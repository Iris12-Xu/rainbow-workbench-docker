"""用同一有限三维滴群比较两个观察者的主虹和副虹视场。"""

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from platform import python_version

import numpy as np

from ..colorimetry import (COLOR_MATCHING_SOURCE, SRGB_SOURCE, encode_display_srgb, matching_xyz,
                         xyz_to_linear_srgb)
from ..output import write_summary
from ..dispersion import DEFAULT_DENSITY_KG_M3, DEFAULT_TEMPERATURE_K, IAPWS_SOURCE, water_refractive_index
from ..provenance import source_revision
from ..references.sphere import deviation_from_cos, folded_rainbow_angle, sphere_angular_power, stationary_cos
from ..scene import Camera, capture, image_shape
from ..solar_spectrum import irradiance_weights, read_g173
from . import scene_case


SUN_DIRECTION = (0., 0., 1.)
ORDERS = (1, 2)
RHO_EDGES_DEG = np.linspace(0., 180., 1801)


def _layer_grid(layer):
    left, right, bottom, top = layer.bounds_xy_m
    center_x, center_y, radius_x, radius_y = layer.ellipse_center_and_radii_m
    pitch = layer.pitch_m
    if (not np.isfinite([left, right, bottom, top, center_x, center_y, radius_x, radius_y, pitch, layer.z_m]).all()
            or not (left < right and bottom < top and min(radius_x, radius_y, pitch) > 0.)):
        raise ValueError("滴群层须给出有限且有效的网格、椭圆和深度")
    xs = np.arange(left + pitch / 2., right, pitch)
    ys = np.arange(bottom + pitch / 2., top, pitch)
    x, y = np.meshgrid(xs, ys)
    support = ((x - center_x) / radius_x)**2 + ((y - center_y) / radius_y)**2 <= 1.
    if not np.any(support):
        raise ValueError("滴群层网格内须有至少一个站位")
    return x[support], y[support]


def _droplet_layers(case):
    parts, records = [], []
    for name, layer in (("foreground", case.foreground), ("background", case.background)):
        x, y = _layer_grid(layer)
        patch = np.zeros_like(x)
        for center_x, center_y, width_x, width_y in layer.patches_xy_and_widths_m:
            if not np.isfinite([center_x, center_y, width_x, width_y]).all() or min(width_x, width_y) <= 0.:
                raise ValueError("滴群斑块须给出有限的中心坐标和正宽度")
            patch = np.maximum(patch, np.exp(-((x - center_x) / width_x)**2 - ((y - center_y) / width_y)**2))
        if (not np.isfinite([layer.base_radius_m, layer.patch_radius_increment_m]).all()
                or layer.base_radius_m <= 0. or layer.patch_radius_increment_m < 0.
                or type(layer.base_drop_count) is not int or layer.base_drop_count <= 0
                or type(layer.patch_extra_drops) is not int or layer.patch_extra_drops < 0):
            raise ValueError("滴群层须给出正的基础滴半径和滴数，以及非负的斑块增量")
        radius = layer.base_radius_m + layer.patch_radius_increment_m * patch
        multiplicity = float(layer.base_drop_count) + np.floor(layer.patch_extra_drops * patch)
        parts.append(np.column_stack((x, y, np.full(x.shape, layer.z_m), radius, multiplicity)))
        records.append({"name": name, **asdict(layer)})
    return np.concatenate(parts), np.repeat(np.arange(len(parts)), [len(part) for part in parts]), records


def _cameras(shape, case):
    positions = np.asarray(case.camera_positions_m, dtype=float)
    if positions.shape != (2, 3) or not np.isfinite(positions).all():
        raise ValueError("场景实验需要两个有限的三维观察者位置")
    if not (np.all(positions[:, 2] < case.foreground.z_m) and case.foreground.z_m < case.background.z_m):
        raise ValueError("两位观察者须在前后两层之前，且前层深度小于后层")
    if not np.isfinite(case.camera_pitch_deg) or not -90. < case.camera_pitch_deg < 90.:
        raise ValueError("相机俯仰须在 (-90°, 90°) 内")
    pitch = np.deg2rad(case.camera_pitch_deg)
    forward = (0., float(np.sin(pitch)), float(np.cos(pitch)))
    return tuple(Camera(tuple(position), forward, (0., 1., 0.), case.camera_fov_deg, shape)
                 for position in positions.tolist())


def _caustic_apices(drops, camera, result, integrated, foreground_z_m):
    records = []
    m = water_refractive_index(550.)
    x, y, z = camera.position_m
    visible = np.flatnonzero(result.visible & (drops[:, 2] == foreground_z_m))
    if not visible.size:
        return records
    for slot, order in enumerate(ORDERS):
        rho = float(folded_rainbow_angle(deviation_from_cos(m, order, stationary_cos(m, order))))
        apex_y = y + (foreground_z_m - z) * np.tan(np.deg2rad(rho))
        apex = [x, float(apex_y), foreground_z_m]
        nearest = visible[np.argmin(np.linalg.norm(drops[visible, :3] - apex, axis=1))]
        row, col = int(result.rows[nearest]), int(result.columns[nearest])
        records.append({
            "order": order, "wavelength_nm": 550., "stationary_angle_deg": rho,
            "reference_plane_z_m": foreground_z_m,
            "ideal_apex_position_m": apex, "nearest_visible_drop_index": int(nearest),
            "nearest_visible_drop_position_m": drops[nearest, :3].tolist(),
            "nearest_visible_drop_rho_deg": float(result.rho_deg[nearest]),
            "nearest_visible_drop_pixel_row_col": [row, col],
            "pixel_power_from_all_layers_w": float(integrated[slot, row, col]),
        })
    return records


def _figures(output, rgb, combined_rgb, integrated):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LogNorm
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10.7, 5.45), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    panels = figure.subplots(2, 3)
    labels = ("Primary", "Secondary", "Combined")
    observers = ("Observer A", "Observer B (moved)")
    for view, axes in enumerate(panels):
        for ax, pixels, label in zip(axes, (*rgb[view], combined_rgb[view]), labels):
            ax.imshow(pixels, interpolation="nearest", origin="upper")
            if view == 0:
                ax.set_title(label)
            ax.set(xticks=[], yticks=[])
            for edge in ax.spines.values():
                edge.set_visible(False)
        axes[0].set_ylabel(observers[view])
    figure.suptitle("Rainbows from two finite droplet layers · shared exposure")
    figure.savefig(output / "scene.png", dpi=150)

    figure = Figure(figsize=(8.2, 5.65), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    panels = figure.subplots(2, 2)
    peak = float(integrated.max())
    norm = LogNorm(vmin=peak * 1.e-4, vmax=peak)
    for view, axes in enumerate(panels):
        for ax, pixels, label in zip(axes, integrated[view], labels):
            image = ax.imshow(np.ma.masked_less_equal(pixels, 0.), norm=norm, cmap="magma",
                              interpolation="nearest", origin="upper")
            if view == 0:
                ax.set_title(label)
            ax.set(xticks=[], yticks=[])
        axes[0].set_ylabel(observers[view])
    figure.colorbar(image, ax=panels, label="Power per pixel (W)", extend="min")
    figure.savefig(output / "power.png", dpi=150)


def _environment():
    return {"git_head_at_run": source_revision(), "python": python_version(), "numpy": np.__version__,
            "scene_study_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "scene_case_source_sha256": sha256(Path(scene_case.__file__).read_bytes()).hexdigest()}


def run(output, solar, *, wavelength_step_nm=5., shape=(132, 200), case=scene_case.DEFAULT_CASE):
    """生成未经曝光处理的波长功率、显示色和彩虹视场对照。"""
    output, solar = Path(output), Path(solar)
    if output.exists():
        raise FileExistsError(output)
    shape = image_shape(shape)
    step = float(wavelength_step_nm)
    if not np.isfinite(step) or not .5 <= step <= 50.:
        raise ValueError("光谱步长须在 0.5–50 nm 内")
    count = round(400. / step)
    if not np.isclose(count * step, 400., rtol=0., atol=1e-9):
        raise ValueError("光谱步长须能整分 380–780 nm")
    aperture_radius = float(case.aperture_radius_m)
    aperture_square = aperture_radius * aperture_radius
    aperture_area = np.pi * aperture_square
    if aperture_radius <= 0. or not 0. < aperture_area < np.inf:
        raise ValueError("入瞳半径须为正，且入瞳面积须为正的有限数值")
    cameras = _cameras(shape, case)
    drops, layer_id, layers = _droplet_layers(case)
    wavelengths = np.linspace(380., 780., count + 1)
    source_nm, source_values, provenance = read_g173(solar)
    normalized_weights, integrated_irradiance = irradiance_weights(wavelengths, source_nm, source_values)
    irradiance = normalized_weights * integrated_irradiance
    indices = water_refractive_index(wavelengths)
    radial = np.asarray([[sphere_angular_power(m, p, RHO_EDGES_DEG).sum(axis=-1) for p in ORDERS]
                         for m in indices])

    spectral = np.empty((len(cameras), len(wavelengths), len(ORDERS), *shape))
    captures = tuple(capture(drops, camera, sun_direction=SUN_DIRECTION, aperture_m2=aperture_area,
                             rho_edges_deg=RHO_EDGES_DEG, radial_power=radial, irradiance_w_m2=irradiance,
                             out=destination)
                     for camera, destination in zip(cameras, spectral))
    integrated = spectral.sum(axis=1)
    xyz = np.einsum("vlprc,lk->vprck", spectral, matching_xyz(wavelengths))
    combined_xyz = xyz.sum(axis=1)
    linear = xyz_to_linear_srgb(xyz)
    combined_linear = xyz_to_linear_srgb(combined_xyz)
    positive = combined_linear[combined_linear > 0.]
    if not positive.size or np.any(integrated.sum(axis=(2, 3)) <= 0.):
        raise FloatingPointError("场景需要可见的主虹、副虹及正显示曝光")
    exposure_quantile = .999
    exposure = 1. / float(np.quantile(positive, exposure_quantile))
    rgb = encode_display_srgb(linear, exposure)
    combined_rgb = encode_display_srgb(combined_linear, exposure)

    layer_pitch = np.array([layer["pitch_m"] for layer in layers])[layer_id]
    normal_tau = np.pi * drops[:, 3]**2 * drops[:, 4] / layer_pitch**2
    layer_records = []
    for i, layer in enumerate(layers):
        member = layer_id == i
        layer_tau = normal_tau[member]
        layer_records.append(layer | {
            "layer_id": i, "site_count": int(member.sum()), "drop_count": int(drops[member, 4].sum()),
            "radius_range_m": [float(drops[member, 3].min()), float(drops[member, 3].max())],
            "max_normal_geometric_optical_depth_estimate": float(layer_tau.max()),
            "mean_normal_geometric_optical_depth_within_active_cells": float(layer_tau.mean()),
        })
    view_records = []
    for camera, view, power in zip(cameras, captures, integrated):
        visible = view.visible
        distance = view.distance_m[visible]
        separation = np.abs(drops[:, 2] - camera.position_m[2])
        oblique_tau = normal_tau * view.distance_m / separation
        layer_maxima = [float(np.max(oblique_tau[visible & (layer_id == i)], initial=0.))
                        for i in range(len(layers))]
        view_records.append({
            "camera": asdict(camera), "in_front_sites": int(view.in_front.sum()),
            "visible_sites": int(visible.sum()), "nonzero_power_pixels_by_order": np.count_nonzero(power, axis=(1, 2)).tolist(),
            "visible_sites_by_layer": np.bincount(layer_id[visible], minlength=len(layers)).tolist(),
            "minimum_distance_m": float(distance.min()), "maximum_distance_m": float(distance.max()),
            "maximum_aperture_half_angle_deg": float(view.aperture_half_angle_deg[visible].max()),
            "maximum_drop_radius_over_distance": float(np.max(drops[visible, 3] / distance)),
            "max_visible_oblique_geometric_optical_depth_estimate_by_layer": layer_maxima,
            "bound_visible_oblique_geometric_optical_depth_estimate": sum(layer_maxima),
            "pixel_power_sum_by_order_w": power.sum(axis=(1, 2)).tolist(),
            "pixel_power_max_by_order_w": power.max(axis=(1, 2)).tolist(),
            "vertical_arc_apices": _caustic_apices(drops, camera, view, power, case.foreground.z_m),
        })
    configuration = {
        "schema_version": 1,
        "environment": _environment(),
        "model": {
            "geometry": "parallel solar illumination, two finite layers of spherical water drops and pinhole projection",
            "sun_direction_photon_propagation": list(SUN_DIRECTION),
            "rho_definition": "angle between photon propagation and sight from observer to drop",
            "projection": "perspective; each site assigned to its center pixel; [row, column] from upper left",
            "pupil": "small aperture solid angle A cos(gamma)/d^2; radial density constant per annulus",
            "approximations": ["geometric optics", "single scattering", "point drop center", "zero thickness per layer",
                               "no extinction, solar angular extent, PSF or other Debye orders"],
            "aperture_area_m2": float(aperture_area), "aperture_radius_m": aperture_radius,
            "camera_pitch_deg": case.camera_pitch_deg,
            "rho_bin_width_deg": float(RHO_EDGES_DEG[1] - RHO_EDGES_DEG[0]), "orders": list(ORDERS),
            "water": {"source": IAPWS_SOURCE, "temperature_k": DEFAULT_TEMPERATURE_K,
                      "density_kg_m3": DEFAULT_DENSITY_KG_M3, "external_refractive_index": 1.},
        },
        "droplet_distribution": {
            "depth_m": float(np.ptp(drops[:, 2])),
            "geometry": "cell centers within the finite ellipse and bounds in each layer, one representative site per cell",
            "site_count": len(drops), "drop_count": int(drops[:, 4].sum()),
            "layers": layer_records,
            "bound_normal_geometric_optical_depth_estimate": sum(
                layer["max_normal_geometric_optical_depth_estimate"] for layer in layer_records),
            "optical_depth_estimate": "multiplicity*pi*radius^2/cell_area, with secant factor for observer rays; bounds sum layer maxima",
        },
        "input_spectrum": {
            **provenance, "band_nm": wavelengths[[0, -1]].tolist(), "step_nm": step, "node_count": len(wavelengths),
            "absolute_band_irradiance_w_m2": integrated_irradiance,
            "scene_illuminant": "collimated use of direct plus circumsolar reference irradiance",
        },
        "views": view_records,
        "physical_output": "W per pixel, summed over each incident wavelength interpolation basis",
        "display": {
            "color_matching_source": COLOR_MATCHING_SOURCE, "srgb_source": SRGB_SOURCE,
            "shared_linear_rgb_exposure": exposure, "shared_exposure_quantile": exposure_quantile,
            "exposure_quantile_population": "positive combined linear-sRGB components from both views",
            "power_figure_limits_w_per_pixel": [float(integrated.max()) * 1.e-4, float(integrated.max())],
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    diagnostics = {field: np.stack([getattr(view, field) for view in captures]) for field in (
        "visible", "in_front", "rows", "columns", "rho_deg", "distance_m", "pupil_cosine", "aperture_half_angle_deg",
    )}
    np.savez_compressed(output / "physical.npz", drops=drops, drop_columns=["x_m", "y_m", "z_m", "radius_m", "count"],
                        drop_layer_id=layer_id, geometric_optical_depth_per_cell=normal_tau,
                        rho_edges_deg=RHO_EDGES_DEG, wavelength_nm=wavelengths, irradiance_w_m2=irradiance,
                        source_nm=source_nm, source_irradiance_w_m2_nm=source_values, refractive_index=indices,
                        orders=ORDERS, radial_power=radial, spectral_power_w=spectral, integrated_power_w=integrated,
                        **diagnostics)
    np.savez_compressed(output / "display_rgb.npz", orders=ORDERS, xyz_by_order=xyz, xyz_combined=combined_xyz,
                        srgb_by_order=rgb, srgb_combined=combined_rgb, exposure=exposure)
    _figures(output, rgb, combined_rgb, integrated)
    write_summary(output, configuration)
    return configuration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solar", type=Path, required=True, help="G173-03 CSV 或官方 ZIP 路径")
    parser.add_argument("--out", type=Path, required=True, help="新的输出目录")
    parser.add_argument("--wavelength-step", type=float, default=5., help="380–780 nm 的分箱步长（nm）")
    options = parser.parse_args()
    try:
        run(options.out, options.solar, wavelength_step_nm=options.wavelength_step)
    except (ValueError, OSError, FloatingPointError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

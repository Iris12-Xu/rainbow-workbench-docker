"""用球滴主虹波动项比较雾滴和雨滴的角谱、色度与角分辨率。"""

import argparse
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from .. import colorimetry, dispersion, solar_spectrum, wave
from ..colorimetry import (COLOR_MATCHING_SOURCE, SRGB_SOURCE, encode_display_srgb, matching_xyz,
                         xyz_to_linear_srgb)
from ..output import write_summary
from ..dispersion import DEFAULT_DENSITY_KG_M3, DEFAULT_TEMPERATURE_K, IAPWS_SOURCE, water_refractive_index
from ..provenance import source_hashes, source_revision
from ..solar_spectrum import irradiance_weights, read_g173


WAVELENGTH_NM = np.linspace(380., 780., 41)
RHO_EDGES_DEG = np.linspace(30., 48., 145)
COARSE_WAVELENGTH_STRIDE = 2
PROFILE_WAVELENGTH_NM = 550.
CHECK_WAVELENGTH_NM = (450., PROFILE_WAVELENGTH_NM, 650.)
MODELS = (("fog_mono", 12., 1.), ("fog_lognormal", 12., 1.35),
          ("rain_mono", 250., 1.), ("rain_lognormal", 250., 1.18))
PROFILE_GROUP = 4
ANGULAR_GROUPS = (1, PROFILE_GROUP, 8)
RADIUS_DEGREES = (7, 13)
ANGULAR_DEGREES = (3, 6)
FRINGE_WINDOW_DEG = 8.
FRINGE_RELATIVE_PROMINENCE = .02
FRINGE_REPORT_LIMIT = 5
MIXTURE_BROADBAND_L1_BUDGET = .01


def _radius_quadrature(median_um, geometric_sigma, degree):
    if geometric_sigma == 1.:
        return np.array([median_um]), np.ones(1)
    nodes, weights = np.polynomial.hermite.hermgauss(degree)
    sizes = median_um * np.exp(np.sqrt(2.) * np.log(geometric_sigma) * nodes)
    return sizes, weights / weights.sum()


def _annular_quadrature(edges, degree):
    """在局部观察角窗内计算归一环带平均权重和各箱立体角。"""
    # 在 μ=cos(ρ) 上积分，方位角对称时 dΩ = 2π|dμ|。
    mu = np.cos(np.deg2rad(edges))
    widths = mu[:-1] - mu[1:]
    centers = (mu[:-1] + mu[1:]) / 2.
    nodes, weights = np.polynomial.legendre.leggauss(degree)
    angles = np.rad2deg(np.arccos(centers[:, None] + widths[:, None] * nodes / 2.))
    return angles, weights / 2., 2. * np.pi * widths


def _weighted_cross_sections(wavelengths, indices, radii, size_weights, angular_nodes, angular_weights):
    shape = angular_nodes.shape
    output = np.zeros((len(wavelengths), shape[0], 2))
    direction = angular_nodes.ravel()
    for i, (wavelength, index) in enumerate(zip(wavelengths, indices)):
        for radius, weight in zip(radii, size_weights):
            values = wave.primary_cross_section(direction, float(radius), float(wavelength), float(index))
            values = np.asarray(values, dtype=float).reshape(*shape, 2)
            if not np.isfinite(values).all() or np.any(values < 0.):
                raise FloatingPointError("单滴主虹微分截面须为有限非负值")
            output[i] += weight * np.einsum("bks,k->bs", values, angular_weights)
    return output


def _binned_average(pixels, solid_angle, group):
    """用立体角加权的粗箱平均替代任意相邻采样点混合。"""
    if group == 1:
        return pixels
    grouped = (pixels * solid_angle).reshape(*pixels.shape[:-1], -1, group)
    return grouped.sum(axis=-1) / solid_angle.reshape(-1, group).sum(axis=-1)


def _half_width(centers, power, peak):
    half = power[peak] / 2.
    left = np.flatnonzero(power[:peak] < half)
    right = np.flatnonzero(power[peak + 1:] < half)
    if not len(left) or not len(right):
        return None
    l, r = int(left[-1]), int(right[0]) + peak + 1
    low = centers[l] + (centers[l + 1] - centers[l]) * (half - power[l]) / (power[l + 1] - power[l])
    high = centers[r] + (centers[r] - centers[r - 1]) * (half - power[r]) / (power[r] - power[r - 1])
    return float(high - low)


def _curve_metrics(centers, power, solid_angle):
    peak = int(np.argmax(power))
    if not np.isfinite(power).all() or power[peak] <= 0.:
        raise FloatingPointError("主虹角窗内须有有限正功率")
    extrema = np.flatnonzero((power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])) + 1
    maxima = np.unique(np.r_[extrema, peak])
    lower = []
    for i, candidate in enumerate(maxima):
        if candidate >= peak or centers[peak] - centers[candidate] > FRINGE_WINDOW_DEG:
            continue
        previous = maxima[i - 1] if i else 0
        following = maxima[i + 1]
        shoulder = max(power[previous:candidate + 1].min(), power[candidate:following + 1].min())
        if power[candidate] - shoulder >= FRINGE_RELATIVE_PROMINENCE * power[peak]:
            lower.append(int(candidate))
    fringes = []
    last = peak
    for candidate in reversed(lower[-FRINGE_REPORT_LIMIT:]):
        trough = float(power[candidate:last + 1].min())
        brightness = float(power[candidate])
        fringes.append({"angle_deg": float(centers[candidate]),
                        "spacing_from_previous_peak_deg": float(centers[last] - centers[candidate]),
                        "height_relative_to_main": brightness / float(power[peak]),
                        "michelson_visibility_against_adjacent_trough": (brightness - trough) / (brightness + trough)})
        last = candidate
    return {"main_peak_bin_center_deg": float(centers[peak]), "main_peak_value": float(power[peak]),
            "main_connected_fwhm_deg": _half_width(centers, power, peak),
            "response_integral_over_angular_window": float(power @ solid_angle),
            "lower_angle_prominent_fringe_count": len(lower), "first_lower_angle_fringes": fringes}


def _xy(xyz):
    total = float(np.sum(xyz))
    return (xyz[:2] / total).tolist() if total > 0. else None


def _compare(test, reference, solid_angle):
    test_total = test.sum(axis=-1)
    ref_total = reference.sum(axis=-1)
    total = float(ref_total @ solid_angle)
    return {"relative_spatial_l1": float(np.abs(test_total - ref_total) @ solid_angle) / total,
            "relative_spatial_l1_sp": ((solid_angle @ abs(test-reference))/(solid_angle @ reference)).tolist(),
            "relative_annulus_integral_difference": float((test_total - ref_total) @ solid_angle) / total,
            "max_abs_bin_difference": float(np.max(np.abs(test_total - ref_total)))}


def _distribution_record(model, radii, weights):
    name, median, sigma = model
    return {"model": name, "median_radius_um": median, "geometric_sigma": sigma,
            "radii_um": radii.tolist(), "normalized_number_weights": weights.tolist(),
            "mean_radius_um": float(weights @ radii), "mean_geometric_cross_section_m2": float(np.pi * (weights @ radii**2) * 1e-12)}


def _environment():
    revision = source_revision()
    packages = {}
    for name in ("numpy", "scipy", "numba", "matplotlib"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"git_head_at_run": revision, "python": platform.python_version(), "platform": platform.platform(),
            "packages": packages, "wave_source_sha256": sha256(Path(wave.__file__).read_bytes()).hexdigest(),
            "study_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


def _figures(output, broadband_sp, angular_resolutions, bin_widths, mono_profile, refined_profile,
             profile_wavelength, colors, radius_degrees):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10.2, 6.3), layout="constrained")
    FigureCanvasAgg(figure)
    panels = figure.subplots(2, 2, sharex=True)
    peak = float(broadband_sp.sum(axis=-1).max())
    labels = (("Fog-size droplets", 0), ("Rain-size droplets", 2))
    fine_centers = (RHO_EDGES_DEG[1:] + RHO_EDGES_DEG[:-1]) / 2.
    for row, (label, first) in enumerate(labels):
        power_ax, fringe_ax = panels[row]
        for i, kind in ((first, "Monodisperse"), (first + 1, f"Lognormal · {radius_degrees[0]} nodes")):
            power = broadband_sp[i].sum(axis=-1)
            power_ax.plot(fine_centers, power, label=f"{kind} · {bin_widths[ANGULAR_GROUPS[0]]:g}°")
            cross_section = mono_profile[i].sum(axis=-1)
            fringe_ax.plot(fine_centers, cross_section / cross_section.max(), label=kind)
        probe_edges, probe_power = angular_resolutions[PROFILE_GROUP]
        power_ax.stairs(probe_power[first + 1].sum(axis=-1), probe_edges,
                        label=f"Lognormal · {bin_widths[PROFILE_GROUP]:g}°",
                        baseline=None, color="#555555", linestyle="--", linewidth=1.)
        check_cross_section = refined_profile[row].sum(axis=-1)
        fringe_ax.plot(fine_centers, check_cross_section / check_cross_section.max(),
                      label=f"Lognormal · {radius_degrees[1]} nodes",
                      color="#555555", linestyle="--", linewidth=1.)
        power_ax.set(yscale="log", ylim=(peak * 1e-6, peak * 1.15), title=label,
                     ylabel="Spectral integral (W/sr per drop)")
        fringe_ax.set(title=f"{profile_wavelength:g} nm angular structure", ylabel="Fraction of each peak")
        for axis in (power_ax, fringe_ax):
            axis.grid(alpha=.23)
            axis.legend(fontsize=8, frameon=False)
    for axis in panels[-1]:
        axis.set_xlabel("Rainbow angle (°)")
    figure.savefig(output / "profiles.png", dpi=155)

    figure = Figure(figsize=(9.2, 3.75), layout="constrained")
    FigureCanvasAgg(figure)
    panels = figure.subplots(4, 1, sharex=True)
    for axis, row, label in zip(panels, colors, ("Fog mono", "Fog lognormal", "Rain mono", "Rain lognormal")):
        axis.imshow(row[None, :, :], origin="upper", extent=(RHO_EDGES_DEG[0], RHO_EDGES_DEG[-1], 0., 1.),
                    interpolation="nearest", aspect="auto")
        axis.set(yticks=[])
        axis.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=8)
    panels[-1].set_xlabel("Rainbow angle (°)")
    figure.suptitle("Approximate display color · one exposure per size family")
    figure.savefig(output / "colors.png", dpi=155)


def run(output, solar, *, radius_degrees=RADIUS_DEGREES):
    """生成单次散射的主虹绝对波动角谱及独立的显示产物。"""
    output, solar = Path(output), Path(solar)
    if output.exists():
        raise FileExistsError(output)
    radius_degrees = tuple(radius_degrees)
    if (len(radius_degrees) != 2 or any(type(degree) is not int for degree in radius_degrees)
            or not 0 < radius_degrees[0] < radius_degrees[1]):
        raise ValueError("粒径求积需要由小到大的两个正整数阶数")
    start = perf_counter()
    requested_nodes = np.asarray((*CHECK_WAVELENGTH_NM, PROFILE_WAVELENGTH_NM))
    node_indices = np.searchsorted(WAVELENGTH_NM, requested_nodes)
    if np.any(node_indices == len(WAVELENGTH_NM)) or not np.array_equal(WAVELENGTH_NM[node_indices], requested_nodes):
        raise ValueError("单色对照波长须是宽带波长网格中的节点")
    check_indices, mono_index = node_indices[:-1], int(node_indices[-1])
    check_wavelengths = WAVELENGTH_NM[check_indices]
    profile_wavelength = WAVELENGTH_NM[mono_index]
    source_wave, source_values, provenance = read_g173(solar)
    coarse_indices = slice(None, None, COARSE_WAVELENGTH_STRIDE)
    coarse_wavelengths = WAVELENGTH_NM[coarse_indices]
    fine_spacing = float(WAVELENGTH_NM[1] - WAVELENGTH_NM[0])
    coarse_spacing = float(coarse_wavelengths[1] - coarse_wavelengths[0])
    coarse_nm_label = f"{coarse_spacing:g}nm"
    angular_edges = {group: RHO_EDGES_DEG[::group] for group in ANGULAR_GROUPS}
    bin_widths = {group: float(edges[1] - edges[0]) for group, edges in angular_edges.items()}
    angular_degree, angular_refined_degree = ANGULAR_DEGREES
    radius_degree, radius_refined_degree = radius_degrees
    weights_fine, incident_total = irradiance_weights(WAVELENGTH_NM, source_wave, source_values)
    weights_coarse, incident_coarse_total = irradiance_weights(coarse_wavelengths, source_wave, source_values)
    weights_fine *= incident_total
    weights_coarse *= incident_coarse_total
    indices = water_refractive_index(WAVELENGTH_NM)
    angular_nodes, angular_weights, solid_angle = _annular_quadrature(RHO_EDGES_DEG, angular_degree)
    angular_nodes_check, angular_weights_check, _ = _annular_quadrature(RHO_EDGES_DEG, angular_refined_degree)
    profile_nm_label = f"{profile_wavelength:g}nm"
    profile_metrics_key = f"cross_section_{profile_wavelength:g}_nm_by_resolution_deg"
    nodal_cross_section = []
    size_quadrature_raw = {}
    refinement_raw = {}
    distributions = []
    size_convergence, broadband_size_convergence, angle_convergence = {}, {}, {}
    refined_profile = []
    for model in MODELS:
        name, median, sigma = model
        radii, size_weights = _radius_quadrature(median, sigma, radius_degree)
        size_quadrature_raw[f"{name}_radii_um"] = radii
        size_quadrature_raw[f"{name}_number_weights"] = size_weights
        distribution = _distribution_record(model, radii, size_weights)
        distributions.append(distribution)
        print(f"08 {name}: {len(radii)} radii × {len(WAVELENGTH_NM)} wavelengths", flush=True)
        primary = _weighted_cross_sections(WAVELENGTH_NM, indices, radii, size_weights, angular_nodes, angular_weights)
        nodal_cross_section.append(primary)
        if sigma == 1.:
            refined = _weighted_cross_sections(check_wavelengths, indices[check_indices], radii, size_weights,
                                               angular_nodes_check, angular_weights_check)
            angle_convergence[name] = [_compare(primary[i], ref, solid_angle) for i, ref in zip(check_indices, refined)]
            refinement_raw[f"{name}_gl{angular_refined_degree}_dcs_sp_m2_per_sr"] = refined
        else:
            refine_radii, refine_weights = _radius_quadrature(median, sigma, radius_refined_degree)
            distribution["refined_quadrature"] = _distribution_record(model, refine_radii, refine_weights)
            size_quadrature_raw[f"{name}_refined_radii_um"] = refine_radii
            size_quadrature_raw[f"{name}_refined_number_weights"] = refine_weights
            print(f"08 {name} refinement: {len(refine_radii)} radii × {len(WAVELENGTH_NM)} wavelengths", flush=True)
            refined = _weighted_cross_sections(WAVELENGTH_NM, indices, refine_radii, refine_weights,
                                               angular_nodes, angular_weights)
            size_convergence[name] = [_compare(primary[i], refined[i], solid_angle) for i in check_indices]
            refinement_raw[f"{name}_gh{radius_refined_degree}_dcs_sp_m2_per_sr"] = refined
            refined_power = np.einsum("lbp,l->bp", refined, weights_fine)
            refinement_raw[f"{name}_gh{radius_refined_degree}_broadband_sp_w_per_sr"] = refined_power
            broadband_power = np.einsum("lbp,l->bp", primary, weights_fine)
            broadband_size_convergence[name] = {}
            for group in ANGULAR_GROUPS:
                test = _binned_average(broadband_power.T, solid_angle, group).T
                reference = _binned_average(refined_power.T, solid_angle, group).T
                comparison = _compare(test, reference, solid_angle.reshape(-1, group).sum(axis=1))
                broadband_size_convergence[name][str(bin_widths[group])] = comparison | {
                    "within_same_window_l1_budget": max(comparison["relative_spatial_l1_sp"])
                    <= MIXTURE_BROADBAND_L1_BUDGET,
                }
            refined_profile.append(refined[mono_index])

    cross = np.asarray(nodal_cross_section)
    spectral_sp = cross * weights_fine[None, :, None, None]
    broadband_sp = spectral_sp.sum(axis=1)
    broadband_coarse = np.einsum("mlbp,l->mbp", cross[:, coarse_indices], weights_coarse)
    xyz = np.einsum("mlb,lc->mbc", spectral_sp.sum(axis=-1), matching_xyz(WAVELENGTH_NM))
    linear = xyz_to_linear_srgb(xyz)
    exposures = np.repeat([1. / float(linear[begin:begin + 2].max()) for begin in (0, 2)], 2)
    colors = np.stack([encode_display_srgb(l, float(e)) for l, e in zip(linear, exposures)])
    mono_profile = cross[:, mono_index]
    resolution_arrays = {}
    metrics = {name: {"broadband_by_resolution_deg": {}, profile_metrics_key: {}}
               for name, _, _ in MODELS}
    angular_resolutions = {}
    for group, edges in angular_edges.items():
        centers = (edges[:-1] + edges[1:]) / 2.
        omega = solid_angle.reshape(-1, group).sum(axis=-1)
        resolved = _binned_average(broadband_sp.swapaxes(1, 2), solid_angle, group).swapaxes(1, 2)
        resolved_cross = _binned_average(mono_profile.swapaxes(1, 2), solid_angle, group).swapaxes(1, 2)
        target = bin_widths[group]
        # 数值地检查每个通道的观测角窗功率在合箱前后保持相同。
        if not np.allclose(np.einsum("mbp,b->mp", resolved, omega),
                           np.einsum("mbp,b->mp", broadband_sp, solid_angle), rtol=1e-14, atol=0.):
            raise FloatingPointError("不同角分辨率的角窗积分不闭合")
        angular_resolutions[group] = (edges, resolved)
        resolution_arrays[f"resolution_{group}_rho_edges_deg"] = edges
        resolution_arrays[f"resolution_{group}_solid_angle_sr"] = omega
        resolution_arrays[f"resolution_{group}_broadband_sp_w_per_sr"] = resolved
        resolution_arrays[f"resolution_{group}_dcs_{profile_nm_label}_sp_m2_per_sr"] = resolved_cross
        for i, (name, _, _) in enumerate(MODELS):
            metrics[name]["broadband_by_resolution_deg"][str(target)] = _curve_metrics(centers, resolved[i].sum(axis=-1), omega)
            metrics[name][profile_metrics_key][str(target)] = _curve_metrics(
                centers, resolved_cross[i].sum(axis=-1), omega)
    for i, (name, _, _) in enumerate(MODELS):
        peak = int(np.argmax(broadband_sp[i].sum(axis=-1)))
        metrics[name]["approximate_cie1931_xy_at_broadband_peak"] = _xy(xyz[i, peak])
        metrics[name]["approximate_cie1931_xy_integrated_over_window"] = _xy(solid_angle @ xyz[i])

    calculation_seconds = perf_counter() - start
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "physical.npz", model_names=[name for name, _, _ in MODELS], channels=["S", "P"],
                        wavelength_nm=WAVELENGTH_NM, check_wavelength_nm=check_wavelengths,
                        **{f"wavelength_{coarse_nm_label}": coarse_wavelengths}, refractive_index=indices,
                        rho_edges_deg=RHO_EDGES_DEG, solid_angle_sr=solid_angle,
                        source_wavelength_nm=source_wave, source_irradiance_w_m2_nm=source_values,
                        node_irradiance_w_m2=weights_fine,
                        **{f"node_irradiance_{coarse_nm_label}_w_m2": weights_coarse},
                        differential_cross_section_sp_m2_per_sr=cross, nodal_radiant_intensity_sp_w_per_sr=spectral_sp,
                        broadband_radiant_intensity_sp_w_per_sr=broadband_sp,
                        **{f"broadband_radiant_intensity_{coarse_nm_label}_sp_w_per_sr": broadband_coarse},
                        **size_quadrature_raw, **resolution_arrays, **refinement_raw)
    np.savez_compressed(output / "display_rgb.npz", model_names=[name for name, _, _ in MODELS],
                        rho_edges_deg=RHO_EDGES_DEG, spectral_weighted_xyz=xyz, srgb=colors, exposures=exposures)
    _figures(output, broadband_sp, angular_resolutions, bin_widths, mono_profile, refined_profile,
             profile_wavelength, colors, radius_degrees)
    summary = {
        "schema_version": 1, "environment": _environment(), "calculation_seconds_excluding_exports": calculation_seconds,
        "source_files_sha256": source_hashes(__file__, wave.__file__, dispersion.__file__, solar_spectrum.__file__,
                                       colorimetry.__file__),
        "observable": {"differential_cross_section": "m²/sr per drop, including unpolarized S/P weights",
                       "radiant_intensity": "W/sr per drop, after applying absolute collimated irradiance",
                       "angular_window_deg": RHO_EDGES_DEG[[0, -1]].tolist(),
                       "resolution": "annular top-hat averages in cos(rho), centered coordinates reported per bin",
                       "scene": "single-scattering expectation per drop, incoherent number mixture of spherical droplets",
                       "scope": "Debye primary term; synthetic isolated droplets without scene propagation or instrument noise"},
        "water": {"source": IAPWS_SOURCE, "temperature_k": DEFAULT_TEMPERATURE_K,
                  "density_kg_m3": DEFAULT_DENSITY_KG_M3, "external_refractive_index": 1.},
        "solar": {**provenance, "window_nm": WAVELENGTH_NM[[0, -1]].tolist(), "integrated_w_m2": incident_total,
                  "coarse_integrated_w_m2": incident_coarse_total, "node_spacing_nm": [fine_spacing, coarse_spacing],
                  "convention": "G173 Direct+circumsolar direct-normal irradiance treated as collimated"},
        "distributions": distributions,
        "fringe_metric": {"lower_angle_window_deg": FRINGE_WINDOW_DEG,
                          "local_prominence_relative_to_main_peak": FRINGE_RELATIVE_PROMINENCE,
                          "maximum_reported_fringes": FRINGE_REPORT_LIMIT,
                          "fwhm": "connected half-maximum interval around the global peak, linearly interpolated from bin centers",
                          "visibility": "Michelson ratio of each reported local maximum and its trough toward the next reported maximum"},
        "metrics": metrics,
        "convergence": {
            "definitions": "relative L1 and integral error use solid angle and the separately refined sample as denominator",
            "angular_gauss_legendre_degrees": list(ANGULAR_DEGREES),
            "radius_gauss_hermite_degrees": list(radius_degrees),
            "monochromatic_comparison_wavelengths_nm": check_wavelengths.tolist(),
            "angular_comparison_monodisperse_m2_per_sr": angle_convergence,
            "radius_monochromatic_comparison_lognormal_m2_per_sr": size_convergence,
            "radius_broadband_comparison_lognormal_w_per_sr": broadband_size_convergence,
            "radius_broadband_same_window_l1_budget": MIXTURE_BROADBAND_L1_BUDGET,
            "wavelength_comparison_w_per_sr": {name: _compare(broadband_coarse[i], broadband_sp[i], solid_angle)
                                                for i, (name, _, _) in enumerate(MODELS)},
        },
        "display": {"exposures_by_model": exposures.tolist(), "shared_within_each_size_family": True,
                    "matching_functions": COLOR_MATCHING_SOURCE, "srgb_encoding": SRGB_SOURCE,
                    "physical_power_and_color_files_are_separate": True},
    }
    write_summary(output, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solar", type=Path, required=True, help="G173-03 CSV 或官方 ZIP 路径")
    parser.add_argument("--out", type=Path, required=True, help="新的输出目录")
    parser.add_argument("--radius-degrees", type=int, nargs=2, metavar=("BASE", "REFINED"),
                        default=RADIUS_DEGREES, help="粒径的基准及加密 Gauss–Hermite 阶数")
    args = parser.parse_args()
    try:
        run(args.out, args.solar, radius_degrees=args.radius_degrees)
    except (ValueError, OSError, FloatingPointError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

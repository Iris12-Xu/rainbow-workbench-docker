"""同一入射采样下的逐波长水滴追迹与独立的显示颜色导出。"""

import numpy as np

from .colorimetry import COLOR_MATCHING_SOURCE, SRGB_SOURCE, encode_display_srgb, matching_xyz, xyz_to_linear_srgb
from .output import write_summary
from .dispersion import DEFAULT_DENSITY_KG_M3, DEFAULT_TEMPERATURE_K, IAPWS_SOURCE, water_refractive_index
from .observables.far_field import collect
from .conditions import MAX_ORDER, check_order


DEFAULT_WAVELENGTHS_NM = tuple(range(380, 781, 10))


def wavelength_weights(wavelengths_nm):
    """波长坐标严格递增。多波长为平坦入射谱的归一化梯形权重。"""
    wavelengths = np.asarray(wavelengths_nm, dtype=float)
    if wavelengths.ndim != 1 or not wavelengths.size or not np.isfinite(wavelengths).all():
        raise ValueError("波长须为非空的一维有限数值序列")
    delta = np.diff(wavelengths)
    if np.any(delta <= 0.):
        raise ValueError("波长须严格递增且互异")
    if len(wavelengths) == 1:
        return np.ones(1)
    return np.r_[delta[0], delta[:-1] + delta[1:], delta[-1]] / (2*delta.sum())


def display_colors(wavelengths, weights, radial_sp):
    """把各阶径向箱功率转换为 XYZ 和显示用 sRGB。路径轴包含外反射、p0、p1…"""
    cmf = matching_xyz(wavelengths)
    xyz = np.einsum("lpr,lc,l->prc", radial_sp.sum(axis=-1), cmf, weights)
    rainbow_xyz = xyz[2:]
    combined = rainbow_xyz.sum(axis=0)
    linear = xyz_to_linear_srgb(rainbow_xyz)
    combined_linear = xyz_to_linear_srgb(combined)
    brightest = max(0., float(combined_linear.max()), float(linear.max(initial=0.)))
    exposure = 1. / brightest if brightest else 1.
    return {"xyz_by_order": rainbow_xyz, "xyz_combined": combined,
            "srgb_by_order": encode_display_srgb(linear, exposure),
            "srgb_combined": encode_display_srgb(combined_linear, exposure),
            "exposure": exposure}


def run(wavelengths_nm, direction, rays, output, *, max_order=MAX_ORDER):
    """保存可加权重算的物理功率和独立的径向 RGB 预览。"""
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}")
    wavelengths = np.asarray(wavelengths_nm, dtype=float)
    indices = water_refractive_index(wavelengths)
    weights = wavelength_weights(wavelengths)
    check_order(max_order)
    radial, path, residual, slices = [], [], [], []

    for number, (wavelength, index, weight) in enumerate(zip(wavelengths, indices, weights)):
        summary, field, _ = collect(float(index), direction, rays, max_order=max_order)
        full_sp = field["path_power_sp"].sum(axis=0) + field["residual_power_sp"]
        closure = float(np.max(np.abs(full_sp - .5)))
        errors = np.array([closure, *summary["errors"].values()])
        if not np.isfinite(errors).all() or errors.max() > 1e-12:
            raise FloatingPointError(f"{wavelength:g} nm 的功率闭合超限")
        if number == 0:
            output.mkdir(parents=True, exist_ok=False)
            (output / "far_field").mkdir()
            paths, rho_edges = field["paths"], field["rho_edges_deg"]
            base = {key: summary[key] for key in ("geometry", "external_refractive_index", "incidence_direction",
                                                   "incidence_frame", "sampling", "stop", "polarization")}
        filename = f"far_field/{number:04d}.npz"
        np.savez_compressed(output / filename, wavelength_nm=wavelength, refractive_index=index, **field)
        radial.append(field["radial_power_sp"])
        path.append(field["path_power_sp"])
        residual.append(field["residual_power_sp"])
        slices.append({"wavelength_nm": float(wavelength), "refractive_index": float(index),
                       "input_weight": float(weight), "far_field_file": filename, "sp_closure": closure,
                       "residual_power_sp": field["residual_power_sp"].tolist(),
                       "residual_power": float(field["residual_power_sp"].sum())})
        del field  # 二维远场逐波长落盘，避免在高阶运行中累积大数组。

    radial_sp, path_sp, tail_sp = np.stack(radial), np.stack(path), np.stack(residual)
    integrated_tail_sp = weights @ tail_sp
    np.savez_compressed(output / "spectral_power.npz", wavelengths_nm=wavelengths, refractive_indices=indices,
                        input_weights=weights, paths=paths, channels=["S", "P"], rho_edges_deg=rho_edges,
                        radial_power_sp=radial_sp, path_power_sp=path_sp, residual_power_sp=tail_sp,
                        integrated_radial_power_sp=np.einsum("l,lprs->prs", weights, radial_sp),
                        integrated_path_power_sp=np.einsum("l,lps->ps", weights, path_sp),
                        integrated_residual_power_sp=integrated_tail_sp)
    colors = display_colors(wavelengths, weights, radial_sp)
    np.savez_compressed(output / "display_rgb.npz", orders=np.arange(1, max_order + 1),
                        rho_edges_deg=rho_edges, **colors)
    summary = {"schema_version": 1, **base, "slices": slices,
               "dispersion": {"model": "IAPWS R9-97", "temperature_k": DEFAULT_TEMPERATURE_K,
                              "density_kg_m3": DEFAULT_DENSITY_KG_M3,
                              "source": IAPWS_SOURCE},
               "wavelength_units": "vacuum nm", "input_spectrum": "flat per nm, trapezoidal weights normalized to 1",
               "power_normalization": "each monochromatic slice per unit incident at its wavelength; integrated power uses input_weights",
               "integrated_residual_power_sp": integrated_tail_sp.tolist(),
               "integrated_residual_power": float(integrated_tail_sp.sum()),
               "color": {"observer": "Wyman et al. 2013 fit to CIE 1931 2 degree",
                         "observer_source": COLOR_MATCHING_SOURCE,
                         "encoding": "sRGB D65", "encoding_source": SRGB_SOURCE, "exposure": colors["exposure"],
                         "quantity": "relative bin power, display only; rainbow orders p>=1"}}
    write_summary(output, summary)

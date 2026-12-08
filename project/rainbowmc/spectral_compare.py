"""Reweight a completed optical run with flat and G173-03 direct spectra."""

import json
from hashlib import sha256
from zipfile import BadZipFile

import numpy as np

from .colorimetry import encode_display_srgb, matching_xyz, xyz_to_linear_srgb
from .output import write_csv, write_summary
from .raytrace.disk_sampling import MAX_RAYS, SAMPLING_RULE
from .references.sphere import sphere_angular_power
from .solar_spectrum import irradiance_weights, read_g173
from .raytrace.sphere import incidence_frame
from .spectrum import wavelength_weights


PROFILES = ("flat", "solar")
CHECK_ORDERS = (1, 2)
RAY_CHECK_NM = (450., 550., 650.)
CLOSURE_ATOL = 1e-12
PATH_RTOL = .01
ANGULAR_RTOL = .02


def _validate_manifest(summary, wave, indices, path_count):
    try:
        if not isinstance(summary, dict) or summary.get("schema_version") != 1 or not summary["dispersion"]:
            raise ValueError("缺少版本或色散信息")
        if summary["geometry"]["type"] != "sphere":
            raise ValueError("几何须为球形液滴")
        incidence_frame(summary["incidence_direction"])
        sampling = summary["sampling"]
        if (sampling["rule"] != SAMPLING_RULE or sampling["seed"] is not None
                or type(sampling["count"]) is not int or not 1 <= sampling["count"] <= MAX_RAYS):
            raise ValueError("入射采样规则或光线数无效")
        stop = summary["stop"]
        if stop["condition"] != "max_order" or stop["max_order"] != path_count - 2:
            raise ValueError("截断阶数与原始路径轴不一致")
        slices = summary["slices"]
        if (not isinstance(slices, list) or not np.array_equal([s["wavelength_nm"] for s in slices], wave)
                or not np.array_equal([s["refractive_index"] for s in slices], indices)):
            raise ValueError("逐波长记录与原始响应不一致")
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"不完整或不一致的 spectrum 清单：{exc}") from exc


def read_run(folder):
    with (folder / "summary.json").open(encoding="utf-8") as handle:
        summary = json.load(handle)
    path = folder / "spectral_power.npz"
    keys = ("wavelengths_nm", "refractive_indices", "paths", "channels", "rho_edges_deg",
            "radial_power_sp", "path_power_sp", "residual_power_sp")
    try:
        with path.open("rb") as stream, np.load(stream, allow_pickle=False) as archive:
            data = {key: archive[key] for key in keys}
    except KeyError as exc:
        raise ValueError(f"缺少原始光谱字段：{exc}") from exc
    except (BadZipFile, EOFError, ValueError) as exc:
        raise ValueError(f"无法读取原始光谱 NPZ：{path}") from exc
    wave, paths, edges = (data[key] for key in ("wavelengths_nm", "paths", "rho_edges_deg"))
    radial, power, tail = (data[key] for key in keys[-3:])
    if (wave.ndim != 1
            or data["refractive_indices"].shape != wave.shape or not np.isfinite(wave).all()
            or not np.all((1. < data["refractive_indices"]) & (data["refractive_indices"] < 2.))
            or len(wave) < 2 or not np.all(np.diff(wave) > 0) or edges.ndim != 1 or len(edges) < 2
            or edges[0] != 0 or edges[-1] != 180 or not np.all(np.diff(edges) > 0)
            or paths.ndim != 1 or len(paths) < 4
            or not np.array_equal(paths, ["external_reflection", *(f"p{p}" for p in range(len(paths)-1))])
            or not np.array_equal(data["channels"], ["S", "P"])
            or radial.shape != (len(wave), len(paths), len(edges)-1, 2)
            or power.shape != (len(wave), len(paths), 2) or tail.shape != (len(wave), 2)):
        raise ValueError("需要带 S/P、原始角箱和主副虹的完整 spectrum 跑次")
    if (any(not np.all(np.isfinite(entry) & (entry >= 0)) for entry in (radial, power, tail))
            or not np.allclose(radial.sum(axis=-2), power, atol=CLOSURE_ATOL, rtol=0)
            or not np.allclose(power.sum(axis=1)+tail, .5, atol=CLOSURE_ATOL, rtol=0)):
        raise ValueError("输入光谱的角箱或分路径功率未闭合")
    if np.any(power[:, 2:4] <= 0.):
        raise ValueError("每个波长的主虹和副虹都需要正的 S/P 出射功率")
    _validate_manifest(summary, wave, data["refractive_indices"], len(paths))
    return data, summary


def combine(data, index, source_nm, irradiance):
    wave = data["wavelengths_nm"][index]
    solar, total = irradiance_weights(wave, source_nm, irradiance)
    weights = np.stack((wavelength_weights(wave), solar))
    radial, path, tail = (data[key][index] for key in ("radial_power_sp", "path_power_sp", "residual_power_sp"))
    return {"input_weights": weights, "solar_band_irradiance_w_m2": total,
            "radial_power_sp": np.einsum("il,lprs->iprs", weights, radial),
            "path_power_sp": np.einsum("il,lps->ips", weights, path),
            "residual_power_sp": weights @ tail,
            "xyz": np.einsum("il,lpr,lc->iprc", weights, radial.sum(axis=-1), matching_xyz(wave))}


def _l1(estimate, reference):
    return float(np.abs(estimate-reference).sum()/reference.sum())


def _polarized_error(estimate, reference):
    return {"angular_rel_l1": _l1(estimate.sum(axis=-1), reference.sum(axis=-1)),
            "angular_sp_rel_l1": {channel: _l1(estimate[:, j], reference[:, j])
                                  for j, channel in enumerate(("S", "P"))}}


def _largest_angular_error(row):
    return max(row["angular_rel_l1"], *row["angular_sp_rel_l1"].values())


def _indices(wave, selection):
    positions = np.searchsorted(wave, selection)
    if np.any(positions == len(wave)) or not np.array_equal(wave[positions], selection):
        raise ValueError("采样复核波长须精确出现在正式跑次中")
    return positions


def _ray_check(data, summary, folder, orders):
    high, high_summary = read_run(folder)
    wave = high["wavelengths_nm"]
    positions = _indices(data["wavelengths_nm"], wave)
    if (tuple(wave) != RAY_CHECK_NM or any(not np.array_equal(high[key], data[key]) for key in ("paths", "rho_edges_deg"))
            or not np.array_equal(high["refractive_indices"], data["refractive_indices"][positions])
            or any(summary.get(key) != high_summary.get(key) for key in ("geometry", "dispersion", "incidence_direction", "stop"))
            or high_summary["sampling"]["rule"] != summary["sampling"]["rule"]
            or high_summary["sampling"]["count"] < 2*summary["sampling"]["count"]):
        raise ValueError("采样复核须采用同一参数、角箱和采样规则，在三个代表波长至少加倍光线数")
    return [{"wavelength_nm": float(w), "order": p, "rays": high_summary["sampling"]["count"], **_polarized_error(
        data["radial_power_sp"][low_i, slot], high["radial_power_sp"][i, slot])}
        for i, (w, low_i) in enumerate(zip(wave, positions)) for p, slot in orders.items()]


def _grid_check(data, source, irradiance, fine, orders):
    wave = data["wavelengths_nm"]
    step = float(wave[1]-wave[0])
    if ((len(wave)-1) < 4 or (len(wave)-1) % 4 or step > 2.5
            or not np.allclose(np.diff(wave), step, atol=1e-10, rtol=0)
            or wave[0] != 380. or wave[-1] != 780.):
        raise ValueError("正式收敛检查需要 380–780 nm、步长不超过 2.5 nm 且可抽稀 4 倍的均匀网格")
    rows, contrasts = [], []
    for stride in (2, 4):
        coarse = combine(data, slice(None, None, stride), source, irradiance)
        for i, profile in enumerate(PROFILES):
            for p, slot in orders.items():
                expected = fine["path_power_sp"][i, slot].sum()
                power_error = float(abs(coarse["path_power_sp"][i, slot].sum()-expected)/expected)
                angular = _polarized_error(coarse["radial_power_sp"][i, slot], fine["radial_power_sp"][i, slot])
                color_y_error = _l1(coarse["xyz"][i, slot, :, 1], fine["xyz"][i, slot, :, 1])
                rows.append({"profile": profile, "order": p, "step_nm": step*stride,
                             "power_rel_error": power_error, **angular,
                             "color_y_rel_l1": color_y_error, "required": stride == 2,
                             "passed": power_error < PATH_RTOL and max(_largest_angular_error(angular), color_y_error) < ANGULAR_RTOL})
        for p, slot in orders.items():
            dense = fine["radial_power_sp"][:, slot].sum(axis=-1)
            sparse = coarse["radial_power_sp"][:, slot].sum(axis=-1)
            delta = np.abs((sparse[1]-sparse[0])-(dense[1]-dense[0])).sum()/dense[0].sum()
            contrasts.append({"order": p, "step_nm": step*stride, "contrast_rel_l1": float(delta), "required": stride == 2})
    return rows, contrasts


def _draw(output, edges, radial, rgb, orders):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    panels, strips = fig.subplots(2, 2, sharex="col", gridspec_kw={"height_ratios": (1, .12)})
    total = radial.sum(axis=-1)/np.diff(edges)
    centers = (edges[:-1]+edges[1:])/2
    for p, ax, strip in zip(CHECK_ORDERS, panels, strips):
        slot = orders[p]
        for i, color in enumerate(("#35689c", "#cd592d")):
            ax.stairs(total[i, slot], edges, color=color, label=PROFILES[i])
        ax.set(title=f"Order {p}", ylabel="Incident power fraction per degree")
        ax.grid(alpha=.18)
        ax.legend(loc="upper left", frameon=False)
        strip.imshow(rgb[:, p-1], aspect="auto", extent=[edges[0], edges[-1], 0, 2], interpolation="nearest", origin="upper")
        peaks = centers[np.argmax(total[:, slot], axis=-1)]
        margin = 4 if p == 1 else 6
        strip.set(xlim=(max(0., peaks.min()-margin), min(180., peaks.max()+margin)),
                  yticks=[], xlabel="Rainbow angle from backward axis (°)")
    fig.suptitle("Flat vs G173-03 direct · common incident power and RGB exposure (top flat, bottom solar)")
    fig.savefig(output, dpi=150)


def run(folder, table, output, *, convergence=False, ray_check=None):
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}")
    if convergence and ray_check is None:
        raise ValueError("正式收敛验收需要明确提供加密的 --ray-check 跑次")
    data, metadata = read_run(folder)
    source, irradiance, provenance = read_g173(table)
    fine = combine(data, slice(None), source, irradiance)
    radial, power, tail, xyz = (fine[key] for key in ("radial_power_sp", "path_power_sp", "residual_power_sp", "xyz"))
    edges, wave = data["rho_edges_deg"], data["wavelengths_nm"]
    orders = {p: list(data["paths"]).index(f"p{p}") for p in CHECK_ORDERS}
    errors = {"path_closure": float(np.abs(power.sum(axis=1)+tail-.5).max()),
              "angular_sum": float(np.abs(radial.sum(axis=-2)-power).max())}
    closure_passed = max(errors.values()) <= CLOSURE_ATOL
    grid, grid_contrasts = _grid_check(data, source, irradiance, fine, orders) if convergence else ([], [])
    ray = _ray_check(data, metadata, ray_check, orders) if ray_check is not None else []
    reference_errors, reference_contrasts = [], {}
    if convergence:
        for p, slot in orders.items():
            reference = np.array([sphere_angular_power(m, p, edges) for m in data["refractive_indices"]])
            exact = np.einsum("il,lrs->irs", fine["input_weights"], reference)
            observed = radial[:, slot]
            for i, profile in enumerate(PROFILES):
                reference_errors.append({"profile": profile, "order": p,
                                         **_polarized_error(observed[i], exact[i])})
            observed, exact = observed.sum(axis=-1), exact.sum(axis=-1)
            reference_contrasts[p] = float(np.abs((observed[1]-observed[0])-(exact[1]-exact[0])).sum()/observed[0].sum())
    passed = (closure_passed and all(row["passed"] for row in grid if row["required"])
              and all(_largest_angular_error(row) < ANGULAR_RTOL for row in [*ray, *reference_errors]))
    xyz_orders = xyz[:, 2:]
    xyz_combined = xyz_orders.sum(axis=1)
    linear = xyz_to_linear_srgb(xyz_orders)
    linear_sum = xyz_to_linear_srgb(xyz_combined)
    peak = max(float(linear.max()), float(linear_sum.max()))
    exposure = 1./peak if peak > 0 else 1.
    rgb = encode_display_srgb(linear, exposure)
    rows = [{"path": str(path), "flat_power": float(a), "solar_power": float(b),
             "solar_minus_flat": float(b-a), "relative_change": float((b-a)/a) if a > 0 else ""}
            for path, a, b in zip([*data["paths"], "tail"], *np.concatenate((power.sum(axis=-1), tail.sum(axis=-1)[:, None]), axis=1))]
    changes = []
    for p, slot in orders.items():
        change = _l1(radial[1, slot].sum(axis=-1), radial[0, slot].sum(axis=-1))
        checks = [r["contrast_rel_l1"] for r in grid_contrasts if r["order"] == p and r["required"]]
        if p in reference_contrasts:
            checks.append(reference_contrasts[p])
        changes.append({"order": p, "solar_vs_flat_l1": change, "max_checked_numerical_l1": max(checks, default=None),
                        "reference_contrast_l1": reference_contrasts.get(p),
                        "larger_than_checked_contrast_variations": change > max(checks) if checks else None})

    manifest_sha = sha256((folder / "summary.json").read_bytes()).hexdigest()
    response_sha = sha256((folder / "spectral_power.npz").read_bytes()).hexdigest()
    ray_identity = None if ray_check is None else {
        "path": str(ray_check.resolve()), "rays": ray[0]["rays"],
        "manifest_sha256": sha256((ray_check / "summary.json").read_bytes()).hexdigest(),
        "response_sha256": sha256((ray_check / "spectral_power.npz").read_bytes()).hexdigest(),
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "power.npz", profiles=PROFILES, wavelengths_nm=wave, rho_edges_deg=edges,
                        paths=data["paths"], bands="vacuum nm", channels=data["channels"], input_weights=fine["input_weights"],
                        radial_power_sp=radial, path_power_sp=power, residual_power_sp=tail)
    np.savez_compressed(output / "color.npz", profiles=PROFILES, rho_edges_deg=edges,
                        orders=np.arange(1, xyz_orders.shape[1]+1), xyz_by_order=xyz_orders, xyz_combined=xyz_combined,
                        srgb_by_order=rgb, srgb_combined=encode_display_srgb(linear_sum, exposure), exposure=exposure)
    write_csv(output / "power.csv", rows)
    _draw(output / "comparison.png", edges, radial, rgb, orders)
    write_summary(output, {"schema_version": 1, "passed": passed, "formal_validation": convergence, "source": provenance,
               "input_run": str(folder.resolve()), "input_response_sha256": response_sha,
               "input_manifest_sha256": manifest_sha, "ray_check_input": ray_identity,
               "band_nm": [float(wave[0]), float(wave[-1])], "wavelength_count": len(wave), "sampling": metadata["sampling"],
               "solar_band_irradiance_w_m2": fine["solar_band_irradiance_w_m2"],
               "normalization": "equal total incident power within the selected band; power shown as incident fractions",
               "secondary_to_primary": dict(zip(PROFILES, map(float, power[:, orders[2]].sum(axis=-1)/power[:, orders[1]].sum(axis=-1)))),
               "exposure": exposure, "errors": errors, "wavelength_convergence": grid, "ray_check": ray,
               "independent_angular_reference": reference_errors, "angular_change": changes, "grid_contrast": grid_contrasts,
               "contrast_check_definition": "numerical comparison of the solar-minus-flat curve; representative wavelength ray checks are separate",
               "thresholds": {"closure": CLOSURE_ATOL, "path_relative": PATH_RTOL, "angular_relative_l1": ANGULAR_RTOL}})
    return passed

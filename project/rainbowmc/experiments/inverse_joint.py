"""在同一组合成观测下检验粒径和波长的联合可辨识性。"""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from .. import dispersion, inverse, wave
from ..observables import angular_scan
from ..dispersion import DEFAULT_DENSITY_KG_M3, DEFAULT_TEMPERATURE_K, IAPWS_SOURCE, water_refractive_index
from ..provenance import source_hashes, source_revision


THETA = np.linspace(134., 145.5, 116)
TRUE_RADIUS_UM = 107.3
TRUE_WAVELENGTH_NM = 557.4
REFERENCE_RADIUS_UM, REFERENCE_WAVELENGTH_NM = 100., 550.
FWHM_DEG = .25
TRUTH_STEP_DEG, TRUTH_EXTRA_TERMS = .005, 16
FIT_STEP_DEG = .025
TRUE_GAIN, TRUE_PEDESTAL = 1.03, .012
NOISE = {"low": .005, "high": .03}
SEED = 20261202
Q_GRID = np.linspace(np.log(.78), np.log(1.25), 13)
W_GRID = np.linspace(495., 615., 11)
LOG_W_GRID = np.log(W_GRID / REFERENCE_WAVELENGTH_NM)
N_STARTS = 5
LOCAL_POINTS = 15
JOINT_LEVELS = (2.295748928898637, 5.991464547107979)
RIDGE_CAP = 1e-10


def _physical(q, log_w):
    return REFERENCE_RADIUS_UM * np.exp(q + log_w), REFERENCE_WAVELENGTH_NM * np.exp(log_w)


def _parameters(q, log_w):
    radius, wavelength = _physical(q, log_w)
    return {"log_ratio": float(q), "wavelength_nm": float(wavelength), "radius_um": float(radius)}


def _instrument(radius, wavelength, m, *, truth=False):
    return inverse.instrument_profile(THETA, float(radius), float(wavelength), float(m), fwhm_deg=FWHM_DEG,
                                      step_deg=TRUTH_STEP_DEG if truth else FIT_STEP_DEG,
                                      extra_terms=TRUTH_EXTRA_TERMS if truth else 0)


def _shape_jacobian(q, w, raw_curve, observation, sigma):
    # 参数变换 q = log(r/R0) − log(λ/λ0)。先分别差分两物理参数。
    h = 2e-4
    template = raw_curve(q, w)
    jac_radius = (raw_curve(q+h, w)-raw_curve(q-h, w))/(2*h)
    jac_wave = (raw_curve(q-h, w+h)-raw_curve(q+h, w-h))/(2*h)
    nuisance = np.column_stack((template/sigma, np.ones(len(template))/sigma))
    nuisance_basis, _ = np.linalg.qr(nuisance)
    gain, pedestal = np.linalg.lstsq(nuisance, observation/sigma, rcond=None)[0]
    derivatives = np.column_stack((jac_radius, jac_wave)) * gain / sigma
    projected = derivatives - nuisance_basis @ (nuisance_basis.T @ derivatives)
    singular = np.linalg.svd(projected, compute_uv=False)
    norms = np.linalg.norm(projected, axis=0)
    cosine = float((projected[:, 0] @ projected[:, 1]) / (norms[0]*norms[1]))
    if singular[1] > 1e-6*singular[0]:
        covariance = np.linalg.inv(projected.T @ projected)
        corr = float(covariance[0, 1]/np.sqrt(covariance[0, 0]*covariance[1, 1]))
        transform = np.array([[1., -1.], [0., 1.]])
        local_sigma = np.sqrt(np.diag(transform @ covariance @ transform.T))
    else:
        corr = None
        local_sigma = np.array([1./norms[0], np.inf])
    return ({"log_derivative_step": h, "fitted_gain": float(gain), "fitted_pedestal": float(pedestal),
             "projected_singular_values": singular.tolist(), "singular_value_ratio": float(singular[1]/singular[0]),
             "projected_column_cosine": cosine, "fisher_correlation_log_radius_wavelength": corr}, projected, local_sigma)


def _minima_on_mesh(values):
    starts = []
    for i, j in np.ndindex(values.shape):
        window = values[max(0, i-1):i+2, max(0, j-1):j+2]
        if values[i, j] <= window.min():
            starts.append((i, j))
    return sorted(starts, key=lambda ij: (values[ij], ij))


def _set_ranges(points, optimum, *, fixed):
    q, w, chi = points.T
    r_um, lambda_nm = _physical(q, w)
    bounds = np.array([[Q_GRID[0], Q_GRID[-1]], [W_GRID[0], W_GRID[-1]]])
    summary = []
    for level in JOINT_LEVELS:
        selected = chi <= optimum + level
        if not np.any(selected):
            raise FloatingPointError("似然点集缺少最优解")
        radius, wavelength = r_um[selected], lambda_nm[selected]
        ratio = q[selected]
        touches = np.any(np.isclose(ratio[:, None], bounds[0], rtol=0., atol=1e-12), axis=0).tolist()
        touches_w = np.any(np.isclose(wavelength[:, None], bounds[1], rtol=0., atol=1e-9), axis=0).tolist()
        summary.append({"level_delta_chi2": level, "parameters": {"log_ratio": [float(ratio.min()), float(ratio.max())],
                        "radius_um": [float(radius.min()), float(radius.max())],
                        "wavelength_nm": [float(wavelength.min()), float(wavelength.max())]},
                        "grid_points": int(np.count_nonzero(selected)), "touches_ratio_search_limits": touches,
                        "touches_wavelength_search_limits": touches_w,
                        "ridge_uses_full_wavelength_domain": bool(fixed and all(touches_w))})
    return summary


def _run_fixed(raw_curve, shape_score, q_truth, w_truth, observation, sigma):
    from scipy.optimize import minimize_scalar

    values = np.array([shape_score(q, 0.) for q in Q_GRID])
    starts = _minima_on_mesh(values[:, None])
    candidates = []
    for i, _ in starts[:N_STARTS]:
        a, b = Q_GRID[max(i-1, 0)], Q_GRID[min(i+1, len(Q_GRID)-1)]
        solved = minimize_scalar(lambda q: shape_score(q, 0.), bounds=(a, b), method="bounded",
                                 options={"xatol": 1e-8, "maxiter": 60})
        candidates.append((float(solved.x), float(solved.fun), bool(solved.success)))
        candidates.append((float(Q_GRID[i]), float(values[i]), True))
    q_best, best, _ = min(candidates, key=lambda candidate: candidate[1])
    at_truth, truth_jac, _ = _shape_jacobian(q_truth, w_truth, raw_curve, observation, sigma)
    at_best, best_jac, width = _shape_jacobian(q_best, 0., raw_curve, observation, sigma)
    new_q = np.linspace(max(Q_GRID[0], q_best-4*width[0]), min(Q_GRID[-1], q_best+4*width[0]), 101)
    q_fine = np.unique(np.r_[Q_GRID, new_q, q_best, q_truth])
    fine = np.array([shape_score(q, 0.) for q in q_fine])
    check_w = LOG_W_GRID[[0, len(LOG_W_GRID)//2, -1]]
    controls = np.stack([raw_curve(q_best, w) for w in check_w])
    scaled = controls/np.exp(2*check_w[:, None])
    max_scale_error = float(np.max(np.abs(scaled/scaled[1].max()-scaled[1]/scaled[1].max())))
    ridge_chi2 = inverse.profile_chi_square(controls, observation, sigma)
    cloud = np.column_stack((np.repeat(q_fine, len(LOG_W_GRID)), np.tile(LOG_W_GRID, len(q_fine)),
                             np.repeat(fine, len(LOG_W_GRID))))
    return ({"best_family_at_wavelength_nm": [_parameters(q_best, w) for w in check_w],
             "chi2_min": best, "truth_delta_chi2": float(shape_score(q_truth, 0.)-best),
             "profile_basin_count_on_coarse_grid": len(starts), "local_q_spacing": float(np.diff(new_q)[0]),
             "initial_and_refined_basin_minima": [{"log_ratio": a, "chi2": b, "success": c} for a, b, c in candidates],
             "at_truth": at_truth, "at_representative_optimum": at_best, "joint_level_sets": _set_ranges(cloud, best, fixed=True),
             "same_ratio_wavelengths_nm": _physical(q_best, check_w)[1].tolist(),
             "same_ratio_gain_removed_peak_scaled_max_delta": max_scale_error,
             "same_ratio_profile_chi2_span": float(np.ptp(ridge_chi2))},
            {"coarse_chi2": np.broadcast_to(values[:, None], (len(Q_GRID), len(LOG_W_GRID))),
             "likelihood_points": cloud, "truth_projected_jacobian": truth_jac, "optimum_projected_jacobian": best_jac,
             "ridge_absolute_templates_in_truth_peak_units": controls, "ridge_control_chi2": ridge_chi2})


def _run_dispersive(raw_curve, shape_score, grid, q_truth, w_truth, observation, sigma):
    from scipy.optimize import minimize

    starts = _minima_on_mesh(grid)
    candidates = []
    for i, j in starts[:N_STARTS]:
        center = np.array([Q_GRID[i], LOG_W_GRID[j]])
        bounds = [(axis[max(k-1, 0)], axis[min(k+1, len(axis)-1)]) for axis, k in ((Q_GRID, i), (LOG_W_GRID, j))]
        solved = minimize(lambda pair: shape_score(*pair), center, method="Powell", bounds=bounds,
                          options={"xtol": 2e-8, "ftol": 1e-10, "maxiter": 50})
        pair = solved.x if solved.fun < grid[i, j] else center
        candidates.append({"start": _parameters(*center), "start_chi2": float(grid[i, j]),
                           "refined_minimum": _parameters(*pair), "chi2": float(shape_score(*pair)),
                           "optimizer_success": bool(solved.success), "function_evaluations": int(solved.nfev)})
    best_case = min(candidates, key=lambda v: v["chi2"])
    q_best = best_case["refined_minimum"]["log_ratio"]
    w_best = float(np.log(best_case["refined_minimum"]["wavelength_nm"]/REFERENCE_WAVELENGTH_NM))
    best = best_case["chi2"]
    at_truth, truth_jac, _ = _shape_jacobian(q_truth, w_truth, raw_curve, observation, sigma)
    at_best, best_jac, widths = _shape_jacobian(q_best, w_best, raw_curve, observation, sigma)
    mesh, ranges = [], []
    for candidate in candidates:
        if candidate["chi2"] > best + JOINT_LEVELS[-1]:
            continue
        p = candidate["refined_minimum"]
        center = [p["log_ratio"], np.log(p["wavelength_nm"]/REFERENCE_WAVELENGTH_NM)]
        axes = [np.linspace(max(coarse[0], mid-4*width), min(coarse[-1], mid+4*width), LOCAL_POINTS)
                for coarse, mid, width in zip((Q_GRID, LOG_W_GRID), center, widths)]
        ranges.append({"center": p, "log_ratio_spacing": float(np.diff(axes[0])[0]),
                       "wavelength_nm_spacing_max": float(np.diff(REFERENCE_WAVELENGTH_NM*np.exp(axes[1])).max())})
        mesh.extend((q, w, shape_score(q, w)) for q in axes[0] for w in axes[1])
        mesh.append((*center, candidate["chi2"]))
    mesh.extend((q, w, grid[i, j]) for i, q in enumerate(Q_GRID) for j, w in enumerate(LOG_W_GRID))
    truth_chi2 = shape_score(q_truth, w_truth)
    cloud = np.array(mesh)
    return ({"best": best_case["refined_minimum"], "chi2_min": best, "truth_delta_chi2": float(truth_chi2-best),
             "profile_basin_count_on_coarse_grid": len(starts), "refined_basins": candidates,
             "local_meshes": ranges, "at_truth": at_truth, "at_optimum": at_best,
             "joint_level_sets": _set_ranges(cloud, best, fixed=False)},
            {"coarse_chi2": grid, "likelihood_points": cloud, "truth_projected_jacobian": truth_jac,
             "optimum_projected_jacobian": best_jac})


def _figure(output, cases, raw):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9., 6.5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    for row, name in enumerate(("fixed_m", "iapws")):
        for col, (level, sigma) in enumerate(NOISE.items()):
            tag = f"{name}_{level}"
            q, w, chi = raw[f"{tag}_likelihood_points"].T
            radius, wavelength = _physical(q, w)
            delta = chi-cases[tag]["chi2_min"]
            ax = axes[row, col]
            keep = np.ones(len(delta), dtype=bool) if row == 0 else delta <= 25.
            ax.scatter(wavelength[keep], radius[keep], s=10., color="#8794a2", alpha=.45)
            near = keep & (delta <= JOINT_LEVELS[1])
            core = keep & (delta <= JOINT_LEVELS[0])
            ax.scatter(wavelength[near], radius[near], s=14., color="#b86238", label=f"Δχ² ≤ {JOINT_LEVELS[1]:.2f}")
            ax.scatter(wavelength[core], radius[core], s=14., color="#183e64", label=f"Δχ² ≤ {JOINT_LEVELS[0]:.2f}")
            ax.scatter(TRUE_WAVELENGTH_NM, TRUE_RADIUS_UM, marker="x", color="#111111", s=45., label="Synthetic truth")
            heading = "Fixed index" if row == 0 else "IAPWS · local view"
            ax.set(title=f"{heading} · noise {sigma:g}", xlabel="Wavelength (nm)", ylabel="Radius (µm)")
            ax.grid(alpha=.18)
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=8)
    figure.savefig(output, dpi=150)


def run(output):
    """运行固定折射率与已知水色散的联合反演比较。"""
    import scipy

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    git = source_revision()
    start = perf_counter()
    m0 = water_refractive_index(TRUE_WAVELENGTH_NM)
    q_truth = float(np.log((TRUE_RADIUS_UM/REFERENCE_RADIUS_UM)/(TRUE_WAVELENGTH_NM/REFERENCE_WAVELENGTH_NM)))
    w_truth = float(np.log(TRUE_WAVELENGTH_NM/REFERENCE_WAVELENGTH_NM))
    absolute_truth = np.asarray(_instrument(TRUE_RADIUS_UM, TRUE_WAVELENGTH_NM, m0, truth=True))
    scale = float(absolute_truth.max())
    if absolute_truth.shape != THETA.shape or not np.isfinite(absolute_truth).all() or scale <= 0.:
        raise FloatingPointError("合成观测的真值角谱须匹配采样轴，并具有有限正峰值")
    eps = np.random.default_rng(SEED).standard_normal(len(THETA))
    observations = {key: TRUE_GAIN*absolute_truth/scale + TRUE_PEDESTAL + sigma*eps for key, sigma in NOISE.items()}

    @lru_cache(maxsize=None)
    def fixed(q, w):
        return np.asarray(_instrument(*_physical(q, w), m0))/scale

    @lru_cache(maxsize=None)
    def dispersive(q, w):
        radius, wavelength = _physical(q, w)
        return np.asarray(_instrument(radius, wavelength, water_refractive_index(wavelength)))/scale

    print("09 joint: computing the finite wavelength-ratio grid", flush=True)
    grid_curves = np.array([[dispersive(q, w) for w in LOG_W_GRID] for q in Q_GRID])
    raw = {"theta_deg": THETA, "truth_dcs_m2_per_sr": absolute_truth, "noise_standard_normal": eps,
           "coarse_log_ratio": Q_GRID, "coarse_wavelength_nm": W_GRID,
           "coarse_dispersive_templates_in_truth_peak_units": grid_curves,
           f"coarse_fixed_templates_at_{REFERENCE_WAVELENGTH_NM:g}nm_in_truth_peak_units": np.array(
               [fixed(q, 0.) for q in Q_GRID])}
    cases = {}
    for level, sigma in NOISE.items():
        observation = observations[level]
        raw[f"observation_{level}"] = observation
        for name, curve in (("fixed_m", fixed), ("iapws", dispersive)):
            tag = f"{name}_{level}"
            print(f"09 joint: refining {tag}", flush=True)

            @lru_cache(maxsize=None)
            def score(q, w):
                return float(inverse.profile_chi_square(curve(q, w)[None, :], observation, sigma)[0])

            if name == "fixed_m":
                report, values = _run_fixed(curve, score, q_truth, w_truth, observation, sigma)
            else:
                grid = inverse.profile_chi_square(grid_curves, observation, sigma)
                report, values = _run_dispersive(curve, score, grid, q_truth, w_truth, observation, sigma)
            cases[tag] = report
            raw.update({f"{tag}_{key}": value for key, value in values.items()})

    inverse_sources = source_hashes(inverse.__file__, angular_scan.__file__, __file__)
    sources = inverse_sources | source_hashes(wave.__file__, dispersion.__file__)
    ridge_pass = all(cases[f"fixed_m_{key}"]["same_ratio_gain_removed_peak_scaled_max_delta"] <= RIDGE_CAP for key in NOISE)
    report = {"schema_version": 1, "passed_scale_ridge_control": ridge_pass, "git_head_at_run": git,
              "source_sha256": {Path(path).name: digest for path, digest in inverse_sources.items()},
              "source_files_sha256": sources, "environment": {"platform": platform.platform(),
              "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
              "calculation_seconds_excluding_exports": perf_counter()-start,
              "truth": _parameters(q_truth, w_truth) | {"refractive_index": m0, "gain": TRUE_GAIN,
              "pedestal_in_truth_peak_units": TRUE_PEDESTAL, "peak_dcs_m2_per_sr": scale,
              "quadrature_step_deg": TRUTH_STEP_DEG, "extra_multipoles": TRUTH_EXTRA_TERMS},
              "observation": {"data_type": "synthetic", "scattering_angle_min_deg": float(THETA[0]),
              "scattering_angle_max_deg": float(THETA[-1]), "pixel_count": len(THETA), "fwhm_deg": FWHM_DEG,
              "noise_sigma_in_truth_peak_units": NOISE, "noise_seed": SEED, "shared_normal_innovations": True},
              "fitting": {"quadrature_step_deg": FIT_STEP_DEG, "extra_multipoles": 0, "profiled_nuisance": ["gain", "pedestal"],
              "coordinates": [f"log((r/λ)/({REFERENCE_RADIUS_UM:g} μm / {REFERENCE_WAVELENGTH_NM:g} nm))",
                              f"log(λ / {REFERENCE_WAVELENGTH_NM:g} nm)"],
              "reference_radius_um": REFERENCE_RADIUS_UM, "reference_wavelength_nm": REFERENCE_WAVELENGTH_NM,
              "ratio_grid_count": len(Q_GRID), "wavelength_grid_count": len(W_GRID),
              "ratio_log_domain": Q_GRID[[0, -1]].tolist(), "wavelength_nm_domain": W_GRID[[0, -1]].tolist(),
              "maximum_coarse_basins_refined": N_STARTS, "local_mesh_points_per_axis": LOCAL_POINTS,
              "fixed_ridge_control_tolerance": RIDGE_CAP,
              "level_sets": "Ranges over the finite searched likelihood cloud, with end-point touch flags. The two fixed levels are descriptive χ² offsets without calibrated joint coverage in the singular model.",
              "level_delta_chi2": JOINT_LEVELS,
              "likelihood_points_columns": ["log_ratio", f"log_wavelength_over_{REFERENCE_WAVELENGTH_NM:g}nm", "chi2"],
              "jacobian_columns": ["log_radius", "log_wavelength"], "dispersive_index": IAPWS_SOURCE,
              "temperature_k": DEFAULT_TEMPERATURE_K, "density_kg_m3": DEFAULT_DENSITY_KG_M3}, "cases": cases}
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/"profiles.npz", **raw)
    _figure(output/"identifiability.png", cases, raw)
    with (output/"summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return ridge_pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    raise SystemExit(0 if run(parser.parse_args().out) else 1)


if __name__ == "__main__":
    main()

"""从有噪声的单色主虹角扫描恢复已知波长及折射率下的球滴半径。"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np

from .. import inverse, wave
from ..inverse import (FIT_ANGULAR_STEP_DEG, NOMINAL_95_DELTA_CHI2, RADIUS_DOMAIN_UM, RADIUS_KNOT_STEP_UM,
                       RADIUS_PROFILE_STEP_UM, _chi2_from_unit, _unit_templates, instrument_profiles,
                       profile_chi_square, radius_template_interpolator, summarize_profile)
from ..observables import angular_scan
from ..output import write_csv, write_json
from ..provenance import source_hashes, source_revision


SEED = 20261209
WAVELENGTH_NM = 650.
INDEX = 1.333
THETA_DEG = np.linspace(136., 146., 251)
RADII_TRUTH_UM = (90.73, 112.36, 136.82)
FWHM_DEG = (.08, .35, 1.)
SNR = (100, 30, 10)
RADIUS_KNOTS = np.linspace(*RADIUS_DOMAIN_UM, round(np.ptp(RADIUS_DOMAIN_UM)/RADIUS_KNOT_STEP_UM)+1)
RADIUS_GRID = np.linspace(*RADIUS_DOMAIN_UM, round(np.ptp(RADIUS_DOMAIN_UM)/RADIUS_PROFILE_STEP_UM)+1)
TRUTH_STEP = .004
TRUTH_PADDING = 55
FIT_STEP = FIT_ANGULAR_STEP_DEG
PEDESTAL = .04
DEFAULT_REPEATS = 64
LIMITS = {"noiseless_radius_bias_um": .15, "noiseless_shape_rms_fraction_of_smallest_noise": .1,
          "sharp_high_snr_p95_relative_abs_error": .02}


def _wilson(success, n):
    probability = success/n
    z = 1.959963984540054
    scale = 1.+z*z/n
    center = (probability+z*z/(2.*n))/scale
    half = z*np.sqrt(probability*(1.-probability)/n+z*z/(4.*n*n))/scale
    return [float(max(0., center-half)), float(min(1., center+half))]


def _coverage(rows):
    errors = np.array([row["error_um"] for row in rows if row["error_um"] is not None])
    success = sum(row["covered"] for row in rows)
    n = len(rows)
    return {"trials": n, "coverage_count": success, "coverage": success/n, "coverage_wilson_95": _wilson(success, n),
            "mean_error_um": float(errors.mean()) if len(errors) else None,
            "rmse_um": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
            "p95_abs_error_um": float(np.quantile(abs(errors), .95)) if len(errors) else None,
            "median_total_interval_width_um": float(np.median([r["total_interval_width_um"] for r in rows])),
            "multimodal_interval_count": sum(r["interval_components"] > 1 for r in rows),
            "boundary_touch_count": sum(r["search_boundary_touched"] for r in rows),
            "flat_count": sum(r["flat_profile"] for r in rows)}


def _multistart(profile):
    from scipy.interpolate import PchipInterpolator
    from scipy.optimize import minimize

    curve = PchipInterpolator(RADIUS_GRID, profile)
    derivative = curve.derivative()
    results = []
    for start in np.linspace(RADIUS_GRID[0]+3., RADIUS_GRID[-1]-3., 7):
        found = minimize(lambda r: float(curve(r)[0]), np.array([start]), jac=derivative, method="L-BFGS-B",
                         bounds=[(RADIUS_GRID[0], RADIUS_GRID[-1])])
        results.append({"start_radius_um": float(start), "fit_radius_um": float(found.x[0]),
                        "chi_square": float(found.fun), "success": bool(found.success)})
    return results


def _draw(output, truth, observed, profiles, coverage):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10., 6.8), layout="constrained")
    FigureCanvasAgg(fig)
    panels = fig.subplots(2, 2)
    for column, (wi, ni) in enumerate(((0, 0), (2, 2))):
        clean = truth[1, wi]
        raw = observed[1, wi, ni, 0]
        ax = panels[0, column]
        ax.plot(THETA_DEG, clean, color="#173e65", lw=2, label="Noiseless synthetic truth")
        ax.scatter(THETA_DEG, raw, s=5., color="#b6633d", alpha=.68, label="First replicate")
        ax.set(title=f"FWHM {FWHM_DEG[wi]:g}° · SNR {SNR[ni]}", xlabel="Scattering angle θ (deg)", ylabel="Detector signal")
        ax = panels[1, column]
        cost = profiles[1, wi, ni, 0]
        ax.plot(RADIUS_GRID, cost-cost.min(), color="#173e65", lw=1.6)
        ax.axvline(RADII_TRUTH_UM[1], color="#b6633d", ls="--", label="True radius")
        ax.axhline(NOMINAL_95_DELTA_CHI2, color="#686c73", ls=":", label="Nominal 95% threshold")
        ax.set(xlabel="Radius (µm)", ylabel="Profile Δχ²", yscale="symlog", ylim=(0., None))
    panels[0, 0].legend(frameon=False, loc="upper right", fontsize=8)
    panels[1, 0].legend(frameon=False, loc="upper right", fontsize=8)
    for ax in panels.ravel():
        ax.grid(alpha=.18)
    fig.savefig(output/"inversion.png", dpi=150)

    fig = Figure(figsize=(9.4, 3.6), layout="constrained")
    FigureCanvasAgg(fig)
    panels = fig.subplots(1, len(RADII_TRUTH_UM))
    for ax, radius in zip(panels, RADII_TRUTH_UM):
        grid = np.array([[coverage[f"{radius:g}/{fwhm:g}/{snr}"]["coverage"] for snr in SNR] for fwhm in FWHM_DEG])
        image = ax.imshow(grid, vmin=.75, vmax=1., cmap="viridis")
        for (row, col), value in np.ndenumerate(grid):
            ax.text(col, row, f"{value:.1%}", ha="center", va="center", color="black" if value > .86 else "white")
        ax.set(xticks=range(len(SNR)), xticklabels=SNR, yticks=range(len(FWHM_DEG)), yticklabels=FWHM_DEG,
               title=f"True radius {radius:g} µm", xlabel="SNR")
    panels[0].set_ylabel("FWHM (deg)")
    fig.colorbar(image, ax=panels, label="Nominal 95% interval coverage")
    fig.savefig(output/"coverage.png", dpi=150)


def run(output, *, repeats=DEFAULT_REPEATS):
    from scipy import __version__ as scipy_version

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    commit = source_revision()
    if type(repeats) is not int or not 8 <= repeats <= 1024:
        raise ValueError("每个条件的模拟次数须在 8–1024 内")
    print("09 生成反演角谱库与更细网格的独立真值", flush=True)
    interpolation, knots = radius_template_interpolator(THETA_DEG, WAVELENGTH_NM, INDEX, fwhm_values_deg=FWHM_DEG,
                                                         knots_um=RADIUS_KNOTS)
    templates = interpolation(RADIUS_GRID).transpose(1, 0, 2)
    absolute_truth = np.array([instrument_profiles(THETA_DEG, radius, WAVELENGTH_NM, INDEX, fwhm_values_deg=FWHM_DEG,
                                                   step_deg=TRUTH_STEP, extra_terms=TRUTH_PADDING) for radius in RADII_TRUTH_UM])
    truth = absolute_truth/absolute_truth.max(axis=-1, keepdims=True)+PEDESTAL
    risk_shape = len(RADII_TRUTH_UM), len(FWHM_DEG), len(SNR), repeats
    observations = np.empty((*risk_shape, len(THETA_DEG)))
    profiles = np.empty((*risk_shape, len(RADIUS_GRID)))
    seed_records = np.empty(risk_shape, dtype=np.uint64)
    noise = [1./s for s in SNR]
    units = [_unit_templates(t, np.ones(len(THETA_DEG))) for t in templates]
    rows, coverage, discretization, starts = [], {}, [], []
    for ti, radius in enumerate(RADII_TRUTH_UM):
        for wi, fwhm in enumerate(FWHM_DEG):
            exact_y = truth[ti, wi]
            sigma_min = np.full(len(THETA_DEG), noise[0])
            same_radius = interpolation(radius)[wi]
            shape_delta = float(np.sqrt(profile_chi_square(same_radius, exact_y, sigma_min)/len(THETA_DEG)))
            clean_profile = _chi2_from_unit(units[wi], exact_y, sigma_min)
            noiseless = summarize_profile(RADIUS_GRID, clean_profile)
            noiseless_bias = noiseless["best_radius_um"]-radius
            discretization.append({"radius_um": radius, "fwhm_deg": fwhm, "noiseless_bias_um": noiseless_bias,
                                   "rms_mismatch_over_smallest_noise": shape_delta,
                                   "chi_square_minimum_noiseless": noiseless["minimum_chi_square"]})
            for ni, (snr, sigma) in enumerate(zip(SNR, noise)):
                group = f"{radius:g}/{fwhm:g}/{snr}"
                seed_sequence = np.random.SeedSequence(SEED, spawn_key=(ti, wi, ni))
                seeds = seed_sequence.generate_state(repeats, dtype=np.uint64)
                y = exact_y+np.array([np.random.default_rng(s).normal(0., sigma, size=len(exact_y)) for s in seeds])
                chi2 = _chi2_from_unit(units[wi], y, np.full(len(THETA_DEG), sigma))
                observations[ti, wi, ni], profiles[ti, wi, ni], seed_records[ti, wi, ni] = y, chi2, seeds
                batch = []
                for replicate, (seed, cost) in enumerate(zip(seeds, chi2)):
                    fit = summarize_profile(RADIUS_GRID, cost)
                    bounds = fit["nominal_intervals_um"]
                    radius_est = fit["best_radius_um"]
                    batch.append({"group": group, "radius_truth_um": radius, "fwhm_deg": fwhm, "snr": snr,
                                  "noise_sigma": sigma, "replicate": replicate, "seed": int(seed),
                                  "radius_estimate_um": radius_est, "error_um": radius_est-radius if radius_est is not None else None,
                                  "chi_square_minimum": fit["minimum_chi_square"],
                                  "nominal_intervals_um": json.dumps(bounds, separators=(",", ":")),
                                  "covered": any(lo <= radius <= hi for lo, hi in bounds),
                                  "total_interval_width_um": sum(hi-lo for lo, hi in bounds), "interval_components": len(bounds),
                                  "search_boundary_touched": fit["touches_lower_bound"] or fit["touches_upper_bound"],
                                  "flat_profile": fit["flat_profile"]})
                rows.extend(batch)
                coverage[group] = _coverage(batch)
                if (wi, ni) in ((0, 0), (2, 2)):
                    starts.append({"group": group, "replicate": 0, "global_grid_minimum": float(chi2[0].min()),
                                   "local_fits": _multistart(chi2[0])})

    max_bias = max(abs(row["noiseless_bias_um"]) for row in discretization)
    max_shape = max(row["rms_mismatch_over_smallest_noise"] for row in discretization)
    maximum_sharp_error = max(coverage[f"{r:g}/{FWHM_DEG[0]:g}/{SNR[0]}"]["p95_abs_error_um"]/r for r in RADII_TRUTH_UM)
    passed = (max_bias <= LIMITS["noiseless_radius_bias_um"]
              and max_shape <= LIMITS["noiseless_shape_rms_fraction_of_smallest_noise"]
              and maximum_sharp_error <= LIMITS["sharp_high_snr_p95_relative_abs_error"])
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output/"trials.csv", rows)
    np.savez_compressed(output/"profiles.npz", theta_deg=THETA_DEG, true_radii_um=RADII_TRUTH_UM, fwhm_deg=FWHM_DEG,
                        snr=SNR, noise_sigma=noise, radius_fit_knots_um=RADIUS_KNOTS, radius_profile_um=RADIUS_GRID,
                        truth_cross_section_m2_sr=absolute_truth, truth_detector_signal=truth, fit_knots_m2_sr=knots,
                        observations=observations, profile_chi_square=profiles, pcg64_seeds=seed_records)
    _draw(output, truth, observations, profiles, coverage)
    write_json(output/"summary.json", {"schema_version": 1, "git_head_at_run": commit, "passed": passed,
               "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy_version},
               "source_files_sha256": source_hashes(__file__, inverse.__file__, wave.__file__, angular_scan.__file__),
               "inputs": {"seed": SEED, "known_wavelength_nm": WAVELENGTH_NM, "known_relative_index": INDEX,
                          "radius_truth_um": RADII_TRUTH_UM, "angular_fwhm_deg": FWHM_DEG, "snr": SNR,
                          "theta_window_deg": [float(THETA_DEG[0]), float(THETA_DEG[-1])], "angles": len(THETA_DEG),
                          "repeats_per_condition": repeats, "truth_angular_step_deg": TRUTH_STEP,
                          "fit_angular_step_deg": FIT_STEP, "truth_extra_multipoles": TRUTH_PADDING,
                          "true_pedestal_detector_units": PEDESTAL, "radius_search_um": RADIUS_GRID[[0, -1]].tolist(),
                          "radius_fit_knot_step_um": float((RADIUS_KNOTS[-1]-RADIUS_KNOTS[0])/(len(RADIUS_KNOTS)-1)),
                          "radius_profile_step_um": float((RADIUS_GRID[-1]-RADIUS_GRID[0])/(len(RADIUS_GRID)-1)),
                          "noise_sigma_detector_units": noise},
               "model": "Synthetic 1D Gaussian angular detector with iid Gaussian noise added after blurring."
                        " Scale and constant offset are profiled; true template peak after blur is one detector unit.",
               "nominal_95_delta_chi2": NOMINAL_95_DELTA_CHI2,
               "interval_definition": f"All connected components on the profiled search grid at Δχ²≤{NOMINAL_95_DELTA_CHI2:.6f};"
                                      " nominal Wilks cutoff with empirical per-condition coverage and Wilson intervals.",
               "limits": LIMITS, "fine_truth_diagnostics": discretization, "coverage_by_condition": coverage,
               "selected_multistart_diagnostics": starts, "trial_count": len(rows),
               "max_noiseless_radius_bias_um": max_bias, "max_noiseless_shape_rms_over_smallest_noise": max_shape,
               "max_sharp_high_snr_p95_relative_error": maximum_sharp_error})
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.out, repeats=args.repeats) else 1)


if __name__ == "__main__":
    main()

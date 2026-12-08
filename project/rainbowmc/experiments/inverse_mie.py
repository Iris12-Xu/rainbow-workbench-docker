"""用完整 Mie 合成角扫描检验 Debye 主虹模板的半径偏差。"""

import argparse
from math import ceil, log, sqrt
from pathlib import Path

import numpy as np

from .. import inverse, wave
from ..observables import angular_scan
from ..output import write_csv
from ..provenance import source_hashes, source_revision
from . import inverse_radius
from .mie_artifacts import publish
from .inverse_radius import (DEFAULT_REPEATS, FIT_STEP, FWHM_DEG, INDEX, PEDESTAL,
                             RADII_TRUTH_UM, RADIUS_GRID, RADIUS_KNOTS, SEED, SNR,
                             THETA_DEG, TRUTH_PADDING, TRUTH_STEP, WAVELENGTH_NM)


def mie_profiles(radius_um, step_deg):
    """沿用第 09 项的高斯响应与补边，先作非偏振强度平均再作卷积。"""
    import miepython
    from scipy.ndimage import gaussian_filter1d

    widths = np.asarray(FWHM_DEG) / sqrt(8 * log(2))
    pad = 5 * widths.max() + step_deg
    lo, hi = THETA_DEG[0] - pad, THETA_DEG[-1] + pad
    grid = np.linspace(lo, hi, ceil((hi - lo) / step_deg) + 1)
    mu = np.cos(np.deg2rad(grid))
    x = wave.size_parameter(radius_um, WAVELENGTH_NM)
    s, p = miepython.S1_S2(INDEX, x, mu, norm="wiscombe")
    strength = (abs(s)**2 + abs(p)**2) / 2
    return np.array([
        np.interp(THETA_DEG, grid, gaussian_filter1d(strength, width / (grid[1] - grid[0]),
                                                    mode="nearest", truncate=5.))
        for width in widths
    ])


def _normalize(profiles):
    return profiles / profiles.max(axis=-1, keepdims=True) + PEDESTAL


def _fit_photometry(template, observation):
    design = np.column_stack((np.ones(len(template)), template))
    offset, gain = np.linalg.lstsq(design, observation, rcond=None)[0]
    if gain < 0:
        offset, gain = observation.mean(), 0.
    return offset + gain * template, gain


def _sensitivity(interpolation, width_index, radius, deb_observation, mie_observation):
    template = interpolation(radius)[width_index]
    # 去除每个候选半径都可以重新拟合的增益和常量背景两种方向。
    template_peak = template.max()
    unit_template = template / template_peak
    prediction, gain = _fit_photometry(unit_template, mie_observation)
    residual = mie_observation - prediction
    slope = interpolation(radius, 1)[width_index] / template_peak
    design = np.column_stack((np.ones(len(template)), unit_template))
    slope -= design @ np.linalg.lstsq(design, slope, rcond=None)[0]
    _, deb_gain = _fit_photometry(unit_template, deb_observation)
    mie_slope = slope * gain
    return {
        "mie_rms_residual_at_true_radius": float(np.sqrt(np.mean(residual**2))),
        "debye_rms_signal_slope_per_um": float(np.sqrt(np.mean((slope * deb_gain)**2))),
        "linearized_mie_bias_um": float((residual @ mie_slope) / (mie_slope @ mie_slope)),
    }


def _trace_minimum(interpolation, templates, deb_observation, mie_observation):
    from scipy.optimize import minimize_scalar
    from scipy.signal import find_peaks

    rows = []
    for fraction in np.linspace(0., 1., 101):
        observation = (1 - fraction) * deb_observation + fraction * mie_observation
        values = inverse.profile_chi_square(templates, observation, 1.)
        indices = find_peaks(-values)[0]
        best = int(values.argmin())
        refined_radius, refined_rss = RADIUS_GRID[best], values[best]
        if 0 < best < len(RADIUS_GRID) - 1:
            fit = minimize_scalar(lambda radius: float(inverse.profile_chi_square(interpolation(radius)[-1],
                                                                                  observation, 1.)),
                                  bounds=(RADIUS_GRID[best - 1], RADIUS_GRID[best + 1]), method="bounded")
            refined_radius, refined_rss = fit.x, fit.fun
        rows.append({"mie_signal_fraction": float(fraction), "grid_best_radius_um": float(RADIUS_GRID[best]),
                     "refined_radius_um": float(refined_radius), "refined_rss": float(refined_rss),
                     "interior_minima_count": int(len(indices)),
                     "grid_minima_um": ",".join(f"{r:.2f}" for r in RADIUS_GRID[indices])})
    return rows


def _refine_direct(observation, bounds):
    from scipy.optimize import minimize_scalar

    def rss(radius):
        template = inverse.instrument_profile(THETA_DEG, radius, WAVELENGTH_NM, INDEX, fwhm_deg=FWHM_DEG[-1],
                                              step_deg=TRUTH_STEP / 2, extra_terms=TRUTH_PADDING)
        return float(inverse.profile_chi_square(template, observation, 1.))

    result = minimize_scalar(rss, bounds=bounds, method="bounded", options={"xatol": 1e-6})
    return {"best_radius_um": float(result.x), "rss": float(result.fun), "converged": bool(result.success)}


def _draw(output, profiles, observations, blends, predictions):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    radius = RADII_TRUTH_UM[-1]
    colors = ("#2e62a0", "#b94f2d")
    names = ("Debye primary observation", "Full Mie observation")
    fig = Figure(figsize=(10.2, 7.3), layout="constrained")
    FigureCanvasAgg(fig)
    panels = fig.subplots(2, 2)
    overview, detail, path, angular = panels.ravel()
    for axis in (overview, detail):
        for cost, name, color in zip(profiles, names, colors):
            axis.plot(RADIUS_GRID, cost, label=name, color=color, lw=1.9)
            best = int(cost.argmin())
            axis.scatter(RADIUS_GRID[best], cost[best], s=26, color=color, zorder=3)
        axis.axvline(radius, color="#666666", ls="--", lw=1.0, label="True radius")
        axis.set(xlabel="Candidate radius (µm)", ylabel="Residual sum of squares")
    overview.set(title="(a) Full radius search", xlim=(65., 160.))
    overview.legend(frameon=False, fontsize=8)
    detail.set(title="(b) Near the minimum", xlim=(127., 142.), ylim=(-.006, .132))
    best_radii = [float(RADIUS_GRID[cost.argmin()]) for cost in profiles]
    for cost, best, color, dx, align in zip(profiles, best_radii, colors, (10, -12), ("left", "right")):
        detail.annotate(f"{best:.2f} µm", (best, float(cost.min())), xytext=(dx, 13), textcoords="offset points",
                        color=color, ha=align, fontsize=9)
    path.plot([row["mie_signal_fraction"] for row in blends], [row["refined_radius_um"] for row in blends],
              color="#493873", lw=2)
    path.set(title="(c) Tracking the minimum", xlabel="Full Mie fraction in the mixed signal",
             ylabel="Best-fit radius (µm)", xlim=(0., 1.))
    for prediction, fit_radius, color in zip(predictions, (radius, best_radii[1]), colors):
        angular.plot(THETA_DEG, (observations[1] - prediction) * 100, label=f"Debye fit at {fit_radius:.2f} µm",
                     color=color, lw=1.7)
    angular.axhline(0., color="#777777", lw=1)
    angular.set(title="(d) Angular residual for the full Mie signal", xlabel="Scattering angle (°)",
                ylabel="Observed − fitted (% of peak)", xlim=(136., 146.))
    angular.legend(frameon=False, fontsize=8, loc="lower right")
    for axis in panels.ravel():
        axis.grid(alpha=.20)
        axis.spines[["right", "top"]].set_visible(False)
    fig.suptitle("Noiseless radius inversion · True radius 136.82 µm · Angular FWHM 1.00°", fontsize=13)
    fig.savefig(output / "radius_residuals.png", dpi=220)


def run(output):
    import miepython
    import scipy

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)

    print("构建第 09 项的 Debye 主虹模板", flush=True)
    interpolation, _ = inverse.radius_template_interpolator(THETA_DEG, WAVELENGTH_NM, INDEX,
                                                             fwhm_values_deg=FWHM_DEG, knots_um=RADIUS_KNOTS,
                                                             step_deg=FIT_STEP)
    templates = interpolation(RADIUS_GRID).transpose(1, 0, 2)
    weights = np.ones(len(THETA_DEG))
    units = [inverse._unit_templates(curves, weights) for curves in templates]
    seed_records = np.empty((len(RADII_TRUTH_UM), len(FWHM_DEG), len(SNR), DEFAULT_REPEATS), dtype=np.uint64)
    estimates = np.empty((*seed_records.shape, 2))
    exact_profiles, observations, rows = [], [], []
    for ti, radius in enumerate(RADII_TRUTH_UM):
        print(f"生成半径 {radius:g} 微米的 Debye 和完整 Mie 合成观测", flush=True)
        debye = inverse.instrument_profiles(THETA_DEG, radius, WAVELENGTH_NM, INDEX, fwhm_values_deg=FWHM_DEG,
                                            step_deg=TRUTH_STEP, extra_terms=TRUTH_PADDING)
        signals = _normalize(np.stack((debye, mie_profiles(radius, TRUTH_STEP)))).transpose(1, 0, 2)
        observations.append(signals)
        by_width = []
        for wi, fwhm in enumerate(FWHM_DEG):
            clean_rss = inverse._chi2_from_unit(units[wi], signals[wi], weights)
            by_width.append(clean_rss)
            clean_estimates = RADIUS_GRID[clean_rss.argmin(axis=-1)]
            for ni, snr in enumerate(SNR):
                seeds = np.random.SeedSequence(SEED, spawn_key=(ti, wi, ni)).generate_state(DEFAULT_REPEATS,
                                                                                             dtype=np.uint64)
                seed_records[ti, wi, ni] = seeds
                noise = np.array([np.random.default_rng(seed).normal(0., 1 / snr, len(THETA_DEG)) for seed in seeds])
                noisy_signals = signals[wi] + noise[:, None, :]
                rss = inverse._chi2_from_unit(units[wi], noisy_signals, weights)
                radii = RADIUS_GRID[rss.argmin(axis=-1)]
                estimates[ti, wi, ni] = radii
                rmse = np.sqrt(np.mean((radii - radius)**2, axis=0))
                rows.append({"true_radius_um": radius, "angular_fwhm_deg": fwhm, "snr": snr,
                             "debye_noiseless_radius_um": clean_estimates[0], "mie_noiseless_radius_um": clean_estimates[1],
                             "debye_rmse_um": rmse[0], "mie_rmse_um": rmse[1]})
        exact_profiles.append(by_width)

    radius = RADII_TRUTH_UM[-1]
    signals = observations[-1][-1]
    costs = exact_profiles[-1][-1]
    best_mie = float(RADIUS_GRID[costs[1].argmin()])
    blends = _trace_minimum(interpolation, templates[-1], *signals)
    sensitivities = [_sensitivity(interpolation, wi, radius, *y) for wi, y in enumerate(observations[-1])]
    fine_mie = _normalize(mie_profiles(radius, TRUTH_STEP / 2))[-1]
    fine_rss = inverse.profile_chi_square(templates[-1], fine_mie, 1.)
    direct_fine = _refine_direct(fine_mie, (best_mie - .25, best_mie + .25))
    predictions = []
    for trial_radius in (radius, best_mie):
        template = interpolation(trial_radius)[-1]
        predictions.append(_fit_photometry(template / template.max(), signals[1])[0])
    independent_best_rss = float(np.sum((signals[1] - predictions[1])**2))
    if not np.isclose(costs[1].min(), independent_best_rss, rtol=1e-10, atol=1e-12):
        raise RuntimeError("直接最小二乘与项目剖面残差的最小值不一致")

    output.mkdir(parents=True, exist_ok=False)
    _draw(output, costs, signals, blends, predictions)
    write_csv(output / "noise_comparison.csv", rows)
    write_csv(output / "minimum_tracking.csv", blends)
    write_csv(output / "radius_residuals.csv", [
        {"candidate_radius_um": r, "debye_rss": a, "mie_rss": b, "mie_fine_rss": c}
        for r, a, b, c in zip(RADIUS_GRID, *costs, fine_rss)
    ])
    np.savez_compressed(output / "angle_and_radius_profiles.npz", theta_deg=THETA_DEG, radius_grid_um=RADIUS_GRID,
                        true_radii_um=RADII_TRUTH_UM, fwhm_deg=FWHM_DEG, snr=SNR, observations=observations,
                        rss=exact_profiles, paired_noise_seeds=seed_records, radius_estimates_um=estimates,
                        wide_mie_fine_signal=fine_mie, wide_mie_fitted_at_true_and_grid_best=predictions)
    publish(output, "mismatch", {
        "source_revision": source_revision(),
        "source_files_sha256": source_hashes(__file__, inverse_radius.__file__, inverse.__file__, wave.__file__,
                                              angular_scan.__file__),
        "software": {"miepython": miepython.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
        "models_in_array_order": ["Debye primary", "Full Mie"], "known_wavelength_nm": WAVELENGTH_NM,
        "known_relative_index": INDEX, "angular_window_deg": [float(THETA_DEG[0]), float(THETA_DEG[-1])],
        "scan_points": len(THETA_DEG), "truth_angular_step_deg": TRUTH_STEP, "fit_angular_step_deg": FIT_STEP,
        "paired_noise_repeats": DEFAULT_REPEATS, "truth_pedestal": PEDESTAL,
        "wide_case": {
            "true_radius_um": radius, "fwhm_deg": FWHM_DEG[-1], "mie_grid_best_radius_um": best_mie,
            "mie_grid_min_rss": float(costs[1].min()), "mie_rss_at_true_radius": float(np.sum((signals[1] - predictions[0])**2)),
            "debye_grid_best_radius_um": float(RADIUS_GRID[costs[0].argmin()]),
            "interior_minima_counts_over_mixed_signals": sorted({row["interior_minima_count"] for row in blends}),
            "refined_endpoints_um": [blends[0]["refined_radius_um"], blends[-1]["refined_radius_um"]],
            "finer_mie_grid_best_radius_um": float(RADIUS_GRID[fine_rss.argmin()]), "direct_fine_fit": direct_fine,
            "finer_mie_max_signal_change": float(np.max(abs(fine_mie - signals[1]))),
        },
        "sensitivity_at_136_82_um": dict(zip(map(str, FWHM_DEG), sensitivities)),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()

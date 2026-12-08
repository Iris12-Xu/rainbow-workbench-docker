"""Fit fixed synthetic Mie scans under controlled virtual calibration errors."""

import argparse
from dataclasses import replace
from math import ceil
from pathlib import Path

import numpy as np

from .. import inverse
from ..observables.angular_scan import AngularScan
from ..output import write_csv, write_summary
from ..provenance import source_hashes, source_revision
from . import compare_radius_scan, fit_mie_reference


KIND = "calibration-bias"
DEFAULTS = {
    "theta_offsets_deg": [-.05, -.01, .01, .05],
    "fwhm_offsets_deg": [-.20, -.10, .10, .20],
    "wavelength_offsets_nm": [-.5, -.1, .1, .5],
    "snrs": [10., 100.],
    "repeats": 64,
    "seed": 20261207,
    "radius_step_um": .01,
    "radius_half_span_um": 12.,
}
AXES = (
    ("theta", "theta_offsets_deg", "Angle zero offset (°)"),
    ("fwhm", "fwhm_offsets_deg", "Angular FWHM offset (°)"),
    ("wavelength", "wavelength_offsets_nm", "Center wavelength offset (nm)"),
)


def _cases(options):
    cases = [("baseline", 0.)]
    for axis, field, _ in AXES:
        values = np.array(options[field], dtype=float)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError(f"{field} must be a list of finite offsets.")
        if not len(values):
            continue
        offsets = np.unique(values[values != 0.])
        if not len(offsets) or offsets[0] >= 0. or offsets[-1] <= 0.:
            raise ValueError(f"{field} must include negative and positive offsets.")
        cases.extend((axis, float(offset)) for offset in offsets)
    if len(cases) == 1:
        raise ValueError("Select at least one virtual calibration factor.")
    return cases


def _biased_scan(scan, axis, offset):
    # Positive offsets are added to the assumed coordinates or instrument parameter.
    if axis == "theta":
        return replace(scan, theta_deg=scan.theta_deg + offset)
    if axis == "fwhm":
        return replace(scan, fwhm_deg=scan.fwhm_deg + offset)
    if axis == "wavelength":
        return replace(scan, wavelength_nm=scan.wavelength_nm + offset)
    return scan


def _statistics(radii, costs, truth):
    summaries = [inverse.summarize_profile(radii, row) for row in costs]
    errors = [fit["best_radius_um"] - truth for fit in summaries if fit["best_radius_um"] is not None]
    covered = [any(lo <= truth <= hi for lo, hi in fit["nominal_intervals_um"]) for fit in summaries]
    boundary = [fit["touches_lower_bound"] or fit["touches_upper_bound"] for fit in summaries]
    return {
        "mean_bias_um": float(np.mean(errors)) if errors else None,
        "rmse_um": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        "coverage_nominal_95": float(np.mean(covered)),
        "interval_boundary_rate": float(np.mean(boundary)),
        "estimates_used": len(errors),
    }


def _calculate_costs(templates, observations, sigma):
    # Reuse the whitened templates for all paired noise draws at this SNR.
    unit = inverse._unit_templates(templates, sigma)
    costs = inverse._chi2_from_unit(unit, observations, sigma)
    if not np.isfinite(costs).all():
        raise ValueError("Nonfinite inverse cost. Check the selected SNR range.")
    return costs


def _figure(path, rows, theta, residuals, cases, snrs):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2).ravel()
    colors = ("#1b6b82", "#bc582d")
    snr = max(snrs)
    for plot, (field, _, label) in zip(axes[:3], AXES):
        if not any(axis == field for axis, _ in cases):
            plot.set_visible(False)
            continue
        for model, color in zip(fit_mie_reference.MODELS, colors):
            series = sorted((r["offset"], r["mean_bias_um"]) for r in rows
                            if r["factor"] in (field, "baseline") and r["model"] == model and r["snr"] == snr)
            plot.plot(*zip(*series), "o-", lw=1.4, color=color, label=model)
        plot.axhline(0., color="#68717c", ls=":")
        plot.set(xlabel=label, ylabel="Mean radius bias (µm)")
        plot.legend(frameon=False)
    last = max((i for i, case in enumerate(cases) if case[0] == cases[1][0]), key=lambda i: cases[i][1])
    unit = " nm" if cases[last][0] == "wavelength" else "°"
    for model, label, color in zip(range(2), fit_mie_reference.MODELS, colors):
        axes[3].plot(theta, residuals[0, model], ls="--", color=color, label=f"{label}, reference")
        axes[3].plot(theta, residuals[last, model], color=color, label=f"{label}, {cases[last][1]:+g}{unit}")
    axes[3].set(xlabel="Scattering angle θ (°)", ylabel="Noiseless residual")
    axes[3].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Virtual calibration offsets · paired synthetic scans · SNR {snr:g}")
    fig.savefig(path, dpi=150)


def run(output, *, progress=None, **overrides):
    options = DEFAULTS | overrides
    if set(overrides) - set(DEFAULTS):
        raise ValueError(f"Unknown calibration settings: {', '.join(sorted(set(overrides) - set(DEFAULTS)))}")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    cases = _cases(options)
    pairs, seed, step = options["repeats"], options["seed"], float(options["radius_step_um"])
    span = float(options["radius_half_span_um"])
    snrs = np.array(options["snrs"], dtype=float)
    if (type(pairs) is not int or not 1 <= pairs <= 512 or type(seed) is not int or seed < 0
            or snrs.ndim != 1 or not len(snrs) or not np.all(np.isfinite(snrs) & (snrs > 0.))
            or len(np.unique(snrs)) != len(snrs) or not np.isfinite(step) or not .0025 <= step <= .2):
        raise ValueError("Set distinct positive SNRs, 1–512 noise draws, a nonnegative seed and a 0.0025–0.2 µm grid step.")

    moment = fit_mie_reference
    theta = moment.THETA_DEG.copy()
    truth = moment.TRUE_RADIUS_UM
    if not is_valid_span(span, truth):
        raise ValueError("The radius search span must include at least ±5 µm and fit within the reference radius domain.")
    nominal_fwhm, wavelength, refractive_index = moment.FWHM_DEG, moment.WAVELENGTH_NM, moment.INDEX
    # Two nested grids include exactly the true radius as a candidate.
    half_bins = 2 * ceil(span / (2 * step))
    radii = truth + np.linspace(-span, span, 2 * half_bins + 1)
    if len(cases) * 2 * len(snrs) * pairs * len(radii) > 40_000_000:
        raise ValueError("The selected offset, noise and radius grids would produce too many saved profiles.")
    empty_scan = AngularScan(theta, np.zeros_like(theta), np.ones_like(theta), wavelength, refractive_index,
                             nominal_fwhm, "peak-normalized", "Full Mie synthetic observation")
    scans = [_biased_scan(empty_scan, axis, offset) for axis, offset in cases]
    clean = moment._mie_templates([truth], .005, theta_deg=theta, fwhm_deg=nominal_fwhm,
                                  wavelength_nm=wavelength, m=refractive_index)[0]
    draws = np.random.default_rng(seed).standard_normal((pairs, len(theta)))

    clean_profiles, noisy_profiles, residuals, metrics = [], [], [], []
    for case_index, ((axis, offset), scan) in enumerate(zip(cases, scans)):
        wavelengths, weights = compare_radius_scan._wavelength_quadrature(scan.wavelength_nm, 0., 2)
        angular_step = min(.005, scan.fwhm_deg / 6) if scan.fwhm_deg else .005
        _, templates = compare_radius_scan._matched_templates(scan, radii, wavelengths, weights, angular_step)
        case_clean, case_noisy, case_residuals = [], [], []
        for model, bank in zip(moment.MODELS, templates):
            profile = inverse.profile_chi_square(bank, clean, np.ones_like(clean))
            fit = inverse.summarize_profile(radii, profile)
            case_clean.append(profile)
            case_residuals.append(inverse.fitted_residual(bank[fit["best_index"]], clean, np.ones_like(clean)))
            model_noisy = []
            for snr in snrs:
                sigma = np.full_like(theta, 1. / snr)
                costs = _calculate_costs(bank, clean + draws * sigma, sigma)
                model_noisy.append(costs)
                fine = _statistics(radii, costs, truth)
                coarse = _statistics(radii[::2], costs[:, ::2], truth)
                metrics.append({"factor": axis, "offset": offset, "model": model, "snr": float(snr),
                                "noiseless_bias_um": None if fit["best_radius_um"] is None else fit["best_radius_um"] - truth,
                                **fine, **{f"coarse_{key}": value for key, value in coarse.items()}})
            case_noisy.append(model_noisy)
        clean_profiles.append(case_clean)
        noisy_profiles.append(case_noisy)
        residuals.append(case_residuals)
        if progress:
            progress(case_index + 1, len(cases))

    mie_reference = inverse.summarize_profile(radii, clean_profiles[0][1])
    if mie_reference["best_index"] != half_bins or mie_reference["minimum_chi_square"] > 1e-10:
        raise FloatingPointError("The zero-offset full Mie fit did not recover synthetic truth on the radius grid.")

    output.mkdir(parents=True)
    write_csv(output / "calibration_metrics.csv", metrics)
    np.savez_compressed(output / "profiles.npz", theta_deg=theta, true_radius_um=truth, radius_um=radii,
                        signal=clean, noise_standard_normal=draws, factors=[axis for axis, _ in cases],
                        offsets=[offset for _, offset in cases], models=moment.MODELS, snr=snrs,
                        chi_square_noisy=noisy_profiles, rss_noiseless=clean_profiles, residuals_noiseless=residuals)
    _figure(output / "calibration_bias.png", metrics, theta, np.array(residuals), cases, snrs)
    summary = {
        "schema_version": 1, "artifact_type": KIND, "data_type": "synthetic_observation",
        "observable": "Radius bias under virtual calibration offsets", "source_revision": source_revision(),
        "source_files_sha256": source_hashes(__file__, compare_radius_scan.__file__, moment.__file__, inverse.__file__),
        "truth": {"radius_um": truth, "wavelength_nm": wavelength, "linewidth_nm": 0.,
                  "relative_index": refractive_index, "fwhm_deg": nominal_fwhm, "model": "Full Mie"},
        "options": options, "radius_bounds_um": [float(radii[0]), float(radii[-1])],
        "radius_step_um": span / half_bins, "coarse_radius_step_um": 2 * span / half_bins,
        "nominal_95_delta_chi2": inverse.NOMINAL_95_DELTA_CHI2,
        "baseline_mie_noiseless": mie_reference,
        "conventions": {"offset": "Added to assumed fit calibration, with the observation fixed.",
                        "coverage": "Fraction containing the synthetic truth in any nominal 95% interval."},
        "metrics_file": "calibration_metrics.csv", "profile_file": "profiles.npz", "figure_file": "calibration_bias.png",
    }
    write_summary(output, summary)
    return summary


def is_valid_span(span, truth):
    low, high = inverse.RADIUS_DOMAIN_UM
    return 5. <= span <= min(truth - low, high - truth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--refine-angle", action="store_true")
    args = parser.parse_args()
    quick = {"theta_offsets_deg": [-.05, .05], "fwhm_offsets_deg": [-.1, .1],
             "wavelength_offsets_nm": [-.5, .5], "repeats": 8, "radius_step_um": .05}
    refine = {"theta_offsets_deg": [-.05, .05], "fwhm_offsets_deg": [], "wavelength_offsets_nm": [],
              "radius_step_um": .005, "radius_half_span_um": 23.}
    options = quick if args.quick else refine if args.refine_angle else {}
    run(args.out, progress=lambda count, total: print(f"{count}/{total} calibration settings", flush=True), **options)


if __name__ == "__main__":
    main()

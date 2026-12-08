"""比较不同半径和角响应下，两类模板受激光线宽影响的程度。"""

import argparse
from math import ceil, floor, log
from pathlib import Path
import platform

import numpy as np

from .. import inverse, wave
from ..observables import angular_scan
from ..output import write_csv, write_summary
from ..provenance import source_hashes, source_revision
from . import fit_mie_reference, laser_linewidth as spectral
from .inverse_radius import (DEFAULT_REPEATS, FIT_STEP, INDEX, PEDESTAL, RADII_TRUTH_UM, RADIUS_GRID,
                             RADIUS_KNOTS, SNR, THETA_DEG, WAVELENGTH_NM)


ANGLE_WIDTHS_DEG = (.35, 1.)
BASE_WIDTHS_NM = (0., .15, .30, .50)
REFINEMENT_STEP_NM = .025
SEED = 184852
BOOTSTRAP_DRAWS = 20_000
TRUTH_LOG_STEP = spectral.LOG_STEP / 8
TRUTH_ANGLE_STEP_DEG = .002


def _truth_profiles(radius, fwhm_deg):
    half = len(spectral._spectral_kernel(BASE_WIDTHS_NM[-1], TRUTH_LOG_STEP)) // 2
    offsets = np.arange(-half, half + 1) * TRUTH_LOG_STEP
    profiles = fit_mie_reference._mie_templates(radius * np.exp(offsets), TRUTH_ANGLE_STEP_DEG,
                                                 normalize=False, fwhm_deg=fwhm_deg)
    return profiles, half


def _truth_at_width(profiles, half, width):
    if width == 0.:
        signal = profiles[half]
    else:
        kernel = spectral._spectral_kernel(width, TRUTH_LOG_STEP)
        extent = len(kernel) // 2
        signal = kernel @ profiles[half - extent:half + extent + 1]
    return signal / signal.max() + PEDESTAL


def _score(templates, observed, noise, radii, true_radius, bootstrap):
    costs, estimates, _ = spectral._score(templates, observed, observed + noise, radii)
    errors = estimates - true_radius
    bootstrap_rmse = np.sqrt(np.mean(errors[:, bootstrap, :]**2, axis=2))
    interval = np.quantile(bootstrap_rmse[:, :, 1] - bootstrap_rmse[:, :, 0], [.025, .975], axis=1).T
    return {
        "estimates": estimates, "minima": radii[costs.argmin(axis=1)], "bias": errors.mean(axis=1),
        "rmse": np.sqrt(np.mean(errors**2, axis=1)), "interval": interval,
        "state": np.where(interval[:, 1] < 0, "mie", np.where(interval[:, 0] > 0, "debye", "undetermined")),
    }


def run(output):
    import miepython
    import scipy

    if output.exists():
        raise FileExistsError(output)
    rng = np.random.default_rng(SEED)
    noise = rng.standard_normal((len(SNR), DEFAULT_REPEATS, len(THETA_DEG))) / np.asarray(SNR)[:, None, None]
    bootstrap = rng.integers(DEFAULT_REPEATS, size=(BOOTSTRAP_DRAWS, DEFAULT_REPEATS))
    radii = np.linspace(RADIUS_GRID[0], RADIUS_GRID[-1], round(np.ptp(RADIUS_GRID) / .0025) + 1)
    logs = spectral._log_radii()
    physical_radii = np.exp(logs)
    knot_step = RADIUS_KNOTS[1] - RADIUS_KNOTS[0]
    knots = knot_step * np.arange(floor(physical_radii[0] / knot_step), ceil(physical_radii[-1] / knot_step) + 1)
    interpolate, _ = inverse.radius_template_interpolator(THETA_DEG, WAVELENGTH_NM, INDEX,
                                                          fwhm_values_deg=ANGLE_WIDTHS_DEG,
                                                          knots_um=knots, step_deg=FIT_STEP)
    records, observations, estimates = [], [], []
    case_keys = []
    for channel, angle in enumerate(ANGLE_WIDTHS_DEG):
        print(f"构建角响应 {angle:g}° 的完整 Mie 库", flush=True)
        mie = fit_mie_reference._mie_templates(physical_radii, spectral.ANGLE_STEP_DEG,
                                               normalize=False, fwhm_deg=angle)
        debye = interpolate(physical_radii)[:, channel]
        truth = [_truth_profiles(radius, angle) for radius in RADII_TRUTH_UM]
        results = [{} for _ in RADII_TRUTH_UM]

        def compare_width(width):
            print(f"角响应 {angle:g}°，激光线宽 {width:g} nm", flush=True)
            if width == 0.:
                direct = fit_mie_reference._mie_templates(radii, spectral.ANGLE_STEP_DEG,
                                                           normalize=False, fwhm_deg=angle)
                template = np.stack((interpolate(radii)[:, channel], direct))
            else:
                template = np.stack([spectral._averaged(logs, source, width, radii) for source in (debye, mie)])
            for radius, (profiles, half), cases in zip(RADII_TRUTH_UM, truth, results):
                observation = _truth_at_width(profiles, half, width)
                cases[width] = observation, [_score(template[:, ::stride], observation, noise, radii[::stride],
                                                    radius, bootstrap) for stride in (2, 1)]

        for width in BASE_WIDTHS_NM:
            compare_width(width)
        refine = set()
        for lo, hi in zip(BASE_WIDTHS_NM[:-1], BASE_WIDTHS_NM[1:]):
            if any(np.any(cases[lo][1][1]["state"] != cases[hi][1][1]["state"]) for cases in results):
                refine.update(round(lo + index * REFINEMENT_STEP_NM, 6)
                              for index in range(1, ceil((hi - lo) / REFINEMENT_STEP_NM - 1e-10)))
        for width in sorted(refine):
            compare_width(width)

        for radius, cases in zip(RADII_TRUTH_UM, results):
            for width, (observation, (base, fine)) in sorted(cases.items()):
                case_keys.append((angle, radius, width))
                observations.append(observation)
                estimates.append([base["estimates"], fine["estimates"]])
                for index, snr in enumerate(SNR):
                    error_debye, error_mie = fine["rmse"][index]
                    lo, hi = fine["interval"][index]
                    records.append({
                        "angular_fwhm_deg": angle, "true_radius_um": radius, "linewidth_nm": width, "snr": snr,
                        "debye_noiseless_radius_um": fine["minima"][0], "mie_noiseless_radius_um": fine["minima"][1],
                        "debye_bias_um": fine["bias"][index, 0], "mie_bias_um": fine["bias"][index, 1],
                        "debye_rmse_um": error_debye, "mie_rmse_um": error_mie, "mie_minus_debye_rmse_um": error_mie-error_debye,
                        "pointwise_ci_low_um": lo, "pointwise_ci_high_um": hi, "coarse_winner": base["state"][index],
                        "fine_winner": fine["state"][index], "grid_sensitive": base["state"][index] != fine["state"][index],
                        "coarse_mie_minus_debye_rmse_um": base["rmse"][index, 1]-base["rmse"][index, 0],
                        "max_estimate_shift_um": np.max(abs(base["estimates"][index] - fine["estimates"][index])),
                    })

    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "paired_results.csv", records)
    np.savez_compressed(output / "paired_observations.npz", case_keys=case_keys, noise=noise, snr=SNR,
                        radius_fine_um=radii, theta_deg=THETA_DEG, bootstrap_indices=bootstrap,
                        clean_signals=observations, estimates_um=estimates)
    write_summary(output, {
        "data_type": "synthetic", "source_revision": source_revision(), "python": platform.python_version(),
        "software": {"numpy": np.__version__, "scipy": scipy.__version__, "miepython": miepython.__version__,
                     "miepython_uses_jit": miepython.USE_JIT},
        "source_files_sha256": source_hashes(__file__, spectral.__file__, fit_mie_reference.__file__,
                                              inverse.__file__, angular_scan.__file__, wave.__file__),
        "wavelength_nm": WAVELENGTH_NM, "relative_index": INDEX, "angular_fwhm_deg": ANGLE_WIDTHS_DEG,
        "true_radius_um": RADII_TRUTH_UM, "linewidth_base_nm": BASE_WIDTHS_NM,
        "linewidth_refinement_nm": REFINEMENT_STEP_NM, "radius_search_um": radii[[0, -1]].tolist(),
        "radius_search_steps_um": [.005, .0025], "spectral_kernel_log_steps": [spectral.LOG_STEP, TRUTH_LOG_STEP],
        "angular_steps_deg": {"fit_mie": spectral.ANGLE_STEP_DEG, "fit_debye": FIT_STEP, "truth": TRUTH_ANGLE_STEP_DEG},
        "snr": SNR, "paired_repeats": DEFAULT_REPEATS, "seed": SEED, "bootstrap_draws": BOOTSTRAP_DRAWS,
        "case_columns": ["angular_fwhm_deg", "true_radius_um", "linewidth_nm"],
        "estimates_axes": ["case", "search_step", "snr", "trial", "model"], "models": fit_mie_reference.MODELS,
        "trials_csv": "paired_results.csv", "data_npz": "paired_observations.npz",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()

"""在固定折射率下复算激光线宽对完整 Mie 粒径反演的影响。"""

import argparse
import json
from math import ceil, floor, log, sqrt
from pathlib import Path

import numpy as np

from .. import inverse, wave
from ..output import write_csv
from ..provenance import source_hashes, source_revision
from . import fit_mie_reference
from .fit_mie_reference import FWHM_DEG, MODELS, TRUE_RADIUS_UM, _mie_templates
from .mie_artifacts import publish, read_arrays
from .inverse_radius import FIT_STEP, INDEX, PEDESTAL, RADIUS_GRID, RADIUS_KNOTS, THETA_DEG, WAVELENGTH_NM


LINEWIDTHS_NM = np.array([0., .05, .15, .50, 1.00])
LOG_STEP = .000012
ANGLE_STEP_DEG = .01
SIGMA_TO_FWHM = sqrt(8 * log(2))
SPECTRAL_PADDING = 6.


def _spectral_kernel(width_nm, step):
    # 令 h=ln(R_eff/R)=ln(λ0/λ)。截面因子 λ² 与积分 Jacobian λ 给出 exp(−3h)。
    sigma_nm = width_nm / SIGMA_TO_FWHM
    limit = -log(1 - SPECTRAL_PADDING * sigma_nm / WAVELENGTH_NM)
    offsets = step * np.arange(-ceil(limit / step), ceil(limit / step) + 1)
    wavelength_delta_nm = WAVELENGTH_NM * np.expm1(-offsets)
    weights = np.exp(-.5 * (wavelength_delta_nm / sigma_nm)**2 - 3 * offsets)
    return weights / weights.sum()


def _log_radii():
    offset = log(TRUE_RADIUS_UM)
    padding = len(_spectral_kernel(LINEWIDTHS_NM[-1], LOG_STEP)) // 2 + 2
    start = floor((log(RADIUS_GRID[0]) - offset) / LOG_STEP) - padding
    end = ceil((log(RADIUS_GRID[-1]) - offset) / LOG_STEP) + padding
    return offset + LOG_STEP * np.arange(start, end + 1)


def build_library():
    logs = _log_radii()
    return _mie_templates(np.exp(logs), ANGLE_STEP_DEG, normalize=False)


def _library_definition():
    import miepython
    import scipy

    backend = {"kind": "numpy"}
    if miepython.USE_JIT:
        import numba

        backend = {"kind": "numba", "version": numba.__version__}
    return {"schema_version": 1, "index": fit_mie_reference.INDEX,
            "wavelength_nm": fit_mie_reference.WAVELENGTH_NM, "angular_fwhm_deg": fit_mie_reference.FWHM_DEG,
            "angular_step_deg": ANGLE_STEP_DEG, "miepython": miepython.__version__, "numpy": np.__version__,
            "mie_backend": backend, "scipy": scipy.__version__,
            "source_files_sha256": source_hashes(fit_mie_reference.__file__, wave.__file__)}


def save_library(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    print(f"计算 {len(_log_radii()):,} 个完整 Mie 角谱", flush=True)
    profiles = build_library()
    with path.open("xb") as handle:
        np.savez(handle, logs=_log_radii(), theta=THETA_DEG, profiles=profiles,
                 definition=json.dumps(_library_definition(), sort_keys=True))


def load_library(path):
    values, digest = read_arrays(path, ("logs", "theta", "profiles", "definition"))
    logs, angles, profiles = (values[key] for key in ("logs", "theta", "profiles"))
    definition = json.loads(str(values["definition"]))
    if (definition != _library_definition() or not np.array_equal(logs, _log_radii())
            or not np.array_equal(angles, THETA_DEG)):
        raise ValueError("分波库的模型、软件、源码或采样网格与当前计算不一致")
    if (profiles.shape != (len(logs), len(angles)) or profiles.dtype.kind != "f"
            or not np.isfinite(profiles).all() or np.any(profiles < 0.) or np.any(profiles.max(axis=1) <= 0.)):
        raise ValueError("分波库含有不合法的强度数组")
    return logs, profiles, digest


def _averaged(logs, profiles, width_nm, radii):
    from scipy.signal import fftconvolve

    step = (logs[-1] - logs[0]) / (len(logs) - 1)
    kernel = _spectral_kernel(width_nm, step)
    points = np.log(radii)
    half = len(kernel) // 2
    if points.min() < logs[half] - 1e-13 or points.max() > logs[-half - 1] + 1e-13:
        raise ValueError("波长卷积所需的有效半径超出光谱库")
    out = np.empty((len(points), profiles.shape[1]))
    for start in range(0, profiles.shape[1], 32):
        columns = slice(start, start + 32)
        # 卷积的索引方向为 i−j，这里需要 h 正向的 i+j。
        blurred = fftconvolve(profiles[:, columns], kernel[::-1, None], mode="same", axes=0)
        out[:, columns] = np.column_stack([np.interp(points, logs, column) for column in blurred.T])
    return out


def _fine_observations(divisor, angle_step):
    step = LOG_STEP / divisor
    center = log(TRUE_RADIUS_UM)
    half = len(_spectral_kernel(LINEWIDTHS_NM[-1], step)) // 2
    effective_radii = np.exp(center + step * np.arange(-half, half + 1))
    profiles = _mie_templates(effective_radii, angle_step, normalize=False)
    signals = []
    for width in LINEWIDTHS_NM[1:]:
        weights = _spectral_kernel(width, step)
        radius_offset = len(weights) // 2
        averaged = weights @ profiles[half - radius_offset:half + radius_offset + 1]
        signals.append(averaged / averaged.max() + PEDESTAL)
    return np.array(signals)


def _score(templates, observation, noisy, radii):
    if (templates.shape != (len(MODELS), len(radii), len(THETA_DEG)) or observation.shape != THETA_DEG.shape
            or noisy.ndim != 3 or noisy.shape[-1] != len(THETA_DEG)
            or any(array.dtype.kind not in "fiu" or not np.isfinite(array).all()
                   for array in (templates, observation, noisy))):
        raise ValueError("模板与扫描需要相容的角网格和有限实数强度")
    weights = np.ones(len(THETA_DEG))
    unit = inverse._unit_templates(templates.reshape(-1, len(THETA_DEG)), weights)
    clean = inverse._chi2_from_unit(unit, observation, weights).reshape(len(MODELS), -1)
    noisy_rss = inverse._chi2_from_unit(unit, noisy, weights).reshape(*noisy.shape[:2], len(MODELS), -1)
    if not np.isfinite(clean).all() or not np.isfinite(noisy_rss).all():
        raise ValueError("残差平方和超出浮点范围")
    return clean, radii[noisy_rss.argmin(axis=-1)], noisy_rss[:, 0]


def _local_check(radii, observations, baseline):
    step = LOG_STEP / 4
    center = log(TRUE_RADIUS_UM)
    padding = len(_spectral_kernel(LINEWIDTHS_NM[-1], step)) // 2 + 2
    check_radii = TRUE_RADIUS_UM + np.array([-.008, 0., .008])
    query = np.r_[radii, check_radii]
    first = floor((log(query.min()) - center) / step) - padding
    last = ceil((log(query.max()) - center) / step) + padding
    logs = center + step * np.arange(first, last + 1)
    library = _mie_templates(np.exp(logs), .004, normalize=False)
    mono = _mie_templates(check_radii)
    rss = [baseline]
    sensitivity = [np.sqrt(inverse.profile_chi_square(mono[[0, 2]], mono[1], 1.) / len(THETA_DEG))]
    for width, observation in zip(LINEWIDTHS_NM[1:], observations[1:]):
        profiles = _averaged(logs, library, width, query)
        rss.append(inverse.profile_chi_square(profiles[:-3], observation, 1.))
        offset_cost = inverse.profile_chi_square(profiles[[-3, -1]], profiles[-2] / profiles[-2].max(), 1.)
        sensitivity.append(np.sqrt(offset_cost / len(THETA_DEG)))
    return np.array(rss), np.array(sensitivity)


def _draw(output, radii, clean_rss, local_radii, local_rss, metrics, rmse, snrs):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10.1, 7.2), layout="constrained")
    FigureCanvasAgg(figure)
    overview, detail, sensitivity, errors = figure.subplots(2, 2).ravel()
    colors = ("#653e82", "#c05a32", "#c58a27", "#317778", "#264e83")
    labels = [f"{width:.2f}" for width in LINEWIDTHS_NM]
    for idx, (label, color, cost, local_cost) in enumerate(zip(labels, colors, clean_rss[:, 1], local_rss)):
        overview.plot(radii, cost, color=color, lw=(.65 if idx < 2 else 1.5),
                      alpha=(.53 if idx < 2 else .94), label=label)
        detail.plot(local_radii, local_cost, color=color, lw=(.9 if idx < 2 else 1.6), label=label)
    for axis in (overview, detail):
        axis.axvline(TRUE_RADIUS_UM, color="#555555", ls="--", lw=1)
        axis.set(xlabel="Candidate radius (µm)", ylabel="Residual sum of squares")
    overview.set(title="(a) Full Mie, complete radius search", xlim=(radii[0], radii[-1]))
    overview.legend(frameon=False, title="Laser FWHM (nm)", ncols=2, fontsize=8, loc="upper right")
    detail.set(title="(b) Full Mie, refined spectral integration", ylim=(0., None))
    detail.set_yscale("symlog", linthresh=1e-5)
    positions = np.arange(len(labels))
    for direction, marker, color, name in (("minus", "o", "#2e62a0", "−0.008 µm"),
                                            ("plus", "s", "#b94f2d", "+0.008 µm")):
        sensitivity.plot(positions, [100 * row[f"{direction}_8nm_rms"] for row in metrics],
                         marker=marker, lw=1.5, color=color, label=name)
    sensitivity.set(title="(c) Signal change for a small radius shift", ylabel="RMS shape change (% of peak)",
                    ylim=(0., None))
    sensitivity.legend(frameon=False, fontsize=8)
    for mi, (name, color, marker) in enumerate(zip(MODELS, ("#2e62a0", "#b94f2d"), ("o", "s"))):
        for si, (snr, line) in enumerate(zip(snrs, ("-", "--", ":"))):
            errors.plot(positions, rmse[:, si, mi], label=f"{name}, {snr}", marker=marker, ms=3.8,
                        color=color, ls=line, lw=1.5)
    errors.set(title="(d) Radius RMSE with paired noise", ylim=(0., None), ylabel="Radius RMSE (µm)")
    errors.legend(frameon=False, fontsize=7.1, ncols=2)
    for axis in (sensitivity, errors):
        axis.set(xticks=positions, xticklabels=labels, xlabel="Laser FWHM (nm)")
    for axis in figure.axes:
        axis.grid(alpha=.20)
        axis.spines[["right", "top"]].set_visible(False)
    figure.suptitle("Gaussian laser linewidth · 650 nm center · 136.82 µm drop · 1° angular FWHM", fontsize=13)
    figure.savefig(output / "linewidth_residuals.png", dpi=220)


def run(input_path, output, library_path=None):
    import miepython
    from scipy.signal import find_peaks

    if output.exists():
        raise FileExistsError(output)
    previous, input_digest = read_arrays(input_path, ("theta_deg", "candidate_radius_um", "snr", "seed", "observation",
                                                     "noisy_observations", "rss", "estimates_um", "first_noisy_rss"))
    np.testing.assert_array_equal(previous["theta_deg"], THETA_DEG)
    radii, snrs, seeds = previous["candidate_radius_um"], previous["snr"], previous["seed"]
    mono = previous["observation"]
    noise = np.array([[np.random.default_rng(seed).normal(0., 1 / snr, len(mono)) for seed in group]
                      for snr, group in zip(snrs, seeds)])
    np.testing.assert_array_equal(mono + noise, previous["noisy_observations"])
    clean_rss = [previous["rss"]]
    estimates = [previous["estimates_um"]]
    first_noisy_rss = [previous["first_noisy_rss"]]

    logs = _log_radii()
    if library_path is None:
        mie_library = build_library()
        library_digest = None
    else:
        logs, mie_library, library_digest = load_library(library_path)
    physical_radii = np.exp(logs)
    knot_step = RADIUS_KNOTS[1] - RADIUS_KNOTS[0]
    extended_knots = knot_step * np.arange(floor(physical_radii[0] / knot_step), ceil(physical_radii[-1] / knot_step) + 1)
    interp, _ = inverse.radius_template_interpolator(THETA_DEG, WAVELENGTH_NM, INDEX, fwhm_values_deg=(FWHM_DEG,),
                                                    knots_um=extended_knots, step_deg=FIT_STEP)
    debye_library = interp(physical_radii)[:, 0]

    print("加密计算真值处的线宽积分", flush=True)
    refined = _fine_observations(4, .004)
    finest = _fine_observations(8, .002)
    reference_change = np.max(abs(refined - finest), axis=-1)
    observations = np.concatenate((mono[None], finest))
    metric_rows = []
    local = abs(radii - TRUE_RADIUS_UM) <= .405
    library_truth_difference = [0.]
    queries = np.r_[radii, TRUE_RADIUS_UM]
    for wi, width in enumerate(LINEWIDTHS_NM[1:], start=1):
        print(f"拟合波长半高全宽 {width:g} nm", flush=True)
        debye = _averaged(logs, debye_library, width, radii)
        mie = _averaged(logs, mie_library, width, queries)
        signal = observations[wi]
        compared = np.stack((debye, mie[:-1]))
        clean, fitted, noisy = _score(compared, signal, signal + noise, radii)
        clean_rss.append(clean)
        estimates.append(fitted)
        first_noisy_rss.append(noisy)
        library_truth_difference.append(float(np.max(abs(signal - PEDESTAL - mie[-1] / mie[-1].max()))))
    clean_rss, estimates, first_noisy_rss = map(np.array, (clean_rss, estimates, first_noisy_rss))
    print("独立加密真值附近的波长积分", flush=True)
    fine_rss, shape_changes = _local_check(radii[local], observations, clean_rss[0, 1, local])
    errors = estimates - TRUE_RADIUS_UM
    rmse = np.sqrt(np.mean(errors**2, axis=2))
    mean = np.mean(errors, axis=2)
    bootstrap = np.random.default_rng(5418).integers(0, seeds.shape[1], size=(20_000, seeds.shape[1]))
    rows = []
    for wi, width in enumerate(LINEWIDTHS_NM):
        metric_rows.append({"laser_fwhm_nm": width, "equivalent_radius_fwhm_um": width * TRUE_RADIUS_UM / WAVELENGTH_NM,
                            "mie_local_minima_prominence_at_least_1e_5": len(find_peaks(-fine_rss[wi], prominence=1e-5)[0]),
                            "minus_8nm_rms": shape_changes[wi][0], "plus_8nm_rms": shape_changes[wi][1],
                            "debye_noiseless_radius_um": radii[clean_rss[wi, 0].argmin()],
                            "mie_noiseless_radius_um": radii[clean_rss[wi, 1].argmin()],
                            "mie_refined_local_noiseless_radius_um": radii[local][fine_rss[wi].argmin()],
                            "mie_noiseless_minimum_rss": float(clean_rss[wi, 1].min()),
                            "max_local_residual_change_with_quadrature_refinement": float(
                                np.max(abs(fine_rss[wi] - clean_rss[wi, 1, local]))),
                            "max_normalized_truth_change_with_quadrature_refinement": float(np.r_[0, reference_change][wi]),
                            "max_normalized_truth_vs_template_difference": library_truth_difference[wi]})
        for si, snr in enumerate(snrs):
            paired = np.sqrt(np.mean(errors[wi, si][bootstrap]**2, axis=1))
            low, high = np.quantile(paired[:, 1] - paired[:, 0], [.025, .975])
            rows.append({"laser_fwhm_nm": width, "snr": int(snr), "paired_trials": seeds.shape[1],
                         "debye_rmse_um": rmse[wi, si, 0], "mie_rmse_um": rmse[wi, si, 1],
                         "debye_bias_um": mean[wi, si, 0], "mie_bias_um": mean[wi, si, 1],
                         "mie_minus_debye_rmse_paired_bootstrap_low95_um": low,
                         "mie_minus_debye_rmse_paired_bootstrap_high95_um": high})

    output.mkdir(parents=True, exist_ok=False)
    _draw(output, radii, clean_rss, radii[local], fine_rss, metric_rows, rmse, snrs)
    write_csv(output / "linewidth_diagnostics.csv", metric_rows)
    write_csv(output / "noise_comparison.csv", rows)
    write_csv(output / "radius_residuals.csv", [
        {"radius_um": radius, **{f"{label}_{width:.2f}nm_rss": clean_rss[wi, mi, ri]
                                for wi, width in enumerate(LINEWIDTHS_NM)
                                for mi, label in enumerate(("debye", "mie"))}}
        for ri, radius in enumerate(radii)
    ])
    np.savez_compressed(output / "linewidth_fits.npz", linewidths_nm=LINEWIDTHS_NM, radius_um=radii, theta_deg=THETA_DEG,
                        snr=snrs, seed=seeds, observations=observations, noise=noise, noiseless_rss=clean_rss,
                        local_radius_um=radii[local], refined_local_mie_rss=fine_rss,
                        first_noisy_rss=first_noisy_rss, estimates_um=estimates)
    publish(output, "linewidth", {"source_revision": source_revision(), "source_files_sha256": source_hashes(
                               __file__, fit_mie_reference.__file__, inverse.__file__),
                           "input_sha256": input_digest, "spectral_library_sha256": library_digest,
                           "spectral_library_definition": _library_definition(), "miepython": miepython.__version__,
                           "wavelength_center_nm": WAVELENGTH_NM, "relative_index_fixed": INDEX,
                           "true_radius_um": TRUE_RADIUS_UM, "angular_fwhm_deg": FWHM_DEG,
                           "radius_search_bounds_um": radii[[0, -1]].tolist(), "radius_search_step_um": float(radii[1] - radii[0]),
                           "log_radius_quadrature_step": LOG_STEP, "template_angular_step_deg": ANGLE_STEP_DEG,
                           "linewidth_diagnostics": metric_rows, "paired_noise_results": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    run(args.input, args.out, args.library)


if __name__ == "__main__":
    main()

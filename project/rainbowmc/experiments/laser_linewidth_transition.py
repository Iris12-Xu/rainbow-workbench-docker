"""细扫激光线宽对残差窄谷和配对半径误差的影响。"""

import argparse
from math import ceil, floor, log
from pathlib import Path

import numpy as np

from .. import inverse
from ..output import write_csv
from ..provenance import source_hashes, source_revision
from . import fit_mie_reference, laser_linewidth as spectral
from .fit_mie_reference import FWHM_DEG, TRUE_RADIUS_UM, _mie_templates
from .mie_artifacts import publish, read_arrays
from .inverse_radius import FIT_STEP, INDEX, PEDESTAL, RADIUS_KNOTS, THETA_DEG, WAVELENGTH_NM


WIDTHS_NM = np.round(np.linspace(.15, .50, 71), 3)
COARSE_WIDTHS_NM = WIDTHS_NM[::5]
PROMINENCES = (1e-4, 1e-5, 1e-6)
LOCAL_HALF_WIDTH_UM = .4


def _truth_profiles(widths):
    step = spectral.LOG_STEP / 8
    half = len(spectral._spectral_kernel(widths[-1], step)) // 2
    logs = log(TRUE_RADIUS_UM) + step * np.arange(-half, half + 1)
    raw = _mie_templates(np.exp(logs), .002, normalize=False)
    signals = []
    for width in widths:
        weights = spectral._spectral_kernel(width, step)
        extent = len(weights) // 2
        signal = weights @ raw[half - extent:half + extent + 1]
        signals.append(signal / signal.max() + PEDESTAL)
    return dict(zip(widths, signals))


def _local_profiles(widths, radii, truth, *, divisor):
    step = spectral.LOG_STEP / divisor
    center = log(TRUE_RADIUS_UM)
    padding = len(spectral._spectral_kernel(widths[-1], step)) // 2 + 2
    start = floor((log(radii[0]) - center) / step) - padding
    end = ceil((log(radii[-1]) - center) / step) + padding
    logs = center + step * np.arange(start, end + 1)
    raw = _mie_templates(np.exp(logs), .004 if divisor == 4 else .002, normalize=False)
    return np.array([
        inverse.profile_chi_square(spectral._averaged(logs, raw, width, radii), truth[width], 1.)
        for width in widths
    ])


def _secondary_valleys(profile):
    from scipy.signal import find_peaks

    indices, props = find_peaks(-profile, prominence=0.)
    secondary = props["prominences"][indices != profile.argmin()]
    return float(secondary.max(initial=0.)), [int(np.count_nonzero(secondary >= threshold)) for threshold in PROMINENCES]


def _fit_width(width, radii, logs, debye, mie, truth, noise, samples):
    templates = np.stack([spectral._averaged(logs, source, width, radii) for source in (debye, mie)])
    clean_rss, estimates, first_noisy_rss = spectral._score(templates, truth[width], truth[width] + noise, radii)
    errors = estimates - TRUE_RADIUS_UM
    rmse = np.sqrt(np.mean(errors**2, axis=1))
    bootstrap_rmse = np.sqrt(np.mean(errors[:, samples, :]**2, axis=2))
    comparison = bootstrap_rmse[:, :, 1] - bootstrap_rmse[:, :, 0]
    interval = np.quantile(comparison, [.025, .975], axis=1).T
    return {"clean_rss": clean_rss, "estimates": estimates, "first_noisy_rss": first_noisy_rss,
            "rmse": rmse, "bias": errors.mean(axis=1), "interval": interval}


def _advantage(interval):
    return np.where(interval[:, 1] < 0, -1, np.where(interval[:, 0] > 0, 1, 0))


def _brackets(widths, states):
    # 逐段保留恢复和丢失优势的情况，避免预设随线宽单调变化。
    changed = np.flatnonzero(states[1:] != states[:-1])
    return [[float(widths[index]), float(widths[index + 1])] for index in changed]


def _draw(output, widths, local_radii, local_rss, prominence, fitted, snrs):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10.4, 7.2), layout="constrained")
    FigureCanvasAgg(figure)
    heatmap, valleys, contrast, errors = figure.subplots(2, 2).ravel()
    image = heatmap.pcolormesh(WIDTHS_NM, local_radii, np.log10(np.maximum(local_rss, 1e-7)).T,
                              vmin=-7, vmax=-.9, cmap="viridis", shading="auto", rasterized=True)
    heatmap.axhline(TRUE_RADIUS_UM, color="white", lw=.85, ls="--")
    heatmap.set(title="(a) Full Mie residual near the true radius", ylabel="Candidate radius (µm)")
    figure.colorbar(image, ax=heatmap, label=r"$\log_{10}$ RSS")

    valleys.plot(WIDTHS_NM, np.maximum(prominence, 1e-9), color="#2c6d72", lw=1.9)
    for threshold, line in zip(PROMINENCES, (":", "--", ":")):
        valleys.axhline(threshold, color="#777777", ls=line, lw=.85)
    valleys.set(title="(b) Largest secondary valley", ylabel="RSS prominence", yscale="log", ylim=(1e-8, .24))

    colors = ("#2d6298", "#a14f37", "#776288")
    rmse = np.array([fitted[width]["rmse"] for width in widths])
    confidence = np.array([fitted[width]["interval"] for width in widths])
    contrast.axhline(0., color="#555555", lw=.85, ls="--")
    for index, (snr, color) in enumerate(zip(snrs, colors)):
        contrast.fill_between(widths, confidence[:, index, 0], confidence[:, index, 1], color=color, alpha=.13)
        contrast.plot(widths, rmse[:, index, 1] - rmse[:, index, 0], color=color, label=f"SNR {snr}", lw=1.5)
        errors.plot(widths, rmse[:, index, 0], color=color, lw=1.4, ls="--")
        errors.plot(widths, rmse[:, index, 1], color=color, lw=1.65)
    contrast.set(title="(c) Paired RMSE difference and 95% intervals", ylabel="Mie − Debye RMSE (µm)")
    contrast.legend(frameon=False, fontsize=8, loc="lower right")
    errors.plot([], [], "k--", lw=1.3, label="Debye primary")
    errors.plot([], [], "k-", lw=1.5, label="Full Mie")
    errors.set(title="(d) Absolute radius RMSE", ylabel="Radius RMSE (µm)", ylim=(0., None))
    errors.legend(frameon=False, fontsize=8, loc="center right")
    for axis in (heatmap, valleys, contrast, errors):
        axis.set(xlabel="Laser FWHM (nm)", xlim=(WIDTHS_NM[0], WIDTHS_NM[-1]))
        axis.spines[["right", "top"]].set_visible(False)
        if axis is not heatmap:
            axis.grid(alpha=.2)
    figure.suptitle("Linewidth transition · 136.82 µm drop · 650 nm center · 1° angular FWHM", fontsize=13)
    figure.savefig(output / "linewidth_transition.png", dpi=220)


def run(input_path, library_path, output):
    if output.exists():
        raise FileExistsError(output)
    previous, input_digest = read_arrays(input_path, ("theta_deg", "radius_um", "snr", "seed", "noise", "linewidths_nm",
                                                     "estimates_um"))
    np.testing.assert_array_equal(previous["theta_deg"], THETA_DEG)
    radii, snrs, seeds, noise = (previous[key] for key in ("radius_um", "snr", "seed", "noise"))
    previous_widths = previous["linewidths_nm"]
    previous_estimates = previous["estimates_um"]
    logs, mie, library_digest = spectral.load_library(library_path)
    physical_radii = np.exp(logs)
    knot_step = RADIUS_KNOTS[1] - RADIUS_KNOTS[0]
    knots = knot_step * np.arange(floor(physical_radii[0] / knot_step), ceil(physical_radii[-1] / knot_step) + 1)
    interp, _ = inverse.radius_template_interpolator(THETA_DEG, WAVELENGTH_NM, INDEX, fwhm_values_deg=(FWHM_DEG,),
                                                    knots_um=knots, step_deg=FIT_STEP)
    debye = interp(physical_radii)[:, 0]
    truth = _truth_profiles(WIDTHS_NM)
    samples = np.random.default_rng(5418).integers(0, seeds.shape[1], size=(20_000, seeds.shape[1]))
    fitted = {}
    for width in COARSE_WIDTHS_NM:
        print(f"全半径搜索，线宽 {width:.3f} nm", flush=True)
        fitted[width] = _fit_width(width, radii, logs, debye, mie, truth, noise, samples)
    for width in COARSE_WIDTHS_NM[[0, -1]]:
        index = np.flatnonzero(previous_widths == width).item()
        np.testing.assert_array_equal(fitted[width]["estimates"], previous_estimates[index])

    coarse_states = np.array([_advantage(fitted[width]["interval"]) for width in COARSE_WIDTHS_NM])
    coarse_differences = np.array([fitted[width]["rmse"][:, 1] - fitted[width]["rmse"][:, 0] for width in COARSE_WIDTHS_NM])
    transitions = np.any(coarse_states[1:] != coarse_states[:-1], axis=1)
    transitions |= np.any(np.signbit(coarse_differences[1:]) != np.signbit(coarse_differences[:-1]), axis=1)
    refined_widths = set()
    for index in np.flatnonzero(transitions):
        lo, hi = COARSE_WIDTHS_NM[index:index + 2]
        refined_widths.update(WIDTHS_NM[(WIDTHS_NM > lo) & (WIDTHS_NM < hi)])
    for width in sorted(refined_widths):
        print(f"加密全半径搜索，线宽 {width:.3f} nm", flush=True)
        fitted[width] = _fit_width(width, radii, logs, debye, mie, truth, noise, samples)
    widths = np.array(sorted(fitted))

    print("在 0.005 nm 线宽网格上加密真值附近的残差曲线", flush=True)
    local_radii = TRUE_RADIUS_UM + np.linspace(-LOCAL_HALF_WIDTH_UM, LOCAL_HALF_WIDTH_UM, 801)
    local_rss = _local_profiles(WIDTHS_NM, local_radii, truth, divisor=4)
    valleys = [_secondary_valleys(profile) for profile in local_rss]
    prominence = np.array([row[0] for row in valleys])
    for field, threshold in zip(range(len(PROMINENCES)), PROMINENCES):
        above = np.flatnonzero(prominence >= threshold)
        if len(above) and above[-1] < len(WIDTHS_NM) - 1:
            print(f"次级窄谷阈值 {threshold:g} 位于 {WIDTHS_NM[above[-1]]:.3f} 至 {WIDTHS_NM[above[-1]+1]:.3f} nm", flush=True)
    check = (abs(prominence / PROMINENCES[1] - 1) <= .50) | np.isin(WIDTHS_NM, [.15, .25, .35, .50])
    check_widths = WIDTHS_NM[check]
    check_rss = _local_profiles(check_widths, local_radii, truth, divisor=8)
    check_map = {width: _secondary_valleys(profile)[0] for width, profile in zip(check_widths, check_rss)}

    state = np.array([_advantage(fitted[width]["interval"]) for width in widths])
    radius_check_widths = set()
    for index in np.flatnonzero(np.any(state[1:] != state[:-1], axis=1)):
        radius_check_widths.update(widths[index:index + 2])
    refined_radii = np.linspace(radii[0], radii[-1], 2 * (len(radii) - 1) + 1)
    radius_check = {}
    for width in sorted(radius_check_widths):
        print(f"复查 0.0025 微米半径网格，线宽 {width:.3f} nm", flush=True)
        radius_check[width] = _fit_width(width, refined_radii, logs, debye, mie, truth, noise, samples)

    output.mkdir(parents=True, exist_ok=False)
    _draw(output, widths, local_radii, local_rss, prominence, fitted, snrs)
    write_csv(output / "secondary_valleys.csv", [
        {"linewidth_nm": width, "largest_secondary_rss_prominence": value, "count_above_1e_4": counts[0],
         "count_above_1e_5": counts[1], "count_above_1e_6": counts[2],
         "finer_quadrature_prominence": check_map.get(width)}
        for width, (value, counts) in zip(WIDTHS_NM, valleys)
    ])
    noise_rows = []
    for width in widths:
        result = fitted[width]
        refined = radius_check.get(width)
        for i, snr in enumerate(snrs):
            low, high = result["interval"][i]
            deb, full = result["rmse"][i]
            noise_rows.append({"linewidth_nm": width, "snr": int(snr), "debye_rmse_um": deb, "mie_rmse_um": full,
                               "mie_minus_debye_rmse_um": full - deb, "paired_ci_low_um": low, "paired_ci_high_um": high,
                               "fine_radius_ci_low_um": None if refined is None else refined["interval"][i, 0],
                               "fine_radius_ci_high_um": None if refined is None else refined["interval"][i, 1]})
    write_csv(output / "paired_rmse.csv", noise_rows)
    np.savez_compressed(output / "transition_profiles.npz", linewidth_local_nm=WIDTHS_NM, linewidth_fit_nm=widths,
                        truth=np.array([truth[width] for width in WIDTHS_NM]), noise=noise, seed=seeds, snr=snrs,
                        local_radius_um=local_radii, mie_local_rss=local_rss, radius_um=radii,
                        global_rss=np.array([fitted[width]["clean_rss"] for width in widths]),
                        first_noisy_rss=np.array([fitted[width]["first_noisy_rss"] for width in widths]),
                        estimates_um=np.array([fitted[width]["estimates"] for width in widths]))
    publish(output, "transition", {"source_revision": source_revision(), "source_files_sha256": source_hashes(
                               __file__, spectral.__file__, fit_mie_reference.__file__, inverse.__file__),
                           "input_sha256": input_digest, "spectral_library_sha256": library_digest,
                           "linewidths_global_fit_nm": widths.tolist(), "linewidths_local_nm": WIDTHS_NM.tolist(),
                           "local_radius_um": local_radii[[0, -1]].tolist(), "paired_trials": int(seeds.shape[1]),
                           "advantage_state_labels": {"-1": "Full Mie", "0": "Inconclusive", "1": "Debye"},
                           "advantage_state_transition_brackets_nm": {
                               str(snr): _brackets(widths, state[:, i]) for i, snr in enumerate(snrs)},
                           "fine_radius_checks_nm": sorted(radius_check), "fine_spectral_checks_nm": check_widths.tolist()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.input, args.library, args.out)


if __name__ == "__main__":
    main()

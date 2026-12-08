"""对同一份完整 Mie 合成观测比较 Mie 与 Debye 主虹模板。"""

import argparse
from math import ceil, log, sqrt
from pathlib import Path

import numpy as np

from .. import inverse, wave
from ..observables import angular_scan
from ..output import write_csv
from ..provenance import source_hashes, source_revision
from . import inverse_mie, inverse_radius
from .mie_artifacts import publish, read_arrays
from .inverse_radius import FIT_STEP, INDEX, RADIUS_KNOTS, THETA_DEG, TRUTH_STEP, WAVELENGTH_NM


TRUE_RADIUS_UM = 136.82
FWHM_DEG = 1.
MODELS = ("Debye primary", "Full Mie")


def _mie_templates(radii, step_deg=TRUTH_STEP, *, normalize=True, fwhm_deg=FWHM_DEG,
                   theta_deg=THETA_DEG, wavelength_nm=WAVELENGTH_NM, m=INDEX):
    """逐半径计算完整分波系数，共用散射角的 π、τ 基底。"""
    import miepython
    from scipy.signal import fftconvolve

    theta = angular_scan._scattering_angles(theta_deg)
    if not np.isfinite([fwhm_deg, step_deg]).all() or fwhm_deg < 0. or step_deg <= 0.:
        raise ValueError("Mie 角响应须有非负宽度和正的细网格步长")
    sigma = fwhm_deg / sqrt(8 * log(2))
    grid = theta
    kernel = None
    if sigma > 0.:
        pad = 5 * sigma + step_deg
        lo, hi = max(0., theta[0] - pad), min(180., theta[-1] + pad)
        if (hi - lo) / 2_000_000 > step_deg:
            raise ValueError("Mie 角响应细网格超出资源上限")
        grid = np.linspace(lo, hi, ceil((hi - lo) / step_deg) + 1)
        spacing = grid[1] - grid[0]
        if spacing <= 0. or fwhm_deg / 2. < np.nextafter(spacing, 0.):
            raise ValueError("Mie 细网格每个非零 FWHM 至少需要两个间隔")
        samples_sigma = sigma / spacing
        extent = int(5 * samples_sigma + .5)
        offsets = np.arange(-extent, extent + 1) / samples_sigma
        kernel = np.exp(-.5 * offsets**2)
        kernel /= kernel.sum()
    mu = np.cos(np.deg2rad(grid))
    x_values = [wave.size_parameter(radius, wavelength_nm) for radius in radii]
    n_terms = miepython.coefficients(m, max(x_values)).shape[1]
    if n_terms * len(mu) > 25_000_000:
        raise ValueError("Mie 分波与角度网格过大，请缩小范围或加大角步长")
    plus, minus = np.empty((n_terms, len(mu))), np.empty((n_terms, len(mu)))
    previous, current = np.zeros_like(mu), np.ones_like(mu)
    for order in range(1, n_terms + 1):
        factor = (2 * order + 1) / (order * (order + 1))
        tau = order * mu * current - (order + 1) * previous
        plus[order - 1] = factor * (current + tau)
        minus[order - 1] = factor * (current - tau)
        previous, current = current, ((2 * order + 1) * mu * current - (order + 1) * previous) / order

    profiles = np.empty((len(radii), len(theta)))
    for start in range(0, len(radii), 96):
        batch = x_values[start:start + 96]
        a = np.zeros((len(batch), n_terms), dtype=complex)
        b = np.zeros_like(a)
        for row, x in enumerate(batch):
            an, bn = miepython.coefficients(m, x)
            a[row, :len(an)], b[row, :len(bn)] = an, bn
        # 非偏振平均等于 (|S1+S2|² + |S1−S2|²)/4，两组分别投影到 π±τ。
        sum_coeff, diff_coeff = np.ascontiguousarray(a + b), np.ascontiguousarray(a - b)
        power = ((sum_coeff.real @ plus)**2 + (sum_coeff.imag @ plus)**2
                 + (diff_coeff.real @ minus)**2 + (diff_coeff.imag @ minus)**2) / 4
        if kernel is not None:
            padded = np.pad(power, ((0, 0), (extent, extent)), mode="edge")
            blurred = fftconvolve(padded, kernel[None, :], mode="valid", axes=-1)
            power = np.array([np.interp(theta, grid, profile) for profile in blurred])
        profiles[start:start + len(batch)] = power
    return profiles / profiles.max(axis=-1, keepdims=True) if normalize else profiles


def _draw(output, radii, rss, noisy_rss, estimates, snrs, grid_best, coarse_best, refined_radius):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10.3, 7.3), layout="constrained")
    FigureCanvasAgg(figure)
    overview, closeup, noisy, distributions = figure.subplots(2, 2).ravel()
    colors = ("#2e62a0", "#b94f2d")
    for axis in (overview, closeup):
        for index in (1, 0):
            axis.plot(radii, rss[index], color=colors[index], lw=(1.6, .7)[index], label=MODELS[index])
            axis.scatter(grid_best[index], rss[index].min(), color=colors[index], s=24, zorder=3)
        axis.axvline(TRUE_RADIUS_UM, color="#666666", lw=1, ls="--", label="True radius")
        axis.set(xlabel="Candidate radius (µm)", ylabel="Residual sum of squares")
    overview.set(title="(a) Noiseless, full radius search", xlim=(radii[0], radii[-1]))
    overview.legend(loc="upper right", frameon=False, fontsize=8)
    closeup.set(title="(b) Narrow minima around the true radius", xlim=(136.25, 137.35), ylim=(-.002, .075))
    coarse_index = np.searchsorted(radii, coarse_best[1])
    closeup.scatter(coarse_best[1], rss[1, coarse_index], facecolors="white", edgecolors=colors[1], s=38, zorder=4)
    closeup.annotate(f"{coarse_best[1]:.2f} µm (0.05 µm grid)", (coarse_best[1], rss[1, coarse_index]),
                     xytext=(-14, 23), textcoords="offset points", color=colors[1], ha="right", fontsize=8,
                     arrowprops={"arrowstyle": "-", "color": colors[1]}, bbox={"fc": "white", "ec": "none", "alpha": .9})
    closeup.annotate(f"{refined_radius:.3f} µm (refined)", (grid_best[1], rss[1].min()), xytext=(15, 16),
                     textcoords="offset points", color=colors[1], fontsize=8,
                     arrowprops={"arrowstyle": "-", "color": colors[1]}, bbox={"fc": "white", "ec": "none", "alpha": .9})

    for index in (1, 0):
        profile = noisy_rss[index]
        noisy.plot(radii, profile, color=colors[index], lw=(1.6, .65)[index], label=MODELS[index])
        noisy.scatter(radii[profile.argmin()], profile.min(), color=colors[index], s=24, zorder=3)
    noisy.axvline(TRUE_RADIUS_UM, color="#666666", lw=1, ls="--")
    noisy.set(title=f"(c) First paired noise draw, SNR {snrs[0]}", xlim=(127., 143.),
              ylim=(0., .17),
              xlabel="Candidate radius (µm)", ylabel="Residual sum of squares")
    centers = np.arange(1, len(snrs) + 1)
    for model_index, (color, offset) in enumerate(zip(colors, (-.17, .17))):
        errors = estimates[:, :, model_index] - TRUE_RADIUS_UM
        distributions.boxplot(list(errors), positions=centers + offset, widths=.27, patch_artist=True,
                              manage_ticks=False, boxprops={"facecolor": color, "alpha": .25, "edgecolor": color},
                              medianprops={"color": color, "linewidth": 1.9},
                              flierprops={"marker": ".", "markeredgecolor": color, "markersize": 3})
    distributions.axhline(0., color="#666666", lw=1, ls="--")
    distributions.set(title=f"(d) Radius errors across {estimates.shape[1]} paired draws per SNR",
                      xticks=centers, xticklabels=snrs, xlabel="Signal-to-noise ratio", ylabel="Radius error (µm)")
    for axis in figure.axes:
        axis.grid(alpha=.2)
        axis.spines[["right", "top"]].set_visible(False)
    figure.suptitle("Full Mie synthetic observation · True radius 136.82 µm · Angular FWHM 1.00°", fontsize=13)
    figure.savefig(output / "template_residuals.png", dpi=220)


def run(input_file, output):
    import miepython
    from scipy.signal import find_peaks

    if output.exists():
        raise FileExistsError(output)
    data, input_digest = read_arrays(input_file, ("true_radii_um", "fwhm_deg", "theta_deg", "radius_grid_um", "snr",
                                                "observations", "paired_noise_seeds", "radius_estimates_um", "rss"))
    ti = np.flatnonzero(data["true_radii_um"] == TRUE_RADIUS_UM).item()
    wi = np.flatnonzero(data["fwhm_deg"] == FWHM_DEG).item()
    np.testing.assert_array_equal(data["theta_deg"], THETA_DEG)
    original_radii = data["radius_grid_um"]
    snrs = data["snr"]
    observation = data["observations"][ti, wi, 1]
    seeds = data["paired_noise_seeds"][ti, wi]
    old_debye_estimates = data["radius_estimates_um"][ti, wi, :, :, 1]
    old_debye_rss = data["rss"][ti, wi, 1]

    print("正在构建完整 Mie 和 Debye 主虹模板", flush=True)
    # 对所有半径加密。完整 Mie 的多个窄谷会被旧网格跳过。
    subdivision = 10
    radii = np.linspace(original_radii[0], original_radii[-1], subdivision * (len(original_radii) - 1) + 1)
    coarse = slice(None, None, subdivision)
    np.testing.assert_allclose(radii[coarse], original_radii, atol=1e-10, rtol=0.)
    mie = _mie_templates(radii)
    interpolate, _ = inverse.radius_template_interpolator(THETA_DEG, WAVELENGTH_NM, INDEX,
                                                            fwhm_values_deg=(FWHM_DEG,), knots_um=RADIUS_KNOTS,
                                                            step_deg=FIT_STEP)
    debye = interpolate(radii)[:, 0, :]
    weights = np.ones(len(observation))
    units = [inverse._unit_templates(templates, weights) for templates in (debye, mie)]
    clean_rss = np.array([inverse._chi2_from_unit(unit, observation, weights) for unit in units])
    np.testing.assert_allclose(clean_rss[0, coarse], old_debye_rss, rtol=1e-10, atol=1e-11)
    coarse_radii = radii[coarse][clean_rss[:, coarse].argmin(axis=-1)]
    clean_radii = radii[clean_rss.argmin(axis=-1)]

    # 参照完整扫描给出的最佳网格点细扫，避免把真值预先塞进候选集合。
    refine_radii = np.round(clean_radii[1] + np.arange(-50, 51) / 2000, 9)
    fine_templates = _mie_templates(refine_radii)
    fine_rss = inverse.profile_chi_square(fine_templates, observation, 1.)
    refined_radius = float(refine_radii[fine_rss.argmin()])
    angular_check_rss = inverse.profile_chi_square(_mie_templates(refine_radii, TRUTH_STEP / 2), observation, 1.)
    reference = inverse_mie.mie_profiles(refined_radius, TRUTH_STEP)[-1]
    max_reference_difference = float(np.max(abs(reference / reference.max() - fine_templates[fine_rss.argmin()])))
    if max_reference_difference > 1e-10:
        raise RuntimeError("矩阵分波求和与 miepython.S1_S2 的直接角谱不一致")

    print("已核对无噪声曲线，正在使用归档中的配对噪声", flush=True)
    noise = np.array([[np.random.default_rng(seed).normal(0., 1 / snr, len(observation)) for seed in group]
                      for snr, group in zip(snrs, seeds)])
    noisy = observation + noise
    noisy_rss = np.stack([inverse._chi2_from_unit(unit, noisy, weights) for unit in units], axis=-2)
    estimates = radii[noisy_rss.argmin(axis=-1)]
    coarse_estimates = radii[coarse][noisy_rss[..., coarse].argmin(axis=-1)]
    np.testing.assert_allclose(coarse_estimates[:, :, 0], old_debye_estimates, rtol=0., atol=1e-10)
    errors = estimates - TRUE_RADIUS_UM
    rows = []
    for snr, group in zip(snrs, errors):
        for name, error in zip(MODELS, group.T):
            rows.append({"snr": int(snr), "template": name, "samples": len(error),
                         "mean_bias_um": float(error.mean()), "rmse_um": float(np.sqrt(np.mean(error**2))),
                         "standard_deviation_um": float(error.std(ddof=1)),
                         "p95_absolute_error_um": float(np.quantile(abs(error), .95))})

    output.mkdir(parents=True, exist_ok=False)
    _draw(output, radii, clean_rss, noisy_rss[0, 0], estimates, snrs, clean_radii, coarse_radii, refined_radius)
    write_csv(output / "radius_residuals.csv", [
        {"candidate_radius_um": radius, "debye_noiseless_rss": deb, "mie_noiseless_rss": mie_cost,
         "debye_first_noisy_rss": noisy_deb, "mie_first_noisy_rss": noisy_mie}
        for radius, deb, mie_cost, noisy_deb, noisy_mie in zip(radii, *clean_rss, *noisy_rss[0, 0])
    ])
    write_csv(output / "noise_comparison.csv", rows)
    np.savez_compressed(output / "paired_fits.npz", candidate_radius_um=radii, theta_deg=THETA_DEG,
                        observation=observation, seed=seeds, snr=snrs, noisy_observations=noisy,
                        rss=clean_rss, first_noisy_rss=noisy_rss[:, 0], estimates_um=estimates,
                        coarse_estimates_um=coarse_estimates,
                        refined_radii_um=refine_radii, refined_rss=fine_rss, refined_finer_angular_rss=angular_check_rss)
    publish(output, "templates", {
        "source_revision": source_revision(), "source_files_sha256": source_hashes(
            __file__, inverse.__file__, inverse_mie.__file__, inverse_radius.__file__, wave.__file__, angular_scan.__file__),
        "input_sha256": input_digest, "miepython": miepython.__version__,
        "true_radius_um": TRUE_RADIUS_UM, "angular_fwhm_deg": FWHM_DEG, "models_in_array_order": list(MODELS),
        "radius_step_um": float((radii[-1] - radii[0]) / (len(radii) - 1)),
        "previous_grid_step_um": float((original_radii[-1] - original_radii[0]) / (len(original_radii) - 1)),
        "noiseless_previous_grid_radius_um": coarse_radii.tolist(),
        "noiseless_grid_radius_um": clean_radii.tolist(), "noiseless_grid_rss": clean_rss.min(axis=-1).tolist(),
        "interior_grid_local_minima_count": [len(find_peaks(-profile)[0]) for profile in clean_rss],
        "refined_mie_radius_um": refined_radius, "refined_mie_rss": float(fine_rss.min()),
        "refined_mie_finer_angular_radius_um": float(refine_radii[angular_check_rss.argmin()]),
        "max_template_change_against_direct_s1_s2": max_reference_difference,
        "noisy_comparison": rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.out)


if __name__ == "__main__":
    main()

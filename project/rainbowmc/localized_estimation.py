"""Bilingual analysis plots rendered from the original fitted and simulated arrays."""

from collections import defaultdict

import numpy as np

from .inverse import NOMINAL_95_DELTA_CHI2
from .localized_physics import rows


def _inverse(figure, files, tr):
    panels = figure.subplots(2, 2)
    with np.load(files[0], allow_pickle=False) as data:
        i = min(1, len(data["true_radii_um"]) - 1)
        for col, (wi, ni) in enumerate(((0, 0), (-1, -1))):
            angle, clean = data["theta_deg"], data["truth_detector_signal"][i, wi]
            observed = data["observations"][i, wi, ni, 0]
            width, snr = data["fwhm_deg"][wi], data["snr"][ni]
            obs, fit = panels[:, col]
            obs.plot(angle, clean, label=tr("无噪声合成信号", "Noiseless synthetic signal"))
            obs.scatter(angle, observed, s=5, alpha=.6, label=tr("首份观测", "First replicate"))
            obs.set(title=tr(f"半高全宽 {width:g}° · 信噪比 {snr:g}", f"FWHM {width:g}° · SNR {snr:g}"),
                    xlabel=tr("散射角 θ (°)", "Scattering angle θ (°)"), ylabel=tr("探测器信号", "Detector signal"))
            cost = data["profile_chi_square"][i, wi, ni, 0]
            fit.plot(data["radius_profile_um"], cost - cost.min())
            fit.axvline(data["true_radii_um"][i], linestyle="--", color="#ad552e", label=tr("半径真值", "True radius"))
            fit.axhline(NOMINAL_95_DELTA_CHI2, linestyle=":", color="#657481", label=tr("名义 95% 阈值", "Nominal 95% threshold"))
            fit.set(xlabel=tr("半径 (µm)", "Radius (µm)"), ylabel=tr("剖面 Δχ²", "Profile Δχ²"), yscale="symlog", ylim=(0., None))
    for axis in panels.ravel():
        axis.grid(alpha=.2)
    panels[0, 0].legend(frameon=False, fontsize=8)
    panels[1, 0].legend(frameon=False, fontsize=8)


def _coverage(figure, files, tr):
    found = defaultdict(list)
    for row in rows(files[0]):
        key = float(row["radius_truth_um"]), float(row["fwhm_deg"]), float(row["snr"])
        found[key].append(row["covered"].lower() == "true")
    radii = sorted({k[0] for k in found})
    widths = sorted({k[1] for k in found})
    snrs = sorted({k[2] for k in found}, reverse=True)
    axes = figure.subplots(1, len(radii), squeeze=False)[0]
    for axis, radius in zip(axes, radii):
        cover = np.array([[np.mean(found[radius, width, snr]) for snr in snrs] for width in widths])
        image = axis.imshow(cover, vmin=.75, vmax=1, cmap="viridis")
        for (i, j), value in np.ndenumerate(cover):
            axis.text(j, i, f"{value:.1%}", ha="center", va="center", color="black" if value > .86 else "white")
        axis.set(title=tr(f"半径真值 {radius:g} µm", f"True radius {radius:g} µm"), xlabel=tr("信噪比", "SNR"),
                 xticks=range(len(snrs)), xticklabels=[f"{v:g}" for v in snrs], yticks=range(len(widths)),
                 yticklabels=[f"{v:g}" for v in widths])
    axes[0].set_ylabel(tr("角响应半高全宽 (°)", "Angular FWHM (°)"))
    figure.colorbar(image, ax=axes, label=tr("名义 95% 区间覆盖率", "Nominal 95% interval coverage"))


def _radius_scan(figure, files, tr, compare=False):
    observation, residual, likelihood = figure.subplots(3, 1)
    with np.load(files[0], allow_pickle=False) as data:
        x = data["theta_deg"]
        signal = data["signal"] if compare else data["observed_signal"]
        observation.scatter(x, signal, s=7, color="#7b8a99", label=tr("合成观测", "Synthetic scan"))
        fitted, errors, profiles, radii, names = (
            (data["fitted"], data["residuals"], data["chi_square"], data["radius_um"], data["models"])
            if compare else (data["fitted_signal"][None], data["residual"][None], data["profile_chi_square"][None],
                             data["radius_profile_um"], [tr("模板拟合", "Template fit")]))
        for name, estimate, difference, chi in zip(names, fitted, errors, profiles):
            observation.plot(x, estimate, label=name)
            residual.plot(x, difference if compare else difference / data["sigma"], label=name)
            likelihood.plot(radii, chi - chi.min(), label=name)
    observation.set(ylabel=tr("扫描信号", "Scan signal"))
    residual.set(xlabel=tr("散射角 θ (°)", "Scattering angle θ (°)"),
                 ylabel=tr("拟合残差", "Fit residual") if compare else tr("残差 / 噪声标准差", "Residual / noise standard deviation"))
    likelihood.set(xlabel=tr("候选半径 (µm)", "Candidate radius (µm)"), ylabel="Δχ²")
    for axis in (observation, residual, likelihood):
        axis.legend(frameon=False, fontsize=8)
        axis.grid(alpha=.18)


def _joint(figure, files, tr):
    from .experiments.inverse_joint import JOINT_LEVELS, NOISE, TRUE_RADIUS_UM, TRUE_WAVELENGTH_NM, _physical

    axes = figure.subplots(2, 2)
    with np.load(files[0], allow_pickle=False) as data:
        for i, group in enumerate(("fixed_m", "iapws")):
            for j, (level, sigma) in enumerate(NOISE.items()):
                q, w, chi = data[f"{group}_{level}_likelihood_points"].T
                radius, wavelength = _physical(q, w)
                delta = chi - chi.min()
                mask = np.ones(len(delta), dtype=bool) if i == 0 else delta <= 25
                axis = axes[i, j]
                axis.scatter(wavelength[mask], radius[mask], s=8, color="#8995a2", alpha=.45)
                for threshold, tone in zip(reversed(JOINT_LEVELS[:2]), ("#b86238", "#183e64")):
                    selection = mask & (delta <= threshold)
                    axis.scatter(wavelength[selection], radius[selection], s=12, color=tone, label=f"Δχ² ≤ {threshold:.2f}")
                axis.scatter(TRUE_WAVELENGTH_NM, TRUE_RADIUS_UM, marker="x", color="black", label=tr("合成真值", "Synthetic truth"))
                title = tr("固定折射率", "Fixed index") if i == 0 else tr("IAPWS · 局部视图", "IAPWS · local view")
                axis.set(title=f"{title} · {tr('噪声', 'noise')} {sigma:g}", xlabel=tr("波长 (nm)", "Wavelength (nm)"),
                         ylabel=tr("半径 (µm)", "Radius (µm)"))
                axis.grid(alpha=.18)
    axes[0, 0].legend(frameon=False, fontsize=8)


def _mismatch(figure, files, tr):
    profile, detail, minima, angular = figure.subplots(2, 2).ravel()
    with np.load(files[0], allow_pickle=False) as data:
        radii = data["radius_grid_um"]
        residuals = data["rss"][-1, -1]
        radius = data["true_radii_um"][-1]
        for axis in (profile, detail):
            for signal, label in zip(residuals, (tr("Debye 观测", "Debye observation"), tr("完整 Mie 观测", "Full Mie observation"))):
                line, = axis.plot(radii, signal, label=label)
                best = int(signal.argmin())
                axis.scatter(radii[best], signal[best], s=22, color=line.get_color())
            axis.axvline(radius, color="#657481", linestyle="--", label=tr("半径真值", "True radius"))
            axis.set(xlabel=tr("候选半径 (µm)", "Candidate radius (µm)"), ylabel=tr("残差平方和", "Residual sum of squares"))
        signal = data["observations"][-1, -1, 1]
        for r, prediction in zip((radius, radii[residuals[1].argmin()]), data["wide_mie_fitted_at_true_and_grid_best"]):
            angular.plot(data["theta_deg"], (signal - prediction) * 100,
                         label=tr(f"在 {r:.2f} µm 的 Debye 拟合", f"Debye fit at {r:.2f} µm"))
    records = rows(files[1])
    minima.plot([float(row["mie_signal_fraction"]) for row in records], [float(row["refined_radius_um"]) for row in records])
    profile.set(title=tr("全半径范围搜索", "Full radius search"), xlim=(65., 160.))
    detail.set(title=tr("最小值附近", "Near the minimum"), xlim=(127., 142.), ylim=(-.006, .132))
    minima.set(xlabel=tr("Mie 信号比例", "Mie signal fraction"), ylabel=tr("加密后最优半径 (µm)", "Refined best radius (µm)"),
               title=tr("最优半径随信号组成的变化", "Best radius across the signal blend"))
    angular.axhline(0, color="#657481", linewidth=1)
    angular.set(title=tr("完整 Mie 信号的角度残差", "Angular residual for the full Mie signal"),
                xlabel=tr("散射角 (°)", "Scattering angle (°)"), ylabel=tr("观测减拟合（峰值百分比）", "Observed − fitted (% of peak)"))
    profile.legend(frameon=False, fontsize=8)
    angular.legend(frameon=False, fontsize=8)
    for axis in (profile, detail, minima, angular):
        axis.grid(alpha=.18)


def _templates(figure, files, tr):
    panels = figure.subplots(2, 2)
    with np.load(files[0], allow_pickle=False) as data:
        radii, rss = data["candidate_radius_um"], data["rss"]
        names = (tr("Debye 主虹", "Debye primary"), tr("完整 Mie", "Full Mie"))
        for i, name in enumerate(names):
            panels[0, 0].plot(radii, rss[i], label=name)
            panels[1, 0].plot(radii, data["first_noisy_rss"][0, i], label=name)
        panels[0, 1].plot(data["refined_radii_um"], data["refined_rss"], label=names[1])
        estimates = data["estimates_um"][0]
        panels[1, 1].boxplot(estimates, tick_labels=names)
        panels[1, 1].set(ylabel=tr("估计半径 (µm)", "Estimated radius (µm)"),
                         title=tr(f"配对噪声 · 信噪比 {data['snr'][0]:g}", f"Paired noise · SNR {data['snr'][0]:g}"))
    for axis in panels.ravel()[:3]:
        axis.set(xlabel=tr("候选半径 (µm)", "Candidate radius (µm)"), ylabel=tr("残差平方和", "Residual sum of squares"))
        axis.legend(frameon=False, fontsize=8)
    panels[0, 0].set_title(tr("无噪声 · 全域搜索", "Noiseless · full search"))
    panels[0, 1].set_title(tr("完整 Mie · 局部加密", "Full Mie · local refinement"))
    panels[1, 0].set_title(tr("首份带噪观测", "First noisy observation"))


def _linewidth(figure, files, tr):
    overview, detail, sensitivity, errors = figure.subplots(2, 2).ravel()
    with np.load(files[0], allow_pickle=False) as data:
        for i, width in enumerate(data["linewidths_nm"]):
            overview.plot(data["radius_um"], data["noiseless_rss"][i, 1], label=f"{width:g} nm")
            detail.plot(data["local_radius_um"], data["refined_local_mie_rss"][i], label=f"{width:g} nm")
    for axis, title in ((overview, tr("完整 Mie · 全半径搜索", "Full Mie · complete radius search")),
                        (detail, tr("完整 Mie · 光谱积分加密", "Full Mie · refined spectral integration"))):
        axis.axvline(136.82, linestyle="--", color="#657481")
        axis.set(title=title, xlabel=tr("候选半径 (µm)", "Candidate radius (µm)"),
                 ylabel=tr("残差平方和", "Residual sum of squares"))
    detail.set_yscale("symlog", linthresh=1e-5)
    records = rows(files[1])
    metrics = rows(files[2])
    for key, label in (("minus_8nm_rms", "−0.008 µm"), ("plus_8nm_rms", "+0.008 µm")):
        sensitivity.plot([float(row["laser_fwhm_nm"]) for row in metrics], [100 * float(row[key]) for row in metrics], "o-", label=label)
    for snr in sorted({float(row["snr"]) for row in records}, reverse=True):
        values = sorted((float(row["laser_fwhm_nm"]), float(row["debye_rmse_um"]), float(row["mie_rmse_um"]))
                        for row in records if float(row["snr"]) == snr)
        x, debye, mie = np.array(values).T
        errors.plot(x, debye, "o--", label=f"Debye · {snr:g}")
        errors.plot(x, mie, "s-", label=f"Mie · {snr:g}")
    sensitivity.set(title=tr("微小半径变化的信号响应", "Signal response to a small radius shift"),
                    ylabel=tr("形状变化 RMS（峰值百分比）", "RMS shape change (% of peak)"))
    errors.set(title=tr("配对噪声下的半径误差", "Radius error with paired noise"),
               ylabel=tr("半径 RMSE (µm)", "Radius RMSE (µm)"))
    for axis in (sensitivity, errors):
        axis.set_xlabel(tr("激光线宽 (nm)", "Laser linewidth (nm)"))
    for axis in (overview, sensitivity, errors):
        axis.legend(frameon=False, fontsize=8, ncols=2)
    for axis in (overview, detail, sensitivity, errors):
        axis.grid(alpha=.18)


def _transition(figure, files, tr):
    from .experiments.laser_linewidth_transition import PROMINENCES, TRUE_RADIUS_UM, _secondary_valleys

    heatmap, valleys, contrast, errors = figure.subplots(2, 2).ravel()
    with np.load(files[0], allow_pickle=False) as data:
        widths = data["linewidth_nm"] if "linewidth_nm" in data else data["linewidth_local_nm"]
        curves, radii = data["mie_local_rss"], data["local_radius_um"]
    image = heatmap.pcolormesh(widths, radii, np.log10(np.maximum(curves, 1e-7)).T, vmin=-7, vmax=-.9,
                              cmap="viridis", shading="auto")
    heatmap.axhline(TRUE_RADIUS_UM, color="white", linestyle="--", linewidth=1)
    heatmap.set(title=tr("半径真值附近的完整 Mie 残差", "Full Mie residual near the true radius"),
                ylabel=tr("候选半径 (µm)", "Candidate radius (µm)"))
    figure.colorbar(image, ax=heatmap, label=tr("残差平方和的对数", r"$\log_{10}$ RSS"))
    valleys.plot(widths, [max(_secondary_valleys(curve)[0], 1e-9) for curve in curves])
    for threshold in PROMINENCES:
        valleys.axhline(threshold, linestyle="--", color="#657481", linewidth=.7)
    valleys.set(title=tr("最显著的次级残差谷", "Largest secondary residual valley"),
                ylabel=tr("残差谷显著度", "RSS prominence"), yscale="log", ylim=(1e-8, .24))
    records = rows(files[1])
    colors = ("#2d6298", "#a14f37", "#776288")
    for snr, color in zip(sorted({float(row["snr"]) for row in records}, reverse=True), colors):
        values = sorted((float(row["linewidth_nm"]), float(row["debye_rmse_um"]), float(row["mie_rmse_um"]),
                         float(row["paired_ci_low_um"]), float(row["paired_ci_high_um"]))
                        for row in records if float(row["snr"]) == snr)
        x, deb, mie, low, high = np.array(values).T
        contrast.fill_between(x, low, high, alpha=.13, color=color)
        contrast.plot(x, mie - deb, color=color, label=tr(f"信噪比 {snr:g}", f"SNR {snr:g}"))
        errors.plot(x, deb, color=color, linestyle="--")
        errors.plot(x, mie, color=color)
    errors.plot([], [], "k--", label=tr("Debye 主虹", "Debye primary"))
    errors.plot([], [], "k-", label=tr("完整 Mie", "Full Mie"))
    contrast.axhline(0., color="#657481", linestyle="--", linewidth=.7)
    contrast.set(title=tr("配对 RMSE 差异与 95% 区间", "Paired RMSE difference and 95% intervals"),
                 ylabel=tr("Mie − Debye 的半径 RMSE (µm)", "Mie − Debye radius RMSE (µm)"))
    errors.set(title=tr("绝对半径误差", "Absolute radius error"), ylabel=tr("半径 RMSE (µm)", "Radius RMSE (µm)"))
    for axis in (contrast, errors):
        axis.legend(frameon=False, fontsize=8)
    for axis in (heatmap, valleys, contrast, errors):
        axis.set(xlabel=tr("激光线宽 (nm)", "Laser linewidth (nm)"), xlim=(widths[0], widths[-1]))


def _calibration(figure, files, tr):
    records = rows(files[0])
    snr = max(float(row["snr"]) for row in records)
    models = tuple(dict.fromkeys(row["model"] for row in records))
    axes = figure.subplots(2, 2).ravel()
    factors = (("theta", tr("角度零点偏差 (°)", "Angle zero offset (°)")),
               ("fwhm", tr("角响应半高全宽偏差 (°)", "Angular FWHM offset (°)")),
               ("wavelength", tr("中心波长偏差 (nm)", "Center wavelength offset (nm)")))
    for axis, (key, label) in zip(axes[:3], factors):
        if not any(row["factor"] == key for row in records):
            axis.set_visible(False)
            continue
        for model in models:
            values = sorted((float(row["offset"]), float(row["mean_bias_um"])) for row in records
                            if row["model"] == model and float(row["snr"]) == snr and row["factor"] in (key, "baseline"))
            axis.plot(*zip(*values), "o-", label=model)
        axis.axhline(0, color="#657481", linestyle="--", linewidth=1)
        axis.set(xlabel=label, ylabel=tr("平均半径偏差 (µm)", "Mean radius bias (µm)"))
        axis.legend(frameon=False, fontsize=8)
    with np.load(files[1], allow_pickle=False) as data:
        factors_in_data = data["factors"]
        first_factor = factors_in_data[1]
        candidates = np.flatnonzero(factors_in_data == first_factor)
        offsets = data["offsets"]
        last = candidates[np.argmax(offsets[candidates])]
        for i, model in enumerate(data["models"]):
            axes[3].plot(data["theta_deg"], data["residuals_noiseless"][0, i], "--", label=f"{model} · {tr('参考', 'reference')}")
            unit = " nm" if first_factor == "wavelength" else "°"
            axes[3].plot(data["theta_deg"], data["residuals_noiseless"][last, i], label=f"{model} · {offsets[last]:+g}{unit}")
    axes[3].set(xlabel=tr("散射角 θ (°)", "Scattering angle θ (°)"), ylabel=tr("无噪声残差", "Noiseless residual"))
    axes[3].legend(frameon=False, fontsize=8)
    figure.suptitle(tr(f"虚拟标定偏差 · 配对合成扫描 · 信噪比 {snr:g}", f"Virtual calibration offsets · paired synthetic scans · SNR {snr:g}"))


PLOTS = {
    "inverse": _inverse, "coverage": _coverage, "joint": _joint,
    "mismatch": _mismatch, "templates": _templates, "linewidth": _linewidth,
    "transition": _transition,
    "radius-scan": _radius_scan,
    "scan-compare": lambda fig, paths, tr: _radius_scan(fig, paths, tr, True),
    "calibration": _calibration,
}

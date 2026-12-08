"""Language-independent data and bilingual labels for physics result figures."""

import csv
import json
from statistics import median

import numpy as np


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _sphere(figure, files, tr, order):
    from matplotlib.patches import Circle

    from .references.sphere import stationary
    from .scene_data import SceneData

    scene = SceneData.open(files[0].parent)
    field = scene.fields(0)
    ray = scene.ray_events(0, order)
    events = ray["events"]
    points = np.array([event["point"] for event in events])
    incident = np.asarray(scene.summary["incidence_frame"]["k"])
    exit_ray = np.asarray(events[-1]["transmitted"]["direction"])
    transverse = points[0] - (points[0] @ incident) * incident
    basis = np.stack((transverse / np.linalg.norm(transverse), incident), axis=1)
    points_2d = points @ basis
    path, spectrum = figure.subplots(1, 2, gridspec_kw={"width_ratios": (.88, 1.36)})
    path.add_patch(Circle((0, 0), 1, facecolor="#eff5fb", edgecolor="#56809e"))
    path.plot(*points_2d.T, "o-", color="#bf561d")
    for start, end, color in (((points[0] - .58 * incident) @ basis, points_2d[0], "#147d72"),
                              (points_2d[-1], (points[-1] + .66 * exit_ray) @ basis, "#285ea6")):
        path.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2})
    for n, point in enumerate(points_2d[1:-1], 1):
        path.annotate(str(n), xy=point, xytext=1.23 * point, ha="center", va="center", color="#bf561d",
                      arrowprops={"arrowstyle": "-", "color": "#bf561d", "lw": .9})
    path.set(xlim=(-1.58, 1.58), ylim=(-1.64, 1.3), aspect="equal",
             title=tr(f"光线 {ray['ray_id']} · 入射平面", f"Ray {ray['ray_id']} · plane of incidence"))
    path.set_axis_off()
    edges = field["rho_edges_deg"]
    power = field["radial_power_sp"][order + 1].sum(axis=-1)
    angle = stationary(scene.summary["refractive_index"], order)
    spectrum.stairs(100 * power / np.diff(edges), edges, label=tr("追迹功率（S + P）", "Traced power (S + P)"))
    spectrum.axvline(angle, linestyle="--", color="#657080", label=tr(f"焦散 {angle:.2f}°", f"Caustic {angle:.2f}°"))
    spectrum.set(xlim=(24, 76), xlabel=tr("虹角 ρ (°)", "Rainbow angle ρ (°)"),
                 ylabel=tr("入射功率 (%/度)", "Incident power (% per degree)"),
                 title=tr("远场径向角谱", "Far-field radial spectrum"))
    spectrum.legend(frameon=False)
    spectrum.grid(alpha=.2)
    title = tr("主虹", "Primary rainbow") if order == 1 else tr("副虹", "Secondary rainbow")
    figure.suptitle(f"{title} · p{order}")


def _solar(figure, files, tr):
    with np.load(files[0], allow_pickle=False) as power, np.load(files[1], allow_pickle=False) as colors:
        edges = power["rho_edges_deg"]
        names, orders = power["paths"].tolist(), colors["orders"].tolist()
        density = power["radial_power_sp"].sum(axis=-1) / np.diff(edges)
        rgb = colors["srgb_by_order"]
    panels, strips = figure.subplots(2, 2, sharex="col", gridspec_kw={"height_ratios": (1, .12)})
    for p, ax, strip in zip((1, 2), panels, strips):
        values = density[:, names.index(f"p{p}")]
        for row, label in zip(values, (tr("平坦谱", "Flat"), tr("太阳谱", "Solar"))):
            ax.stairs(row, edges, label=label)
        ax.set(title=tr(f"第 {p} 阶虹", f"Order {p}"),
               ylabel=tr("每度入射功率比例", "Incident power fraction per degree"))
        ax.legend(frameon=False)
        ax.grid(alpha=.18)
        strip.imshow(rgb[:, orders.index(p)], aspect="auto", extent=(edges[0], edges[-1], 0, 2),
                     origin="upper", interpolation="nearest")
        centers = (edges[:-1] + edges[1:]) / 2
        peaks = centers[np.argmax(values, axis=-1)]
        margin = 4 if p == 1 else 6
        strip.set(xlim=(max(0., peaks.min() - margin), min(180., peaks.max() + margin)), yticks=[],
                  xlabel=tr("虹角（从反入射轴量起）(°)", "Rainbow angle from backward axis (°)"))
    figure.suptitle(tr("平坦谱与 G173-03 直射太阳谱 · 共同入射功率及曝光", "Flat vs G173-03 direct · common incident power and RGB exposure"))


def _single_drop(figure, files, tr):
    from .scene_data import SceneData
    from .viewer import draw

    scene = SceneData.open(files[0].parent)
    draw(figure, scene, wave=0, order=1, step=2, combined=True, aperture=(42., 0., 2.),
         language=tr("zh", "en"))


def _sampling(figure, files, tr):
    data = rows(files[0])
    panels = figure.subplots(1, 2)
    cases = (("radial_l1", "p2", "mean_normalized_l1", tr("副虹径向角谱", "Secondary radial spectrum"),
              tr("平均归一化 L1 误差", "Mean normalized L1 error")),
             ("cone_power", "p1", "rmse", tr("偏轴接收锥中的主虹", "Primary rainbow in offset cone"),
              tr("绝对功率 RMSE", "Absolute power RMSE")))
    for axis, (metric, order, field, title, ylabel) in zip(panels, cases):
        for method in dict.fromkeys(row["method"] for row in data):
            values = sorted((int(row["rays"]), float(row[field])) for row in data if row["channel"] == "total"
                            and row["method"] == method and row["metric"] == metric and row["observable"] == order)
            if values:
                x, y = np.array(values).T
                axis.loglog(x, np.where(y > 0, y, np.nan), "o-", label=method)
        axis.set(title=title, xlabel=tr("入射圆盘采样点数", "Incident disk positions"), ylabel=ylabel)
        axis.grid(which="both", alpha=.22)
    panels[0].legend(frameon=False, fontsize=8)


def _hpc(figure, files, tr):
    data = [row for row in rows(files[0]) if row["precision"] == "64" and row["max_order"] == "13"]
    duration, error = figure.subplots(1, 2)
    for backend in dict.fromkeys(row["backend"] for row in data):
        sample = sorted((int(row["rays"]), 1000 * float(row["total_s"]), 100 * float(row["p2_radial_total_l1"]))
                        for row in data if row["backend"] == backend and row["p2_radial_total_l1"])
        if sample:
            x, times, errors = np.array(sample).T
            duration.loglog(x, times, "o-", label=backend)
            error.semilogx(x, errors, "o-", label=backend)
    for axis, ylabel in ((duration, tr("端到端耗时 (ms)", "End-to-end time (ms)")),
                          (error, tr("副虹径向 L1 误差 (%)", "Secondary radial L1 error (%)"))):
        axis.set(xlabel=tr("光线数", "Ray count"), ylabel=ylabel)
        axis.grid(which="both", alpha=.22)
    duration.legend(frameon=False, fontsize=8)
    figure.suptitle(tr("CPU / CUDA 对比 · FP64，最高 13 阶", "CPU / CUDA benchmark · FP64, up to order 13"))


def _paper_benchmark(figure, files, tr):
    hp = {row["backend"]: 1000 * float(row["total_s"]) for row in rows(files[0])
          if (row["rays"], row["max_order"], row["precision"]) == ("65536", "13", "64")}
    queries = rows(files[1])
    left, right = figure.subplots(1, 2)
    groups = ((left, [hp[name] for name in ("numpy_3d", "numba_multi", "cuda")],
               (tr("三维 NumPy", "3D NumPy"), tr("六线程 Numba", "Six-thread Numba"), "CUDA"),
               tr("光线追迹端到端耗时", "End-to-end ray tracing")),
              (right, [1000 * median(float(row["seconds"]) for row in queries if row["method"] == name)
                       for name in ("direct", "full_table", "mlp_monotone")],
               (tr("直接积分", "Direct quadrature"), tr("65 节点查表", "65-node lookup"), tr("单调 CDF MLP", "Monotone CDF MLP")),
               tr("球滴径向角谱查询", "Radial spectrum queries")))
    for axis, values, labels, title in groups:
        axis.scatter(values, range(len(values)))
        axis.set(xscale="log", xlim=(min(values) * .65, max(values) * 1.8), title=title,
                 xlabel=tr("中位耗时 (ms)", "Median time (ms)"), yticks=range(len(values)), yticklabels=labels)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=.22)


def _scene(figure, files, tr, color):
    from matplotlib.colors import LogNorm

    with np.load(files[0], allow_pickle=False) as data:
        pixels = (np.concatenate((data["srgb_by_order"], data["srgb_combined"][:, None]), axis=1)
                  if color else data["integrated_power_w"])
    panels = figure.subplots(pixels.shape[0], pixels.shape[1], squeeze=False)
    titles = (tr("主虹", "Primary"), tr("副虹", "Secondary"), tr("叠加", "Combined"))
    peak = float(pixels.max())
    for view, axes in enumerate(panels):
        for j, axis in enumerate(axes):
            datum = pixels[view, j]
            image = axis.imshow(datum if color else np.ma.masked_less_equal(datum, 0), origin="upper",
                                interpolation="nearest", cmap=None if color else "magma",
                                norm=None if color or peak <= 0 else LogNorm(vmin=peak * 1e-4, vmax=peak))
            axis.set(xticks=[], yticks=[])
            if view == 0:
                axis.set_title(titles[j])
        axes[0].set_ylabel(tr("观察者 A", "Observer A") if view == 0 else tr("观察者 B（移动后）", "Observer B (moved)"))
    if not color:
        figure.colorbar(image, ax=panels, label=tr("每像素功率 (W)", "Power per pixel (W)"), extend="min")
    else:
        figure.suptitle(tr("有限滴群的彩虹 · 共同曝光", "Rainbows from finite droplet layers · shared exposure"))


def _wave(figure, files, tr):
    with np.load(files[0], allow_pickle=False) as data:
        prefixes = [key.removesuffix("_theta_deg") for key in data.files if key.endswith("_theta_deg")]
        panels = figure.subplots(len(prefixes), 2, squeeze=False)
        for prefix, axes in zip(prefixes, panels):
            theta = data[prefix + "_theta_deg"]
            for i, axis in enumerate(axes):
                for name, label in (("geometric", tr("几何光学", "Geometric optics")), ("debye", tr("Debye 主虹", "Debye primary")), ("airy", tr("Airy 近似", "Airy approximation"))):
                    axis.plot(theta, data[f"{prefix}_{name}_m2_sr"][:, i], label=label, linewidth=1.2)
                axis.set(title=f"{prefix[1:]} µm · {'SP'[i]}", xlabel=tr("散射角 θ (°)", "Scattering angle θ (°)"),
                         ylabel=tr("微分截面 (m²/sr)", "Differential cross section (m²/sr)"))
    panels[0, 0].legend(frameon=False, fontsize=8)


def _mixture(figure, files, tr, color):
    bins = (tr("单一粒径", "Monodisperse"), tr("对数正态粒径", "Lognormal size distribution"))
    families = (tr("雾滴", "Fog-size droplets"), tr("雨滴", "Rain-size droplets"))
    x_label = tr("虹角 (°)", "Rainbow angle (°)")
    with np.load(files[0], allow_pickle=False) as data:
        edges = data["rho_edges_deg"]
        if color:
            panels = figure.subplots(4, 1, sharex=True)
            for i, (axis, rgb) in enumerate(zip(panels, data["srgb"])):
                axis.imshow(rgb[None], origin="upper", extent=(edges[0], edges[-1], 0., 1.), interpolation="nearest", aspect="auto")
                axis.set(yticks=[], ylabel=f"{families[i // 2]}\n{bins[i % 2]}")
            panels[-1].set_xlabel(x_label)
            return
        panels = figure.subplots(2, 2, sharex=True)
        wave = data["wavelength_nm"]
        wave_index = int(np.argmin(abs(wave - 550)))
        power = data["broadband_radiant_intensity_sp_w_per_sr"].sum(axis=-1)
        peak = float(power.max())
        centers = (edges[:-1] + edges[1:]) / 2
        for i, (wide, mono) in enumerate(panels):
            for j, label in enumerate(bins):
                slot = 2 * i + j
                wide.plot(centers, power[slot], label=label)
                cross = data["differential_cross_section_sp_m2_per_sr"][slot, wave_index].sum(axis=-1)
                mono.plot(centers, cross / cross.max(), label=label)
            probe = data["resolution_4_broadband_sp_w_per_sr"][2 * i + 1].sum(axis=-1)
            probe_edges = data["resolution_4_rho_edges_deg"]
            wide.stairs(probe, probe_edges, baseline=None, linestyle="--", color="#555555",
                        label=tr("对数正态 · 较粗角箱", "Lognormal · coarser bins"))
            prefix = ("fog_lognormal_gh", "rain_lognormal_gh")[i]
            refined_key = next((name for name in data.files if name.startswith(prefix) and name.endswith("_dcs_sp_m2_per_sr")), None)
            if refined_key:
                array = data[refined_key]
                nodes = wave if len(array) == len(wave) else data["check_wavelength_nm"]
                refined = array[np.argmin(abs(nodes - wave[wave_index]))].sum(axis=-1)
                if refined.max() > 0.:
                    mono.plot(centers, refined / refined.max(), linestyle="--", color="#555555",
                              label=tr("粒径积分加密", "Refined size integration"))
            wide.set(yscale="log", ylim=(peak * 1e-6, peak * 1.15), title=families[i],
                     ylabel=tr("宽带辐射强度 (W/sr 每滴)", "Broadband radiant intensity (W/sr per drop)"))
            mono.set(title=tr(f"{wave[wave_index]:g} nm 角谱结构", f"Angular structure at {wave[wave_index]:g} nm"),
                     ylabel=tr("相对各自峰值", "Fraction of each peak"))
            for axis in (wide, mono):
                axis.legend(frameon=False, fontsize=8)
                axis.grid(alpha=.2)
        for axis in panels[-1]:
            axis.set_xlabel(x_label)


def _spheroid(figure, files, tr):
    from matplotlib.colors import PowerNorm

    from .spheroid_study import _draw_ray, _ridge_window

    summary = json.loads(files[0].read_text(encoding="utf-8"))
    with np.load(files[1], allow_pickle=False) as data:
        rho, phi = data["rho_edges_deg"], data["azimuth_edges_deg"]
        density = data["power_fraction"] / data["solid_angle_sr"]
        aspect = data["axis_ratios"][-1]
    rays, angles = summary["oblate_example_rays"], summary["analytic_sphere_rainbow_deg"]
    layout = figure.add_gridspec(3, len(rays))
    for j, (ray, angle) in enumerate(zip(rays, angles)):
        path = figure.add_subplot(layout[0, j], projection="3d")
        _draw_ray(path, aspect, ray)
        path.set_title(tr(f"第 {j + 1} 阶虹光路", f"Order {j + 1} ray path"))
        within = _ridge_window(rho, angle)
        first, last = np.flatnonzero(within)[[0, -1]]
        maximum = density[:, j, :, within].max() or 1.
        for i, (zh, en) in enumerate((("球形", "Sphere"), ("扁球形", "Oblate"))):
            axis = figure.add_subplot(layout[i + 1, j])
            axis.pcolormesh(rho[first:last + 2], phi, density[i, j][:, within] / maximum * 100, cmap="magma",
                            norm=PowerNorm(gamma=.52, vmin=0, vmax=100))
            axis.axvline(angle, color="white", linestyle="--", linewidth=.7)
            axis.set_title(tr(zh, en), fontsize=9)
            if j == 0:
                axis.set_ylabel(tr("方位角 (°)", "Azimuth (°)"))
            if i == 1:
                axis.set_xlabel(tr("虹角 (°)", "Rainbow angle (°)"))


PLOTS = {
    "primary": lambda fig, paths, tr: _sphere(fig, paths, tr, 1),
    "secondary": lambda fig, paths, tr: _sphere(fig, paths, tr, 2),
    "single-drop": _single_drop, "solar": _solar, "sampling": _sampling, "hpc": _hpc, "paper-benchmark": _paper_benchmark,
    "scene-color": lambda fig, paths, tr: _scene(fig, paths, tr, True),
    "scene-power": lambda fig, paths, tr: _scene(fig, paths, tr, False),
    "wave": _wave,
    "mixture": lambda fig, paths, tr: _mixture(fig, paths, tr, False),
    "mixture-color": lambda fig, paths, tr: _mixture(fig, paths, tr, True),
    "spheroid": _spheroid,
}

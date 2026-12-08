"""本地三维查看器。绘图与控件读取已有跑次，探测器按需重放同一批光线。"""

import json
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

import numpy as np
from matplotlib.figure import Figure

from .scene_data import SceneData


PANEL = "#12243a"
INK = "#192d45"
BLUE = "#2564ab"
TEAL = "#14877e"
ORANGE = "#d16822"
PURPLE = "#7656b9"


def _axes_labels(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=INK, fontsize=9)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.tick_params(labelsize=8, colors=INK)


def _segment(ax, start, end, color, style="-", width=2.):
    ax.plot(*np.vstack((start, end)).T, color=color, ls=style, lw=width)


def _cone(frame, rho_deg, phi_deg, half_deg):
    u, v, k = (np.array(frame[name]) for name in ("u", "v", "k"))
    rho, phi, half = np.deg2rad((rho_deg, phi_deg, half_deg))
    transverse = np.cos(phi)*u + np.sin(phi)*v
    axis = np.sin(rho)*transverse - np.cos(rho)*k
    tangent = np.cos(rho)*transverse + np.sin(rho)*k
    side = np.cross(axis, tangent)
    rotation = np.linspace(0., 2*np.pi, 49)
    ring = np.cos(half)*axis + np.sin(half)*(np.cos(rotation)[:, None]*tangent + np.sin(rotation)[:, None]*side)
    return axis, ring


def _draw_drop(ax, scene, ray, step, aperture, camera, translate):
    latitude = np.linspace(0., np.pi, 13)
    longitude = np.linspace(0., 2*np.pi, 25)
    sphere = (np.outer(np.sin(latitude), np.cos(longitude)), np.outer(np.sin(latitude), np.sin(longitude)),
              np.broadcast_to(np.cos(latitude)[:, None], (13, 25)))
    ax.plot_wireframe(*sphere, color="#5d7b9b", alpha=.38, linewidth=.55, rstride=2, cstride=2)
    events = ray["events"][:step+1]
    points = np.array([event["point"] for event in events])
    first, current = events[0], events[-1]
    k = np.array(first["incoming"]["direction"])
    _segment(ax, points[0] - .85*k, points[0], TEAL, width=2.8)
    if len(points) > 1:
        ax.plot(*points.T, color=ORANGE, lw=2.6)
    ax.scatter(*points[-1], s=45, color=ORANGE, edgecolor="white", linewidth=.8)
    if current["transmitted"]["direction"] is not None:
        k_transmitted = np.asarray(current["transmitted"]["direction"])
        _segment(ax, points[-1], points[-1] + .75*k_transmitted, PURPLE, width=2.3)
    k_reflected = np.asarray(current["reflected"]["direction"])
    _segment(ax, points[-1], points[-1] + .52*k_reflected, ORANGE, style="--", width=1.4)
    if aperture:
        q, rim = _cone(scene.summary["incidence_frame"], *aperture)
        _segment(ax, np.zeros(3), 1.37*q, BLUE, style=":", width=1.4)
        ax.plot(*(1.42*rim).T, color=BLUE, lw=1.1, alpha=.85)
    elev, azim, bound = camera
    ax.view_init(elev=elev, azim=azim)
    ax.set(xlim=(-bound, bound), ylim=(-bound, bound), zlim=(-bound, bound))
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.set_title(translate(f"光线 {ray['ray_id']} · 界面 {step}/{len(ray['events'])-1}",
                           f"Ray {ray['ray_id']}  ·  Interface {step} of {len(ray['events'])-1}"), color=INK, fontsize=10)
    return current


def draw(figure, scene, *, wave, order, step, combined, aperture=None, camera=(23., -55., 1.65), language="en"):
    """渲染一个状态。旋转/缩放只作用于相机，探测孔径沿独立角度轴定义。"""
    field = scene.fields(wave)
    ray = scene.ray_events(wave, order)
    figure.clear()
    wavelength = scene.wavelengths_nm[wave]
    def tr(zh, en):
        return zh if language == "zh" else en

    label = tr("单色", "Monochromatic") if wavelength is None else f"{wavelength:g} nm"
    figure.suptitle(tr(f"{label} · 虹级 p{order}", f"{label}  ·  Rainbow order p{order}"), color=PANEL, fontsize=12)
    layout = figure.add_gridspec(3, 2, height_ratios=(1.1, 1., .22), width_ratios=(1.02, 1.))
    path_ax = figure.add_subplot(layout[:2, 0], projection="3d")
    current = _draw_drop(path_ax, scene, ray, step, aperture, camera, tr)
    radial_ax = figure.add_subplot(layout[0, 1])
    map_ax = figure.add_subplot(layout[1:, 1])
    info_ax = figure.add_subplot(layout[2, 0])
    rho, phi = field["rho_edges_deg"], field["azimuth_edges_deg"]
    slot = order + 1
    power_by_path = field["radial_power_sp"].sum(axis=-1)
    density = power_by_path / np.diff(rho)
    radial_ax.stairs(density[slot], rho, color=PURPLE, lw=1.7, label=f"p{order}")
    if combined:
        radial_ax.stairs(density[2:].sum(axis=0), rho, color=TEAL, lw=1.3, label=tr("所有虹级", "All rainbow orders"))
    radial_ax.set_xlim(0, 180)
    invert = field["power_sp"][2:].sum(axis=(0, 3)) if combined else field["power_sp"][slot].sum(axis=-1)
    relative_density = invert / field["solid_angle_sr"]
    # 对数显示始终引用当前数据的峰值。数值功率与上方线图保留绝对归一化。
    peak = relative_density.max()
    show = np.log10(np.maximum(relative_density / peak, 1e-5)) if peak > 0. else np.full_like(relative_density, -5.)
    image = map_ax.pcolormesh(rho, phi, show.T, shading="flat", cmap="magma", vmin=-5, vmax=0)
    scale = figure.colorbar(image, ax=map_ax, fraction=.042, pad=.03, ticks=[-5, -3, -1, 0])
    scale.ax.tick_params(labelsize=7)
    scale.set_label(tr(r"相对峰值 $\log_{10}$", r"$\log_{10}$ of peak"), size=8)
    if aperture:
        map_ax.scatter(aperture[0], aperture[1] % 360, s=58, marker="+", color="cyan", linewidth=1.4)
    _axes_labels(map_ax, tr("虹角 ρ (°)", "Rainbow angle ρ (°)"), tr("方位角 φ (°)", "Azimuth φ (°)"))
    _axes_labels(radial_ax, tr("虹角 ρ (°)", "Rainbow angle ρ (°)"), tr("入射归一功率 / °", "Incident power fraction / °"))
    radial_ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    radial_ax.grid(alpha=.18)
    radial_ax.legend(loc="upper right", frameon=False, fontsize=8)
    if scene.display_rgb is not None:
        colors = scene.display_rgb
        strip = (colors["srgb_combined"] if combined else colors["srgb_by_order"][order-1])
        color_bar = radial_ax.inset_axes([0., .02, 1., .06])
        color_bar.imshow(strip[None, ...], aspect="auto", interpolation="nearest", extent=[rho[0], rho[-1], 0, 1])
        color_bar.text(.99, .5, tr("全光谱颜色", "Full-spectrum color"), color="white", fontsize=6, ha="right", va="center",
                       transform=color_bar.transAxes)
        color_bar.axis("off")
    info_ax.axis("off")
    branch = current["transmitted"]
    sp = branch["power_sp"]
    pos = ", ".join(f"{x:+.3f}" for x in current["point"])
    out = tr("无", "none") if branch["direction"] is None else ", ".join(f"{x:+.3f}" for x in branch["direction"])
    info_ax.text(0., .97, f"{tr('位置', 'Position')} ({pos})   ·   {tr('透射方向', 'Transmission direction')} ({out})\n"
                 f"{tr('本光线', 'This ray')} T = {branch['power']:.3g}  (S {sp[0]:.3g}, P {sp[1]:.3g})   ·   "
                 f"p{order} {tr('总功率', 'total')} {100*field['path_power_sp'][slot].sum():.4g}%   ·   "
                 f"{tr('尾功率', 'Tail')} {100*field['residual_power_sp'].sum():.4g}%",
                 color=INK, fontsize=8, transform=info_ax.transAxes, va="top")
    if language == "zh":
        from matplotlib import font_manager
        from matplotlib.text import Text

        installed = {font.name for font in font_manager.fontManager.ttflist}
        family = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in installed), None)
        if family:
            for text in figure.findobj(Text):
                if any(ord(character) > 0x3200 for character in text.get_text()):
                    text.set_fontfamily(family)
    return path_ax


def wavelength_index(scene, wavelength_nm=None):
    if wavelength_nm is None:
        return len(scene.wavelengths_nm)//2
    if wavelength_nm not in scene.wavelengths_nm:
        raise ValueError("指定波长不在该跑次中")
    return scene.wavelengths_nm.index(wavelength_nm)


def snapshot(root, output, wavelength_nm=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    scene = SceneData.open(root)
    if not scene.orders:
        raise ValueError("查看器需要包含至少一级彩虹的跑次")
    figure = Figure(figsize=(11, 6.4), layout="constrained", facecolor="#f4f7fc")
    FigureCanvasAgg(figure)
    draw(figure, scene, wave=wavelength_index(scene, wavelength_nm), order=1, step=2, combined=True,
         aperture=(42., 0., 2.))
    with output.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=140)


def probe_scene(scene, wave, aperture):
    from .detector import probe

    summary = scene.summary
    direction, rays = scene.replay_sampling()
    wavelength_nm = scene.wavelengths_nm[wave]
    m = summary["refractive_index"] if wavelength_nm is None else summary["slices"][wave]["refractive_index"]
    result = probe(m, direction, rays, summary["stop"]["max_order"], *aperture)
    result["wavelength_nm"] = wavelength_nm
    return result


def create_window(root, wavelength_nm=None, *, language="en", language_file=None):
    import tkinter as tk
    from tkinter import ttk

    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    scene = SceneData.open(root)
    if not scene.orders:
        raise ValueError("查看器需要包含至少一级彩虹的跑次")
    window = tk.Tk()
    def tr(zh, en):
        return zh if language == "zh" else en

    controls = []

    def localize(widget, zh, en):
        controls.append((widget, zh, en))
        widget.configure(text=tr(zh, en))
        return widget

    window.title(tr("RainbowMC | 单滴光路", "RainbowMC  |  Single-drop laboratory"))
    window.geometry("1130x735")
    window.minsize(900, 630)
    style = ttk.Style(window)
    style.theme_use("clam")
    style.configure("Main.TFrame", background="#f4f7fc")
    style.configure("Banner.TLabel", background=PANEL, foreground="white", font=("Segoe UI", 15, "bold"), padding=(14, 9))
    style.configure("Run.TLabel", background="#e5edf8", foreground=INK, padding=(12, 7))
    localize(ttk.Label(window, style="Banner.TLabel"), "单滴光路 / RainbowMC", "Single-drop laboratory  /  RainbowMC").pack(fill="x")
    toolbar = ttk.Frame(window, padding=(10, 7), style="Main.TFrame")
    toolbar.pack(fill="x")
    wave = ttk.Combobox(toolbar, state="readonly", width=12,
                        values=[tr("单色", "Monochromatic") if w is None else f"{w:g} nm" for w in scene.wavelengths_nm])
    wave.current(wavelength_index(scene, wavelength_nm))
    order = ttk.Combobox(toolbar, state="readonly", width=5, values=scene.orders)
    order.current(0)
    step = tk.DoubleVar(value=2.)
    mix = tk.BooleanVar(value=False)
    localize(ttk.Label(toolbar), "波长", "Wavelength").pack(side="left", padx=(0, 4))
    wave.pack(side="left", padx=(0, 12))
    localize(ttk.Label(toolbar), "虹级", "Ray order").pack(side="left", padx=(0, 4))
    order.pack(side="left", padx=(0, 9))
    localize(ttk.Label(toolbar), "界面", "Interface").pack(side="left")
    slider = ttk.Scale(toolbar, from_=0, to=2, variable=step, length=140)
    slider.pack(side="left", padx=(4, 5))
    combine = localize(ttk.Checkbutton(toolbar, variable=mix), "叠加所有虹级", "Sum all rainbow orders")
    combine.pack(side="left", padx=(4, 8))
    localize(ttk.Label(toolbar), "拖动旋转 · 滚轮缩放", "Drag to rotate · scroll to zoom").pack(side="right")

    detector_row = ttk.Frame(window, padding=(10, 3), style="Main.TFrame")
    detector_row.pack(fill="x")
    entries = []
    for zh, en, value in (("探测器 ρ (°)", "Detector ρ (°)", "42"), ("φ (°)", "φ (°)", "0"),
                          ("半开角 (°)", "Half-angle (°)", "2")):
        localize(ttk.Label(detector_row), zh, en).pack(side="left", padx=(8, 3))
        entry = ttk.Entry(detector_row, width=7)
        entry.insert(0, value)
        entry.pack(side="left")
        entries.append(entry)
    status = tk.StringVar(value=tr("拖动液滴查看光路，点击测量可计算孔径接收功率。",
                                  "Drag the liquid sphere to inspect the ray. Select Measure to evaluate the detector aperture."))
    ttk.Label(window, textvariable=status, style="Run.TLabel").pack(side="bottom", fill="x")
    figure = Figure(figsize=(10.8, 6), layout="constrained", facecolor="#f4f7fc")
    canvas = FigureCanvasTkAgg(figure, master=window)
    canvas.get_tk_widget().pack(fill="both", expand=True)
    camera, axes, aperture = [23., -55., 1.65], [None], [(42., 0., 2.)]
    measurement = Queue()

    def redraw(event=None):
        maximum = int(order.get()) + 1
        slider.configure(to=maximum)
        position = max(0, min(round(float(slider.get())), maximum))
        if axes[0] is not None:
            camera[:2] = [axes[0].elev, axes[0].azim]
        try:
            axes[0] = draw(figure, scene, wave=wave.current(), order=int(order.get()), step=position,
                           combined=mix.get(), aperture=aperture[0], camera=camera, language=language)
        except (ValueError, OSError) as error:
            status.set(str(error))
        canvas.draw_idle()

    def choose_order(event=None):
        slider.configure(to=int(order.get())+1)
        slider.set(int(order.get())+1)
        redraw()

    def zoom(event):
        if event.inaxes is not axes[0]:
            return
        camera[2] = float(np.clip(camera[2] * (.90 if event.step > 0 else 1.11), .6, 4.))
        bound = camera[2]
        axes[0].set(xlim=(-bound, bound), ylim=(-bound, bound), zlim=(-bound, bound))
        canvas.draw_idle()

    def collect_measurement():
        try:
            index, selected, summed, result = measurement.get_nowait()
        except Empty:
            window.after(100, collect_measurement)
            return
        measure.state(["!disabled"])
        if isinstance(result, Exception):
            status.set(str(result))
            return
        paths = result["paths"]
        if summed:
            name = tr("所有虹级", "all rainbow orders")
            value = sum(item["power"] for path, item in paths.items() if path.startswith("p") and path != "p0")
        else:
            name = f"p{selected}"
            value = paths[name]["power"]
        label = tr("单色", "monochromatic") if scene.wavelengths_nm[index] is None else f"{scene.wavelengths_nm[index]:g} nm"
        status.set(f"{label}  ·  {name} {tr('接收', 'received')} {100*value:.5g}%  ·  "
                   f"{tr('所有路径', 'all paths')} {100*result['received']['power']:.5g}%  ·  "
                   f"Ω {result['detector']['solid_angle_sr']:.4g} sr  ·  {result['received']['hit_count']} {tr('次命中', 'path hits')}")

    def start_measurement():
        try:
            rho, phi, half = (float(entry.get()) for entry in entries)
            if not np.isfinite([rho, phi, half]).all() or not (0 <= rho <= 180 and 0 < half <= 180):
                raise ValueError(tr("角度须有限，0 ≤ ρ ≤ 180 且 0 < 半开角 ≤ 180。",
                                    "Use finite detector angles, 0 ≤ ρ ≤ 180 and 0 < half-angle ≤ 180."))
        except ValueError as error:
            status.set(str(error))
            return
        cone = (rho, phi, half)
        index, selected, summed = wave.current(), int(order.get()), mix.get()
        aperture[0] = cone
        redraw()
        measure.state(["disabled"])
        status.set(tr("正在重放入射光线并测量孔径…", "Measuring the saved incident sampling…"))

        def worker():
            try:
                result = probe_scene(scene, index, cone)
            except Exception as error:
                result = error
            measurement.put((index, selected, summed, result))

        Thread(target=worker, daemon=True).start()
        window.after(100, collect_measurement)

    def set_language(value):
        nonlocal language
        if value == language:
            return
        language = value
        window.title(tr("RainbowMC | 单滴光路", "RainbowMC  |  Single-drop laboratory"))
        for widget, zh, en in controls:
            widget.configure(text=tr(zh, en))
        index = wave.current()
        wave.configure(values=[tr("单色", "Monochromatic") if w is None else f"{w:g} nm" for w in scene.wavelengths_nm])
        wave.current(index)
        redraw()

    localize(ttk.Button(detector_row, command=lambda: set_language("en" if language == "zh" else "zh")),
             "English", "中文").pack(side="right", padx=8)
    measure = localize(ttk.Button(detector_row, command=start_measurement), "测量孔径", "Measure aperture")
    measure.pack(side="left", padx=12)
    wave.bind("<<ComboboxSelected>>", redraw)
    order.bind("<<ComboboxSelected>>", choose_order)
    slider.configure(command=redraw)
    combine.configure(command=redraw)
    canvas.mpl_connect("scroll_event", zoom)
    redraw()
    if language_file is not None:
        preferences = Path(language_file)
        last_shared_language = language

        def sync_language():
            nonlocal last_shared_language
            try:
                shared = json.loads(preferences.read_text(encoding="utf-8")).get("language")
            except (OSError, ValueError, AttributeError):
                shared = None
            if shared in ("zh", "en") and shared != last_shared_language:
                last_shared_language = shared
                set_language(shared)
            window.after(350, sync_language)

        window.after(350, sync_language)
    return window


def open_window(root, wavelength_nm=None, *, language="en", language_file=None):
    create_window(root, wavelength_nm, language=language, language_file=language_file).mainloop()

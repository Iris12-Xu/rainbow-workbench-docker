"""生成球形与扁球形液滴各级虹的三维光路与远场对照。"""

from time import perf_counter

import numpy as np

from .output import write_json
from .conditions import check_water_index
from .references.sphere import stationary
from .raytrace.spheroid import trace
from .raytrace.vectors import KIN, rainbow_angle


def _spectrum(m, aspect, count, seed, max_order, rho_edges, phi_edges):
    rng = np.random.default_rng(seed)
    sums = np.zeros(max_order + 2)
    grid = np.zeros((max_order, len(phi_edges) - 1, len(rho_edges) - 1))
    residual = 0.0
    closure_error = 0.0
    for start in range(0, count, 50_000):
        size = min(50_000, count - start)
        rays = rng.random((size, 2))
        accumulated = np.zeros(size)
        for index, (_, direction, power, remaining) in enumerate(
            trace(rays[:, 0], 2 * np.pi * rays[:, 1], m, aspect, max_order)
        ):
            sums[index] += power.sum()
            accumulated += power
            closure_error = max(closure_error, float(np.max(np.abs(accumulated + remaining - 1))))
            if index >= 2:
                phi = np.rad2deg(np.arctan2(direction[:, 1], direction[:, 0])) % 360
                # 功率为零的全反射分支无需额外筛选，直方图权重自然为零。
                grid[index - 2] += np.histogram2d(phi, rainbow_angle(direction), (phi_edges, rho_edges), weights=power)[0]
        residual += remaining.sum()
    if closure_error > 1e-11 or not np.allclose(grid.sum((1, 2)), sums[2:], atol=1e-10):
        raise FloatingPointError("光路功率或角度箱汇总不守恒")
    return grid / count, sums / count, residual / count, closure_error


def _representative_ray(m, aspect, order):
    incidence = np.arccos(np.sqrt((m**2 - 1) / (order * (order + 2))))
    b = np.clip(np.sin(incidence) + np.linspace(-0.04, 0.015, 31), 0, 1 - 1e-8)
    steps = list(trace(b**2, np.full(len(b), np.deg2rad(35)), m, aspect, order))
    _, last_direction, last_power, _ = steps[-1]
    index = np.argmax(last_power)
    points = np.array([step[0][index] for step in steps])
    return {
        "points": points.tolist(),
        "outgoing_direction": last_direction[index].tolist(),
        "rainbow_angle_deg": float(rainbow_angle(last_direction[index])),
        "azimuth_deg": float(np.rad2deg(np.arctan2(last_direction[index, 1], last_direction[index, 0])) % 360),
        "power_after_each_step": [*[float(step[3][index]) for step in steps[:-1]], float(last_power[index])],
    }


def _draw_ray(ax, aspect, ray):
    latitude = np.linspace(0, np.pi, 15)
    longitude = np.linspace(0, 2 * np.pi, 27)
    x = np.outer(np.sin(latitude), np.cos(longitude))
    z = np.outer(np.sin(latitude), np.sin(longitude))
    y = np.broadcast_to(aspect * np.cos(latitude)[:, None], x.shape)
    ax.plot_wireframe(x, z, y, rstride=2, cstride=3, color="#718b9d", linewidth=0.43, alpha=0.57)

    points = np.asarray(ray["points"])
    k_out = np.asarray(ray["outgoing_direction"])
    for start, direction, color in ((points[0] - 0.75 * KIN, KIN, "#248778"), (points[-1], k_out, "#7c4abc")):
        ax.quiver(*start[[0, 2, 1]], *direction[[0, 2, 1]], length=0.75, arrow_length_ratio=0.26,
                  color=color, linewidth=2.6)
    ax.plot(*points[:, [0, 2, 1]].T, color="#d66616", linewidth=2.4, zorder=4)
    ax.scatter(*points[1:-1, [0, 2, 1]].T, color="#a95215", edgecolors="white", s=34, depthshade=False, zorder=5)
    ax.set(xlim=(-1.26, 1.26), ylim=(-1.55, 1.18), zlim=(-1.02, 1.02))
    ax.set_box_aspect((2.52, 2.73, 2.04), zoom=1.16)
    ax.view_init(elev=49, azim=163)
    ax.set_axis_off()


def _ridge_window(rho, angle):
    return (rho[1:] > angle - 18) & (rho[:-1] < angle + 18)


def _plot(output, m, aspect, count, rho, phi, density, rays, analytic):
    from matplotlib.colors import PowerNorm
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    from .plots import plt, save

    count_orders = len(rays)
    figure = plt.figure(figsize=(max(7.8, 4.0 * count_orders), 10.1), facecolor="#fbfcfe")
    figure.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.13, hspace=0.28, wspace=0.21)
    layout = figure.add_gridspec(3, count_orders, height_ratios=(0.92, 1, 1))
    figure.text(0.074, 0.963, "Rainbow paths and far-field patterns", fontsize=26, fontweight="bold", color="#192c3b")
    figure.text(0.075, 0.926, f"Side illumination  •  refractive index {m:.5f}  •  minor/major axis {aspect:.3f}"
                f"  •  {count:,} incident rays per shape", fontsize=12, color="#4d6374")
    handles = [Line2D([], [], color=color, lw=2.6, label=label) for color, label in
               (("#248778", "Incident ray"), ("#d66616", "Inside drop  /  dots mark reflections"), ("#7c4abc", "Exiting ray"))]
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.07, 0.911), ncols=3, frameon=False)
    figure.text(0.018, 0.47, "SPHERE", rotation=90, va="center", color="#344e60", fontweight="bold", fontsize=11)
    figure.text(0.018, 0.23, "OBLATE DROP", rotation=90, va="center", color="#344e60", fontweight="bold", fontsize=11)

    names = ("Primary", "Secondary", "Tertiary", "Quaternary")
    for column, (ray, angle) in enumerate(zip(rays, analytic)):
        p = column + 1
        path = figure.add_subplot(layout[0, column], projection="3d")
        path.set_facecolor(figure.get_facecolor())
        _draw_ray(path, aspect, ray)
        name = names[column] if column < len(names) else f"Order {p}"
        path.set_title(f"{name}  ·  {p} internal reflection{'s' if p > 1 else ''}",
                       y=1.0, color="#243946", fontweight="bold", fontsize=12)

        within = _ridge_window(rho, angle)
        first, last = np.flatnonzero(within)[[0, -1]]
        rho_window = rho[first:last + 2]
        max_density = density[:, column, :, within].max() or 1.0
        for row in range(2):
            ax = figure.add_subplot(layout[row + 1, column])
            values = density[row, column][:, within] / max_density * 100
            image = ax.pcolormesh(rho_window, phi, values, cmap="magma", rasterized=True,
                                  norm=PowerNorm(gamma=0.52, vmin=0, vmax=100))
            ax.axvline(angle, color="white", ls=(0, (3, 4)), lw=0.8, alpha=0.78)
            ax.set(ylim=(0, 360), yticks=(0, 90, 180, 270, 360), xlim=(rho_window[0], rho_window[-1]))
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.tick_params(labelsize=9, length=3, color="#526979")
            if column == 0:
                ax.set_ylabel("Azimuth (°)", fontsize=10)
            else:
                ax.tick_params(labelleft=False)
            if row == 0:
                ax.set_title(f"Spherical rainbow at {angle:.2f}°", loc="left", fontsize=10, color="#405a6c", pad=5)
            else:
                ax.set_xlabel("Angle from backward direction (°)", fontsize=9)

    color_ax = figure.add_axes([0.075, 0.054, 0.20, 0.012])
    bar = figure.colorbar(image, cax=color_ax, orientation="horizontal", ticks=(0, 25, 100))
    bar.outline.set_visible(False)
    color_ax.tick_params(labelsize=8, length=2)
    figure.text(0.296, 0.045, "Color shows power per solid angle (% of the peak bin in each column).\n"
                "Dashed lines mark the spherical rainbow angles.", fontsize=9, color="#4d6374")
    save(figure, output, "rainbow_orders_3d")


def run(m, aspect, rays, max_order, seed, output):
    check_water_index(m)
    if not np.isfinite(aspect) or not 0 < aspect < 1:
        raise ValueError("扁球的短长轴比必须在 0 与 1 之间")
    if rays < 1 or seed < 0 or max_order not in range(1, 11):
        raise ValueError("要求入射光线数为正，种子非负，最大虹级在 1–10 之间")
    output.mkdir(parents=True, exist_ok=False)
    rho = np.linspace(0, 180, 901)
    phi = np.linspace(0, 360, 73)
    area = np.diff(np.deg2rad(phi))[:, None] * -np.diff(np.cos(np.deg2rad(rho)))[None, :]
    runs = []
    grids = []
    for ratio in (1.0, aspect):
        start = perf_counter()
        grid, power, remaining, closure_error = _spectrum(m, ratio, rays, seed, max_order, rho, phi)
        grids.append(grid)
        runs.append({"axis_ratio": ratio, "external_reflection": float(power[0]), "direct_transmission": float(power[1]),
                     "rainbow_order_power": power[2:].tolist(), "remaining_internal_power": remaining,
                     "max_per_ray_power_error": closure_error, "seconds": perf_counter() - start})

    grid = np.stack(grids)
    density = grid / area
    analytic = [stationary(m, p) for p in range(1, max_order + 1)]
    centers = (rho[:-1] + rho[1:]) / 2
    for row, result in enumerate(runs):
        ridges = []
        for index, angle in enumerate(analytic):
            within = _ridge_window(rho, angle)
            # 方位角 0° 和 90° 各使用两侧相邻的 5° 方位分箱。
            peaks = []
            for azimuth in (0, 18):
                averaged = density[row, index][[azimuth - 1, azimuth]].sum(axis=0)[within]
                peaks.append(float(centers[within][averaged.argmax()]) if averaged.max() > 0 else None)
            ridges.append({"order": index + 1, "near_azimuth_0_deg": peaks[0], "near_azimuth_90_deg": peaks[1]})
        result["peak_bin_center_deg"] = ridges
    examples = [_representative_ray(m, aspect, p) for p in range(1, max_order + 1)]
    np.savez_compressed(output / "far_field.npz", rho_edges_deg=rho, azimuth_edges_deg=phi,
                        axis_ratios=[1.0, aspect], orders=np.arange(1, max_order + 1), power_fraction=grid,
                        solid_angle_sr=area)
    _plot(output, m, aspect, rays, rho, phi, density, examples, analytic)
    write_json(output / "summary.json", {"schema_version": 1, "refractive_index": m, "incident_rays_per_shape": rays, "seed": seed,
               "incidence_direction": KIN.tolist(), "oblate_symmetry_axis": [0, 1, 0], "polarization": "unpolarized",
               "orders": list(range(1, max_order + 1)), "analytic_sphere_rainbow_deg": analytic,
               "oblate_example_rays": examples, "results": runs})

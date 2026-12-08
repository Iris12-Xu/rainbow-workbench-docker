"""用同一批球形光线生成远场功率与可重建的代表路径。"""

import numpy as np

from ..conditions import MAX_ORDER, check_index, check_order
from ..output import branch_record, event_record, write_json, write_summary
from ..raytrace.disk_sampling import SAMPLING_RULE, check_ray_count, incident_batches, representative_ray_id
from ..raytrace.sphere import exit_angles, incidence_frame, trace
from .angular import annulus_solid_angle


MAX_ANGULAR_GRID_BYTES = 256 * 1024**2


def _power_record(power_sp):
    return {"power": float(power_sp.sum()), "power_sp": power_sp.tolist()}


def _angular_bins(rho, azimuth, axial, weighted, rho_edges, phi_edges):
    """共享两路偏振的二维箱号。轴上光线只有径向箱号。"""
    rho_bins, phi_bins = len(rho_edges) - 1, len(phi_edges) - 1
    if np.any(axial):
        axial_power = np.stack([np.histogram(rho[axial], rho_edges, weights=weighted[axial, c])[0]
                                for c in range(2)], axis=-1)
        off_axis = ~axial
        rho, azimuth, weighted = rho[off_axis], azimuth[off_axis], weighted[off_axis]
    else:
        axial_power = np.zeros((rho_bins, 2))
    rho_ids = np.searchsorted(rho_edges, rho, side="right") - 1
    phi_ids = np.searchsorted(phi_edges, azimuth, side="right") - 1
    # 与 histogram2d 的左右边界约定一致，最后一个箱包含右端点。
    rho_ids[rho == rho_edges[-1]] -= 1
    phi_ids[azimuth == phi_edges[-1]] -= 1
    ids = rho_ids * phi_bins + phi_ids
    power = np.stack([np.bincount(ids, weights=weighted[:, c], minlength=rho_bins*phi_bins)
                      for c in range(2)], axis=-1)
    return power.reshape(rho_bins, phi_bins, 2), axial_power


def collect(m, direction, rays, *, max_order=MAX_ORDER, rho_edges=None, record_rays=False):
    """聚合同一批三维光线。所有汇总功率以入射总功率为分母。"""
    m = float(m)
    check_index(m)
    direction = np.asarray(direction, dtype=float)
    frame = incidence_frame(direction)
    check_ray_count(rays)
    check_order(max_order)
    rho_edges = np.linspace(0., 180., 361) if rho_edges is None else np.asarray(rho_edges, dtype=float)
    annuli = annulus_solid_angle(rho_edges)
    phi_edges = np.linspace(0., 360., 73)
    paths = ("external_reflection", *(f"p{p}" for p in range(max_order + 1)))
    rho_bins, phi_bins = len(rho_edges) - 1, len(phi_edges) - 1
    grid_bytes = len(paths) * rho_bins * phi_bins * 2 * np.dtype(float).itemsize
    if grid_bytes > MAX_ANGULAR_GRID_BYTES:
        raise ValueError("单次 S/P 远场角谱超过 256 MiB，请减少角箱或最高虹级")
    solid_angle = annuli[:, None] * (np.diff(phi_edges)/360.)
    if not np.all(solid_angle > 0.):
        raise ValueError("虹角箱过窄，浮点计算无法区分其立体角")
    grid = np.zeros((len(paths), rho_bins, phi_bins, 2))
    axial_grid = np.zeros((len(paths), rho_bins, 2))
    path_sp = np.zeros((len(paths), 2))
    tail_sp = np.zeros(2)
    max_ray_error = 0.

    # 每阶取与标量焦散入射参数最接近的现有样本，只用于选择代表光线。
    preferred_ray_ids = {}
    if record_rays:
        for p in range(1, max_order + 1):
            preferred_ray_ids[f"p{p}"] = representative_ray_id(m, p, rays)
    selected_ids = sorted(set(preferred_ray_ids.values()))
    examples = {}

    for start, area, phi, weights in incident_batches(rays):
        stop = start + len(area)
        selected = [(i, i - start) for i in selected_ids if start <= i < stop]
        for i, row in selected:
            examples[i] = {"ray_id": i, "impact_parameter_over_radius": float(np.sqrt(area[row])),
                           "incident_azimuth_rad": float(phi[row]), "sample_weight": float(weights[row]),
                           "events": []}

        cumulative = np.zeros((stop - start, 2))
        for event in trace(area, phi, m, direction=direction, max_order=max_order):
            branch = event.outgoing
            slot = event.sequence
            cumulative += branch.power_sp
            weighted = branch.power_sp * weights[:, None]
            path_sp[slot] += weighted.sum(axis=0)
            propagating = np.isfinite(branch.direction).all(axis=1)
            rho, azimuth, axial = exit_angles(branch.direction[propagating], frame)
            weighted = weighted[propagating]
            binned, on_axis = _angular_bins(rho, azimuth, axial, weighted, rho_edges, phi_edges)
            grid[slot] += binned
            axial_grid[slot] += on_axis
            for i, row in selected:
                examples[i]["events"].append(event_record(event, row))

        remaining = event.continuing
        tail_sp += (remaining.power_sp * weights[:, None]).sum(axis=0)
        max_ray_error = max(max_ray_error, float(np.max(np.abs(cumulative + remaining.power_sp - .5))))
        for i, row in selected:
            examples[i]["residual"] = branch_record(remaining, row, "truncated_inside")

    radial = grid.sum(axis=2) + axial_grid
    max_bin_error = float(np.max(np.abs(radial.sum(axis=1) - path_sp)))
    summary = {
        "schema_version": 1,
        "geometry": {"type": "sphere", "center": [0., 0., 0.], "radius": 1., "position_unit": "drop_radius"},
        "refractive_index": m, "external_refractive_index": 1.,
        "incidence_direction": direction.tolist(),
        "incidence_frame": dict(zip(("u", "v", "k"), (axis.tolist() for axis in frame))),
        "polarization": "unpolarized; S and P in the local ray basis", "channels": ["S", "P"],
        "sampling": {"count": rays, "rule": SAMPLING_RULE, "seed": None},
        "angle_units": "degrees", "rho_axis": "-k_in", "rho_edges_deg": rho_edges.tolist(),
        "azimuth_edges_deg": phi_edges.tolist(),
        "stop": {"condition": "max_order", "max_order": max_order, "last_exit_order": event.order,
                 "tail_internal_reflections": event.order + 1},
        "paths": {name: _power_record(power) for name, power in zip(paths, path_sp)},
        "residual": _power_record(tail_sp), "representative_ray_ids": preferred_ray_ids,
        "errors": {
            "max_per_ray_sp_closure": max_ray_error, "max_spectrum_sp_sum_error": max_bin_error,
            "global_power_closure": float(abs(path_sp.sum() + tail_sp.sum() - 1.)),
        },
    }

    field = {"paths": paths, "channels": ["S", "P"], "rho_edges_deg": rho_edges,
             "azimuth_edges_deg": phi_edges, "solid_angle_sr": solid_angle, "power_sp": grid,
             "axial_power_sp": axial_grid, "radial_power_sp": radial, "path_power_sp": path_sp,
             "residual_power_sp": tail_sp}
    return summary, field, list(examples.values())


def run(m, direction, rays, output, *, max_order=MAX_ORDER):
    """导出执行到指定内反射次数的单色运行，默认四级。"""
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}")
    summary, field, examples = collect(m, direction, rays, max_order=max_order, record_rays=True)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "far_field.npz", **field)
    write_json(output / "rays.json", {"schema_version": 1, "rays": examples})
    write_summary(output, summary)

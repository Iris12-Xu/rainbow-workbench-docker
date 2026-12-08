"""单滴远场角孔径响应。以整束入射功率为分母，偏振为光线局部 S/P。"""

import numpy as np

from ..conditions import check_index, check_order, cone_angles
from ..raytrace.disk_sampling import SAMPLING_RULE, incident_batches
from ..raytrace.sphere import incidence_frame, trace
from ..raytrace.vectors import unit


def cone_geometry(frame, center_rho_deg, azimuth_deg, half_angle_deg):
    """返回归一化方位角、轴向量、弦长上限和整球标记。"""
    u, v, k = frame
    alpha, beta = cone_angles(center_rho_deg, half_angle_deg)
    azimuth = float(azimuth_deg)
    if not np.isfinite(azimuth):
        raise ValueError("孔径方位角须为有限数值")
    azimuth %= 360.
    if azimuth == 360.:
        azimuth = 0.
    theta = np.deg2rad(azimuth)
    if alpha == 0.:
        axis = -k
    elif alpha == np.pi:
        axis = k
    else:
        axis = unit(np.sin(alpha)*(np.cos(theta)*u + np.sin(theta)*v) - np.cos(alpha)*k)
    # 弦长形式在很小的孔径下仍可区分不同夹角，避免 1−cos(beta) 舍入为零。
    chord_limit = 2.*np.sin(beta/2.)
    return azimuth, axis, chord_limit, beta == np.pi


def cone_membership(direction, axis, chord_limit, whole_sphere):
    """分别返回有效出射和孔径命中的掩码。"""
    finite = np.isfinite(direction).all(axis=1)
    if whole_sphere:
        return finite, finite
    return finite, finite & (np.linalg.norm(direction - axis, axis=1) <= chord_limit)


def _power_record(power_sp):
    return {"power_sp": power_sp.tolist(), "power": float(power_sp.sum())}


def probe(m, direction, rays, max_order, center_rho_deg, azimuth_deg, half_angle_deg):
    """从与远场相同的圆盘样本重放，累加进入圆锥的真实三维出射分支。"""
    m = float(m)
    check_index(m)
    check_order(max_order)
    direction = np.asarray(direction, dtype=float)
    frame = u, v, k = incidence_frame(direction)
    azimuth, axis, chord_limit, whole_sphere = cone_geometry(frame, center_rho_deg, azimuth_deg, half_angle_deg)
    solid_angle = float(np.pi * chord_limit**2)
    names = ("external_reflection", *(f"p{p}" for p in range(max_order+1)))
    received = np.zeros((len(names), 2))
    missed = np.zeros(2)
    residual = np.zeros(2)
    hits = np.zeros(len(names), dtype=np.int64)
    max_ray_error = 0.
    for _, area, phi, weights in incident_batches(rays):
        cumulative = np.zeros((len(area), 2))
        for event in trace(area, phi, m, direction=direction, max_order=max_order):
            branch = event.outgoing
            cumulative += branch.power_sp
            finite, accepted = cone_membership(branch.direction, axis, chord_limit, whole_sphere)
            weighted = branch.power_sp * weights[:, None]
            received[event.sequence] += weighted[accepted].sum(axis=0)
            missed += weighted[~accepted & finite].sum(axis=0)
            hits[event.sequence] += np.count_nonzero(accepted)
        tail = event.continuing.power_sp
        residual += (tail*weights[:, None]).sum(axis=0)
        max_ray_error = max(max_ray_error, float(np.max(np.abs(cumulative + tail - .5))))

    received_sp = received.sum(axis=0)
    received_total = _power_record(received_sp)
    received_total.update(mean_power_per_sr=received_total["power"]/solid_angle, hit_count=int(hits.sum()))
    return {"schema_version": 1,
            "refractive_index": m, "incidence_direction": direction.tolist(),
            "incidence_frame": {"u": u.tolist(), "v": v.tolist(), "k": k.tolist()},
            "sampling": {"count": rays, "rule": SAMPLING_RULE, "seed": None},
            "stop": {"condition": "max_order", "max_order": max_order, "last_exit_order": max_order,
                     "tail_internal_reflections": max_order+1},
            "detector": {"center_rho_deg": float(center_rho_deg), "azimuth_deg": azimuth,
                         "half_angle_deg": float(half_angle_deg), "direction": axis.tolist(),
                         "solid_angle_sr": solid_angle},
            "paths": {name: {**_power_record(power), "hit_count": int(count)}
                      for name, power, count in zip(names, received, hits)},
            "received": received_total, "missed": _power_record(missed), "residual": _power_record(residual),
            "errors": {"global_power_closure": float(abs((received_sp + missed + residual).sum() - 1.)),
                       "max_per_ray_sp_closure": max_ray_error}}

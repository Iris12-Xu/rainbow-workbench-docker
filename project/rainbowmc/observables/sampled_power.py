"""以显式的入射样本估计分级功率、孔径响应和径向角谱。"""

import numpy as np

from ..raytrace.sphere import exit_angles, incidence_frame, trace
from .detector import cone_geometry, cone_membership


def estimate_power(samples, *, m, direction, orders, max_order, cone, edges, roulette_seed=None):
    """Estimate absolute power, reusing the same deterministic ray geometry in both estimators."""
    area, phi, weights = samples
    weights = np.asarray(weights, dtype=float)
    if not np.isfinite(weights).all():
        raise FloatingPointError("采样权重须为有限数值")
    if weights.shape != np.shape(area) or np.any(weights < 0.):
        raise ValueError("采样权重须与样本形状一致且非负有限")
    frame = incidence_frame(direction)
    _, axis, chord_limit, whole_sphere = cone_geometry(frame, cone[0], cone[1], cone[2])
    path = np.zeros((max_order+3, 2))
    captured = np.zeros((max_order+2, 2))
    angular = np.zeros((len(orders), len(edges)-1, 2))
    order_slots = {order: index for index, order in enumerate(orders)}
    roulette = roulette_seed is not None
    if roulette:
        # Two equal-energy launches per sample, one per local polarization, to isolate path-selection noise.
        draws = np.random.default_rng(roulette_seed).random((len(area), 2))
        cumulative = np.zeros(draws.shape)
        alive = np.ones(draws.shape, dtype=bool)
    for event in trace(area, phi, m, direction=direction, max_order=max_order):
        branch = event.outgoing
        if roulette:
            cumulative += 2*branch.power_sp
            selected = alive & (draws < cumulative)
            alive &= ~selected
            contribution = .5*weights[:, None]*selected
        else:
            contribution = weights[:, None]*branch.power_sp
        path[event.sequence] = contribution.sum(axis=0)
        finite, admitted = cone_membership(branch.direction, axis, chord_limit, whole_sphere)
        captured[event.sequence] = contribution[admitted].sum(axis=0)
        if event.order in order_slots:
            rho = exit_angles(branch.direction[finite], frame)[0]
            slot = order_slots[event.order]
            for j in range(2):
                angular[slot, :, j] = np.histogram(rho, edges, weights=contribution[finite, j])[0]
    tail = .5*alive if roulette else event.continuing.power_sp
    path[-1] = (weights[:, None]*tail).sum(axis=0)
    closure = float(np.max(np.abs(path.sum(axis=0)-.5)))
    sum_error = float(np.max(np.abs(angular.sum(axis=1)-path[np.array(orders)+1])))
    if not np.isfinite([closure, sum_error]).all() or max(closure, sum_error) > 1e-12:
        raise FloatingPointError("研究估计量的功率或角箱闭合超限")
    return {"path": path, "cone": captured, "radial": angular, "closure": closure, "angular_sum_error": sum_error}

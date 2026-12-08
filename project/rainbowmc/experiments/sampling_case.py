"""阶段 04 和 05 共用的球滴工况、样本预算与对照量。"""

import numpy as np

from ..observables.sampled_power import estimate_power
from ..references.aperture import reference_probe
from ..references.sphere import sphere_angular_power, sphere_path_power


M = 4/3
DIRECTION = (2., -.7, 3.)
CONE = (42., 57., 2.)  # rho, azimuth, half-angle, degrees
ORDERS = (1, 2, 13)
COUNTS = (1024, 4096, 16384, 65536)
MAX_ORDER = 13
BIN_COUNT = 360
BIN_WIDTH_DEG = 180./BIN_COUNT
EDGES = np.linspace(0., 180., BIN_COUNT+1)
RADIAL_CAP = .02
CONE_CAP = 2e-5


def estimate(samples, *, m=M, direction=DIRECTION, orders=ORDERS, max_order=MAX_ORDER, cone=CONE,
             edges=EDGES, roulette_seed=None):
    return estimate_power(samples, m=m, direction=direction, orders=orders, max_order=max_order,
                          cone=cone, edges=edges, roulette_seed=roulette_seed)


def references():
    def at_precision(degree, steps):
        return {"path": sphere_path_power(M, MAX_ORDER, degree),
                "cone": reference_probe(M, MAX_ORDER, CONE[0], CONE[2], degree=degree, root_steps=steps)[:-1],
                "radial": np.array([sphere_angular_power(M, p, EDGES, degree=degree, root_steps=steps) for p in ORDERS])}

    coarse, fine = at_precision(64, 48), at_precision(128, 56)
    deltas = {key: float(np.abs(fine[key]-coarse[key]).max()) for key in fine}
    if max(deltas.values()) > 1e-11:
        raise FloatingPointError("独立积分参考未通过加密检查")
    return fine, deltas

"""观测量共用的角网格几何。"""

import numpy as np


def annulus_solid_angle(rho_edges_deg):
    edges = np.asarray(rho_edges_deg, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or edges[0] != 0. or edges[-1] != 180.
            or not np.all(np.diff(edges) > 0.)):
        raise ValueError("虹角边界须从 0° 严格递增至 180°")
    lo, hi = edges[:-1], edges[1:]
    # 和 2π(cos(lo)−cos(hi)) 等值，在轴端细角箱的有效精度更高。
    midpoint_to_axis = np.minimum((hi+lo)/2., ((180.-lo)+(180.-hi))/2.)
    angle = 4*np.pi*np.sin(np.deg2rad(midpoint_to_axis))*np.sin(np.deg2rad((hi-lo)/2.))
    if not np.all(angle > 0.):
        raise ValueError("虹角箱过窄，立体角无法用浮点数表示")
    return angle

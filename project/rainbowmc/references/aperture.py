"""由球滴偏向角和径向环的独立方位积分计算孔径功率。"""

import numpy as np

from ..conditions import check_index, check_order, cone_angles
from .sphere import _fresnel_sp, deviation_from_cos, folded_rainbow_angle, sphere_path_power, stationary_cos


def _azimuth_fraction(rho, alpha, beta):
    # 各径向环离探测器轴的最小、最大角距。
    nearest = np.abs(rho - alpha)
    if alpha == 0. or alpha == np.pi:
        return (nearest <= beta).astype(float)
    farthest = np.pi - np.abs(np.pi - (alpha + rho))
    full = beta >= farthest
    partial = (~full) & (beta > nearest)
    result = full.astype(float)
    # 点积阈值改写为 cos(phi/2) 或 sin(phi/2) 的平方关系，避免小角相消。
    t = rho[partial]
    near = nearest[partial]
    numerator = np.sin((beta + near)/2.) * np.sin((beta - near)/2.)
    fraction = numerator/(np.sin(alpha)*np.sin(t))
    result[partial] = (2./np.pi)*np.arcsin(np.sqrt(np.clip(fraction, 0., 1.)))
    return result


def _rainbow_cuts(m, p, angles, steps):
    centers = np.arange(-1, p+3, 2)[:, None]*np.pi
    targets = np.unique(np.r_[(centers + angles).ravel(), (centers - angles).ravel()])
    pieces = (0., stationary_cos(m, p), 1.) if p else (0., 1.)
    cuts = list(pieces)
    for a, b in zip(pieces, pieces[1:]):
        start, end = deviation_from_cos(m, p, np.array([a, b]))
        hits = targets[(targets > min(start, end)) & (targets < max(start, end))]
        lo, hi = np.full(hits.shape, a), np.full(hits.shape, b)
        for _ in range(steps):
            middle = (lo + hi)/2.
            right = (deviation_from_cos(m, p, middle) < hits) == (start < end)
            lo, hi = np.where(right, middle, lo), np.where(right, hi, middle)
        cuts.extend((lo + hi)/2.)
    return np.unique(cuts)


def reference_probe(m, max_order, center_rho_deg, half_angle_deg, *, degree=128, root_steps=56):
    """独立标量角孔径积分，行顺序为外反射、p0…p_max、未出射余量。"""
    m = float(m)
    check_index(m)
    check_order(max_order)
    alpha, beta = cone_angles(center_rho_deg, half_angle_deg)
    if beta == np.pi:
        return sphere_path_power(m, max_order, degree)

    # 方位接受比例仅在这两个径向角度穿越 0 或 1；额外切开 0/π 折叠点。
    angles = np.unique([0., abs(alpha - beta), np.pi - abs(np.pi - (alpha + beta)), np.pi])
    nodes, weights = np.polynomial.legendre.leggauss(degree)
    t = (nodes + 1.)*(np.pi/4.)
    position = np.sin(t)**2
    # x = a + (b-a) sin²(t) 缓和角孔径转折处的开方变化。
    jacobian = np.sin(2.*t)*(np.pi/4.)
    rows = []
    for p in range(-1, max_order+1):
        if p == -1:
            cuts = np.r_[0., np.cos(angles[1:-1][::-1]/2.), 1.]
        else:
            cuts = _rainbow_cuts(m, p, angles, root_steps)
        width = np.diff(cuts)[:, None]
        x = cuts[:-1, None] + width*position
        r = _fresnel_sp(m, x)
        if p == -1:
            rho, power = 2.*np.arccos(x), r
        else:
            rho = np.deg2rad(folded_rainbow_angle(deviation_from_cos(m, p, x)))
            power = (1.-r)**2 * r**p
        # 非偏振输入，每个通道的入射测度为 x dx。
        mass = x * _azimuth_fraction(rho, alpha, beta) * width*jacobian*weights
        rows.append((mass[..., None]*power).sum(axis=(0, 1)))
    rows.append(sphere_path_power(m, max_order, degree)[-1])
    return np.array(rows)

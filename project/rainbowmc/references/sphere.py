"""使用标量偏向角和一维积分给出同一物理模型内的独立比较。"""

from functools import lru_cache

import numpy as np


def angles(m, order, incidence):
    refraction = np.arcsin(np.sin(incidence) / m)
    deviation = order * np.pi + 2 * incidence - 2 * (order + 1) * refraction
    scatter = np.arctan2(np.abs(np.sin(deviation)), np.cos(deviation))
    rho = np.arctan2(np.abs(np.sin(deviation)), -np.cos(deviation))
    return np.rad2deg(deviation), np.rad2deg(scatter), np.rad2deg(rho)


def stationary(m, order):
    incidence = np.arccos(np.sqrt((m**2 - 1) / (order * (order + 2))))
    return float(angles(m, order, incidence)[2])


def path_fractions(m, cap, points=2**19):
    # 令 x=cos(i)，面积权重为 2x dx。这个变量使擦边处的积分更平滑。
    x = (np.arange(points, dtype=float) + 0.5) / points
    cos_r = np.sqrt(1 - (1 - x**2) / m**2)
    rs = ((x - m * cos_r) / (x + m * cos_r))**2
    completed = [
        float(np.mean(2 * x * (1 - rs)**2 * rs**p)) for p in range(cap - 1)
    ]
    return np.array([
        np.mean(2 * x * rs),
        *completed,
        np.mean(2 * x * (1 - rs) * rs**(cap - 1)),
    ])


def deviation_from_cos(m, order, x):
    """标量累计偏向角（弧度）。x = cos(i)，范围 [0, 1]。"""
    b = np.sqrt((1 - x) * (1 + x))
    incidence = np.arctan2(b, x)
    refraction = np.arctan2(b, np.sqrt(x*x + (m-1)*(m+1)))
    return order * np.pi + 2 * incidence - 2 * (order + 1) * refraction


def folded_rainbow_angle(deviation):
    return np.rad2deg(np.arctan2(np.abs(np.sin(deviation)), -np.cos(deviation)))


def stationary_cos(m, order):
    return np.sqrt((m-1)*(m+1) / (order * (order + 2)))


def _fresnel_sp(m, x):
    y = np.sqrt(x*x + (m-1)*(m+1))  # m cos(r)
    rs = ((x - y) / (x + y))**2
    rp = ((m*m*x - y) / (m*m*x + y))**2
    return np.stack((rs, rp), axis=-1)


@lru_cache(maxsize=8)
def _gauss_rule(degree):
    nodes, weights = np.polynomial.legendre.leggauss(degree)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def sphere_path_power(m, max_order, degree=128):
    """标量积分。行顺序为外反射、p0…p_max、截断余量，列为 S/P。"""
    nodes, weights = _gauss_rule(degree)
    x = (1 + nodes) / 2
    # 2x dx 乘非偏振的每通道 1/2，再乘从 [-1, 1] 变换的 Jacobian。
    w = (x * weights / 2)[:, None]
    r = _fresnel_sp(m, x)
    paths = [(w*r).sum(axis=0)]
    paths.extend((w * (1-r)**2 * r**p).sum(axis=0) for p in range(max_order + 1))
    paths.append((w * (1-r) * r**(max_order + 1)).sum(axis=0))
    return np.array(paths)


def sphere_angular_power(m, order, edges_deg, *, degree=128, root_steps=56):
    """把角箱边界逆映射到所有入射区间，再对各区间作 S/P 功率积分。"""
    edges = np.asarray(edges_deg, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or edges[0] != 0. or edges[-1] != 180.
            or not np.all(np.diff(edges) > 0.)):
        raise ValueError("虹角箱边界须从 0° 严格递增至 180°")
    nodes, weights = _gauss_rule(degree)
    rho = np.deg2rad(edges)
    # rho 是到最近奇数倍 π 的距离。0° 和 180° 边界也切开折叠点。
    centers = np.arange(-1, order + 3, 2)[:, None] * np.pi
    boundaries = np.unique(np.concatenate(((centers + rho).ravel(), (centers - rho).ravel())))
    pieces = (0., stationary_cos(m, order), 1.) if order else (0., 1.)
    spectrum = np.zeros((len(edges) - 1, 2))
    for left, right in zip(pieces, pieces[1:]):
        start, end = deviation_from_cos(m, order, np.array([left, right]))
        increasing = start < end
        targets = boundaries[(boundaries > min(start, end)) & (boundaries < max(start, end))]
        if not increasing:
            targets = targets[::-1]
        lo, hi = np.full(len(targets), left), np.full(len(targets), right)
        for _ in range(root_steps):
            mid = (lo + hi) / 2
            move_right = (deviation_from_cos(m, order, mid) < targets) == increasing
            lo, hi = np.where(move_right, mid, lo), np.where(move_right, hi, mid)
        cuts = np.r_[left, (lo + hi) / 2, right]
        mids, half_widths = (cuts[1:] + cuts[:-1]) / 2, np.diff(cuts) / 2
        angles_deg = folded_rainbow_angle(deviation_from_cos(m, order, mids))
        bins = np.clip(np.searchsorted(edges, angles_deg, side="right") - 1, 0, len(spectrum) - 1)
        x = mids[:, None] + half_widths[:, None] * nodes
        r = _fresnel_sp(m, x)
        mass = half_widths[:, None] * ((x*weights)[..., None] * (1-r)**2 * r**order).sum(axis=1)
        np.add.at(spectrum, bins, mass)
    return spectrum

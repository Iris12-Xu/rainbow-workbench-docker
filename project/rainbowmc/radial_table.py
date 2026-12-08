"""焦散对齐的球形径向角谱查表。每路总功率始终由独立积分给出。"""

from dataclasses import dataclass

import numpy as np

from .references.sphere import deviation_from_cos, folded_rainbow_angle, sphere_angular_power, sphere_path_power, stationary_cos


TABLE_INDEX_RANGE = (1.325, 1.355)
TABLE_MAX_ORDER = 4


def _caustic(m, p):
    center = float(folded_rainbow_angle(deviation_from_cos(m, p, stationary_cos(m, p))))
    if not 1e-6 < center < 180.-1e-6:
        raise ValueError("此折射率的焦散接近轴端，无法使用径向查表")
    return center


def direct_radial(m, rho_edges, max_order):
    """直接计算每级 [order, rho, S/P] 独立箱积分。"""
    return np.array([sphere_angular_power(m, p, rho_edges) for p in range(1, max_order+1)])


@dataclass(frozen=True)
class RadialTable:
    indices: np.ndarray
    coordinates: np.ndarray
    normalized_cdf: np.ndarray

    @classmethod
    def build(cls, indices, *, max_order=TABLE_MAX_ORDER, half_bins=512):
        indices = np.asarray(indices, dtype=float)
        low, high = TABLE_INDEX_RANGE
        if (indices.ndim != 1 or len(indices) < 2 or not np.all((low <= indices) & (indices <= high))
                or not np.all(np.diff(indices) > 0.)):
            raise ValueError(f"查表折射率须为 [{low}, {high}] 内严格递增的数值")
        if (type(max_order) is not int or not 1 <= max_order <= TABLE_MAX_ORDER
                or type(half_bins) is not int or half_bins < 1):
            raise ValueError(f"查表需要 1–{TABLE_MAX_ORDER} 级及正坐标箱数")
        q = np.linspace(-1., 1., 2*half_bins+1)
        cdf = np.empty((len(indices), max_order, len(q), 2))
        cdf[:, :, 0] = 0.
        for i, m in enumerate(indices):
            for p in range(1, max_order+1):
                center = _caustic(m, p)
                scale = np.where(q < 0, center, 180.-center)
                edges = center + np.sign(q)*q*q*scale
                edges[[0, -1]] = [0., 180.]
                mass = sphere_angular_power(m, p, edges)
                cumulative = np.cumsum(mass, axis=0)
                cdf[i, p-1, 1:] = cumulative/cumulative[-1]
        return cls(indices.copy(), q, cdf)

    def interpolate_cdf(self, m):
        """在表内插值，返回各阶归一化的条件 CDF。"""
        if not self.indices[0] <= m <= self.indices[-1]:
            raise ValueError("查询折射率超出查表区间")
        upper = np.clip(np.searchsorted(self.indices, m), 1, len(self.indices)-1)
        lo, hi = self.indices[upper-1:upper+1]
        fraction = (m-lo)/(hi-lo)
        return (1.-fraction)*self.normalized_cdf[upper-1] + fraction*self.normalized_cdf[upper]

    def query(self, m, rho_edges):
        """插值条件 CDF，再在目标虹角箱上取差。保留未归一化的实际分级功率。"""
        cdf = self.interpolate_cdf(m)
        edges = np.asarray(rho_edges, dtype=float)
        if (edges.ndim != 1 or len(edges) < 2 or edges[0] != 0. or edges[-1] != 180.
                or not np.all(np.diff(edges) > 0.)):
            raise ValueError("虹角箱边界须从 0° 严格递增至 180°")
        max_order = len(cdf)
        target = np.empty((max_order, len(edges)-1, 2))
        for p in range(1, max_order+1):
            center = _caustic(m, p)
            delta = edges-center
            scale = np.where(delta < 0, center, 180.-center)
            q = np.sign(delta)*np.sqrt(np.abs(delta)/scale)
            for channel in range(2):
                values = np.interp(q, self.coordinates, cdf[p-1, :, channel])
                target[p-1, :, channel] = np.diff(values)
        return target*sphere_path_power(m, max_order)[2:-1, None, :]

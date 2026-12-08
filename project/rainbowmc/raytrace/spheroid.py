"""扁球液滴的三维几何光学。以非偏振入射功率为 1，对各光路分支确定性分配能量。"""

import numpy as np

from .vectors import EPS, KIN, dot, unit


def _power(field):
    return np.sum(np.abs(field)**2, axis=(1, 2))


def _split(direction, normal, field, n1, n2):
    """法向指向第二介质，场矢量的平方范数已按功率归一化。"""
    cos_i = np.clip(dot(direction, normal), 0, 1)
    tangent = (n1 / n2) * (direction - cos_i[:, None] * normal)
    cos_t_sq = 1 - dot(tangent, tangent)
    cos_t = np.sqrt(cos_t_sq.astype(complex))
    reflected = unit(direction - 2 * cos_i[:, None] * normal)
    # 全反射样本保留有限的占位方向，透射功率为零。
    transmitted = unit(tangent + cos_t.real[:, None] * normal)

    s = np.cross(direction, normal)
    normal_incidence = dot(s, s) < (32 * EPS)**2
    axial = direction[normal_incidence]
    transverse = np.eye(3)[np.argmin(np.abs(axial), axis=1)]
    s[normal_incidence] = np.cross(axial, transverse)
    s = unit(s)
    incident_p = np.cross(direction, s)
    in_s = np.einsum("ni,nij->nj", s, field)
    in_p = np.einsum("ni,nij->nj", incident_p, field)
    r_s = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)
    r_p = (n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t)
    # 透明介质中传播透射的振幅为正实数，功率透射系数为 1 - |r|²。
    t_s = np.sqrt(np.maximum(0, 1 - np.abs(r_s)**2))
    t_p = np.sqrt(np.maximum(0, 1 - np.abs(r_p)**2))
    t_s[cos_t_sq <= 0] = t_p[cos_t_sq <= 0] = 0

    def outgoing(k, f_s, f_p):
        p = np.cross(k, s)
        return s[:, :, None] * (f_s[:, None] * in_s)[:, None, :] + p[:, :, None] * (f_p[:, None] * in_p)[:, None, :]

    return reflected, outgoing(reflected, r_s, r_p), transmitted, outgoing(transmitted, t_s, t_p)


def trace(area, azimuth, m, aspect, max_order):
    """追迹侧向入射光。先返回外反射，随后依次返回 p=0 到 max_order 的出射分支。"""
    axes = np.array([1.0, aspect, 1.0])
    inverse_axes_squared = 1 / axes**2
    b = np.sqrt(area)
    point = axes * np.stack([b * np.cos(azimuth), b * np.sin(azimuth), -np.sqrt(1 - area)], axis=1)
    direction = np.broadcast_to(KIN, point.shape)
    # 两组相互独立、等功率的入射偏振。界面之间保留复振幅和基底转动。
    field = np.broadcast_to(np.eye(3, 2, dtype=complex) / np.sqrt(2), (len(b), 3, 2))
    reflected, outside, direction, field = _split(direction, -unit(point * inverse_axes_squared), field, 1, m)
    yield point, reflected, _power(outside), _power(field)

    for _ in range(max_order + 1):
        # 从表面出发，选取与椭球的另一个交点。
        distance = -2 * dot(point * inverse_axes_squared, direction) / dot(direction * inverse_axes_squared, direction)
        if np.any(distance <= 0) or not np.isfinite(distance).all():
            raise FloatingPointError("椭球内的下一个交点距离必须为正且有限")
        point = point + distance[:, None] * direction
        point = unit(point / axes) * axes
        direction, field, transmitted, outside = _split(direction, unit(point * inverse_axes_squared), field, m, 1)
        yield point, transmitted, _power(outside), _power(field)

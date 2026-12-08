"""单色、非偏振平行光在单位球内的三维功率分束。"""

from dataclasses import dataclass

import numpy as np

from ..conditions import MAX_ORDER, check_index, check_order
from .vectors import dot, unit


def incidence_frame(direction):
    """返回以入射方向为第三轴的右手基底 (u, v, k)。"""
    k = np.asarray(direction, dtype=float)
    if k.shape != (3,) or not np.isfinite(k).all() or not np.any(k):
        raise ValueError("入射方向须为有限、非零三维向量")
    k = unit(k / np.max(np.abs(k)))
    axis = np.eye(3)[np.argmin(np.abs(k))]
    u = unit(axis - dot(axis, k) * k)
    return u, np.cross(k, u), k


def exit_angles(direction, frame):
    """返回虹角、方位角（度）及轴上掩码。轴上方位角为 NaN。"""
    u, v, k = frame
    x, y = dot(direction, u), dot(direction, v)
    transverse = np.hypot(x, y)
    axial = transverse <= 32 * np.finfo(float).eps
    rho = np.rad2deg(np.arctan2(transverse, -dot(direction, k)))
    phi = np.rad2deg(np.arctan2(y, x)) % 360.
    # 模运算的结果可能因舍入刚好等于右端点。
    phi = np.where(phi == 360., 0., phi)
    return rho, np.where(axial, np.nan, phi), axial


@dataclass(frozen=True)
class Branch:
    direction: np.ndarray
    power_sp: np.ndarray

    @property
    def power(self):
        return self.power_sp.sum(axis=-1)


@dataclass(frozen=True)
class Event:
    sequence: int
    point: np.ndarray
    outward_normal: np.ndarray
    s_axis: np.ndarray
    incoming: Branch
    reflected: Branch
    transmitted: Branch
    tir: np.ndarray

    @property
    def order(self):
        return self.sequence - 1 if self.sequence else None

    @property
    def outgoing(self):
        return self.reflected if self.order is None else self.transmitted

    @property
    def continuing(self):
        return self.transmitted if self.order is None else self.reflected


def _split_coefficients(optical_impact_sq, n1, n2, cos_i=None):
    if cos_i is None:
        cos_i = np.sqrt((1. - optical_impact_sq) + (n1 - 1.) * (n1 + 1.)) / n1
    sin_t_sq = optical_impact_sq / n2**2
    transmitted_normal_sq = (1. - optical_impact_sq) + (n2 - 1.) * (n2 + 1.)
    tir = transmitted_normal_sq < 0.
    cos_t = np.sqrt(np.maximum(0., transmitted_normal_sq)) / n2
    sin_t = np.sqrt(np.minimum(1., sin_t_sq))

    a = cos_i[:, None] * np.array([n1, n2])
    b = cos_t[:, None] * np.array([n2, n1])
    propagating = ~tir
    reflectance = np.ones_like(a)
    a_prop, b_prop = a[propagating], b[propagating]
    denominator = a_prop + b_prop
    reflectance[propagating] = ((a_prop - b_prop) / denominator)**2
    # 直接计算 T，在接近全反射时避免从 1 减去接近 1 的 R。
    transmittance = np.zeros_like(b)
    transmittance[propagating] = 4. * a_prop * b_prop / denominator**2
    return sin_t, cos_t, reflectance, transmittance, tir


def _apply_split(incoming, normal, tangent, signed_sine, coefficients):
    sin_t, cos_t, reflectance, transmittance, tir = coefficients
    k = incoming.direction
    reflected = unit(k - 2. * dot(k, normal)[:, None] * normal)
    transmitted = unit(np.copysign(sin_t, signed_sine)[:, None] * tangent + cos_t[:, None] * normal)
    transmitted[tir] = np.nan
    return (Branch(reflected, incoming.power_sp * reflectance),
            Branch(transmitted, incoming.power_sp * transmittance), tir.copy())


def _split(incoming, normal, s_axis, n1, n2, *, optical_impact_sq=None):
    """法线指向第二介质。可用单位球守恒量精确计算掠入射余弦。"""
    k = incoming.direction
    tangent = np.cross(normal, s_axis)
    signed_sine = dot(k, tangent)
    cos_i = None
    if optical_impact_sq is None:
        optical_impact_sq = (n1 * signed_sine)**2
        cos_i = np.clip(dot(k, normal), 0., 1.)
    coefficients = _split_coefficients(optical_impact_sq, n1, n2, cos_i)
    return _apply_split(incoming, normal, tangent, signed_sine, coefficients)


def trace(impact_sq, azimuth_rad, m, *, direction=(0., 0., 1.), max_order=MAX_ORDER):
    """依次生成入口、p=0…max_order 界面事件，按输入行保持光线身份。"""
    check_index(m)
    check_order(max_order)
    area = np.asarray(impact_sq, dtype=float)
    azimuth = np.asarray(azimuth_rad, dtype=float)
    if (area.ndim != 1 or not area.size or area.shape != azimuth.shape
            or not np.all((area >= 0.) & (area < 1.)) or not np.isfinite(azimuth).all()):
        raise ValueError("需提供等长、非空的一维 b² 和方位角数组，且 0 ≤ b² < 1")

    u, v, k = incidence_frame(direction)
    radial = np.cos(azimuth)[:, None] * u + np.sin(azimuth)[:, None] * v
    radial[area == 0.] = u
    s_axis = unit(np.cross(k, radial))
    point = unit(np.sqrt(area)[:, None] * radial - np.sqrt(1. - area)[:, None] * k)
    incoming = Branch(np.broadcast_to(k, point.shape), np.full((area.size, 2), .5))
    # n²|x × k|² = b² 在折射和反射中守恒。方向和交点仍沿三维球面计算。
    reflected, transmitted, tir = _split(incoming, -point, s_axis, 1., m, optical_impact_sq=area)
    event = Event(0, point, point, s_axis, incoming, reflected, transmitted, tir)
    yield event

    # 每次抵达内界面的介质方向均为 m→1，入射角也由同一撞击参数决定。
    inner_coefficients = _split_coefficients(area, m, 1.)
    for sequence in range(1, max_order + 2):
        incoming = event.continuing
        distance = -2. * dot(event.point, incoming.direction)
        if np.any(distance <= 0.) or not np.isfinite(distance).all():
            raise FloatingPointError("球内下一交点距离须为正且有限")
        point = unit(event.point + distance[:, None] * incoming.direction)
        tangent = np.cross(point, s_axis)
        signed_sine = dot(incoming.direction, tangent)
        reflected, transmitted, tir = _apply_split(incoming, point, tangent, signed_sine, inner_coefficients)
        event = Event(sequence, point, point, s_axis, incoming, reflected, transmitted, tir)
        yield event

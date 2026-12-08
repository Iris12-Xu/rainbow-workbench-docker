"""simulate 命令使用的 S 偏振随机光子追迹，入射沿 +z。"""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .conditions import check_water_index
from .raytrace.vectors import EPS, KIN, dot, rainbow_angle, unit


class Status(IntEnum):
    EXTERNAL_REFLECTION = 0
    DROPLET_EXIT = 1
    TRUNCATED = 2


@dataclass
class Photons:
    direction: np.ndarray
    internal_reflections: np.ndarray
    status: np.ndarray
    interactions: np.ndarray


def entry_on_sphere(impact_sq, azimuth):
    # 初始光线横坐标为 b(cos φ, sin φ)。沿 +z 求单位球的前表面根。
    b = np.sqrt(impact_sq)
    return np.stack(
        (b * np.cos(azimuth), b * np.sin(azimuth), -np.sqrt(1 - impact_sq)),
        axis=-1,
    )


def next_sphere_hit(point, direction):
    # 已知起点在单位球表面，二次方程的两根是 0 和 -2 x·k。
    # 使用物理上的远根，避免固定偏移引入几何误差或重复击中起点。
    distance = -2 * dot(point, direction)
    if np.any(distance <= 0) or not np.isfinite(distance).all():
        raise FloatingPointError("球内传播未得到正的界面交点距离")
    return unit(point + distance[..., None] * direction)


def interface(direction, normal, n1, n2):
    """法向指向第二介质。返回反射方向、透射方向、S 功率反射率、全反射标志。"""
    raw_cos_i = dot(direction, normal)
    if np.any(raw_cos_i < -32 * EPS) or np.any(raw_cos_i > 1 + 32 * EPS):
        raise ValueError("界面法向必须指向第二介质，方向及法向必须为单位向量")
    cos_i = np.clip(raw_cos_i, 0, 1)
    tangent = direction - raw_cos_i[..., None] * normal
    refracted_tangent = (n1 / n2) * tangent
    discriminant = 1 - dot(refracted_tangent, refracted_tangent)
    # 小于舍入容差的负根按临界入射处理。临界时 R=1。
    tir = discriminant < -32 * EPS
    cos_t = np.sqrt(np.maximum(discriminant, 0))
    reflected = unit(direction - 2 * raw_cos_i[..., None] * normal)
    transmitted = unit(refracted_tangent + cos_t[..., None] * normal)
    transmitted = np.where(tir[..., None], np.nan, transmitted)
    incident = n1 * cos_i
    emerging = n2 * cos_t
    amplitude = np.divide(
        incident - emerging,
        incident + emerging,
        out=np.ones_like(cos_i),
        where=(incident + emerging) > 0,
    )
    reflectance = np.where(tir, 1.0, np.clip(amplitude**2, 0, 1))
    return reflected, transmitted, reflectance, tir


def reflected_branch(reflectance, u):
    return u < reflectance


def _check_parameters(m, max_interactions):
    check_water_index(m)
    if not isinstance(max_interactions, int) or not 1 <= max_interactions <= 255:
        raise ValueError("最大界面相互作用次数必须是 [1, 255] 内的整数")


def _trace(impact_sq, azimuth, m, max_interactions, draw):
    point = entry_on_sphere(impact_sq, azimuth)
    direction = np.broadcast_to(KIN, point.shape)
    reflected, transmitted, reflectance, _ = interface(direction, -point, 1.0, m)
    external = reflected_branch(reflectance, draw(0, len(point)))
    status = np.full(len(point), Status.TRUNCATED, dtype=np.uint8)
    status[external] = Status.EXTERNAL_REFLECTION
    result = Photons(
        np.full_like(point, np.nan),
        np.zeros(len(point), dtype=np.uint8),
        status,
        np.ones(len(point), dtype=np.uint8),
    )
    result.direction[external] = reflected[external]

    ids = np.flatnonzero(~external)
    point = point[ids]
    direction = transmitted[ids]
    for depth in range(1, max_interactions):
        if not len(ids):
            break
        point = next_sphere_hit(point, direction)
        reflected, transmitted, reflectance, _ = interface(direction, point, m, 1.0)
        keep = reflected_branch(reflectance, draw(depth, len(ids)))
        exiting = ids[~keep]
        result.interactions[ids] += 1
        result.internal_reflections[ids[keep]] += 1
        result.status[exiting] = Status.DROPLET_EXIT
        result.direction[exiting] = transmitted[~keep]
        ids = ids[keep]
        point = point[keep]
        direction = reflected[keep]
    return result


def trace_photon(impact, azimuth, m, *, seed=0, max_interactions=12):
    """追迹一条指定 b/R 和方位角的入射光线。结果各列保留一行。"""
    _check_parameters(m, max_interactions)
    if not 0 <= impact < 1 or not np.isfinite(azimuth):
        raise ValueError("要求 0≤b/R<1，并提供有限的方位角（弧度）")
    rng = np.random.default_rng(seed)
    return _trace(
        np.array([impact**2]), np.array([azimuth]), m, max_interactions,
        lambda depth, size: rng.random(size),
    )


def batches(m, count, seed, max_interactions=12, batch_size=50_000, checkpoints=()):
    """分批均匀照明。每个界面深度单独用随机子流，改变批大小不改变光子前缀。"""
    _check_parameters(m, max_interactions)
    if count < 1 or batch_size < 1:
        raise ValueError("光子数和批大小必须为正")
    streams = np.random.SeedSequence(seed).spawn(2 + max_interactions)
    area, angle, *branch = map(np.random.default_rng, streams)
    start = 0
    for stop in sorted({count, *(n for n in checkpoints if 0 < n < count)}):
        while start < stop:
            size = min(batch_size, stop - start)
            yield _trace(
                area.random(size), 2 * np.pi * angle.random(size), m, max_interactions,
                lambda depth, size: branch[depth].random(size),
            )
            start += size

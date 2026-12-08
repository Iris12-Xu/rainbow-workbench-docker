"""Fixed-budget samplers for the projected disk in b²/R² and azimuth."""

from math import isqrt

import numpy as np

METHODS = ("iid", "stratified", "sobol_shift", "midpoint_golden")
SOBOL_BITS = 52
BATCH_SIZE = 16_384
SAMPLING_RULE = "midpoint_cos_i_golden_azimuth"
# N 达到 2**26 时，首个中点的 b²=1−(0.5/N)² 在 float64 中会舍入为 1。
MAX_RAYS = 2**26 - 1


def check_ray_count(rays):
    if type(rays) is not int or not 1 <= rays <= MAX_RAYS:
        raise ValueError(f"入射光线数须为 1–{MAX_RAYS:,} 的整数")


def incident_rows(index, rays):
    """按运行中的确定性规则返回指定采样行的 b²、方位角和权重。"""
    cos_i = (index + .5) / rays
    area = 1. - cos_i**2
    phi = 2. * np.pi * np.remainder(index * ((np.sqrt(5.) - 1.) / 2.), 1.)
    weights = 2. * cos_i / rays
    return area, phi, weights


def incident_batches(rays):
    """依次返回起始 ray_id、b²、方位角和入射归一化权重。"""
    check_ray_count(rays)
    for start in range(0, rays, BATCH_SIZE):
        stop = min(start + BATCH_SIZE, rays)
        area, phi, weights = incident_rows(np.arange(start, stop), rays)
        yield start, area, phi, weights


def representative_ray_id(m, order, rays):
    """返回余弦中点最接近指定内反射阶焦散的采样行。"""
    cos_i = np.sqrt((m*m - 1.) / (order * (order + 2)))
    return min(int(rays * cos_i), rays - 1)


def _is_integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _sobol_uint(n):
    """First n two-dimensional Gray-ordered Sobol points, as dyadic integers."""
    # Joe & Kuo, Notes on generating Sobol' sequences, eqs. (2), (4).
    # https://web.maths.unsw.edu.au/~fkuo/sobol/joe-kuo-notes.pdf
    # Dimension 1 uses v_j = 2^(-j). Dimension 2 uses x+1, m_1=1,
    # so v_(j+1) = v_j XOR (v_j >> 1) in a fixed-point word.
    index = np.arange(n, dtype=np.uint64)
    gray = index ^ (index >> 1)
    first = np.zeros(n, dtype=np.uint64)
    second = np.zeros(n, dtype=np.uint64)
    direction_first = direction_second = np.uint64(1 << (SOBOL_BITS-1))
    for bit in range((n-1).bit_length()):
        active = (gray >> bit) & 1
        first ^= active * direction_first
        second ^= active * direction_second
        direction_first = direction_first >> 1
        direction_second = direction_second ^ (direction_second >> 1)
    return first, second


def _stratified(n, rng):
    side = isqrt(n)
    if side*side != n:
        raise ValueError("stratified 的光线数必须是完全平方数")
    a, b = np.divmod(np.arange(n), side)
    jitter = rng.random((n, 2))
    # Preserve the half-open upper boundary if addition rounds a jitter up.
    impact_sq = np.minimum((a+jitter[:, 0])/side, np.nextafter((a+1)/side, 0.))
    angle_fraction = np.minimum((b+jitter[:, 1])/side, np.nextafter((b+1)/side, 0.))
    return impact_sq, angle_fraction


def sample_disk(method, n, seed=None):
    """Return normalized impact squared, azimuth in radians, and incident weights.

    The three randomized methods use uniform projected-disk area and equal
    weights. ``sobol_shift`` uses independent coordinate-wise XOR masks, not
    nested Owen scrambling. The 52-bit cell centers keep rays off boundaries;
    each shifted point is uniform over these discrete centers. Measure errors
    with independent shifts instead of assuming a rate for angular indicators.

    ``midpoint_golden`` replays the existing deterministic cos(i) midpoint rule
    with its 2*cos(i)/n area weights and takes no seed.
    """
    if method not in METHODS:
        raise ValueError(f"未知圆盘采样方法：{method}")
    if not _is_integer(n) or not 1 <= n <= MAX_RAYS:
        raise ValueError(f"入射光线数须为 1–{MAX_RAYS:,} 的整数")
    n = int(n)
    if method == "midpoint_golden":
        if seed is not None:
            raise ValueError("midpoint_golden 是确定性方法，不使用 seed")
        return incident_rows(np.arange(n), n)
    if not _is_integer(seed) or seed < 0:
        raise ValueError("随机采样需要显式的非负整数 seed")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    if method == "iid":
        impact_sq, fraction = rng.random((n, 2)).T
    elif method == "stratified":
        impact_sq, fraction = _stratified(n, rng)
    else:
        if n & (n-1):
            raise ValueError("sobol_shift 的光线数必须是 2 的幂")
        a, b = _sobol_uint(n)
        shifts = rng.integers(1 << SOBOL_BITS, size=2, dtype=np.uint64)
        impact_sq = np.ldexp((a ^ shifts[0]).astype(float) + .5, -SOBOL_BITS)
        fraction = np.ldexp((b ^ shifts[1]).astype(float) + .5, -SOBOL_BITS)
    azimuth = np.minimum(2*np.pi*fraction, np.nextafter(2*np.pi, 0.))
    return impact_sq, azimuth, np.full(n, 1./n)

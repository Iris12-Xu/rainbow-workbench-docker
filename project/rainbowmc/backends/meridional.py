"""阶段 05 的球形子午面后端，使用与三维事件追迹相同的样本。"""

from math import atan2, cos, sin, sqrt
from time import perf_counter

import numpy as np

from ..observables.detector import cone_geometry


def parameters(m, cone, bin_count):
    _, axis, chord_limit, _ = cone_geometry(np.eye(3), *cone)
    return np.array([m, *axis, chord_limit**2, bin_count])


def buffers(n, max_order):
    outgoing = max_order + 2
    return (np.empty((outgoing+1, n, 2)), np.empty((outgoing, n), dtype=np.int32),
            np.empty((outgoing, n), dtype=np.uint8))


def _chunk(samples, params, power, bins, hits, first, stop):
    """按光线写独立输出，供 Python 和 Numba 后端共用。"""
    m, axis_u, axis_v, axis_k, chord_sq, num_bins = params
    one = m/m
    two = one+one
    pi = atan2(one-one, -one)
    last_bin = int(num_bins)-1
    outgoing = len(bins)
    m_sq = m*m
    contrast = (m-one)*(m+one)
    cast = params.dtype.type
    for j in range(first, stop):
        # 从原始双精度 b² 读取擦边余弦，再转换计算精度。
        area = samples[0, j]
        x = cast(sqrt(1.-area))
        b = sqrt(cast(area))
        y = sqrt(cast(1.-area)+contrast)
        inc_twice = two*atan2(b, x)
        refr_twice = two*atan2(b, y)
        azimuth = cast(samples[1, j] if area != 0. else 0.)
        az_cos, az_sin = cos(azimuth), sin(azimuth)
        w = cast(samples[2, j])/two

        a_p = m_sq*x
        sum_s, sum_p = x+y, a_p+y
        ratio_s, ratio_p = (x-y)/sum_s, (a_p-y)/sum_p
        rs, rp = ratio_s*ratio_s, ratio_p*ratio_p
        ts, tp = (two*two*x*y)/(sum_s*sum_s), (two*two*a_p*y)/(sum_p*sum_p)
        power[0, j, 0], power[0, j, 1] = w*rs, w*rp
        remaining_s, remaining_p = w*ts, w*tp
        for path in range(outgoing):
            if path == 0:
                angle = pi-inc_twice
            else:
                angle = refr_twice-inc_twice+cast(path-1)*(refr_twice-pi)
                power[path, j, 0], power[path, j, 1] = remaining_s*ts, remaining_p*tp
                remaining_s *= rs
                remaining_p *= rp
            if area == 0.:
                transverse, longitudinal = cast(0.), one if path % 2 else -one
            else:
                transverse, longitudinal = sin(angle), cos(angle)
            rho = atan2(abs(transverse), -longitudinal)
            bins[path, j] = min(last_bin, int(rho*(num_bins/pi)))
            du = transverse*az_cos-axis_u
            dv = transverse*az_sin-axis_v
            dk = longitudinal-axis_k
            hits[path, j] = du*du+dv*dv+dk*dk <= chord_sq
        power[outgoing, j, 0], power[outgoing, j, 1] = remaining_s, remaining_p


def _numpy(samples, params, power, bins, hits):
    m, axis_u, axis_v, axis_k, chord_sq, num_bins = params
    cast = params.dtype.type
    area, azimuth, weights = samples
    pi = cast(np.pi)
    x, b = np.sqrt(1.-area).astype(cast), np.sqrt(area.astype(cast))
    y = np.sqrt((1.-area).astype(cast)+(m-1)*(m+1))
    inc_twice, refr_twice = 2*np.arctan2(b, x), 2*np.arctan2(b, y)
    axial_ray = area == 0.
    azimuth = np.where(axial_ray, 0., azimuth).astype(cast)
    az_cos, az_sin = np.cos(azimuth), np.sin(azimuth)
    w = weights.astype(cast)/2
    a = np.stack((x, m*m*x), axis=1)
    denom = a+y[:, None]
    reflectance = ((a-y[:, None])/denom)**2
    transmit = 4*a*y[:, None]/(denom*denom)
    power[0] = w[:, None]*reflectance
    remaining = w[:, None]*transmit
    last_bin = int(num_bins)-1
    for path in range(len(bins)):
        if path == 0:
            angle = pi-inc_twice
        else:
            angle = refr_twice-inc_twice+cast(path-1)*(refr_twice-pi)
            power[path] = remaining*transmit
            remaining *= reflectance
        transverse = np.where(axial_ray, cast(0.), np.sin(angle))
        longitudinal = np.where(axial_ray, cast(1. if path % 2 else -1.), np.cos(angle))
        scaled_rho = np.arctan2(abs(transverse), -longitudinal)*(num_bins/pi)
        bins[path] = np.minimum(last_bin, scaled_rho.astype(np.int32))
        du = transverse*az_cos-axis_u
        dv = transverse*az_sin-axis_v
        dk = longitudinal-axis_k
        hits[path] = du*du+dv*dv+dk*dk <= chord_sq
    power[-1] = remaining


def aggregate(power, bins, hits, orders, bin_count):
    path = power.sum(axis=1)
    cone = np.einsum("pnc,pn->pc", power[:-1], hits, optimize=False)
    radial = np.empty((len(orders), bin_count, 2))
    for slot, order in enumerate(orders):
        p = order+1
        for channel in range(2):
            radial[slot, :, channel] = np.bincount(bins[p], weights=power[p, :, channel], minlength=bin_count)
    return {"path": path, "cone": cone, "radial": radial}


class CpuTrace:
    def __init__(self, backend, precision, n, max_order, threads=1):
        self.device_bytes = 0
        self.buffers = buffers(n, max_order)
        self.params_dtype = np.float64 if precision == 64 else np.float32
        self.backend = backend
        if backend == "numpy":
            self.compute = _numpy
            return
        worker = _chunk
        if backend != "python":
            import numba

            worker = numba.njit(_chunk, nogil=True)
        if backend == "numba_multi":
            from concurrent.futures import ThreadPoolExecutor

            self.pool = ThreadPoolExecutor(max_workers=threads)
            self.slices = tuple((i*n//threads, (i+1)*n//threads) for i in range(threads))
            # 单线程编译。并行计时包含任务分派和等待。
            self.prime_worker = lambda samples, params: worker(samples, params, *self.buffers, 0, 0)

            def compute(samples, params, *out):
                jobs = [self.pool.submit(worker, samples, params, *out, start, stop) for start, stop in self.slices]
                for job in jobs:
                    job.result()

            self.compute = compute
        else:
            self.compute = lambda samples, params, *out: worker(samples, params, *out, 0, n)

    def run(self, samples, params):
        start = perf_counter()
        converted = params.astype(self.params_dtype, copy=False)
        self.compute(samples, converted, *self.buffers)
        return 0., perf_counter()-start, 0.

    def prime(self, samples, params):
        if self.backend == "numba_multi":
            self.prime_worker(samples, params.astype(self.params_dtype, copy=False))
        return self.run(samples, params)

    def close(self):
        if self.backend == "numba_multi":
            self.pool.shutdown()

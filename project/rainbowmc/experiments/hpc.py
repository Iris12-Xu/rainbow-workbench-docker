"""在阶段 04 的固定圆盘样本上比较球滴正演后端。"""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import platform
import sys
from threading import Event, Thread
from time import perf_counter

import numpy as np

from ..backends.cuda import CudaTrace, gpu_environment
from ..backends.meridional import CpuTrace, aggregate, parameters
from ..output import write_csv, write_json
from ..provenance import source_revision
from ..raytrace.disk_sampling import sample_disk
from ..references.aperture import reference_probe
from ..references.sphere import sphere_path_power
from .sampling_case import (BIN_WIDTH_DEG, CONE, CONE_CAP, COUNTS, DIRECTION, EDGES, M, MAX_ORDER, ORDERS,
                            RADIAL_CAP, estimate, references)


CASES = tuple((count, MAX_ORDER) for count in COUNTS)+((16384, 2), (16384, 64))
CLOSURE_CAP = 1e-12


def _memory(fn):
    """另跑一次，每毫秒采样当前进程 RSS，包含线程并排除驱动设备内存。"""
    import psutil

    process = psutil.Process()
    baseline = process.memory_info().rss
    peak = [baseline]
    stop = Event()

    def sample():
        while not stop.wait(.001):
            peak[0] = max(peak[0], process.memory_info().rss)

    monitor = Thread(target=sample, daemon=True)
    monitor.start()
    try:
        fn()
        peak[0] = max(peak[0], process.memory_info().rss)
    finally:
        stop.set()
        monitor.join()
    return baseline, peak[0]


def _reference(cap, standard):
    if cap == MAX_ORDER:
        return standard
    orders = [p for p in ORDERS if p <= cap]
    return {"path": sphere_path_power(M, cap), "cone": reference_probe(M, cap, CONE[0], CONE[2])[:-1],
            "radial": standard["radial"][[ORDERS.index(p) for p in orders]]}


def _score(out, ref, original, orders):
    path, cone, radial = (out[k] for k in ("path", "cone", "radial"))
    p2 = orders.index(2)
    ref_p2 = ref["radial"][p2].sum(axis=1)
    radial_error = np.abs(radial[p2].sum(axis=1)-ref_p2).sum()/ref_p2.sum()
    cone_error = abs(cone[2].sum()-ref["cone"][2].sum())
    closure = np.abs(path.sum(axis=0)-.5).max()
    angular_error = np.abs(radial.sum(axis=1)-path[np.array(orders)+1]).max()
    radial_delta = np.abs(radial-original["radial"]).sum(axis=1)/original["radial"].sum(axis=1)
    path_delta = np.abs(path-original["path"])
    cone_delta = np.abs(cone-original["cone"])
    # 保留弱阶的相对检查，近零亦登记绝对差。
    close = (np.all(path_delta <= 1e-10*np.abs(original["path"])+3e-18)
             and np.all(cone_delta <= 1e-10*np.abs(original["cone"])+3e-18)
             and radial_delta.max() <= 1e-10 and max(closure, angular_error) <= CLOSURE_CAP)
    return {"p2_radial_total_l1": float(radial_error), "p1_cone_total_abs": float(cone_error),
            "physical_targets_met": bool(radial_error <= RADIAL_CAP and cone_error <= CONE_CAP),
            "closure_sp_max_abs": float(closure), "radial_sum_max_abs": float(angular_error),
            "path_delta_3d_max_abs": float(path_delta.max()), "cone_delta_3d_max_abs": float(cone_delta.max()),
            "radial_delta_3d_max_sp_l1": float(radial_delta.max()), "same_samples_verified": bool(close)}


def _step(backend, samples, params, orders):
    start = perf_counter()
    h2d, trace, d2h = backend.run(samples, params)
    aggregate_start = perf_counter()
    result = aggregate(*backend.buffers, orders, int(params[-1]))
    end = perf_counter()
    return result, (h2d, trace, d2h, end-aggregate_start, end-start)


def _run_case(n, cap, repeats, threads, library, standard, rng, raw, *, numpy_only=False):
    orders = tuple(p for p in ORDERS if p <= cap)
    sample_start = perf_counter()
    samples = np.stack(sample_disk("midpoint_golden", n))
    sampling = perf_counter()-sample_start
    fingerprint = sha256(samples.astype("<f8", copy=False).tobytes()).hexdigest()
    params = parameters(M, CONE, len(EDGES)-1)
    ref = _reference(cap, standard)
    backends = {}
    if numpy_only:
        recipes = [("numpy", p) for p in (64, 32)]
    else:
        recipes = [(name, 64) for name in ("python", "numpy", "numba", "numba_multi")]
        recipes.extend((name, 32) for name in ("numpy", "numba", "numba_multi"))
    if library is not None:
        recipes.extend(("cuda", p) for p in (64, 32))
    setup = {}
    started = perf_counter()
    original = estimate(samples, orders=orders, max_order=cap)
    setup["numpy_3d", 64] = (0., perf_counter()-started)

    def replay():
        start = perf_counter()
        result = estimate(samples, orders=orders, max_order=cap)
        return result, (None, None, None, None, perf_counter()-start)

    base_key = ("numpy_3d", 64)
    try:
        for name, precision in recipes:
            start = perf_counter()
            if name == "cuda":
                backend = CudaTrace(library, precision, n, cap)
            else:
                backend = CpuTrace(name, precision, n, cap, threads)
            backends[name, precision] = backend
            initialized = perf_counter()
            backend.prime(samples, params)
            setup[name, precision] = (initialized-start, perf_counter()-initialized)
        results = {}
        runs = []
        keys = [base_key, *recipes]
        for repetition in range(repeats):
            for seq, index in enumerate(rng.permutation(len(keys))):
                key = keys[index]
                out, clocks = replay() if key == base_key else _step(backends[key], samples, params, orders)
                if key in results and any(not np.array_equal(out[name], results[key][name]) for name in out):
                    raise FloatingPointError(f"相同输入的重复输出有变化：{key}")
                results[key] = out
                runs.append((key, repetition, seq, clocks))
        if sha256(samples.astype("<f8", copy=False).tobytes()).hexdigest() != fingerprint:
            raise RuntimeError("基准后端改动了输入样本")
        key_prefix = f"n{n}_p{cap}"
        for key, values in ref.items():
            raw[f"{key_prefix}_ref_{key}"] = values
        rows = []
        for key in keys:
            name, precision = key
            values = results[key]
            for observable in ("path", "cone", "radial"):
                raw[f"{key_prefix}_{name}_{precision}_{observable}"] = values[observable]
            if key == base_key:
                rss_start, rss_peak = _memory(replay)
                bin_changes, hit_changes, host_bytes, device_bytes = None, None, None, 0
            else:
                backend = backends[key]
                rss_start, rss_peak = _memory(lambda: _step(backend, samples, params, orders))
                _, baseline_bins, baseline_hits = backends["numpy", 64].buffers
                _, ours_bins, ours_hits = backend.buffers
                bin_changes = int(np.count_nonzero(ours_bins != baseline_bins))
                hit_changes = int(np.count_nonzero(ours_hits != baseline_hits))
                host_bytes = samples.nbytes+params.nbytes+sum(arr.nbytes for arr in backend.buffers)
                device_bytes = backend.device_bytes
            score = _score(values, ref, original, orders)
            score["same_samples_verified"] &= not (bin_changes or hit_changes)
            common = {"rays": n, "max_order": cap, "backend": name, "precision": precision,
                      "threads": threads if name == "numba_multi" else 1}
            clocks = [observed for recorded, _, _, observed in runs if recorded == key]
            medians = [float(np.median(items)) if items[0] is not None else None for items in zip(*clocks)]
            rows.append(common | {"sample_sha256_le_f64": fingerprint, "sampling_s": sampling,
                                  "setup_s": setup[key][0], "first_call_s": setup[key][1],
                                  "host_to_device_s": medians[0], "trace_s": medians[1],
                                  "device_to_host_s": medians[2], "aggregate_s": medians[3],
                                  "total_s": medians[4], "rss_before_replay_bytes": rss_start,
                                  "peak_rss_replay_bytes": rss_peak, "host_buffer_bytes": host_bytes,
                                  "device_buffer_bytes": device_bytes,
                                  "changed_bins_vs_numpy64": bin_changes, "changed_hits_vs_numpy64": hit_changes} | score)
        detailed = [{"rays": n, "max_order": cap, "backend": key[0], "precision": key[1],
                     "repeat": repetition, "position": seq, "host_to_device_s": clocks[0], "trace_s": clocks[1],
                     "device_to_host_s": clocks[2], "aggregate_s": clocks[3], "total_s": clocks[4]}
                    for key, repetition, seq, clocks in runs]
        return rows, detailed
    finally:
        for backend in backends.values():
            backend.close()


def run(output, *, library=None, repeats=5, threads=6, cases=CASES, numpy_only=False):
    if output.exists():
        raise FileExistsError(output)
    if repeats < 3 or threads < 1:
        raise ValueError("至少测三次，线程数须为正")
    if not hasattr(os, "sched_getaffinity"):
        raise OSError("阶段 05 基准在 Linux/WSL 上运行")
    affinity = sorted(os.sched_getaffinity(0))
    if not numpy_only and threads > len(affinity):
        raise ValueError("线程数超出当前进程可用 CPU")
    git = source_revision()
    library_sha256 = sha256(library.read_bytes()).hexdigest() if library is not None else None
    versions = {"numpy": np.__version__, "python": sys.version, "linux": platform.platform()}
    if not numpy_only:
        import numba
        versions["numba"] = numba.__version__
    if library is not None:
        drivers = gpu_environment()["detected"]
        versions["gpu"] = "\n".join(f"{item['name']}, {item['driver']}, {item['mib']} MiB" for item in drivers)
    standard, deltas = references()
    raw, rows, timing = {}, [], []
    seed = 20261201
    rng = np.random.default_rng(seed)
    for n, cap in cases:
        print(f"阶段 05 {n} 条光线 / p={cap}", flush=True)
        block, timings = _run_case(n, cap, repeats, threads, library, standard, rng, raw, numpy_only=numpy_only)
        rows.extend(block)
        timing.extend(timings)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output/"benchmarks.csv", rows)
    write_csv(output/"timings.csv", timing)
    np.savez_compressed(output/"estimates.npz", **raw)
    passed = all(row["same_samples_verified"] for row in rows if row["precision"] == 64)
    write_json(output/"summary.json", {
        "schema_version": 1, "git_head_at_run": git, "versions": versions, "cpu_affinity": affinity,
        "scope": {"m": M, "incidence_direction": DIRECTION, "cone_rho_phi_half_angle_deg": CONE,
                  "radial_orders": ORDERS, "bin_width_deg": BIN_WIDTH_DEG, "sample_method": "midpoint_golden",
                  "cases": cases, "repeats": repeats, "backend_order_seed": seed},
        "budgets": {"p2_total_normalized_radial_l1": RADIAL_CAP, "p1_total_absolute_cone": CONE_CAP,
                    "closure_absolute_sp": CLOSURE_CAP, "same_samples_radial_sp_l1": 1e-10,
                    "same_samples_path_cone": "3e-18 + 1e-10 * absolute same-sample 3D value"},
        "stage04_reference_deltas": deltas, "fp64_same_samples_passed": passed,
        "cuda_measured": library is not None, "cuda_library_sha256": library_sha256,
        "timing": "Interleaved warm wall-clock; sampling, initialization and first execution/JIT separate."
                  " CUDA trace and transfer are synchronous; host reduction is timed for all projected backends."
                  " 3D NumPy estimate reports combined tracing and reduction.",
        "memory": "Additional warm execution per backend, RSS sampled at 1 ms, includes all resident host buffers."
                  " Device bytes are exact array buffers exclusive of CUDA context/runtime overhead."})
    return passed


def configure(parser):
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cuda-library", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--smoke", action="store_true", help="仅跑 1024 光线的项目基线与 NumPy/CUDA")


def execute(args):
    return run(args.out, library=args.cuda_library, repeats=args.repeats, threads=args.threads,
               cases=CASES[:1] if args.smoke else CASES, numpy_only=args.smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    configure(parser)
    raise SystemExit(0 if execute(parser.parse_args()) else 1)


if __name__ == "__main__":
    main()

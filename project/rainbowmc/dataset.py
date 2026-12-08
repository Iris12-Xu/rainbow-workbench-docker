"""保存模拟结果和独立蒙特卡洛抽查的计数、逐光子记录。"""

import json
from time import perf_counter

import numpy as np

from .output import write_csv, write_json
from .physics import Photons, Status, batches, rainbow_angle


def make_edges(width):
    if not np.isfinite(width) or not 0.01 <= width <= 30:
        raise ValueError("分箱宽度须在 [0.01°, 30°] 内")
    bins = round(180 / width)
    if not np.isclose(bins * width, 180, rtol=0, atol=1e-10):
        raise ValueError("分箱宽度必须整除 180°")
    return np.linspace(0, 180, bins + 1)


def labels(cap):
    return ["external", *(f"p{order}" for order in range(cap - 1)), "truncated"]


def collect(m, count, seed, cap, batch_size, checkpoints=()):
    clock = perf_counter()
    columns = Photons(
        np.empty((count, 3), dtype=float),
        np.empty(count, dtype=np.uint8),
        np.empty(count, dtype=np.uint8),
        np.empty(count, dtype=np.uint8),
    )
    timing = {}
    start = 0
    for part in batches(m, count, seed, cap, batch_size, checkpoints):
        stop = start + len(part.status)
        columns.direction[start:stop] = part.direction
        columns.internal_reflections[start:stop] = part.internal_reflections
        columns.status[start:stop] = part.status
        columns.interactions[start:stop] = part.interactions
        timing[stop] = perf_counter() - clock
        start = stop
    return columns, timing


def summarize(photons, count, edges, cap):
    status = photons.status[:count]
    p = photons.internal_reflections[:count]
    exited = status == Status.DROPLET_EXIT
    class_ids = np.where(
        exited, p + 1, np.where(status == Status.TRUNCATED, cap, 0)
    )
    counts = np.bincount(class_ids, minlength=cap + 1)
    hist = np.array([
        np.histogram(rainbow_angle(photons.direction[:count][exited & (p == order)]), edges)[0]
        for order in (1, 2)
    ])
    if len(counts) != cap + 1 or counts.sum() != count:
        raise RuntimeError("路径计数与入射光子数不一致")
    for order in (1, 2):
        expected = counts[order + 1] if order + 2 <= cap else 0
        if hist[order - 1].sum() != expected:
            raise RuntimeError("角度分箱与出射路径计数不一致")
    return hist, counts


def save_photons(path, photons, m, seed, cap, batch_size, edges):
    metadata = {
        "m": m, "n_outside": 1.0, "radius": 1.0,
        "incidence": "+z", "polarization": "S per plane of incidence",
        "max_interactions_including_entry": cap, "batch_size": batch_size,
        "seed": seed, "photons": len(photons.status),
        "rng": "NumPy PCG64 with SeedSequence substreams",
        "statuses": {item.name: int(item) for item in Status},
    }
    # 避免 dataclasses.asdict 对整批光子逐列深拷贝。
    np.savez(
        path, direction=photons.direction, status=photons.status,
        internal_reflections=photons.internal_reflections, interactions=photons.interactions,
        run_json=json.dumps(metadata), edges_deg=edges,
    )

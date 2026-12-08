"""记录球形任务的实测耗时、确定性基线误差与 GPU 环境。"""

import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .backends.cuda import gpu_environment
from .observables.detector import probe
from .observables.far_field import collect
from .output import write_csv, write_summary
from .radial_table import RadialTable, direct_radial
from .references.sphere import sphere_path_power


def _times(call, repeats):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        times.append(perf_counter()-start)
    return {"samples": times, "median_s": float(np.median(times)), "p95_s": float(np.percentile(times, 95))}


def _scene_timings(root):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from .scene_data import SceneData
    from .viewer import draw

    scene = SceneData.open(root)
    if not scene.orders:
        raise ValueError("场景计时至少需要一级虹")
    wave = len(scene.wavelengths_nm)//2
    field = scene.fields(wave)
    figure = Figure(figsize=(10.8, 6), layout="constrained")
    canvas = FigureCanvasAgg(figure)

    def render():
        draw(figure, scene, wave=wave, order=scene.orders[0], step=2, combined=True)
        canvas.draw()

    render()
    with TemporaryDirectory() as folder:
        artifact = Path(folder) / "case.npz"
        disk_write = _times(lambda: np.savez_compressed(artifact, **field), 3)
        size = artifact.stat().st_size

        def read_field():
            with np.load(artifact, allow_pickle=False) as data:
                return [data[key] for key in data.files]

        disk_read = _times(read_field, 5)
    return {"wavelength_nm": scene.wavelengths_nm[wave], "orders": len(scene.orders), "compressed_bytes": size,
            "save_npz": disk_write, "read_npz": disk_read, "open_scene": _times(lambda: SceneData.open(root), 5),
            "cached_render_agg": _times(render, 5)}


def run(output, *, scene_root=None):
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}")
    edges = np.linspace(0., 180., 721)
    indices = np.linspace(1.325, 1.355, 65)
    samples = indices[np.arange(0, 64, 4)] + .37*(indices[1]-indices[0])
    order = 4
    # 热启动同一 NumPy/积分节点缓存。构表耗时单独记账。
    direct_radial(4/3, edges, order)
    start = perf_counter()
    table = RadialTable.build(indices, max_order=order)
    build_s = perf_counter()-start
    rows, direct_times, lookup_times = [], [], []
    for m in samples:
        start = perf_counter()
        reference = direct_radial(m, edges, order)
        direct_times.append(perf_counter()-start)
        start = perf_counter()
        value = table.query(m, edges)
        lookup_times.append(perf_counter()-start)
        expected_sum = reference.sum(axis=-2)
        differences = value-reference
        errors = np.abs(differences).sum(axis=-2)/expected_sum
        for i in range(order):
            for channel, number in enumerate(("S", "P")):
                rows.append({"m": float(m), "order": i+1, "channel": number,
                             "l1_normalized": float(errors[i, channel]),
                             "max_bin_error": float(np.max(np.abs(differences[i, :, channel]))),
                             "power_closure_error": float(abs(value[i, :, channel].sum()-expected_sum[i, channel]))})

    rays = 131_072
    scenario = (4/3, (2., -.7, 3.), rays)
    bench = {"sphere_13_2d": _times(lambda: collect(*scenario, max_order=13, rho_edges=edges), 5),
             "detector_4": _times(lambda: probe(*scenario, 4, 42., 57., 8.), 5),
             "direct_13_radial": _times(lambda: direct_radial(4/3, edges, 13), 5),
             "direct_4_power": _times(lambda: sphere_path_power(4/3, 4), 7)}
    for key, times in (("lookup_4_radial", lookup_times), ("direct_4_radial", direct_times)):
        bench[key] = {"samples": times, "median_s": float(np.median(times)), "p95_s": float(np.percentile(times, 95))}
    interval = bench["direct_4_radial"]["median_s"] - bench["lookup_4_radial"]["median_s"]
    target = .001
    max_l1 = max(row["l1_normalized"] for row in rows)
    report = {"schema_version": 1, "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                                     "system": platform.system(), "processor": platform.processor()},
              "benchmark_scope": "single-process CPU, computation only, no file I/O or GUI",
              "timings": bench, "sphere_rays": rays, "rho_bin_width_deg": .25, "gpu": gpu_environment(),
              "lookup": {"domain": [float(indices[0]), float(indices[-1])], "order": order, "nodes": len(indices),
                         "query_count": len(samples), "build_s": build_s, "max_radial_l1": max_l1,
                         "target_radial_l1": target, "accepted": max_l1 <= target,
                         "break_even_queries": int(np.ceil(build_s/interval)) if interval > 0 else None}}
    if scene_root is not None:
        report["scene"] = _scene_timings(scene_root)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "lookup_errors.csv", rows)
    np.savez_compressed(output / "radial_table.npz", indices=table.indices, coordinates=table.coordinates,
                        normalized_cdf=table.normalized_cdf)
    write_summary(output, report)

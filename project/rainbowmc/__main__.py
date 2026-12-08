"""球形液滴的三维追迹、验证、色散和场景测量。"""

import argparse
import json
import os
from pathlib import Path

# 小型矩阵的单线程基准可减少线程调度开销。环境变量可以覆盖设置。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def simulate(args):
    import numpy as np

    from .dataset import collect, labels, make_edges, save_photons, summarize
    from .output import write_json
    from .physics import _check_parameters
    from .references.sphere import stationary

    _check_parameters(args.m, args.max_interactions)
    if args.photons < 1 or args.batch_size < 1 or args.seed < 0:
        raise ValueError("光子数与批大小必须为正，种子必须非负")
    edges = make_edges(args.bin_width)
    args.out.mkdir(parents=True, exist_ok=False)
    photons, timing = collect(args.m, args.photons, args.seed, args.max_interactions, args.batch_size)
    save_photons(
        args.out / "photons.npz", photons, args.m, args.seed, args.max_interactions, args.batch_size, edges,
    )
    hist, paths = summarize(photons, args.photons, edges, args.max_interactions)
    names = labels(args.max_interactions)
    totals = hist.sum(axis=1, keepdims=True)
    conditional = np.divide(hist, totals, out=np.full(hist.shape, np.nan), where=totals > 0)
    np.savez(
        args.out / "histogram.npz", edges_deg=edges, histogram_counts=hist,
        conditional=conditional, path_counts=paths, path_fractions=paths / args.photons, classes=names,
    )
    write_json(args.out / "summary.json", {
        "m": args.m, "seed": args.seed, "photons": args.photons, "trace_seconds": timing[args.photons],
        "bin_width_deg": args.bin_width, "max_interactions": args.max_interactions,
        "classes": dict(zip(names, map(int, paths))),
        "analytic_stationary_deg": [stationary(args.m, p) for p in (1, 2)],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    single = sub.add_parser("simulate", help="模拟单个折射率并保留原始光子和计数")
    single.add_argument("--m", type=float, required=True)
    single.add_argument("--photons", type=int, default=100_000)
    single.add_argument("--seed", type=int, default=17)
    single.add_argument("--max-interactions", type=int, default=12)
    single.add_argument("--batch-size", type=int, default=50_000)
    single.add_argument("--bin-width", type=float, default=0.5)
    single.add_argument("--out", type=Path, required=True)

    spheroid = sub.add_parser("spheroid", help="计算球形与扁球形液滴的各级虹及三维光路")
    spheroid.add_argument("--m", type=float, default=4 / 3, help="相对折射率")
    spheroid.add_argument("--aspect", type=float, default=0.96, help="扁球的短长轴比")
    spheroid.add_argument("--rays", type=int, default=1_000_000, help="每种液滴的入射采样数")
    spheroid.add_argument("--max-order", type=int, default=4, help="最高内部反射次数，范围 1 到 10")
    spheroid.add_argument("--seed", type=int, default=17)
    spheroid.add_argument("--out", type=Path, required=True)

    sphere = sub.add_parser("sphere", help="输出单色球形液滴光路、角谱和功率账")
    sphere.add_argument("--m", type=float, default=4 / 3, help="相对折射率")
    sphere.add_argument("--direction", type=float, nargs=3, default=(0., 0., 1.), metavar=("X", "Y", "Z"))
    sphere.add_argument("--rays", type=int, default=65_536, help="入射采样数")
    sphere.add_argument("--max-order", type=int, default=4, help="最高内反射次数，默认 4")
    sphere.add_argument("--out", type=Path, required=True)

    spectral = sub.add_parser("spectrum", help="模拟逐波长水滴色散并分别保存光谱功率和显示 RGB")
    spectral.add_argument("--wavelengths", type=float, nargs="+", metavar="NM", help="真空波长，默认 380–780 nm，每 10 nm 一个样本")
    spectral.add_argument("--direction", type=float, nargs=3, default=(0., 0., 1.), metavar=("X", "Y", "Z"))
    spectral.add_argument("--rays", type=int, default=16_384, help="每个波长的入射采样数")
    spectral.add_argument("--max-order", type=int, default=4, help="最高内反射次数，默认 4")
    spectral.add_argument("--out", type=Path, required=True)

    compare = sub.add_parser("compare-spectra", help="用同一水滴响应对照平坦谱和 G173-03 太阳谱")
    compare.add_argument("--run", type=Path, required=True, help="已完成的 spectrum 跑次")
    compare.add_argument("--solar-table", type=Path, required=True, help="原始 G173-03 CSV 或 ZIP")
    compare.add_argument("--out", type=Path, required=True)
    compare.add_argument("--convergence", action="store_true", help="核对三档波长网格并与独立角谱积分比较")
    compare.add_argument("--ray-check", type=Path, help="高光线数的 450/550/650 nm 跑次")

    validate_sphere = sub.add_parser("validate-sphere", help="用独立球形理论验证 1–13 级彩虹")
    validate_sphere.add_argument("--out", type=Path, required=True)

    view = sub.add_parser("view", help="查看已完成的球形单色或多波长跑次")
    view.add_argument("--run", type=Path, required=True)
    view.add_argument("--wavelength", type=float, help="从保存的波长中指定初始值，默认取中间波长")
    view.add_argument("--language", choices=("zh", "en"), default="en", help="交互查看器界面语言")
    view.add_argument("--language-file", type=Path, help=argparse.SUPPRESS)
    view.add_argument("--snapshot", type=Path, help="渲染初始视图到新 PNG 文件")

    detect = sub.add_parser("detect", help="用已保存的入射样本复算圆锥探测器的接收功率")
    detect.add_argument("--run", type=Path, required=True)
    detect.add_argument("--wavelength", type=float, help="指定保存的波长，默认取中间波长")
    detect.add_argument("--rho", type=float, required=True, help="中心虹角，单位度")
    detect.add_argument("--phi", type=float, default=0., help="中心方位角，单位度")
    detect.add_argument("--half-angle", type=float, required=True, help="接收圆锥半开角，单位度")
    detect.add_argument("--out", type=Path, required=True)

    performance = sub.add_parser("benchmark-sphere", help="测量三维追迹、探测器和确定性径向查表")
    performance.add_argument("--out", type=Path, required=True)
    performance.add_argument("--scene", type=Path, help="可选的已完成跑次，用于测量读写和无头渲染")

    sampling = sub.add_parser("study-sampling", help="以独立积分为基准比较球滴入射采样和路径选择")
    sampling.add_argument("--out", type=Path, required=True)
    sampling.add_argument("--counts", type=int, nargs="+", help="从 1024、4096、16384、65536 中选取递增预算")
    sampling.add_argument("--repeats", type=int, default=16, help="每种随机估计量在每个预算下的重复次数")
    sampling.add_argument("--seed", type=int, default=20261201)

    from .experiments import radius_scan

    radius_scan.configure_parser(sub.add_parser("radius-scan", help="生成主虹角扫描并从保存的观测反演半径"))

    args = parser.parse_args()
    try:
        if args.command == "simulate":
            simulate(args)
        elif args.command == "spheroid":
            from .spheroid_study import run
            run(args.m, args.aspect, args.rays, args.max_order, args.seed, args.out)
        elif args.command == "sphere":
            from .observables.far_field import run
            run(args.m, args.direction, args.rays, args.out, max_order=args.max_order)
        elif args.command == "spectrum":
            from .spectrum import DEFAULT_WAVELENGTHS_NM, run
            run(args.wavelengths or DEFAULT_WAVELENGTHS_NM, args.direction, args.rays, args.out, max_order=args.max_order)
        elif args.command == "compare-spectra":
            from .spectral_compare import run
            if not run(args.run, args.solar_table, args.out, convergence=args.convergence, ray_check=args.ray_check):
                parser.exit(1, f"光谱对照超限，详见 {args.out / 'summary.json'}\n")
        elif args.command == "validate-sphere":
            from .experiments.sphere_validation import run
            if not run(args.out):
                parser.exit(1, f"球形验证超限，详见 {args.out / 'summary.json'}\n")
        elif args.command == "view":
            from .viewer import open_window, snapshot
            if args.snapshot is None:
                open_window(args.run, args.wavelength, language=args.language, language_file=args.language_file)
            else:
                snapshot(args.run, args.snapshot, args.wavelength)
        elif args.command == "detect":
            from .scene_data import SceneData
            from .viewer import probe_scene, wavelength_index
            if args.out.exists():
                raise FileExistsError(f"输出文件已存在：{args.out}")
            scene = SceneData.open(args.run)
            result = probe_scene(scene, wavelength_index(scene, args.wavelength), (args.rho, args.phi, args.half_angle))
            result["source_run"] = str(args.run.resolve())
            with args.out.open("x", encoding="utf-8") as handle:
                json.dump(result, handle, ensure_ascii=False, allow_nan=False, indent=2)
                handle.write("\n")
        elif args.command == "benchmark-sphere":
            from .performance import run
            run(args.out, scene_root=args.scene)
        elif args.command == "study-sampling":
            from .experiments.sampling import run
            from .experiments.sampling_case import COUNTS
            run(args.out, counts=args.counts or COUNTS, repeats=args.repeats, seed=args.seed)
        elif args.command == "radius-scan":
            radius_scan.run_cli(args)
    except (ValueError, OSError, FloatingPointError, ImportError) as exc:
        parser.exit(2, f"错误：{exc}\n")


if __name__ == "__main__":
    main()

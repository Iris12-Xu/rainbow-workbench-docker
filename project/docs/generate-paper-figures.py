"""生成论文的架构图及基于既有计时 CSV 的计算效率图。"""

import argparse
from csv import DictReader
from pathlib import Path
from statistics import median

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as PlotPath


def architecture(output, font):
    figure = Figure(figsize=(10.8, 6.0), facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.add_axes((.025, .03, .95, .94), xlim=(-.22, 11.0), ylim=(-1.12, 5.08))
    axis.set_axis_off()
    ink = "#18314a"
    blue, orange = "#26657e", "#905228"

    def box(x, y, width, title, detail, edge, fill, height=.80):
        axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.03,rounding_size=.10",
                                     ec=edge, fc=fill, lw=1.05))
        axis.text(x+width/2, y+height*.66, title, color=edge, fontsize=12, ha="center", va="center",
                  fontproperties=font)
        axis.text(x+width/2, y+height*.27, detail, color=ink, fontsize=9.1, ha="center", va="center",
                  fontproperties=font)

    def arrow(start, end, color):
        axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11,
                                      linewidth=1.0, color=color, shrinkA=2, shrinkB=2))

    def routed_arrow(points, color):
        axis.add_patch(FancyArrowPatch(path=PlotPath(points), arrowstyle="-|>", mutation_scale=11,
                                      linewidth=1.0, color=color))

    box(3.55, 4.15, 3.70, "命令行、实验入口与工作台", "统一传入物理参数、采样设置和观测条件", ink, "#eff3f8")
    rows = (
        (2.88, blue, "#eaf5f9", (("几何正演", "圆盘采样、界面追迹、计算后端"),
                                    ("观测统计", "远场分箱、孔径、滴群像素"),
                                    ("独立验证", "偏向角和分级功率积分"))),
        (1.72, orange, "#fbf2e7", (("波动正演", "Airy、Debye、完整 Mie"),
                                      ("仪器模型", "光谱平均、角响应和扫描"),
                                      ("粒径反演", "残差剖面、噪声对照"))),
    )
    positions = (.30, 4.05, 7.80)
    arrow((3.55, 4.42), (1.70, 3.68), blue)
    routed_arrow([(3.52, 4.72), (.06, 4.72), (.06, 2.12), (.27, 2.12)], orange)
    for y, color, fill, cells in rows:
        for x, (title, detail) in zip(positions, cells):
            box(x, y, 2.70, title, detail, color, fill)
        for x in positions[:-1]:
            arrow((x+2.74, y+.40), (x+3.72, y+.40), color)
    routed_arrow([(10.54, 3.28), (10.77, 3.28), (10.77, .58), (10.54, .58)], blue)
    arrow((9.15, 1.72), (9.15, .99), orange)
    box(.30, .18, 10.20, "版本化结果归档", "摘要 JSON、物理数组 NPZ、表格 CSV 和图件 PNG", ink, "#eff3f8")
    box(3.55, -1.02, 3.70, "结果查看与导出", "校验资产、生成 ZIP", ink, "#eff3f8")
    arrow((5.40, .15), (5.40, -.19), ink)
    figure.savefig(output/"paper-architecture.png", dpi=220)


def benchmarks(results, output, font):
    with (results/"05-hpc-evidence/benchmarks.csv").open(encoding="utf-8-sig") as handle:
        hpc = {row["backend"]: 1000*float(row["total_s"]) for row in DictReader(handle)
               if (row["rays"], row["max_order"], row["precision"]) == ("65536", "13", "64")}
    with (results/"06-surrogate-evidence/timings.csv").open(encoding="utf-8-sig") as handle:
        timings = {}
        for row in DictReader(handle):
            timings.setdefault(row["method"], []).append(1000*float(row["seconds"]))
    figure = Figure(figsize=(9.6, 3.7), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    left, right = figure.subplots(1, 2)
    plots = (
        (left, [hpc[name] for name in ("numpy_3d", "numba_multi", "cuda")],
         ["三维 NumPy", "六线程 Numba", "CUDA"], "光线追迹端到端耗时", "稳态中位数（ms）",
         [20, 50, 100, 200, 400]),
        (right, [median(timings[name]) for name in ("direct", "full_table", "mlp_monotone")],
         ["直接积分", "65 节点查表", "单调 CDF MLP"], "球滴径向角谱查询", "单次查询中位数（ms）",
         [.2, .5, 1, 2, 5, 10, 20, 40]),
    )
    for axis, values, labels, title, xlabel, ticks in plots:
        levels = range(len(labels))
        axis.scatter(values, levels, c=("#5d7187", "#267f88", "#bc7047"), s=56, zorder=3)
        axis.set_xscale("log")
        axis.set_xlim(min(values)*.65, max(values)*2.)
        axis.set_ylim(-.45, len(labels)-.55)
        axis.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
        axis.set_yticks(levels, labels)
        axis.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
        axis.invert_yaxis()
        axis.set_title(title, fontproperties=font, fontsize=12)
        axis.set_xlabel(xlabel, fontproperties=font)
        for level, value in zip(levels, values):
            axis.annotate(f"{value:.3g}", (value, level), xytext=(7, 0), textcoords="offset points",
                          va="center", fontsize=9)
        for tick in axis.get_yticklabels():
            tick.set_fontproperties(font)
        axis.grid(axis="x", alpha=.22)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(output/"paper-benchmarks.png", dpi=220)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--font-file", type=Path, required=True, help="可显示中文的字体文件")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent/"figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    font = FontProperties(fname=args.font_file)
    architecture(args.out, font)
    benchmarks(args.results, args.out, font)


if __name__ == "__main__":
    main()

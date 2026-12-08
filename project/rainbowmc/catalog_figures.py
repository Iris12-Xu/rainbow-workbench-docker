"""Render bilingual versions of the workbench's scientific plots."""

import csv
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path

from PIL import Image


SOURCES = {
    "convergence": "evidence/wave-legendre-crosscheck/summary.json",
    "matrix": "evidence/linewidth-matrix/paired_results.csv",
    "surrogate": "evidence/06-surrogate-evidence/summary.json",
}

LOCALIZED_ARCHIVED_FIGURES = {
    "surrogate": "figures/radial-surrogate-benchmark.png",
}


def render_evidence_figure(path, key, language):
    return render_scientific_figure(key, (path,), language)


def render_scientific_figure(key, paths, language):
    versions = []
    for path in map(Path, paths):
        info = path.stat()
        versions.append((path, info.st_mtime_ns, info.st_size))
    return _render(tuple(versions), key, language)


@lru_cache(maxsize=12)
def _render(versions, key, language):
    from matplotlib import font_manager, rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.text import Text

    family = None
    if language == 0:
        installed = {font.name for font in font_manager.fontManager.ttflist}
        family = next((font for font in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if font in installed), None)

    def tr(zh, en):
        return zh if language == 0 else en

    with rc_context({"font.family": [family, "DejaVu Sans"]} if family else {}):
        figure = Figure(figsize=(10, 4.0) if key == "surrogate" else (10, 5.7), layout="constrained")
        FigureCanvasAgg(figure)
        plots = {"convergence": _convergence, "matrix": _linewidth_matrix, "surrogate": _surrogate}
        paths = tuple(version[0] for version in versions)
        if key in plots:
            plots[key](figure, paths[0], tr)
        else:
            from .localized_physics import PLOTS as physical_plots
            from .localized_estimation import PLOTS as estimation_plots

            (physical_plots | estimation_plots)[key](figure, paths, tr)
        if family:
            for artist in figure.findobj(Text):
                if any("\u4e00" <= char <= "\u9fff" for char in artist.get_text()):
                    artist.set_fontfamily([family, "DejaVu Sans"])
        with BytesIO() as output:
            figure.savefig(output, format="png", dpi=170)
            output.seek(0)
            with Image.open(output) as source:
                return source.copy()


def _surrogate(figure, path, tr):
    summary = json.loads(path.read_text(encoding="utf-8"))
    methods = summary["methods"]
    names = {
        "direct": tr("直接积分", "Direct quadrature"),
        "linear_table": tr("46 节点线性查表", "Linear lookup · 46 nodes"),
        "pchip_table": tr("46 节点 PCHIP 查表", "PCHIP lookup · 46 nodes"),
        "full_table": tr("65 节点完整查表", "Full lookup · 65 nodes"),
        "mlp_linear": tr("线性输出 MLP *", "Linear MLP *"),
        "mlp_monotone": tr("单调 CDF MLP", "Monotone CDF MLP"),
    }
    positions = range(len(names))
    colors = ("#496277", "#327b8c", "#327b8c", "#327b8c", "#b65831", "#675b9a")
    durations = [1000 * methods[name]["median_query_s"] for name in names]
    errors = [100 * methods[name]["worst_l1"] for name in names]
    budget = 100 * summary["decision_thresholds"]["conditional_each_order_sp_l1"]
    test_count = len(summary["split"]["test_block"]) + len(summary["split"]["test_off_node"])
    time_axis, error_axis = figure.subplots(1, 2, sharey=True)
    time_axis.set_xscale("log")
    time_axis.set_xlim(min(durations) * .74, max(durations) * 3.0)
    time_axis.set_title(tr("查询耗时", "Query time"))
    time_axis.set_xlabel(tr("单次查询耗时中位数 (ms，对数刻度)", "Median single-query time (ms, log scale)"))
    time_axis.set_ylabel(tr("方法", "Method"))
    time_axis.set_yticks(positions, list(names.values()))
    time_axis.invert_yaxis()
    error_axis.set_xlim(-budget * .04, max(budget, *errors) * 1.19)
    error_axis.axvline(budget, color="#657481", linestyle="--", linewidth=1,
                       label=tr(f"误差门槛 {budget:g}%", f"{budget:g}% error limit"))
    error_axis.set_title(tr("同一测试集上的误差", "Error on the common test set"))
    error_axis.set_xlabel(tr("最坏归一化径向 L1 误差 (%)", "Worst normalized radial L1 error (%)"))
    error_axis.legend(loc="upper right", frameon=False, fontsize=8)
    for axis, values in ((time_axis, durations), (error_axis, errors)):
        axis.scatter(values, positions, c=colors, s=34, zorder=3)
        for y, value in enumerate(values):
            label = f"{value:.3f}" if axis is time_axis else (f"{value:.2e}" if value < 1e-5 else f"{value:.5f}")
            axis.annotate(label, (value, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
        axis.grid(axis="x", alpha=.18)
    figure.suptitle(tr(f"球滴径向角谱代理 · {test_count} 个测试点，虹级 1–4",
                       f"Radial spectrum surrogates · {test_count} test cases, rainbow orders 1–4"))
    figure.supxlabel(tr("* 线性输出 MLP 出现负的角箱质量。", "* Linear MLP produced negative bin mass."), fontsize=9)


def _convergence(figure, path, tr):
    summary = json.loads(path.read_text(encoding="utf-8"))
    bins = sorted((float(width), info) for width, info in summary["comparisons_by_bin_width_deg"].items())
    widths = [width for width, _ in bins]
    axis = figure.subplots()
    comparisons = (
        ("legendre_refinement", tr("分段 Legendre 加密前后", "Legendre refinement")),
        ("hermite_to_refined_legendre", tr("Hermite 49 点与加密 Legendre", "49-node Hermite vs refined Legendre")),
    )
    for (key, label), color in zip(comparisons, ("#236b86", "#b65831")):
        axis.plot(widths, [100 * info[key]["relative_spatial_l1"] for _, info in bins],
                  "o-", color=color, linewidth=2, label=label)
    budget = 100 * summary["broadband_l1_budget"]
    axis.axhline(budget, color="#576573", linestyle="--", label=tr(f"误差预算 {budget:g}%", f"Error budget {budget:g}%"))
    axis.set_yscale("log")
    axis.set_xticks(widths, [f"{width:g}" for width in widths])
    axis.set(xlabel=tr("角箱宽度 (°)", "Angular bin width (°)"),
             ylabel=tr("宽带角谱相对 L1 差异 (%)", "Relative broadband angular L1 difference (%)"))
    axis.grid(alpha=.18, which="both")
    axis.legend(frameon=False)
    figure.suptitle(tr("宽带雨滴 · 粒径积分交叉核查", "Broadband raindrops · radius quadrature cross-check"))


def _linewidth_matrix(figure, path, tr):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if float(row["snr"]) == 100.]
    responses = sorted({float(row["angular_fwhm_deg"]) for row in rows})
    radii = sorted({float(row["true_radius_um"]) for row in rows})
    axes = figure.subplots(1, len(responses), sharey=True, squeeze=False)[0]
    for axis, response in zip(axes, responses):
        for radius in radii:
            values = sorted((float(row["linewidth_nm"]), float(row["mie_minus_debye_rmse_um"]))
                            for row in rows if float(row["angular_fwhm_deg"]) == response
                            and float(row["true_radius_um"]) == radius)
            axis.plot(*zip(*values), "o-", markersize=3, linewidth=1.6, label=f"{radius:g} µm")
        axis.axhline(0, color="#576573", linestyle="--", linewidth=1)
        axis.set(title=tr(f"角响应宽度 {response:g}°", f"Angular FWHM {response:g}°"),
                 xlabel=tr("光源线宽 (nm)", "Source linewidth (nm)"))
        axis.grid(alpha=.18)
    axes[0].set_ylabel(tr("Mie − Debye 的半径 RMSE (µm)", "Mie − Debye radius RMSE (µm)"))
    axes[-1].legend(title=tr("合成真值半径", "Synthetic true radius"), frameon=False)
    figure.suptitle(tr("多半径线宽对照 · SNR 100，点估计", "Linewidth across radii · SNR 100, point estimates"))

"""Controlled Monte Carlo variance study for the validated sphere geometry."""

from collections.abc import Iterable
from time import perf_counter

import numpy as np

from ..output import write_csv, write_summary
from ..raytrace.disk_sampling import sample_disk
from .sampling_case import (BIN_WIDTH_DEG, CONE, CONE_CAP, COUNTS, DIRECTION, EDGES, M, MAX_ORDER, ORDERS,
                            RADIAL_CAP, estimate, references)


METHODS = ("iid", "stratified", "sobol_shift", "midpoint_golden", "iid_roulette")
CHANNELS = ("S", "P", "total")


def _seed(root, count, replicate, stream):
    return int(np.random.SeedSequence([root, count, replicate, stream]).generate_state(1, dtype=np.uint64)[0])


def _sp_total(data):
    return np.concatenate((data, data.sum(axis=-1, keepdims=True)), axis=-1)


def _scalar_rows(method, n, kind, observed, truth, identifiers):
    rows = []
    samples = _sp_total(observed).transpose(1, 0, 2)
    for obs, sample_table, ref in zip(identifiers, samples, _sp_total(truth)):
        error_table = sample_table-ref
        for j, channel in enumerate(CHANNELS):
            error = error_table[:, j]
            rmse = float(np.sqrt(np.mean(error**2)))
            rows.append({"method": method, "rays": n, "metric": kind, "observable": obs, "channel": channel,
                         "reference_power": float(ref[j]), "mean_error": float(error.mean()), "rmse": rmse,
                         "stdev": float(error.std(ddof=1)) if len(error) > 1 else "",
                         "mean_normalized_l1": "", "rmse_relative": rmse/float(ref[j]) if ref[j] > 0 else "",
                         "zero_estimate_count": int(np.count_nonzero(sample_table[:, j] == 0))})
    return rows


def _rows(method, n, estimate_group, ref):
    slots = [p+1 for p in ORDERS]
    obs = [f"p{p}" for p in ORDERS]
    observed_path = np.stack([r["path"][slots+[-1]] for r in estimate_group])
    observed_cone = np.stack([np.vstack((r["cone"][slots], r["cone"].sum(axis=0))) for r in estimate_group])
    rows = _scalar_rows(method, n, "path_power", observed_path, ref["path"][slots+[-1]], [*obs, "tail"])
    rows.extend(_scalar_rows(method, n, "cone_power", observed_cone,
                             np.vstack((ref["cone"][slots], ref["cone"].sum(axis=0))), [*obs, "all_outgoing"]))
    reference = _sp_total(ref["radial"])
    estimates = _sp_total(np.stack([r["radial"] for r in estimate_group]))
    l1 = np.abs(estimates-reference).sum(axis=-2)/reference.sum(axis=-2)
    for oi, order in enumerate(obs):
        for j, channel in enumerate(CHANNELS):
            values = l1[:, oi, j]
            rows.append({"method": method, "rays": n, "metric": "radial_l1", "observable": order, "channel": channel,
                         "reference_power": float(reference[oi, :, j].sum()), "mean_error": "", "rmse": "",
                         "stdev": float(values.std(ddof=1)) if len(values) > 1 else "",
                         "mean_normalized_l1": float(values.mean()), "rmse_relative": "",
                         "zero_estimate_count": int(np.count_nonzero(estimates[:, oi, :, j].sum(axis=-1) == 0))})
    return rows


def _draw(output, observations, budgets):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    panels = figure.subplots(1, 2)
    for method in METHODS:
        for ax, metric, label, field in ((panels[0], "radial_l1", "p2", "mean_normalized_l1"),
                                        (panels[1], "cone_power", "p1", "rmse")):
            values = [r[field] for r in observations if r["channel"] == "total" and r["method"] == method
                      and r["metric"] == metric and r["observable"] == label]
            ax.loglog(budgets, np.where(np.asarray(values) > 0, values, np.nan), marker="o", label=method)
    for ax, title, ylabel in zip(panels, ("Secondary rainbow radial spectrum", "Primary rainbow in offset cone"),
                                ("Mean normalized L1", "Absolute power RMSE")):
        ax.set(title=title, xlabel="Incident disk positions", ylabel=ylabel)
        ax.grid(which="both", alpha=.22)
    panels[0].legend(frameon=False, fontsize=8)
    figure.savefig(output, dpi=150)


def measured_budgets(observations: Iterable[dict], timing):
    """First measured count meeting the common probe and angular thresholds."""
    thresholds = {("radial_l1", "p2"): RADIAL_CAP, ("cone_power", "p1"): CONE_CAP}
    budgets = {}
    for method in METHODS:
        budgets[method] = {}
        for (metric, obs), cap in thresholds.items():
            field = "mean_normalized_l1" if metric == "radial_l1" else "rmse"
            candidates = [r["rays"] for r in observations if r["method"] == method and r["metric"] == metric
                          and r["observable"] == obs and r["channel"] == "total" and r[field] <= cap]
            n = min(candidates, default=None)
            budgets[method][metric] = {"observable": obs, "target": cap, "first_measured_rays": n,
                                       "median_seconds": timing[method, n] if n is not None else None}
    return budgets


def run(output, *, counts=COUNTS, repeats=16, seed=20261201):
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}")
    counts = tuple(counts)
    if (not counts or counts != tuple(sorted(set(counts))) or not all(n in COUNTS for n in counts)
            or type(repeats) is not int or not 2 <= repeats <= 64 or type(seed) is not int or seed < 0):
        raise ValueError("需要递增的标准样本预算、2–64 次随机重复及非负种子")
    ref, reference_deltas = references()
    observations, executions, raw, timing = [], [], [], {}
    seed_stream = {"iid": 1, "iid_roulette": 1, "stratified": 2, "sobol_shift": 3}
    # Prime code paths so the first measured group does not absorb imports or initialization.
    estimate(sample_disk("iid", 256, 0), roulette_seed=1)
    for n in counts:
        for method in METHODS:
            estimates, elapsed = [], []
            for repeat in range(1 if method == "midpoint_golden" else repeats):
                disk_seed = None if method == "midpoint_golden" else _seed(seed, n, repeat, seed_stream[method])
                roulette_seed = _seed(seed, n, repeat, 4) if method == "iid_roulette" else None
                start = perf_counter()
                samples = sample_disk("iid" if roulette_seed is not None else method, n, disk_seed)
                result = estimate(samples, roulette_seed=roulette_seed)
                elapsed.append(perf_counter()-start)
                estimates.append(result)
                raw.append(result)
                executions.append({"method": method, "rays": n, "repeat": repeat, "disk_seed": disk_seed,
                                   "roulette_seed": roulette_seed, "elapsed_s": elapsed[-1],
                                   "power_closure": result["closure"], "angular_sum_error": result["angular_sum_error"]})
            timing[method, n] = float(np.median(elapsed))
            observations.extend(_rows(method, n, estimates, ref))

    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "observables.csv", observations)
    write_csv(output / "replicates.csv", executions)
    paths = ("external_reflection", *(f"p{p}" for p in range(MAX_ORDER+1)), "tail")
    np.savez_compressed(output / "estimates.npz", rho_edges_deg=EDGES, orders=ORDERS, paths=paths,
                        cone_paths=paths[:-1], channels=["S", "P"],
                        methods=[row["method"] for row in executions], rays=[row["rays"] for row in executions],
                        replicate=[row["repeat"] for row in executions],
                        **{key: np.array([row[key] or 0 for row in executions], dtype=np.uint64)
                           for key in ("disk_seed", "roulette_seed")},
                        **{f"has_{key}": np.array([row[key] is not None for row in executions])
                           for key in ("disk_seed", "roulette_seed")},
                        **{name: np.stack([row[name] for row in raw]) for name in ("path", "cone", "radial")},
                        **{f"reference_{name}": value for name, value in ref.items()})
    _draw(output / "convergence.png", observations, counts)
    write_summary(output, {"schema_version": 1, "configuration": {"m": M, "incidence_direction": list(DIRECTION),
               "detector_rho_azimuth_half_angle_deg": list(CONE), "max_order": MAX_ORDER, "orders": list(ORDERS),
               "counts": list(counts), "rho_bin_width_deg": BIN_WIDTH_DEG, "repeats_random": repeats, "root_seed": seed},
               "sample_definition": "N incident disk positions; S/P each receive half the weight per position",
               "roulette_definition": "paired IID positions, one categorical path per polarization; uses split geometry, not early termination",
               "deterministic_definition": "single deterministic run per budget; errors shown without replicate variance",
               "timing_scope": "CPU sampling, shared tracing and aggregation; fixed group order; excludes file I/O; one timing per deterministic budget",
               "budget_definition": "First measured count meeting each empirical error target; null if none; no guarantee for other counts or seeds",
               "reference_max_abs_difference_64_128": reference_deltas,
               "max_power_closure": max(r["power_closure"] for r in executions),
               "max_angular_sum_error": max(r["angular_sum_error"] for r in executions),
               "first_measured_budget": measured_budgets(observations, timing)})

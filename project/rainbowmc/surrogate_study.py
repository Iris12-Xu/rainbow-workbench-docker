"""用未见折射率检验球滴径向角谱代理。"""

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .output import write_csv, write_json
from .provenance import source_revision
from .radial_mlp import RadialMLP, fit
from .radial_table import TABLE_INDEX_RANGE, TABLE_MAX_ORDER, RadialTable, _caustic, direct_radial
from .references.sphere import sphere_angular_power, sphere_path_power


ANCHORS = np.linspace(*TABLE_INDEX_RANGE, 65)
VALIDATION_BLOCKS = ((1.331, 1.333), (1.346, 1.3475))
TEST_BLOCKS = ((1.3365, 1.339), (1.350, 1.3525))
FINE_EDGES = np.linspace(0., 180., 1441)
GRIDS = {"fine": FINE_EDGES, "coarse": FINE_EDGES[::2], "offset": np.r_[0., FINE_EDGES[1::2], 180.]}
L1_CAP = .001
CLOSURE_CAP = 1e-12
MASS_FLOOR = -1e-12
SEED = 20261201


def _inside(indices, blocks):
    return np.logical_or.reduce([(indices >= lo) & (indices <= hi) for lo, hi in blocks])


def _interior(blocks, count):
    return np.concatenate([lo + (hi-lo)*(np.arange(count)+.375)/count for lo, hi in blocks])


def split():
    blocks = VALIDATION_BLOCKS+TEST_BLOCKS
    off = ANCHORS[:-1:2] + .317*(ANCHORS[1]-ANCHORS[0])
    return {"train": ANCHORS[~_inside(ANCHORS, blocks)], "validation": _interior(VALIDATION_BLOCKS, 7),
            "test_block": _interior(TEST_BLOCKS, 11), "test_off_node": off[~_inside(off, blocks)]}


def _pressure_edges(m, order):
    center = _caustic(m, order)
    return np.r_[0., center-.25, center, center+.25, 180.]


def _project(cumulative, q, m, edge_sets):
    result = {name: np.empty((TABLE_MAX_ORDER, len(edges)-1, 2)) for name, edges in edge_sets[0].items()}
    for p, sets in enumerate(edge_sets, start=1):
        center = _caustic(m, p)
        for name, edges in sets.items():
            delta = edges-center
            offsets = np.sign(delta)*np.sqrt(np.abs(delta)/np.where(delta < 0., center, 180.-center))
            for j in range(2):
                result[name][p-1, :, j] = np.diff(np.interp(offsets, q, cumulative[p-1, j]))
    return result


def _cdf(masses):
    return np.concatenate((np.zeros((*masses.shape[:-1], 1)), np.cumsum(masses, axis=-1)), axis=-1)


def _edge_sets(m):
    return tuple(GRIDS | {"caustic": _pressure_edges(m, p)} for p in range(1, TABLE_MAX_ORDER+1))


def _exact(m, edge_sets, *, degree, steps):
    outputs = {name: [] for name in (*GRIDS, "caustic")}
    path = sphere_path_power(m, TABLE_MAX_ORDER, degree=degree)
    for order, sets in enumerate(edge_sets, start=1):
        merged = np.unique(np.concatenate(tuple(sets.values())))
        powers = sphere_angular_power(m, order, merged, degree=degree, root_steps=steps)
        cumulative = np.vstack((np.zeros(2), np.cumsum(powers, axis=0)))
        for name, edges in sets.items():
            outputs[name].append(np.diff(cumulative[np.searchsorted(merged, edges)], axis=0))
    return {name: np.array(values) for name, values in outputs.items()} | {"path": path}


def _relative_l1(pred, truth, path):
    return np.abs(pred-truth).sum(axis=1)/path


def _cdf_row(table, m):
    return table.interpolate_cdf(m).transpose(0, 2, 1)


def _predicted(cdf, q, m, edge_sets):
    paths = sphere_path_power(m, TABLE_MAX_ORDER)
    projected = _project(cdf, q, m, edge_sets)
    return {key: values*paths[2:-1, None, :] for key, values in projected.items()} | {"path": paths}


def _scores(group, m, label, pred, truth):
    path = truth["path"][2:-1]
    integration = pred["fine"].sum(axis=1)
    full = pred["path"].copy()
    full[2:-1] = integration
    limits = np.max(abs(full.sum(axis=0)-.5))
    power_error = integration-path
    l1 = {key: _relative_l1(pred[key], truth[key], path) for key in GRIDS}
    fine_min = (pred["fine"]/path[:, None, :]).min(axis=1)
    shifted_inconsistency = abs(pred["fine"].reshape(TABLE_MAX_ORDER, -1, 2, 2).sum(axis=2)-pred["coarse"]).max()
    near = pred["caustic"][:, 1:3].sum(axis=1)
    exact_near = truth["caustic"][:, 1:3].sum(axis=1)
    # 单一极值附近，p1 的理论支撑在焦散低角侧，p2 在高角侧。
    forbidden = np.zeros_like(path)
    forbidden[0] = abs(pred["caustic"][0, 2:]).sum(axis=0)
    forbidden[1] = abs(pred["caustic"][1, :2]).sum(axis=0)
    result = []
    for p in range(TABLE_MAX_ORDER):
        center = _caustic(m, p+1)
        fine_centers = (FINE_EDGES[:-1]+FINE_EDGES[1:])/2
        local = abs(fine_centers-center) <= .5
        for j, channel in enumerate(("S", "P")):
            peak = fine_centers[local][np.argmax(pred["fine"][p, local, j])]
            exact_peak = fine_centers[local][np.argmax(truth["fine"][p, local, j])]
            result.append({"split": group, "m": float(m), "method": label, "order": p+1, "channel": channel,
                           "shape_l1_fine": float(l1["fine"][p, j]), "shape_l1_025deg": float(l1["coarse"][p, j]),
                           "shape_l1_offset": float(l1["offset"][p, j]), "power_reference": float(path[p, j]),
                           "power_error": float(power_error[p, j]), "minimum_bin_fraction": float(fine_min[p, j]),
                           "negative_bin_count": int(np.count_nonzero(pred["fine"][p, :, j] < 0.)),
                           "caustic_window_power_reference": float(exact_near[p, j]),
                           "caustic_window_abs_error": float(abs(near[p, j]-exact_near[p, j])),
                           "caustic_window_rel_error": float(abs(near[p, j]-exact_near[p, j])/exact_near[p, j]),
                           "caustic_local_peak_error_deg": float(peak-exact_peak),
                           "forbidden_region_abs_power": float(forbidden[p, j]) if p < 2 else None,
                           "closure_sp_max_abs": float(limits), "fine_to_coarse_max_abs": float(shifted_inconsistency)})
    return result


def _points(indices):
    return [(float(m), _edge_sets(m)) for m in indices]


def _timing(queries, test, methods):
    rows = []
    for repetition in range(3):
        for i, m in enumerate(test):
            for method in np.roll(methods, repetition+i):
                start = perf_counter()
                queries[method](m)
                rows.append({"repeat": repetition, "m": m, "method": method, "seconds": perf_counter()-start})
    return rows


def run(output):
    import scipy
    from scipy.interpolate import PchipInterpolator

    if output.exists():
        raise FileExistsError(output)
    git = source_revision()
    split_sets = split()
    training = split_sets["train"]
    build_start = perf_counter()
    trained_table = RadialTable.build(training)
    data_seconds = perf_counter()-build_start
    masses = np.diff(trained_table.normalized_cdf, axis=2).transpose(0, 1, 3, 2)
    start = perf_counter()
    pchip = PchipInterpolator(training, masses, axis=0, extrapolate=False)
    pchip_seconds = perf_counter()-start
    start = perf_counter()
    dense_table = RadialTable.build(ANCHORS)
    dense_seconds = perf_counter()-start
    q = trained_table.coordinates

    def pchip_cdf(m):
        mass = pchip(m)
        return _cdf(mass/mass.sum(axis=-1, keepdims=True))

    print("06 验证集预计算", flush=True)
    values = _points(split_sets["validation"])
    validations = [(m, sets, _exact(m, sets, degree=192, steps=60)) for m, sets in values]
    candidates = {}
    best = {}
    evaluations = []
    setup = {"direct": 0., "linear_table": data_seconds, "pchip_table": data_seconds+pchip_seconds,
             "full_table": dense_seconds}
    for kind in ("linear", "monotone"):
        best_score = np.inf
        training_seconds = 0.
        for rank, width in ((4, 8), (8, 12)):
            label = f"mlp_{kind}_r{rank}_w{width}"
            print(f"06 训练 {label}", flush=True)
            start = perf_counter()
            model = fit(training, masses, kind=kind, rank=rank, width=width, seed=SEED)
            training_seconds += perf_counter()-start
            candidate_rows = []
            start = perf_counter()
            for m, sets, truth in validations:
                pred = _predicted(_cdf(model.mass(m)), q, m, sets)
                candidate_rows.extend(_scores("validation", m, label, pred, truth))
            training_seconds += perf_counter()-start
            score = max(row["shape_l1_fine"] for row in candidate_rows)
            evaluations.extend(candidate_rows)
            candidates[label] = {"worst_validation_l1": score, "fit": model.fit_info}
            if score < best_score:
                best_score = score
                best[kind] = (label, model)
        setup[f"mlp_{kind}"] = data_seconds+training_seconds

    cdfs = {"linear_table": lambda m: _cdf_row(trained_table, m), "pchip_table": pchip_cdf,
            "full_table": lambda m: _cdf_row(dense_table, m)}
    for kind, (_, model) in best.items():
        cdfs[f"mlp_{kind}"] = lambda m, model=model: _cdf(model.mass(m))
    methods = ["direct", *cdfs]
    raw = {f"indices_{key}": vals for key, vals in split_sets.items()}
    raw["q"] = q
    raw["training_sp_mass"] = masses
    order_rows = []
    reference_check = 0.
    for group, indices in split_sets.items():
        if not group.startswith("test"):
            continue
        print(f"06 评估 {group} {len(indices)}", flush=True)
        kept = {}
        for m, sets in _points(indices):
            truth = _exact(m, sets, degree=192, steps=60)
            direct = _exact(m, sets, degree=128, steps=56)
            ref_path = truth["path"][2:-1]
            reference_check = max(reference_check, max(_relative_l1(direct[g], truth[g], ref_path).max() for g in GRIDS))
            outputs = {"direct": direct} | {name: _predicted(fn(m), q, m, sets) for name, fn in cdfs.items()}
            for name, prediction in outputs.items():
                order_rows.extend(_scores(group, m, name, prediction, truth))
            for name, prediction in (list(outputs.items())+[("truth", truth)]):
                for field, data in prediction.items():
                    kept.setdefault(f"{group}_{name}_{field}", []).append(data)
        raw.update({key: np.array(data) for key, data in kept.items()})

    def timed_query(fn, m):
        path = sphere_path_power(m, TABLE_MAX_ORDER)[2:-1]
        sets = tuple({"coarse": GRIDS["coarse"]} for _ in range(TABLE_MAX_ORDER))
        return _project(fn(m), q, m, sets)["coarse"]*path[:, None, :]

    queries = {name: lambda m, fn=fn: timed_query(fn, m) for name, fn in cdfs.items()}
    queries["direct"] = lambda m: direct_radial(m, GRIDS["coarse"], TABLE_MAX_ORDER)
    queries["linear_table"] = lambda m: trained_table.query(m, GRIDS["coarse"])
    queries["full_table"] = lambda m: dense_table.query(m, GRIDS["coarse"])
    test = np.concatenate((split_sets["test_block"], split_sets["test_off_node"]))
    durations = _timing(queries, test, methods)
    output.mkdir(parents=True, exist_ok=False)
    for kind, (_, model) in best.items():
        artifact = output/f"mlp_{kind}.npz"
        model.save(artifact)
        np.testing.assert_array_equal(model.mass(test[0]), RadialMLP.load(artifact).mass(test[0]))
    write_csv(output/"test_metrics.csv", order_rows)
    write_csv(output/"validation_metrics.csv", evaluations)
    write_csv(output/"timings.csv", durations)
    np.savez_compressed(output/"estimates.npz", **raw)
    statistics = {}
    medians = {name: float(np.median([v["seconds"] for v in durations if v["method"] == name])) for name in methods}
    for name in methods:
        rows = [row for row in order_rows if row["method"] == name]
        l1_max = max(row[key] for row in rows for key in ("shape_l1_fine", "shape_l1_025deg", "shape_l1_offset"))
        neg = min(row["minimum_bin_fraction"] for row in rows)
        closure = max(row["closure_sp_max_abs"] for row in rows)
        saved_s = medians["direct"]-medians[name]
        statistics[name] = {"worst_l1": l1_max, "minimum_bin_fraction": neg, "max_closure_abs": closure,
                            "pass": l1_max <= L1_CAP and neg >= MASS_FLOOR and closure <= CLOSURE_CAP,
                            "median_query_s": medians[name], "setup_s": setup[name],
                            "queries_to_amortize_vs_direct": setup[name]/saved_s if saved_s > 0. else None}
    deterministic = min((medians[k] for k in cdfs if k.endswith("table") and statistics[k]["pass"]), default=medians["direct"])
    deploy = [k for k in cdfs if k.startswith("mlp_") and statistics[k]["pass"] and medians[k] <= .9*deterministic]
    write_json(output/"summary.json", {"schema_version": 1, "git_head_at_run": git, "seed": SEED,
               "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
               "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
               "split": {name: data.tolist() for name, data in split_sets.items()}, "m_domain": TABLE_INDEX_RANGE,
               "validation_blocks": VALIDATION_BLOCKS, "test_blocks": TEST_BLOCKS, "selected_by_validation": {k: v[0] for k, v in best.items()},
               "candidates": candidates, "precision": {"direct_degree": 128, "reference_degree": 192,
               "reference_root_steps": 60, "direct_reference_worst_l1": reference_check},
               "decision_thresholds": {"conditional_each_order_sp_l1": L1_CAP,
               "closure_absolute_sp": CLOSURE_CAP, "minimum_mass_fraction": MASS_FLOOR,
               "maximum_deploy_latency_vs_fastest_passing_table": .9},
               "timing_scope": "Three interleaved warm repeats on both test splits, 0.25 degree grid. Tables and MLP query exact S/P integrated powers. Setup includes training mass generation and validation selection for MLPs, with held-out reference generation outside deployment costs.",
               "methods": statistics, "deploy_candidates": deploy})
    # A negative proxy result is still an accepted comparison when the independent baseline converges.
    return bool(reference_check <= L1_CAP/10 and statistics["direct"]["pass"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    raise SystemExit(0 if run(parser.parse_args().out) else 1)

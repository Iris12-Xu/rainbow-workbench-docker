"""Coordinate-aware plots built from verified scientific arrays."""

from dataclasses import dataclass
import csv

import numpy as np

from .experiments.radius_scan import fit_archive_files


@dataclass(frozen=True)
class Curve:
    key: str
    x: np.ndarray
    y: np.ndarray
    name: tuple[str, str]
    xlabel: tuple[str, str]
    ylabel: tuple[str, str]


RAINBOW_ANGLE = ("虹角 ρ (°)", "Rainbow angle ρ (°)")
SCAN_ANGLE = ("散射角 θ (°)", "Scattering angle θ (°)")
RADIUS = ("候选半径 (µm)", "Candidate radius (µm)")
POWER = ("入射归一功率 / 度", "Incident-normalized power per degree")


def _convergence(workspace, record):
    validation = record["kind"] == "validation"
    filename = "convergence.csv" if validation else "observables.csv"
    if not any(item["path"] == filename for item in record["files"]):
        return []
    groups = {}
    with workspace.artifact(record["id"], filename).open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row["channel"] != "total":
                continue
            if validation:
                if row["case"] != "1" or row["order"] != "2":
                    continue
                width = float(row["bin_width_deg"])
                title = (f"工况 1 · {width:g}° 箱", f"Case 1 · {width:g}° bins")
                error = float(row["radial_l1"])
            else:
                if row["metric"] != "radial_l1" or row["observable"] != "p2":
                    continue
                title = (row["method"], row["method"])
                error = float(row["mean_normalized_l1"])
            groups.setdefault(title, []).append((int(row["rays"]), error))
    curves = []
    for title, points in groups.items():
        counts, errors = np.array(sorted(points)).T
        curves.append(Curve(f"convergence.{title[1]}", counts, errors, title, ("光线数", "Ray count"),
                            ("副虹角谱归一 L1 误差", "Secondary-bow normalized L1 error")))
    return curves


def _radial_curves(edges, powers, paths):
    centers = (edges[1:] + edges[:-1]) / 2
    widths = np.diff(edges)
    for order, zh, en in (("p1", "主虹", "Primary"), ("p2", "副虹", "Secondary")):
        if order in paths:
            spectrum = powers[list(paths).index(order)]
            for label, channel in (("S+P", spectrum.sum(axis=-1)), ("S", spectrum[:, 0]), ("P", spectrum[:, 1])):
                yield Curve(f"{order}.{label}", centers, channel / widths, (f"{zh} {label}", f"{en} {label}"),
                            RAINBOW_ANGLE, POWER)


def _profiles_for_radius_scan(workspace, record_id, summary):
    scan_file, fit_file, _, digest = fit_archive_files(summary)
    workspace._verified_artifact(workspace.get(record_id), scan_file, expected_sha256=digest)
    with np.load(workspace.artifact(record_id, fit_file), allow_pickle=False) as data:
        y_label = ("扫描信号", "Scan signal")
        x = data["theta_deg"]
        chi = data["profile_chi_square"]
        return [Curve("signal", x, data["observed_signal"], ("合成观测", "Synthetic observation"), SCAN_ANGLE, y_label),
                Curve("fitted", x, data["fitted_signal"], ("模板拟合", "Template fit"), SCAN_ANGLE, y_label),
                Curve("residual", x, data["residual"], ("拟合残差", "Fit residual"), SCAN_ANGLE, y_label),
                Curve("chi-square", data["radius_profile_um"], chi - chi.min(),
                      ("半径似然剖面", "Radius likelihood profile"), RADIUS, ("Δχ²", "Δχ²"))]


def load_curves(workspace, record, summary):
    kind, record_id = record["kind"], record["id"]
    if kind in ("validation", "sampling"):
        return _convergence(workspace, record)
    if kind == "radius-scan":
        return _profiles_for_radius_scan(workspace, record_id, summary)
    assets = {"sphere": "far_field.npz", "spectrum": "spectral_power.npz", "mixture": "physical.npz",
              "inverse": "profiles.npz", "calibration-bias": "profiles.npz",
              "scan-compare": "profiles.npz",
              "mie-inversion": "full_scan_profiles.npz"}
    filename = assets.get(kind)
    if filename is None or not any(asset["path"] == filename for asset in record["files"]):
        return []
    with np.load(workspace.artifact(record_id, filename), allow_pickle=False) as data:
        if kind in ("sphere", "spectrum"):
            field = "radial_power_sp" if kind == "sphere" else "integrated_radial_power_sp"
            return list(_radial_curves(data["rho_edges_deg"], data[field], data["paths"]))
        if kind == "mixture":
            edges = data["rho_edges_deg"]
            power = data["broadband_radiant_intensity_sp_w_per_sr"].sum(axis=-1)
            return [Curve(f"mixture.{label}", (edges[1:] + edges[:-1]) / 2, row, (label, label), RAINBOW_ANGLE,
                          ("辐射强度 (W/sr)", "Radiant intensity (W/sr)"))
                    for label, row in zip(data["model_names"].tolist(), power)]
        if kind == "inverse":
            costs = data["profile_chi_square"][0, 0, 0, 0]
            return [Curve("inverse.baseline", data["radius_profile_um"], costs - costs.min(),
                          ("首个合成工况的首份观测", "First synthetic case, first draw"), RADIUS, ("Δχ²", "Δχ²"))]
        if kind == "calibration-bias":
            curves = []
            for i, model in enumerate(data["models"].tolist()):
                costs = data["rss_noiseless"][0, i]
                curves.append(Curve(f"calibration.{i}", data["radius_um"], costs - costs.min(),
                                    (f"{model} 零偏差剖面", f"{model} zero-offset profile"), RADIUS, ("ΔRSS", "ΔRSS")))
                curves.append(Curve(f"calibration.residual.{i}", data["theta_deg"], data["residuals_noiseless"][0, i],
                                    (f"{model} 零偏差残差", f"{model} zero-offset residual"), SCAN_ANGLE,
                                    ("拟合残差", "Fit residual")))
            return curves
        if kind == "scan-compare":
            curves = []
            for i, model in enumerate(data["models"].tolist()):
                costs = data["chi_square"][i]
                curves.append(Curve(f"scan-compare.likelihood.{i}", data["radius_um"], costs - costs.min(),
                                    (f"{model} 似然剖面", f"{model} likelihood profile"), RADIUS, ("Δχ²", "Δχ²")))
                curves.append(Curve(f"scan-compare.residual.{i}", data["theta_deg"], data["residuals"][i],
                                    (f"{model} 残差", f"{model} residual"), SCAN_ANGLE, ("拟合残差", "Fit residual")))
            return curves
        if kind == "mie-inversion":
            radii = data["radius_um"]
            linewidths = data["linewidth_nm"]
            profiles = data["global_rss"]
            return [Curve(f"mie.{index}.{model}", radii, row - row.min(),
                          (f"线宽 {linewidths[index]:g} nm · {model}", f"{linewidths[index]:g} nm linewidth · {model}"),
                          RADIUS, ("ΔRSS", "ΔRSS"))
                    for index in (0, len(linewidths) // 2, len(linewidths) - 1)
                    for model, row in zip(("Debye", "Mie"), profiles[index])]
    return []

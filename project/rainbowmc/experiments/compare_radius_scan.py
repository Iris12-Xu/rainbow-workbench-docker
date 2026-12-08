"""用已校准的同一份角扫描比较 Debye 与完整 Mie 粒径拟合。"""

import csv
from hashlib import sha256
from io import StringIO
import json
from math import ceil, log, sqrt
from pathlib import Path

import numpy as np

from .. import inverse, wave
from ..observables import angular_scan
from ..output import write_csv, write_summary
from ..provenance import source_hashes, source_revision
from . import fit_mie_reference


DEFAULT_RADIUS_STEP_UM = .005
DEFAULT_WAVELENGTH_NODES = 17


def _read_scan(contents, metadata):
    rows = csv.DictReader(StringIO(contents.decode("utf-8-sig")))
    columns = ("theta_deg", "signal", "sigma")
    if (not rows.fieldnames or not set(columns) <= set(rows.fieldnames)
            or len(rows.fieldnames) != len(set(rows.fieldnames))):
        raise ValueError("扫描 CSV 须有唯一的 theta_deg、signal、sigma 列")
    try:
        data = np.array([[float(row[name]) for name in columns] for row in rows], dtype=float)
        observation = metadata["observation"]
        response = metadata["angular_response"]
        spectrum = metadata["laser_spectrum"]
        reference = metadata["reference"]
        if (observation["data_type"] not in ("measured", "synthetic")
                or not isinstance(observation["drop_id"], str) or not observation["drop_id"].strip()
                or observation["drop_id"] != reference["drop_id"]
                or not isinstance(reference["method"], str) or not reference["method"].strip()):
            raise ValueError("须声明观测类型和参考方法，并用同一个 drop_id 配对观测与参考")
        if (metadata["polarization"] != "unpolarized" or response["model"] != angular_scan.DETECTOR_MODEL
                or spectrum["model"] != "gaussian"):
            raise ValueError("比较入口使用非偏振光、一维高斯角响应和高斯光源谱")
        width, radius, uncertainty = (float(spectrum["fwhm_nm"]), float(reference["radius_um"]),
                                      float(reference["standard_uncertainty_um"]))
        if not np.isfinite([width, radius, uncertainty]).all() or width < 0. or min(radius, uncertainty) <= 0.:
            raise ValueError("线宽须为非负，参考半径及其标准不确定度须为正有限值")
        if data.size == 0:
            raise ValueError("扫描 CSV 没有观测行")
        scan = angular_scan.AngularScan(*data.T, metadata["wavelength_nm"], metadata["relative_index"],
                                       response["fwhm_deg"], metadata["signal_unit"], observation["source"])
    except (KeyError, TypeError) as exc:
        raise ValueError("扫描行或校准元数据缺少所需字段") from exc
    return scan, width, radius, uncertainty


def _wavelength_quadrature(wavelength_nm, width_nm, order):
    if type(order) is not int or not 2 <= order <= 128:
        raise ValueError("波长 Gauss–Hermite 阶数须为 2 至 128 的整数")
    if width_nm == 0.:
        return np.array([wavelength_nm]), np.array([1.])
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    wavelengths = wavelength_nm + width_nm / (2 * sqrt(log(2))) * nodes
    if not np.all(np.isfinite(wavelengths) & (wavelengths > 0.)):
        raise ValueError("该高斯光谱的积分节点超出正波长范围")
    return wavelengths, weights / weights.sum()


def _matched_templates(scan, radii, wavelengths, weights, angular_step):
    # 固定 m 时，由尺寸参数等效到中心波长。截面强度仍乘实际 λ² 相对因子。
    ratios = scan.wavelength_nm / wavelengths
    lower, upper = radii[0] * ratios.min(), radii[-1] * ratios.max()
    knots = np.linspace(lower, upper, ceil((upper-lower) / inverse.RADIUS_KNOT_STEP_UM) + 1)
    interpolation, _ = inverse.radius_template_interpolator(
        scan.theta_deg, scan.wavelength_nm, scan.relative_index, fwhm_values_deg=(scan.fwhm_deg,),
        knots_um=knots, step_deg=angular_step)
    debye = np.zeros((len(radii), len(scan.theta_deg)))
    mie = np.zeros_like(debye)
    for ratio, weight in zip(ratios, weights / ratios**2):
        effective = radii * ratio
        debye += weight * interpolation(effective)[:, 0]
        mie += weight * fit_mie_reference._mie_templates(effective, angular_step, normalize=False,
                                                        theta_deg=scan.theta_deg, fwhm_deg=scan.fwhm_deg,
                                                        wavelength_nm=scan.wavelength_nm, m=scan.relative_index)
    return knots, (debye, mie)


def _radius_grid(scan, bounds, step):
    lo, hi = map(float, bounds)
    if not np.isfinite([lo, hi, step]).all() or not 0. < lo < hi or step <= 0.:
        raise ValueError("搜索范围须为正有限递增值，搜索步长须为正有限值")
    intervals = (hi - lo) / step
    if not np.isfinite(intervals) or (intervals + 3) * len(scan.theta_deg) > 10_000_000:
        raise ValueError("半径与角度网格组合过大，请缩小半径搜索范围")
    radii = np.linspace(lo, hi, 2 * max(1, ceil(intervals / 2)) + 1)
    if np.any(np.diff(radii) <= 0.):
        raise ValueError("浮点精度不足以分辨半径搜索网格")
    return radii


def _fit_observation(scan, radii, wavelengths, weights, angular_step, reference):
    knots, templates = _matched_templates(scan, radii, wavelengths, weights, angular_step)
    costs = np.array([inverse.profile_chi_square(template, scan.signal, scan.sigma) for template in templates])
    results, residuals = {}, []
    for label, template, profile in zip(fit_mie_reference.MODELS, templates, costs):
        fit = inverse.summarize_profile(radii, profile)
        fit_radius = fit["best_radius_um"]
        fit["reference_error_um"] = None if fit_radius is None or reference is None else fit_radius - reference
        fit["coarse_grid_best_radius_um"] = inverse.summarize_profile(radii[::2], profile[::2])["best_radius_um"]
        residuals.append(inverse.fitted_residual(template[fit["best_index"]], scan.signal, scan.sigma))
        results[label] = fit
    return knots, costs, results, np.array(residuals)


def compare_saved_synthetic(source, output, *, radius_bounds_um=inverse.RADIUS_DOMAIN_UM,
                            radius_step_um=DEFAULT_RADIUS_STEP_UM, progress=None):
    """Fit both templates to the exact scan stored by a preceding synthetic run."""
    import miepython
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from .radius_scan import fit_archive_files

    source = Path(source)
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    scan_path, _, _, expected = fit_archive_files(summary)
    original_scan = (source / scan_path).read_bytes()
    digest = sha256(original_scan).hexdigest()
    if digest != expected:
        raise ValueError("保存的合成角扫描校验失败")
    scan = angular_scan.AngularScan.from_record(json.loads(original_scan))
    radii = _radius_grid(scan, radius_bounds_um, float(radius_step_um))
    if progress:
        progress(1, 3)
    angular_step = min(.01, scan.fwhm_deg / 6) if scan.fwhm_deg else .01
    reference = summary.get("truth_radius_um")
    knots, costs, results, residuals = _fit_observation(scan, radii, np.array([scan.wavelength_nm]), np.array([1.]),
                                                       angular_step, reference)
    if progress:
        progress(2, 3)
    fitted = scan.signal - residuals
    output = Path(output)
    output.mkdir(parents=True)
    (output / "scan.json").write_bytes(original_scan)
    np.savez_compressed(output / "profiles.npz", models=fit_mie_reference.MODELS, radius_um=radii,
                        debye_radius_knots_um=knots, theta_deg=scan.theta_deg, signal=scan.signal,
                        sigma=scan.sigma, chi_square=costs, fitted=fitted, residuals=residuals)
    write_csv(output / "residuals.csv", [
        {"theta_deg": float(theta), "signal": float(signal), "sigma": float(sigma),
         "debye_fitted": float(df), "mie_fitted": float(mf), "debye_residual": float(dr), "mie_residual": float(mr)}
        for theta, signal, sigma, df, mf, dr, mr in zip(scan.theta_deg, scan.signal, scan.sigma, *fitted, *residuals)
    ])
    figure = Figure(figsize=(9, 7), layout="constrained")
    FigureCanvasAgg(figure)
    observation_axis, residual_axis, likelihood_axis = figure.subplots(3, 1)
    observation_axis.scatter(scan.theta_deg, scan.signal, s=7, c="#587184", label="Synthetic scan")
    for index, (label, color) in enumerate(zip(fit_mie_reference.MODELS, ("#235f86", "#b35626"))):
        observation_axis.plot(scan.theta_deg, fitted[index], label=label, color=color)
        residual_axis.plot(scan.theta_deg, residuals[index], label=label, color=color)
        likelihood_axis.plot(radii, costs[index] - costs[index].min(), label=label, color=color)
    observation_axis.set(ylabel="Scan signal")
    residual_axis.set(xlabel="Scattering angle θ (°)", ylabel="Fit residual")
    likelihood_axis.set(xlabel="Candidate radius (µm)", ylabel="Δχ²")
    for axis in (observation_axis, residual_axis, likelihood_axis):
        axis.legend(frameon=False, fontsize=8)
    figure.savefig(output / "model_comparison.png", dpi=150)
    write_summary(output, {"schema_version": 1, "artifact_type": "saved-synthetic-template-comparison",
                           "observation": {"data_type": "synthetic", "source": scan.source},
                           "observable": "Debye and full Mie fits of one saved synthetic scan",
                           "source_revision": source_revision(), "miepython_version": miepython.__version__,
                           "source_run_id": source.name, "scan_file": "scan.json", "scan_sha256": digest,
                           "reference_radius_um": reference, "radius_bounds_um": list(radius_bounds_um),
                           "radius_step_um": float(np.diff(radii).mean()), "wavelength_nm": scan.wavelength_nm,
                           "angular_fwhm_deg": scan.fwhm_deg, "profile_file": "profiles.npz", "results": results})
    if progress:
        progress(3, 3)


def compare(scan_file, metadata_file, calibration_file, reference_file, output,
            *, radius_bounds_um=inverse.RADIUS_DOMAIN_UM, radius_step_um=DEFAULT_RADIUS_STEP_UM,
            wavelength_nodes=DEFAULT_WAVELENGTH_NODES):
    """保存原始扫描、标定和独立参考的字节级快照，以及两套模板的逐角结果。"""
    import miepython
    import scipy

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    paths = {"scan": Path(scan_file), "metadata": Path(metadata_file),
             "calibration": Path(calibration_file), "reference": Path(reference_file)}
    raw = {key: path.read_bytes() for key, path in paths.items()}
    if not all(raw.values()):
        raise ValueError("须提供非空的扫描、元数据、校准和独立粒径记录")
    metadata = json.loads(raw["metadata"])
    scan, width, reference, uncertainty = _read_scan(raw["scan"], metadata)
    radii = _radius_grid(scan, radius_bounds_um, radius_step_um)
    lo, hi = radii[[0, -1]]
    wavelengths, weights = _wavelength_quadrature(scan.wavelength_nm, width, wavelength_nodes)
    angular_step = min(.01, scan.fwhm_deg / 6) if scan.fwhm_deg else .01
    knots, costs, results, residuals = _fit_observation(scan, radii, wavelengths, weights, angular_step, reference)
    fitted = scan.signal - residuals
    if not np.isfinite(fitted).all():
        raise ValueError("拟合曲线超出浮点范围")

    output.mkdir(parents=True, exist_ok=False)
    (output / "inputs").mkdir()
    records = {}
    for role, contents in raw.items():
        relative = Path("inputs") / f"{role}{paths[role].suffix}"
        (output / relative).write_bytes(contents)
        records[role] = {"file": relative.as_posix(), "source_filename": paths[role].name,
                         "sha256": sha256(contents).hexdigest()}
    write_csv(output / "residuals.csv", [
        {"theta_deg": theta, "signal": signal, "sigma": sigma, "debye_fitted": d_fit, "mie_fitted": m_fit,
         "debye_residual": d_res, "mie_residual": m_res}
        for theta, signal, sigma, d_fit, m_fit, d_res, m_res in zip(scan.theta_deg, scan.signal, scan.sigma,
                                                                 *fitted, *residuals)
    ])
    np.savez_compressed(output / "profiles.npz", models=fit_mie_reference.MODELS, radius_um=radii,
                        debye_radius_knots_um=knots, theta_deg=scan.theta_deg, signal=scan.signal, sigma=scan.sigma,
                        wavelengths_nm=wavelengths, wavelength_weights=weights, chi_square=costs,
                        fitted=fitted, residuals=residuals)
    summary = {
        "schema_version": 1, "artifact_type": "radius_scan_template_comparison", "source_revision": source_revision(),
        "source_files_sha256": source_hashes(__file__, fit_mie_reference.__file__, inverse.__file__, angular_scan.__file__,
                                              wave.__file__),
        "software": {"miepython": miepython.__version__, "scipy": scipy.__version__, "numpy": np.__version__},
        "observation": metadata["observation"], "inputs": records, "reference_radius_um": reference,
        "reference_standard_uncertainty_um": uncertainty, "signal_unit": scan.signal_unit,
        "wavelength_nm": scan.wavelength_nm, "relative_index": scan.relative_index, "linewidth_fwhm_nm": width,
        "angular_fwhm_deg": scan.fwhm_deg, "fit_angular_step_deg": angular_step, "wavelength_nodes": len(wavelengths),
        "radius_step_um": (hi-lo)/(len(radii)-1), "radius_bounds_um": [lo, hi],
        "nominal_95_delta_chi2": inverse.NOMINAL_95_DELTA_CHI2,
        "uncertainty_scope": "Scan noise conditional on fixed calibration and model; reference uncertainty reported separately.",
        "observable": "Weighted angular-scan residuals and radius profile for Debye primary and full Mie",
        "residual_file": "residuals.csv", "profile_file": "profiles.npz", "results": results,
    }
    write_summary(output, summary)
    return summary

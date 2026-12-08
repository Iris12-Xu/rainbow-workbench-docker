"""单滴 Debye 正演、合成探测器角扫描和粒径反演。"""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .. import inverse, wave
from ..observables import angular_scan
from ..output import write_json, write_summary
from ..provenance import source_hashes, source_revision
from ..references import sphere


DEFAULT_RADIUS_UM = 100.37
DEFAULT_WAVELENGTH_NM = 650.
DEFAULT_INDEX = 1.333
DEFAULT_FWHM_DEG = .08
DEFAULT_SIGMA = .01
DEFAULT_SEED = 20261209
THETA_DEG = np.linspace(136., 146., 251)
TRUTH_STEP_DEG = .004
TRUTH_EXTRA_TERMS = 55
BACKGROUND = .04
SIGNAL_UNIT = "peak_normalized_detector_units"
SCAN_ARTIFACT_TYPE = "radius_scan_observation"
FIT_ARTIFACT_TYPE = "radius_scan_fit"
FIT_OBSERVABLE = "Radius profile likelihood for a synthetic angle scan"
DEMO_OBSERVABLE = "Single-drop synthetic angle scan and radius inversion"
FIT_COORDINATES = ("theta_deg", "radius_profile_um")
FIT_METRICS = ("observed_signal", "profile_chi_square")


def fit_archive_files(summary):
    """返回摘要指定的扫描、拟合和图件路径及扫描校验值。"""
    artifact_type = summary.get("artifact_type")
    observation = summary.get("observation")
    if (summary.get("schema_version") != 1 or not isinstance(observation, dict)
            or observation.get("data_type") != "synthetic" or not isinstance(summary.get("fit"), dict)):
        raise ValueError("radius-scan 需要已完成的合成角扫描拟合摘要")
    if artifact_type == FIT_ARTIFACT_TYPE:
        scan_file, fit_file = summary.get("scan_file"), summary.get("fit_file")
        scan_sha = summary.get("scan_sha256")
    elif "artifact_type" not in summary and summary.get("observable") == FIT_OBSERVABLE:
        # 第一版独立拟合把扫描的引用保存在 inputs 中。
        inputs = summary.get("inputs")
        if not isinstance(inputs, dict):
            raise ValueError("旧版独立拟合缺少扫描输入")
        scan_file, fit_file = inputs.get("scan_file"), summary.get("fit_file")
        scan_sha = inputs.get("scan_sha256")
    elif ("artifact_type" not in summary and summary.get("observable") == DEMO_OBSERVABLE
          and summary.get("fit_summary") == "fit/summary.json"):
        scan_file, fit_file = summary.get("scan_file"), "fit/fit.npz"
        scan_sha = summary.get("scan_sha256")
    else:
        raise ValueError("radius-scan 需要支持的角扫描拟合结果类型")
    plot_file = summary.get("plot")
    if (any(not isinstance(path, str) or not path for path in (scan_file, fit_file, plot_file))
            or not isinstance(scan_sha, str) or len(scan_sha) != 64
            or any(char not in "0123456789abcdef" for char in scan_sha)):
        raise ValueError("角扫描拟合摘要缺少有效的文件路径或扫描 SHA-256")
    return scan_file, fit_file, plot_file, scan_sha


def validate_fit_data(scan_bytes, fit_path, summary):
    """校验归档的扫描和拟合数组能共同描述同一次拟合。"""
    record = json.loads(scan_bytes)
    scan = angular_scan.AngularScan.from_record(record)
    if record["observation"] != summary["observation"]:
        raise ValueError("归档扫描和拟合摘要的观测来源不一致")
    try:
        with np.load(fit_path, allow_pickle=False) as archive:
            for name, expected in zip(("theta_deg", "observed_signal", "sigma"), (scan.theta_deg, scan.signal, scan.sigma)):
                if not np.array_equal(archive[name], expected):
                    raise ValueError(f"拟合数组与归档扫描不一致：{name}")
            radii, chi = (archive[name] for name in ("radius_profile_um", "profile_chi_square"))
            if (radii.ndim != 1 or len(radii) < 2 or not np.all(np.isfinite(radii) & (radii > 0.))
                    or not np.all(np.diff(radii) > 0.) or chi.shape != radii.shape
                    or not np.all(np.isfinite(chi) & (chi >= 0.))):
                raise ValueError("拟合半径和 χ² 数组不合法")
            declared = summary["fit"]
            expected = inverse.summarize_profile(radii, chi)
            for key, value in expected.items():
                if key == "nominal_intervals_um":
                    # 旧归档先加共同残差再求交点，允许其舍入差。
                    a, b = np.asarray(declared[key], dtype=float), np.asarray(value, dtype=float)
                    matches = a.shape == b.shape and np.allclose(a, b, rtol=0., atol=1e-9)
                else:
                    matches = type(declared[key]) is type(value) and declared[key] == value
                if not matches:
                    raise ValueError(f"拟合摘要与半径剖面不一致：{key}")
            fitted, residual, template = (archive[key] for key in
                                          ("fitted_signal", "residual", "cross_section_at_best_index_m2_sr"))
            if (any(values.shape != scan.signal.shape or not np.isrealobj(values) or not np.isfinite(values).all()
                    for values in (fitted, residual, template))
                    or not np.array_equal(scan.signal-residual, fitted)):
                raise ValueError("归档中的拟合曲线或残差与扫描不一致")
            whitened = residual/scan.sigma
            from_template = inverse.fitted_residual(template, scan.signal, scan.sigma)
            precision = 1e-12*float(np.max(abs(scan.signal)))
            if not (np.isclose(whitened @ whitened, chi[expected["best_index"]], rtol=1e-10, atol=1e-12)
                    and np.allclose(residual, from_template, rtol=1e-10, atol=precision)):
                raise ValueError("归档中的拟合曲线或模板与 χ² 最小值不一致")
    except (KeyError, TypeError, OSError, EOFError, BadZipFile) as exc:
        raise ValueError("无法读取完整的角扫描拟合数组") from exc


def _report(observable):
    from scipy import __version__ as scipy_version

    return {
        "schema_version": 1, "git_head_at_run": source_revision(),
        "source_files_sha256": source_hashes(__file__, angular_scan.__file__, inverse.__file__, wave.__file__, sphere.__file__),
        "environment": {"numpy": np.__version__, "scipy": scipy_version},
        "observable": observable,
    }


def simulate_scan(output, *, radius_um=DEFAULT_RADIUS_UM, wavelength_nm=DEFAULT_WAVELENGTH_NM, m=DEFAULT_INDEX,
                  fwhm_deg=DEFAULT_FWHM_DEG, sigma=DEFAULT_SIGMA, seed=DEFAULT_SEED, noise=True):
    """保存可独立拟合的扫描及单列的合成真值。"""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    radius_um, wavelength_nm, m, fwhm_deg, sigma = map(float, (radius_um, wavelength_nm, m, fwhm_deg, sigma))
    if not np.isfinite(sigma) or sigma <= 0. or type(seed) is not int or seed < 0:
        raise ValueError("噪声标准差须为正有限数值，种子须为非负整数")
    if type(noise) is not bool:
        raise ValueError("是否加入合成噪声须为布尔值")

    theta = THETA_DEG
    cross_section_sp = wave.primary_cross_section(180.-theta, radius_um, wavelength_nm, m,
                                                  extra_terms=TRUTH_EXTRA_TERMS)
    response = angular_scan.instrument_profile(theta, radius_um, wavelength_nm, m, fwhm_deg=fwhm_deg,
                                               step_deg=TRUTH_STEP_DEG, extra_terms=TRUTH_EXTRA_TERMS)
    peak = response.max()
    if not np.isfinite(peak) or peak <= 0.:
        raise ValueError("该工况的主虹角响应无可归一化的信号")
    clean = response/peak+BACKGROUND
    signal = clean+np.random.default_rng(seed).normal(0., sigma, size=len(theta)) if noise else clean
    scan = angular_scan.AngularScan(theta, signal, np.full(theta.shape, sigma), wavelength_nm, m, fwhm_deg,
                                   SIGNAL_UNIT, "Debye primary and Gaussian angular response")
    record = scan.to_record()

    output.mkdir(parents=True, exist_ok=False)
    scan_file = output/"scan.json"
    write_json(scan_file, record)
    np.savez_compressed(output/"forward.npz", theta_deg=theta, channels=("S", "P"),
                        cross_section_sp_m2_sr=cross_section_sp, response_cross_section_m2_sr=response,
                        noiseless_signal=clean, truth_radius_um=radius_um)
    write_summary(output, {
        **_report("Debye primary cross section and synthetic angle scan"),
        "artifact_type": SCAN_ARTIFACT_TYPE,
        "observation": record["observation"],
        "inputs": {"truth_radius_um": radius_um, "wavelength_nm": wavelength_nm, "relative_index": m,
                   "angular_response": record["angular_response"], "seed": seed, "noise_applied": noise,
                   "noise_sigma": sigma, "background": BACKGROUND, "truth_angular_step_deg": TRUTH_STEP_DEG,
                   "truth_extra_multipoles": TRUTH_EXTRA_TERMS},
        "geometric_primary_theta_deg": 180.-sphere.stationary(m, 1),
        "response_peak_cross_section_m2_sr": float(peak), "signal_unit": SIGNAL_UNIT,
        "scan_file": scan_file.name, "forward_file": "forward.npz",
    })
    return scan_file


def _plot(path, arrays, result, scan):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 7), layout="constrained")
    FigureCanvasAgg(fig)
    scan_ax, residual_ax, likelihood_ax = fig.subplots(3, 1, height_ratios=(2, 1, 2))
    theta = arrays["theta_deg"]
    scan_ax.scatter(theta, arrays["observed_signal"], s=8, alpha=.65, label="Synthetic scan")
    scan_ax.plot(theta, arrays["fitted_signal"], color="#9a3f27", label="Profiled fit")
    theta_caustic = 180.-sphere.stationary(scan.relative_index, 1)
    if theta[0] <= theta_caustic <= theta[-1]:
        scan_ax.axvline(theta_caustic, color="0.5", ls="--", label="Geometrical caustic")
    scan_ax.set(ylabel="Detector signal" if scan.signal_unit == SIGNAL_UNIT else scan.signal_unit)
    scan_ax.legend(frameon=False)
    residual_ax.plot(theta, arrays["residual"]/arrays["sigma"], color="#173e65")
    residual_ax.axhline(0, color="0.5", lw=1)
    residual_ax.set(xlabel="Scattering angle θ (deg)", ylabel="Residual / σ")

    chi = arrays["profile_chi_square"]
    likelihood_ax.plot(arrays["radius_profile_um"], chi-chi.min(), color="#173e65")
    for lo, hi in result["nominal_intervals_um"]:
        likelihood_ax.axvspan(lo, hi, color="#ddaa55", alpha=.3)
    likelihood_ax.axhline(inverse.NOMINAL_95_DELTA_CHI2, color="0.5", ls="--", label="Nominal 95% threshold")
    if result["best_radius_um"] is not None:
        likelihood_ax.axvline(result["best_radius_um"], color="#9a3f27", lw=1,
                              label=f"Best radius {result['best_radius_um']:.2f} µm")
    likelihood_ax.set(xlabel="Radius (µm)", ylabel="Profile Δχ²", yscale="symlog", ylim=(0., None))
    likelihood_ax.legend(frameon=False)
    fig.savefig(path, dpi=150)


def fit_scan(scan_file, output, *, radius_bounds_um=inverse.RADIUS_DOMAIN_UM):
    """仅从保存的扫描文件拟合，并留存实际读取的原始字节。"""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    contents = Path(scan_file).read_bytes()
    record = json.loads(contents)
    scan = angular_scan.AngularScan.from_record(record)
    result, arrays = inverse.fit_radius_scan(scan, radius_bounds_um=radius_bounds_um)
    scan_sha = sha256(contents).hexdigest()

    output.mkdir(parents=True, exist_ok=False)
    (output/"scan.json").write_bytes(contents)
    np.savez_compressed(output/"fit.npz", **arrays)
    _plot(output/"inversion.png", arrays, result, scan)
    summary = {
        **_report(FIT_OBSERVABLE), "artifact_type": FIT_ARTIFACT_TYPE,
        "observation": record["observation"],
        "inputs": {"radius_search_um": list(radius_bounds_um), "wavelength_nm": scan.wavelength_nm,
                   "relative_index": scan.relative_index, "angular_response": record["angular_response"],
                   "signal_unit": scan.signal_unit},
        "nominal_95_delta_chi2": inverse.NOMINAL_95_DELTA_CHI2,
        "scan_file": "scan.json", "scan_sha256": scan_sha, "fit_file": "fit.npz",
        "plot": "inversion.png", "fit": result,
    }
    write_summary(output, summary)
    return summary


def run(output, *, radius_bounds_um=inverse.RADIUS_DOMAIN_UM, **simulation_options):
    """运行完整案例，拟合从磁盘读回刚生成的观测。"""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    scan_file = simulate_scan(output/"simulation", **simulation_options)
    summary = fit_scan(scan_file, output/"fit", radius_bounds_um=radius_bounds_um)
    truth = float(simulation_options.get("radius_um", DEFAULT_RADIUS_UM))
    result = summary["fit"]
    estimate = result["best_radius_um"]
    report = {
        **_report(DEMO_OBSERVABLE), "artifact_type": FIT_ARTIFACT_TYPE,
        "observation": summary["observation"], "truth_radius_um": truth,
        "scan_file": "simulation/scan.json", "fit_file": "fit/fit.npz",
        "fit_summary": "fit/summary.json", "plot": "fit/inversion.png",
        "scan_sha256": summary["scan_sha256"], "fit": result,
        "radius_error_um": None if estimate is None else estimate-truth,
        "truth_in_nominal_intervals": any(lo <= truth <= hi for lo, hi in result["nominal_intervals_um"]),
    }
    write_summary(output, report)
    return report


def configure_parser(parser):
    from .compare_radius_scan import DEFAULT_RADIUS_STEP_UM, DEFAULT_WAVELENGTH_NODES

    commands = parser.add_subparsers(dest="scan_action", required=True)
    simulate = commands.add_parser("simulate", help="生成保存到磁盘的合成角扫描")
    fit = commands.add_parser("fit", help="从已有 scan.json 拟合液滴半径")
    demo = commands.add_parser("demo", help="运行正演、角扫描和读回复算案例")
    compare = commands.add_parser("compare", help="同一份有校准和独立参照的角扫描拟合两种模板")
    for command in (simulate, demo):
        command.add_argument("--radius-um", type=float, default=DEFAULT_RADIUS_UM)
        command.add_argument("--wavelength-nm", type=float, default=DEFAULT_WAVELENGTH_NM)
        command.add_argument("--m", type=float, default=DEFAULT_INDEX, help="已知相对折射率")
        command.add_argument("--fwhm-deg", type=float, default=DEFAULT_FWHM_DEG)
        command.add_argument("--sigma", type=float, default=DEFAULT_SIGMA, help="探测器信号单位下的噪声标准差")
        command.add_argument("--seed", type=int, default=DEFAULT_SEED)
        command.add_argument("--no-noise", action="store_true", help="生成无噪扫描，同时保留拟合参考噪声尺度")
    fit.add_argument("--scan", type=Path, required=True)
    compare.add_argument("--scan", type=Path, required=True)
    compare.add_argument("--metadata", type=Path, required=True)
    compare.add_argument("--calibration", type=Path, required=True)
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--radius-step-um", type=float, default=DEFAULT_RADIUS_STEP_UM)
    compare.add_argument("--wavelength-nodes", type=int, default=DEFAULT_WAVELENGTH_NODES)
    for command in (fit, demo, compare):
        command.add_argument("--radius-range-um", type=float, nargs=2, default=inverse.RADIUS_DOMAIN_UM,
                             metavar=("LOW", "HIGH"))
    for command in (simulate, fit, demo, compare):
        command.add_argument("--out", type=Path, required=True)


def run_cli(args):
    if args.scan_action == "compare":
        from .compare_radius_scan import compare
        compare(args.scan, args.metadata, args.calibration, args.reference, args.out,
                radius_bounds_um=args.radius_range_um, radius_step_um=args.radius_step_um,
                wavelength_nodes=args.wavelength_nodes)
        return
    if args.scan_action == "fit":
        fit_scan(args.scan, args.out, radius_bounds_um=args.radius_range_um)
        return
    options = dict(radius_um=args.radius_um, wavelength_nm=args.wavelength_nm, m=args.m, fwhm_deg=args.fwhm_deg,
                   sigma=args.sigma, seed=args.seed, noise=not args.no_noise)
    if args.scan_action == "simulate":
        simulate_scan(args.out, **options)
    else:
        run(args.out, radius_bounds_um=args.radius_range_um, **options)

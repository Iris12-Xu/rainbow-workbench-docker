"""统一研究工作区，供命令行及桌面界面共用。"""

import argparse
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from tempfile import NamedTemporaryFile
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .provenance import source_revision
from .experiments import calibration_bias, mie_artifacts, radius_scan
from .experiments.sampling_case import COUNTS


LABELS = {
    "sphere": "Single-drop ray tracing", "spectrum": "Single-drop dispersion", "validation": "Independent sphere validation",
    "solar": "Reference solar spectrum", "sampling": "Monte Carlo sampling", "hpc": "CPU and CUDA benchmark",
    "surrogate": "Neural surrogate comparison", "scene": "Observer scene", "wave": "Airy and Debye comparison",
    "mixture": "Broadband rainbow and fogbow", "spheroid": "Spheroid boundary verification",
    "inverse": "Radius inversion", "joint": "Radius-wavelength identifiability", "measured": "External observations",
    "radius-scan": "Single-drop scan and radius fit",
    "scan-compare": "Debye and Mie comparison on one synthetic scan",
    "aperture": "Circular detector aperture",
    "sphere-bench": "Native sphere and lookup benchmark",
    "historical": "Exploratory project history",
    "spheroid-shape": "Spherical and spheroidal drop comparison",
    calibration_bias.KIND: "Virtual calibration bias",
    mie_artifacts.WORKSPACE_KIND: "Full Mie radius and linewidth study",
}
RUN_DEFAULTS = {
    "sphere": {"m": 4/3, "direction": [2., -.7, 3.], "rays": 4096, "max_order": 4},
    "spectrum": {"wavelengths_nm": [450., 550., 650.], "direction": [0., 0., 1.], "rays": 4096, "max_order": 4},
    "validation": {},
    "solar": {"source_run": "", "solar": None},
    "sampling": {"counts": list(COUNTS), "repeats": 16, "seed": 20261201},
    "hpc": {"repeats": 5, "threads": 6, "smoke": False},
    "sphere-bench": {},
    "surrogate": {},
    "spheroid-shape": {"m": 4/3, "aspect": .96, "rays": 1_000_000, "max_order": 4, "seed": 20261201},
    "aperture": {"source_run": "", "wavelength_nm": "", "rho_deg": 42., "phi_deg": 0., "half_angle_deg": 8.},
    "scene": {"solar": None, "wavelength_step_nm": 5., "shape": [132, 200]},
    "wave": {}, "mixture": {"solar": None}, "inverse": {"repeats": 64}, "joint": {},
    "radius-scan": {"fwhm_deg": radius_scan.DEFAULT_FWHM_DEG, "sigma": radius_scan.DEFAULT_SIGMA,
                    "seed": radius_scan.DEFAULT_SEED, "noise": True},
    "scan-compare": {"source_run": "", "radius_bounds_um": [65., 160.], "radius_step_um": .02},
    calibration_bias.KIND: calibration_bias.DEFAULTS,
}
CATALOG = {
    "sphere": "04-regression-sphere", "validation": "04-regression-validate", "solar": "03-solar-verified",
    "sampling": "04-sampling-verified", "hpc": "05-hpc-verified", "surrogate": "06-radial-surrogate",
    "scene": "07-observer-scene", "wave": "08-spherical-verified", "mixture": "08-wave-mixtures-verified",
    "spheroid": "08-spheroid-boundary", "inverse": "09-radius-verified", "joint": "09-inverse-joint-verified",
}
RESULT_ARRAYS = {
    "sphere": ("far_field.npz", ("paths", "rho_edges_deg", "azimuth_edges_deg"),
               ("power_sp", "radial_power_sp", "path_power_sp", "residual_power_sp")),
    "spectrum": ("spectral_power.npz", ("wavelengths_nm", "rho_edges_deg", "paths"),
                 ("radial_power_sp", "integrated_radial_power_sp", "path_power_sp", "residual_power_sp")),
    "scene": ("physical.npz", ("wavelength_nm", "rho_edges_deg", "orders"), ("integrated_power_w", "spectral_power_w")),
    "mixture": ("physical.npz", ("wavelength_nm", "rho_edges_deg", "model_names"), ("broadband_radiant_intensity_sp_w_per_sr",)),
    "inverse": ("profiles.npz", ("theta_deg", "true_radii_um", "fwhm_deg", "snr", "radius_profile_um"), ("profile_chi_square",)),
    "radius-scan": (None, radius_scan.FIT_COORDINATES, radius_scan.FIT_METRICS),
    "scan-compare": ("profiles.npz", ("theta_deg", "radius_um", "models"), ("fitted", "chi_square", "residuals")),
}
DATA_TYPES = {"hpc": "measured_software_timing", "inverse": "synthetic_observation", "joint": "synthetic_observation",
              "radius-scan": "synthetic_observation", mie_artifacts.WORKSPACE_KIND: "synthetic_observation",
              calibration_bias.KIND: "synthetic_observation",
              "historical": "historical_exploratory_evidence",
              "scan-compare": "synthetic_observation",
              "solar": "published_reference_and_simulation", "scene": "synthetic_scene", "measured": "external_measured_observation"}
OBSERVABLES = {"sphere": "Incident-normalized S/P power", "spectrum": "Incident-normalized spectral S/P power",
               "sampling": "Incident-normalized path, aperture and angular-bin power", "hpc": "Seconds and incident-normalized S/P power",
               "surrogate": "Conditioned radial shape and incident-normalized S/P power",
               "inverse": "Synthetic detector signal and profile chi-square", "joint": "Synthetic detector signal and profile chi-square",
               mie_artifacts.WORKSPACE_KIND: "Synthetic angular scan and radius residual sum of squares"}
RUN_ID = re.compile(r"[0-9a-f]{32}")
ASSET_CHUNK = 1024*1024


def _json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path, data):
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(payload, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _digest(path):
    with path.open("rb") as handle:
        return hashlib_digest(handle)


def hashlib_digest(handle, target=None):
    digest = sha256()
    while block := handle.read(ASSET_CHUNK):
        digest.update(block)
        if target is not None:
            target.write(block)
    return digest.hexdigest()


def _date():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _calculation_source():
    root = Path(__file__).resolve().parent
    digest = sha256()
    for source in sorted(root.rglob("*.py")):
        digest.update(source.relative_to(root).as_posix().encode("utf-8")+b"\0")
        digest.update(bytes.fromhex(_digest(source)))
    return digest.hexdigest()


def _assets(root):
    files = []
    for item in sorted(root.rglob("*")):
        if item.is_symlink():
            raise ValueError(f"结果目录包含符号链接：{item.relative_to(root)}")
        if item.is_file():
            files.append({"path": item.relative_to(root).as_posix(), "size": item.stat().st_size, "sha256": _digest(item)})
    return files


def _asset_path(root, key):
    parts = PurePosixPath(key)
    if parts.is_absolute() or not parts.parts or any(p in (".", "..") or "\\" in p or ":" in p for p in parts.parts):
        raise ValueError("归档资产路径无效")
    result = root.joinpath(*parts.parts)
    if not result.resolve().is_relative_to(root.resolve()) or not result.is_file() or result.is_symlink():
        raise ValueError(f"归档资产不存在或超出工作区：{key}")
    return result


def _summary(root, assets):
    content = _asset_path(root, "summary.json").read_bytes()
    digest = sha256(content).hexdigest()
    asset = next((item for item in assets if item["path"] == "summary.json"), None)
    if asset is None or asset["size"] != len(content) or asset["sha256"] != digest:
        raise ValueError("归档时结果摘要发生变化")
    value = json.loads(content.decode("utf-8"))
    if (not isinstance(value, dict)
            or (value.get("schema_version") != 1 and mie_artifacts.legacy_study(value) is None)):
        raise ValueError("结果缺少支持的 summary.json 完成标记")
    return value, digest


def _provenance(kind, summary, summary_sha, *, revision=None):
    env = summary.get("environment")
    env = env if isinstance(env, dict) else {}
    artifact_rev = summary.get("git_head_at_run") or env.get("git_head_at_run") or summary.get("source_revision")
    data_type = DATA_TYPES.get(kind, "numerical_simulation")
    observation = summary.get("observation", {})
    if kind == "measured" and (not isinstance(observation, dict) or observation.get("data_type") != "measured"
                               or not isinstance(observation.get("source"), str) or not observation["source"].strip()):
        raise ValueError("外部实测结果须声明 observation.data_type 和 observation.source")
    if kind != "measured" and isinstance(observation, dict) and observation.get("data_type") == "measured":
        raise ValueError("声明为实测的结果须使用 measured 分类")
    display = summary.get("display", summary.get("colorimetry", summary.get("color")))
    physical = summary.get("physical_output", summary.get("quantity", summary.get("observable", OBSERVABLES.get(kind))))
    provenance = {"data_type": data_type, "source_summary_sha256": summary_sha,
                  "algorithm_revision": artifact_rev or revision,
                  "external_measurement_source": observation.get("source") if kind == "measured" else None,
                  "physical_observable": physical, "display_metadata": display}
    if kind == "historical":
        provenance.update(historical_stage=summary["historical_stage"], historical_title=summary["title"],
                          historical_source_folder=summary["source_folder"])
    return provenance


def _check_result_type(kind, directory, summary, assets):
    if kind == "scan-compare" or summary.get("artifact_type") == "saved-synthetic-template-comparison":
        expected = {"scan.json", "profiles.npz", "model_comparison.png", "residuals.csv"}
        actual = {asset["path"]: asset["sha256"] for asset in assets if asset["size"] > 0}
        if (kind != "scan-compare" or summary.get("artifact_type") != "saved-synthetic-template-comparison"
                or not expected <= actual.keys() or summary.get("scan_sha256") != actual.get("scan.json")):
            raise ValueError("同一角扫描的模型对照须保留原始观测、拟合剖面、逐角残差和图件")
    if kind == "historical" or summary.get("artifact_type") == "historical":
        if kind != "historical" or summary.get("artifact_type") != kind or not summary.get("originals"):
            raise ValueError("历史归档须保留来源和原始文件")
        actual = {asset["path"]: asset["sha256"] for asset in assets}
        if any(actual.get(item["asset"]) != item["sha256"] for item in summary["originals"]):
            raise ValueError("历史文件与来源摘要不一致")
    if kind == calibration_bias.KIND or summary.get("artifact_type") == calibration_bias.KIND:
        expected = {"calibration_metrics.csv", "profiles.npz", "calibration_bias.png"}
        if (kind != calibration_bias.KIND or summary.get("artifact_type") != kind
                or summary.get("data_type") != "synthetic_observation"
                or not expected <= {asset["path"] for asset in assets if asset["size"] > 0}):
            raise ValueError("标定偏差归档须包含合成观测标识、拟合数组、指标和图件")
    mie_study = mie_artifacts.result_study(summary)
    if kind == mie_artifacts.WORKSPACE_KIND or mie_study is not None:
        if kind != mie_artifacts.WORKSPACE_KIND or mie_study is None:
            raise ValueError("完整 Mie 产物与所选的研究结果类别不符")
        mie_artifacts.validate_result(directory, mie_study, {asset["path"] for asset in assets if asset["size"] > 0})
        return
    if kind == "radius-scan":
        scan_file, fit_file, plot_file, scan_sha = radius_scan.fit_archive_files(summary)
        available = {asset["path"] for asset in assets if asset["size"] > 0}
        if not {scan_file, fit_file, plot_file} <= available:
            raise ValueError("角扫描拟合归档缺少扫描、拟合数组或图件")
        contents = _asset_path(directory, scan_file).read_bytes()
        if sha256(contents).hexdigest() != scan_sha:
            raise ValueError("归档扫描的 SHA-256 与拟合摘要不一致")
        radius_scan.validate_fit_data(contents, _asset_path(directory, fit_file), summary)
    elif summary.get("artifact_type") in (radius_scan.FIT_ARTIFACT_TYPE, radius_scan.SCAN_ARTIFACT_TYPE):
        raise ValueError("角扫描产物与所选的研究结果类别不符")


class CalculationCancelled(RuntimeError):
    """A desktop calculation was stopped before its results were published."""


class WorkspaceBusy(RuntimeError):
    """Another process owns a workspace operation lock."""


def _calculate(kind, options, target, *, progress=None):
    if kind == "sphere":
        from .far_field import run
        run(options["m"], options["direction"], options["rays"], target, max_order=options["max_order"])
    elif kind == "spectrum":
        from .spectrum import run
        run(options["wavelengths_nm"], options["direction"], options["rays"], target, max_order=options["max_order"])
    elif kind == "validation":
        from .experiments.sphere_validation import run
        run(target)
    elif kind == "solar":
        from .spectral_compare import run
        run(Path(options["source_run"]), Path(options["solar"]), target)
    elif kind == "sampling":
        from .experiments.sampling import run
        run(target, counts=options["counts"], repeats=options["repeats"], seed=options["seed"])
    elif kind == "hpc":
        from .experiments.hpc import CASES, run
        smoke = options["smoke"]
        run(target, repeats=options["repeats"], threads=options["threads"], cases=CASES[:1] if smoke else CASES,
            numpy_only=smoke)
    elif kind == "sphere-bench":
        from .performance import run
        run(target)
    elif kind == "surrogate":
        from .surrogate_study import run
        run(target)
    elif kind == "spheroid-shape":
        from .spheroid_study import run
        run(options["m"], options["aspect"], options["rays"], options["max_order"], options["seed"], target)
    elif kind == "aperture":
        from .output import write_summary
        from .scene_data import SceneData
        from .viewer import probe_scene, wavelength_index

        scene = SceneData.open(options["source_run"])
        wavelength = float(options["wavelength_nm"]) if options["wavelength_nm"] else None
        aperture = options["rho_deg"], options["phi_deg"], options["half_angle_deg"]
        result = probe_scene(scene, wavelength_index(scene, wavelength), aperture)
        result["source_run_id"] = Path(options["source_run"]).name
        target.mkdir(parents=True)
        write_summary(target, result)
    elif kind == "scene":
        from .scene_study import run
        run(target, options["solar"], wavelength_step_nm=options["wavelength_step_nm"], shape=options["shape"])
    elif kind == "mixture":
        from .wave_mixtures import run
        run(target, options["solar"])
    elif kind == "wave":
        from .wave_study import run
        if not run(target):
            raise FloatingPointError("波动对照未通过既定验收")
    elif kind == "inverse":
        from .inverse_study import run
        if not run(target, repeats=options["repeats"]):
            raise FloatingPointError("单参数反演未通过既定验收")
    elif kind == "joint":
        from .inverse_joint import run
        if not run(target):
            raise FloatingPointError("联合反演未通过比例退化对照")
    elif kind == "radius-scan":
        radius_scan.run(target, **options)
    elif kind == "scan-compare":
        from .experiments.compare_radius_scan import compare_saved_synthetic
        compare_saved_synthetic(options["source_run"], target, radius_bounds_um=options["radius_bounds_um"],
                                radius_step_um=options["radius_step_um"], progress=progress)
    elif kind == calibration_bias.KIND:
        calibration_bias.run(target, progress=progress, **options)


class Workspace:
    def __init__(self, root, *, create=False):
        self.root = Path(root).expanduser().resolve()
        self.manifest = self.root/"workspace.json"
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
            with self._writer():
                if not self.manifest.exists():
                    _write_json(self.manifest, {"schema_version": 1, "created_at": _date(), "records": []})
        self._read()

    @contextmanager
    def _writer(self, lock_name=".writer-lock"):
        with (self.root / lock_name).open("a+b") as handle:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                # msvcrt 允许对文件末端之后的字节范围加锁。
                lock = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                unlock = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                lock = lambda: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                unlock = lambda: fcntl.flock(handle, fcntl.LOCK_UN)
            try:
                lock()
            except OSError as exc:
                raise WorkspaceBusy("另一计算或保存正在写入同一工作区") from exc
            try:
                yield
            finally:
                unlock()

    def _read(self):
        manifest = _json(self.manifest)
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or not isinstance(manifest.get("records"), list):
            raise ValueError("工作区格式不受支持")
        identifiers = set()
        for record in manifest["records"]:
            identifier = record.get("id") if isinstance(record, dict) else None
            if (not isinstance(identifier, str) or not RUN_ID.fullmatch(identifier) or identifier in identifiers
                    or record.get("relative_path") != f"runs/{identifier}" or record.get("kind") not in LABELS
                    or record.get("status") not in ("complete", "failed", "running", "cancelled")
                    or record.get("origin") not in ("generated", "imported") or not isinstance(record.get("label"), str)
                    or not isinstance(record.get("files"), list) or not isinstance(record.get("provenance"), dict)
                    or not isinstance(record.get("inputs"), dict)):
                raise ValueError("工作区包含无效或重复的结果记录")
            identifiers.add(identifier)
        return manifest

    def records(self):
        return self._read()["records"]

    @staticmethod
    def _find(records, identifier):
        for record in records:
            if record["id"] == identifier:
                return record
        raise ValueError(f"找不到结果记录：{identifier}")

    def get(self, identifier):
        return self._find(self.records(), identifier)

    def _path(self, record):
        run_root = self.root/"runs"
        path = run_root/record["id"]
        if run_root.is_symlink() or path.is_symlink() or not path.resolve().is_relative_to(self.root):
            raise ValueError("工作区结果目录超出有效范围")
        return path

    def directory(self, identifier):
        record = self.get(identifier)
        if record["status"] != "complete":
            raise ValueError("只有已完成的记录可以查看物理结果")
        result = self._path(record)
        if _digest(_asset_path(result, "summary.json")) != record["provenance"]["source_summary_sha256"]:
            raise ValueError("结果摘要校验失败")
        if _assets(result) != record["files"]:
            raise ValueError("结果资产校验失败")
        return result

    def artifact(self, identifier, relative):
        return self._verified_artifact(self.get(identifier), relative)

    def _verified_artifact(self, record, relative, *, expected_sha256=None):
        if record["status"] != "complete":
            raise ValueError("只有已完成的记录可以查看物理结果")
        asset = next((item for item in record["files"] if item["path"] == relative), None)
        if asset is None:
            raise ValueError(f"结果未归档此资产：{relative}")
        if expected_sha256 is not None and asset["sha256"] != expected_sha256:
            raise ValueError("归档扫描的 SHA-256 与拟合摘要不一致")
        path = _asset_path(self._path(record), relative)
        if path.stat().st_size != asset["size"] or _digest(path) != asset["sha256"]:
            raise ValueError(f"结果资产校验失败：{relative}")
        return path

    def _new(self, kind, label, origin, inputs, parent=None, *, identifier=None):
        identifier = identifier or uuid4().hex
        return {"id": identifier, "label": str(label or LABELS[kind]), "kind": kind, "origin": origin,
                "relative_path": f"runs/{identifier}", "status": "running", "created_at": _date(),
                "inputs": inputs, "parent_id": parent, "files": [], "provenance": {}}

    def _finish(self, record, directory, *, generated=False):
        record["files"] = _assets(directory)
        summary, digest = _summary(directory, record["files"])
        _check_result_type(record["kind"], directory, summary, record["files"])
        revision = record["provenance"]["calculation_source"]["git_revision"] if generated else None
        record["provenance"] = _provenance(record["kind"], summary, digest, revision=revision)
        record["status"] = "complete"
        record["finished_at"] = _date()

    def attach(self, kind, source, *, label=None):
        if kind not in LABELS:
            raise ValueError(f"不支持的研究结果类别：{kind}")
        source = Path(source).expanduser().resolve(strict=True)
        if not source.is_dir() or self.root.is_relative_to(source) or source.is_relative_to(self.root):
            raise ValueError("须选择工作区之外的已完成结果目录")
        original = _assets(source)
        summary, digest = _summary(source, original)
        _provenance(kind, summary, digest)
        _check_result_type(kind, source, summary, original)
        if kind == "hpc":
            required = {"benchmarks.csv", "timings.csv", "estimates.npz"}
            nonempty = {item["path"] for item in original if item["size"] > 0}
            if not required <= nonempty or type(summary.get("cuda_measured")) is not bool:
                raise ValueError("性能实测归档须包含 benchmarks.csv、timings.csv、estimates.npz 和 CUDA 实测标记")
        with self._writer():
            manifest = self._read()
            record = self._new(kind, label, "imported", {"archived_summary_file": "summary.json"})
            destination = self._path(record)
            manifest["records"].append(record)
            _write_json(self.manifest, manifest)
            try:
                for asset in original:
                    item = destination.joinpath(*PurePosixPath(asset["path"]).parts)
                    item.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(_asset_path(source, asset["path"]), item)
                self._finish(record, destination)
                if record["files"] != original:
                    raise ValueError("导入前后的文件校验值不一致")
                record["provenance"]["import_source_directory"] = str(source)
            except Exception as exc:
                record.update(status="failed", finished_at=_date(), error=f"{type(exc).__name__}: {exc}")
                _write_json(self.manifest, manifest)
                raise
            _write_json(self.manifest, manifest)
        return record

    def _prepare(self, kind, options):
        if kind not in RUN_DEFAULTS:
            raise ValueError(f"当前工作区的计算入口不支持：{kind}")
        selected = {} if options is None else options
        if not isinstance(selected, dict) or selected.keys()-RUN_DEFAULTS[kind].keys():
            raise ValueError("计算参数应为 JSON 对象，且仅包含此计算入口的字段")
        inputs = RUN_DEFAULTS[kind] | selected
        json.dumps(inputs, allow_nan=False)
        if "solar" in inputs and (not isinstance(inputs["solar"], str) or not inputs["solar"].strip()):
            raise ValueError("需要明确的太阳光谱 CSV 或 ZIP 路径")
        if "solar" in inputs:
            inputs["solar"] = str(Path(inputs["solar"]).expanduser().resolve())
        if "source_run" in inputs:
            identifier = inputs["source_run"]
            if not isinstance(identifier, str) or not RUN_ID.fullmatch(identifier):
                raise ValueError("需要一个已完成的来源跑次")
        return inputs

    def _snapshot(self, original, prior=None):
        if prior:
            chosen = _asset_path(self.root, prior["path"])
            if _digest(chosen) != prior["sha256"]:
                raise ValueError("保存的太阳谱输入校验失败")
            return chosen, prior
        chosen = Path(original).expanduser().resolve(strict=True)
        if chosen.suffix.lower() not in (".csv", ".zip"):
            raise ValueError("太阳谱文件须为 CSV 或 ZIP")
        digest = _digest(chosen)
        relative = f"inputs/{digest}{chosen.suffix.lower()}"
        snapshot = self.root/relative
        if snapshot.parent.is_symlink() or not snapshot.parent.resolve().is_relative_to(self.root):
            raise ValueError("太阳谱输入存储目录超出工作区")
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if not snapshot.exists():
            with NamedTemporaryFile(dir=snapshot.parent, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    with chosen.open("rb") as incoming:
                        copied = hashlib_digest(incoming, stream)
                except BaseException:
                    stream.close()
                    temporary.unlink(missing_ok=True)
                    raise
            try:
                if copied != digest:
                    raise ValueError("太阳谱在读取时发生变化")
                os.replace(temporary, snapshot)
            finally:
                temporary.unlink(missing_ok=True)
        if _digest(_asset_path(self.root, relative)) != digest:
            raise ValueError("保存的太阳谱输入校验失败")
        return snapshot, {"path": relative, "sha256": digest, "size": snapshot.stat().st_size}

    def _run_logged(self, manifest, kind, inputs, label, *, parent=None, execute=_calculate, identifier=None):
        if identifier is not None and (not RUN_ID.fullmatch(identifier)
                                       or any(run["id"] == identifier for run in manifest["records"])):
            raise ValueError("运行编号无效或已经使用")
        record = self._new(kind, label, "generated", inputs, parent["id"] if parent else None, identifier=identifier)
        target = self._path(record)
        source_identity = {"git_revision": source_revision(), "python_sources_sha256": _calculation_source(),
                           "python": sys.version.split()[0], "numpy": np.__version__}
        record["provenance"]["calculation_source"] = source_identity
        manifest["records"].append(record)
        _write_json(self.manifest, manifest)
        actual = inputs.copy()
        try:
            if "solar" in actual:
                actual["solar"], record["input_snapshot"] = self._snapshot(actual["solar"], parent.get("input_snapshot") if parent else None)
                _write_json(self.manifest, manifest)
            if "source_run" in actual:
                source = self.get(actual["source_run"])
                allowed = {"solar": ("spectrum",), "scan-compare": ("radius-scan",), "aperture": ("sphere", "spectrum")}[kind]
                if source["kind"] not in allowed:
                    raise ValueError("来源跑次与当前计算不兼容")
                actual["source_run"] = str(self.directory(source["id"]))
            execute(kind, actual, target)
            if _calculation_source() != source_identity["python_sources_sha256"]:
                raise RuntimeError("计算期间项目源码发生变化")
            self._finish(record, target, generated=True)
            record["provenance"]["calculation_source"] = source_identity
        except Exception as exc:
            record["status"] = "cancelled" if isinstance(exc, CalculationCancelled) else "failed"
            record["finished_at"] = _date()
            record["error"] = f"{type(exc).__name__}: {exc}"
            _write_json(self.manifest, manifest)
            raise
        _write_json(self.manifest, manifest)
        return record

    def run(self, kind, options=None, *, label=None, execute=None, identifier=None):
        inputs = self._prepare(kind, options)
        with self._writer():
            return self._run_logged(self._read(), kind, inputs, label, execute=execute or _calculate, identifier=identifier)

    def resume(self, identifier, *, execute=None, new_identifier=None):
        with self._writer():
            manifest = self._read()
            earlier = self._find(manifest["records"], identifier)
            if earlier["origin"] != "generated":
                raise ValueError("继续计算需要工作区保存的计算参数")
            inputs = self._prepare(earlier["kind"], earlier["inputs"])
            if earlier["status"] == "running":
                earlier.update(status="failed", finished_at=_date(), error="Previous computation interrupted")
            return self._run_logged(manifest, earlier["kind"], inputs, earlier["label"], parent=earlier,
                                    execute=execute or _calculate, identifier=new_identifier)

    def recover_interrupted(self):
        """Recover records whose writer no longer holds the workspace lock."""
        with self._writer():
            manifest = self._read()
            interrupted = [run for run in manifest["records"] if run["status"] == "running"]
            if interrupted:
                for run in interrupted:
                    run.update(status="failed", finished_at=_date(), error="Previous computation interrupted")
                _write_json(self.manifest, manifest)

    def compare(self, a_id, b_id):
        records = self.records()
        a, b = self._find(records, a_id), self._find(records, b_id)
        kind = a["kind"]
        if kind != b["kind"] or kind not in RESULT_ARRAYS:
            raise ValueError("定量比较需要两个同类且具有兼容数组的结果")
        if any(record["status"] != "complete" for record in (a, b)):
            raise ValueError("只有已完成的记录可以查看物理结果")
        name, coordinates, metrics = RESULT_ARRAYS[kind]
        scan_sha = None
        if kind == "radius-scan":
            paths = []
            for record in (a, b):
                summary, _ = _summary(self._path(record), record["files"])
                scan_file, fit_file, _, digest = radius_scan.fit_archive_files(summary)
                self._verified_artifact(record, scan_file, expected_sha256=digest)
                if scan_sha is not None and scan_sha != digest:
                    raise ValueError("逐项比较拟合结果需要相同的输入扫描（SHA-256 不同）")
                scan_sha = digest
                paths.append(self._verified_artifact(record, fit_file))
        else:
            paths = [self._verified_artifact(record, name) for record in (a, b)]
            if kind == "scan-compare":
                sums = [_summary(self._path(run), run["files"])[0]["scan_sha256"] for run in (a, b)]
                if sums[0] != sums[1]:
                    raise ValueError("逐项比较拟合结果需要相同的输入扫描（SHA-256 不同）")
                scan_sha = sums[0]
        with np.load(paths[0], allow_pickle=False) as left, np.load(paths[1], allow_pickle=False) as right:
            if any(key not in left or key not in right or not np.array_equal(left[key], right[key]) for key in coordinates):
                raise ValueError("物理数组的坐标或分组不同，不能逐项比较")
            differences = {}
            for key in metrics:
                if key not in left or key not in right:
                    raise ValueError(f"缺少比较所需的物理数组：{key}")
                x, y = left[key], right[key]
                if x.shape != y.shape or not x.size or not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError("物理数组形状不同或包含非有限数值")
                absolute = abs(x-y)
                differences[key] = {"equal": bool(np.array_equal(x, y)), "max_abs_difference": float(absolute.max()),
                                    "sum_abs_difference": float(absolute.sum())}
        same_inputs = None
        if a["origin"] == b["origin"] == "generated":
            same_inputs = (a["inputs"] == b["inputs"]
                           and a.get("input_snapshot", {}).get("sha256") == b.get("input_snapshot", {}).get("sha256"))
        report = {"schema_version": 1, "kind": kind, "record_ids": [a_id, b_id], "same_input_parameters": same_inputs,
                  "coordinate_keys": coordinates, "differences": differences}
        if scan_sha is not None:
            report["scan_sha256"] = scan_sha
        return report

    def export(self, destination, run_ids=None):
        records = self.records()
        selected = ([r for r in records if r["status"] == "complete"] if run_ids is None else
                    [self._find(records, identifier) for identifier in dict.fromkeys(run_ids)])
        if not selected or any(r["status"] != "complete" for r in selected):
            raise ValueError("导出需要至少一个已完成记录")
        dependencies = []
        seen = {r["id"] for r in selected}
        for record in selected:
            source_id = record["inputs"].get("source_run")
            if source_id and source_id not in seen:
                source = self._find(records, source_id)
                if source["status"] != "complete":
                    raise ValueError("导出的结果包含尚未完成的来源跑次")
                dependencies.append(source)
                seen.add(source_id)
        exported = selected + dependencies
        destination = Path(destination).expanduser().absolute()
        resolved = destination.resolve()
        if any(resolved.is_relative_to(self.root/folder) for folder in ("runs", "inputs")):
            raise ValueError("请在运行结果和输入快照目录之外保存导出报告")
        archive = ZipFile(destination, "x", compression=ZIP_DEFLATED)
        try:
            with archive:
                inputs = {r["input_snapshot"]["path"]: r["input_snapshot"] for r in exported if "input_snapshot" in r}
                report = {"schema_version": 1, "workspace_created_at": self._read()["created_at"],
                          "exported_at": _date(), "records": selected, "input_snapshots": list(inputs.values()),
                          "archive_paths": "artifacts/<record-id>/<asset path>; input snapshots under inputs/"}
                if dependencies:
                    report["dependency_records"] = dependencies
                archive.writestr("report.json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
                files = [(self.root, key, input_file) for key, input_file in inputs.items()]
                files.extend((self._path(record), f"artifacts/{record['id']}/{file['path']}", file)
                             for record in exported for file in record["files"])
                for root, name, file in files:
                    path = _asset_path(root, file["path"])
                    with path.open("rb") as source, archive.open(name, "w") as target:
                        digest = hashlib_digest(source, target)
                    if digest != file["sha256"] or path.stat().st_size != file["size"]:
                        raise ValueError(f"归档资产校验失败：{file['path']}")
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    commands.add_parser("list")
    commands.add_parser("gui")
    run = commands.add_parser("run")
    run.add_argument("kind", choices=RUN_DEFAULTS)
    run.add_argument("--options", default="{}", help="JSON object")
    run.add_argument("--label")
    attach = commands.add_parser("attach")
    attach.add_argument("kind", choices=LABELS)
    attach.add_argument("source", type=Path)
    attach.add_argument("--label")
    catalog = commands.add_parser("catalog")
    catalog.add_argument("results_root", type=Path)
    resume = commands.add_parser("resume")
    resume.add_argument("id")
    compare = commands.add_parser("compare")
    compare.add_argument("a")
    compare.add_argument("b")
    export = commands.add_parser("export")
    export.add_argument("destination", type=Path)
    export.add_argument("ids", nargs="*")
    args = parser.parse_args()
    try:
        workspace = Workspace(args.workspace, create=args.command in ("init", "gui"))
        if args.command == "gui":
            from .workspace_ui import main as gui
            gui(workspace.root)
            return
        if args.command in ("init", "list"):
            value = workspace.records()
        elif args.command == "run":
            with redirect_stdout(sys.stderr):
                value = workspace.run(args.kind, json.loads(args.options), label=args.label)
        elif args.command == "attach":
            value = workspace.attach(args.kind, args.source, label=args.label)
        elif args.command == "catalog":
            existing = [r["provenance"].get("import_source_directory") for r in workspace.records() if r["origin"] == "imported"]
            available = {kind: args.results_root/name for kind, name in CATALOG.items()}
            missing = [name for name, src in available.items() if not (src/"summary.json").is_file()]
            if missing:
                raise FileNotFoundError(f"研究结果目录缺少完成记录：{', '.join(missing)}")
            value = [workspace.attach(kind, src) for kind, src in available.items() if str(src.resolve()) not in existing]
        elif args.command == "resume":
            with redirect_stdout(sys.stderr):
                value = workspace.resume(args.id)
        elif args.command == "compare":
            value = workspace.compare(args.a, args.b)
        else:
            value = str(workspace.export(args.destination, args.ids or None))
        print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError, FloatingPointError, ImportError) as exc:
        parser.exit(1, f"{type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()

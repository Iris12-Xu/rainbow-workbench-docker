"""Import identifiable early coursework runs as separately labeled evidence."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .output import write_summary


HISTORY = (
    ("smoke_v1", "初版光子追迹试跑", "Initial photon-tracing smoke run", "exploratory", ("summary.json",)),
    ("course_v1", "早期 MLP 与线性插值对照", "Early MLP and linear interpolation", "exploratory",
     ("config.json", "completed.json", "evaluation.csv", "timings.csv")),
    ("alignment_v2", "峰位对齐探索", "Exploratory peak alignment", "exploratory",
     ("shape_checks_summary.csv", "test_support.csv", "timings.csv")),
    ("validation_diagnosis_v2", "角谱峰位偏差诊断", "Angular peak alignment diagnostics", "diagnostic",
     ("method.json", "summary.csv")),
    ("task_split_v3", "分任务模型验证集对照", "Split-model validation study", "validation_only",
     ("protocol.json", "validation_completed.json", "validation_summary.csv")),
    ("local_regression_v4", "局部回归与新测试集复核", "Local regression on a fresh test set", "held_out_followup",
     ("protocol.json", "fresh_test/completed.json", "fresh_test/evaluation_summary.csv", "fresh_test/paired_differences.csv")),
)


def import_history(workspace, archive_root):
    archive_root = Path(archive_root).resolve(strict=True)
    existing = {
        record["provenance"].get("source_summary_sha256")
        for record in workspace.records() if record["kind"] == "historical"
    }
    imported = []
    for folder, zh, en, stage, names in HISTORY:
        paths = [archive_root.joinpath(folder, name) for name in names]
        if any(not path.is_file() or not path.resolve().is_relative_to(archive_root) for path in paths):
            continue
        with TemporaryDirectory() as temporary:
            bundle = Path(temporary)
            details = []
            for name, source in zip(names, paths):
                relative = Path("original") / name
                destination = bundle / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                content = source.read_bytes()
                destination.write_bytes(content)
                details.append({"original_path": f"{folder}/{name}", "asset": relative.as_posix(),
                                "sha256": sha256(content).hexdigest()})
            write_summary(bundle, {"schema_version": 1, "artifact_type": "historical", "historical_stage": stage,
                                   "title": {"zh": zh, "en": en}, "source_folder": folder, "originals": details})
            archive_digest = sha256((bundle / "summary.json").read_bytes()).hexdigest()
            if archive_digest not in existing:
                imported.append(workspace.attach("historical", bundle, label=en))
                existing.add(archive_digest)
    return imported

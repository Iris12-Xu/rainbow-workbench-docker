"""完整 Mie 研究的输入快照和结果归档约定。"""

from hashlib import file_digest
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from ..output import write_summary


ARTIFACT_TYPE = "mie_radius_study"
WORKSPACE_KIND = "mie-inversion"
STUDIES = {
    "mismatch": ("angle_and_radius_profiles.npz", "radius_residuals.png", "radius_grid_um", "rss",
                 {"wide_case", "sensitivity_at_136_82_um", "known_wavelength_nm"}),
    "templates": ("paired_fits.npz", "template_residuals.png", "candidate_radius_um", "rss",
                  {"noiseless_grid_rss", "refined_mie_radius_um", "input_sha256"}),
    "linewidth": ("linewidth_fits.npz", "linewidth_residuals.png", "radius_um", "noiseless_rss",
                  {"linewidth_diagnostics", "paired_noise_results", "input_sha256"}),
    "transition": ("transition_profiles.npz", "linewidth_transition.png", "radius_um", "global_rss",
                   {"linewidths_global_fit_nm", "linewidths_local_nm", "input_sha256"}),
    "transition-audit": ("full_scan_profiles.npz", "linewidth_transition.png", "radius_um", "global_rss",
                         {"filled_linewidths_nm", "fine_log_radius_quadrature_step", "parent_scan_sha256"}),
}


def read_arrays(path, names):
    """对实际读取的文件句柄计算校验值，同时拒绝读取中的原地修改。"""
    try:
        with Path(path).open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                fields = archive.files if names is None else names
                arrays = {name: archive[name] for name in fields}
            stream.seek(0)
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("读取过程中 NumPy 归档发生变化")
    except (OSError, KeyError, TypeError, EOFError, BadZipFile) as exc:
        raise ValueError(f"无法读取完整的 NumPy 归档：{path}") from exc
    return arrays, digest


def legacy_study(summary):
    if "schema_version" in summary or "artifact_type" in summary or not isinstance(summary.get("source_files_sha256"), dict):
        return None
    matches = [name for name, spec in STUDIES.items() if spec[-1] <= summary.keys()]
    return matches[0] if len(matches) == 1 else None


def result_study(summary):
    if summary.get("artifact_type") != ARTIFACT_TYPE:
        return legacy_study(summary)
    study = summary.get("study")
    version = summary.get("schema_version")
    if type(version) is not int or version != 1 or not isinstance(study, str) or study not in STUDIES:
        raise ValueError("完整 Mie 结果类型或版本不受支持")
    return study


def validate_result(directory, study, available):
    from PIL import Image

    array_file, plot_file, radius_key, rss_key, _ = STUDIES[study]
    if not {array_file, plot_file} <= available:
        raise ValueError("完整 Mie 归档缺少半径剖面数组或图件")
    try:
        with Image.open(directory/plot_file, formats=["PNG"]) as plot:
            plot.verify()
    except (OSError, SyntaxError) as exc:
        raise ValueError("完整 Mie 归档的 PNG 图件不可读取") from exc
    arrays, _ = read_arrays(directory/array_file, (radius_key, rss_key))
    radii, rss = arrays[radius_key], arrays[rss_key]
    if (radii.ndim != 1 or len(radii) < 2 or rss.shape[-2:] != (2, len(radii)) or not rss.size
            or any(a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in (radii, rss))
            or radii[0] <= 0. or np.any(radii[1:] <= radii[:-1]) or np.any(rss < 0.)):
        raise ValueError("完整 Mie 归档的半径或残差剖面不合法")


def publish(output, study, summary):
    write_summary(output, {
        **summary, "schema_version": 1, "artifact_type": ARTIFACT_TYPE, "study": study,
        "observation": {"data_type": "synthetic", "source": "Calculated spherical-drop scattering"},
        "observable": "Synthetic angular scan and radius residual sum of squares",
    })

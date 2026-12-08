"""Bilingual result descriptions keyed by the coursework evidence index."""

from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile


@dataclass(frozen=True)
class Result:
    key: str
    group: str
    title: tuple[str, str]
    finding: tuple[str, str]
    kind: str | None = None


RESULTS = (
    Result("sphere", "physics", ("球滴光路和独立积分验证", "Spherical ray paths and independent integration"),
           ("从光线进出液滴的路径解释主副虹。用独立积分核对分阶角谱、S/P 功率和截断余量。",
            "Follow rays through the drop to explain the primary and secondary bows. Independent integration checks order-resolved spectra, S/P power and truncation."), "sphere"),
    Result("solar", "physics", ("水色散与参考太阳谱", "Water dispersion and the reference solar spectrum"),
           ("对同一球滴响应比较平坦谱和 ASTM G173 参考太阳谱，保留物理功率与显示颜色。",
            "Apply a flat spectrum and the ASTM G173 reference spectrum to the same spherical-drop response. The archive includes physical power and display color."), "solar"),
    Result("sampling", "methods", ("圆盘采样与 Fresnel 功率分束", "Disk sampling and Fresnel power splitting"),
           ("以独立积分为基准，分别比较副虹角谱和主虹孔径功率随样本量的误差。",
            "Use independent integration to compare secondary-bow errors and primary-bow aperture power as the sample count changes."), "sampling"),
    Result("hpc", "methods", ("CPU/CUDA 光线追迹", "CPU and CUDA ray tracing"),
           ("同一光追及误差预算下对比端到端计时。归档记录原设备、编译、传输和聚合开销。",
            "Compare end-to-end timings for the same workloads and error budget. The archive records the original hardware, compilation, transfers and aggregation."), "hpc"),
    Result("surrogate", "methods", ("直接积分、查表与 MLP 角谱代理", "Direct integration, lookup and MLP surrogate"),
           ("对照留出折射率上的角谱误差及查询时间。结论限定于已检验的折射率和虹级。",
            "Compare angular-spectrum error and query time at held-out refractive indices. The conclusions cover the tested indices and rainbow orders."), "surrogate"),
    Result("scene", "physics", ("双观察者与有限滴群", "Two observers and a finite droplet field"),
           ("在稀薄介质单次散射模型中移动观察者，比较可见弧段和每像素接收功率。",
            "Move the observer in a single-scattering simulation of a dilute droplet field, then compare the visible arcs and power received per pixel."), "scene"),
    Result("wave", "physics", ("单色主虹波动模型", "Monochromatic primary-rainbow wave models"),
           ("Airy 与 Debye 主虹项按同一角度和归一约定比较，查看主峰、条纹和粒径依赖。",
            "Put the Airy and Debye primary-bow models on a common angular and normalization convention to compare peaks, fringes and radius dependence."), "wave"),
    Result("mixture", "physics", ("宽带雨虹、雾虹与扁球几何", "Broadband rainbows, fogbows and spheroid geometry"),
           ("比较不同粒径分布下的宽带角谱与共曝光颜色，并查看独立的扁球边界核查。",
            "Compare broadband spectra and color under shared exposure for different radius distributions, and inspect a separate spheroid boundary check."), "mixture"),
    Result("spheroid-shape", "physics", ("球形与扁球形光路对照", "Spherical and spheroidal ray paths"),
           ("用相同的入射坐标比较球滴与扁球的代表光路和分阶远场。",
            "Use common incident coordinates to compare representative paths and order-resolved far fields for spheres and spheroids."), "spheroid-shape"),
    Result("convergence", "methods", ("宽带雨滴细角谱粒径收敛", "Radius integration convergence for fine broadband spectra"),
           ("用 0.125° 角箱和独立求积对照核查球滴宽带粒径积分的收敛。",
            "Check convergence of broadband spherical-drop averaging in 0.125° bins against an independent quadrature.")),
    Result("inverse", "inverse", ("Debye 同模型单参数基准", "Single-parameter Debye inversion baseline"),
           ("在已知合成真值下查看单滴半径残差剖面、误差和区间覆盖。",
            "Inspect radius residual profiles, errors and interval coverage against known synthetic truth."), "inverse"),
    Result("radius-scan", "inverse", ("单滴合成角扫描与拟合", "Single-drop synthetic scan and fit"),
           ("从正演生成角扫描，保留角响应和噪声设定，读回同一份观测后拟合半径。",
            "Simulate a scan with a specified angular response and noise, then read it back and fit the radius."), "radius-scan"),
    Result("joint", "inverse", ("Debye 半径和波长联合反演", "Joint Debye radius and wavelength inversion"),
           ("固定折射率时展示尺寸参数导致的退化，再比较引入已知水色散的合成工况。",
            "Show the size-parameter degeneracy for constant refractive index, then compare the synthetic case with known water dispersion."), "joint"),
    Result("mismatch", "inverse", ("完整 Mie 合成观测与 Debye 模型失配", "Full Mie synthetic observations and Debye mismatch"),
           ("用完整 Mie 生成角扫描，观察 Debye 模板失配如何移动半径残差最低点。",
            "Generate synthetic scans with full Mie and inspect how Debye template mismatch shifts the radius residual minimum."), "mie-inversion"),
    Result("template", "inverse", ("同一 Mie 观测的两种单色拟合模板", "Two monochromatic templates for the same Mie scan"),
           ("让两套模板拟合同一份合成观测和配对噪声，比较全域残差及半径误差。",
            "Fit the same synthetic observation and paired noise with both templates, then compare global residuals and radius errors."), "mie-inversion"),
    Result("linewidth", "inverse", ("五档激光线宽", "Five laser linewidths"),
           ("以五档高斯光源线宽对比残差结构、半径灵敏度与误差。",
            "Compare radius sensitivity, residual structure and errors across five Gaussian source linewidths."), "mie-inversion"),
    Result("transition", "inverse", ("0.15–0.50 nm 线宽过渡区", "The 0.15–0.50 nm linewidth transition"),
           ("查看指定工况的 71 档扫描、配对误差区间和阈值附近的积分加密。",
            "Inspect the 71-point scan, paired error intervals and refined quadrature near the threshold for the stated setup."), "mie-inversion"),
    Result("matrix", "inverse", ("多半径、多角响应的线宽对照", "Linewidth across radii and angular responses"),
           ("比较三个半径、两档角响应与多组噪声工况，并显示判定对搜索网格的敏感性。",
            "Compare three radii, two angular responses and multiple noise conditions, including sensitivity of conclusions to the search grid."), "mie-inversion"),
    Result("calibration", "inverse", ("虚拟标定偏差与粒径反演", "Virtual calibration bias and radius inversion"),
           ("在同一份完整 Mie 合成观测上逐项改变拟合端的角度零点、角响应宽度和中心波长。两套模板使用相同真值和配对噪声。",
            "Vary the fit-side angle zero, angular response width and center wavelength one at a time. Both templates use the same full Mie observations, synthetic truth and paired noise."), "calibration-bias"),
    Result("workspace", "methods", ("工作台与结果导出", "Workspace and evidence export"),
           ("查看 Windows 工作台的验收记录、可复现性检查及档案清单。",
            "Review Windows workspace checks, reproducibility evidence and archived files.")),
)

GROUPS = {
    "physics": ("彩虹物理", "Rainbow physics"),
    "methods": ("计算方法与验证", "Numerical methods and verification"),
    "inverse": ("参数反演", "Parameter inference"),
}

STORY = (
    ("sphere", ("主副虹从哪里来", "Where do the primary and secondary bows come from?"),
     ("沿着球滴中的光线找到一次与两次内反射，观察角谱上出现亮弧的位置。虹角 ρ 从反入射轴量起，散射角 θ 从入射传播方向量起，ρ + θ = 180°。",
      "Trace one and two internal reflections to the bright arcs. The rainbow angle ρ starts at the anti-incident axis and the scattering angle θ at the incident propagation direction. Their sum is 180°.")),
    ("wave", ("粒径怎样改变波动条纹", "How does radius change wave fringes?"),
     ("单色球滴算例用波动模型比较主峰附近的条纹。切换半径时，同时看峰位和条纹间距。",
      "Monochromatic wave calculations show fringes near the primary peak. Examine peak location and fringe spacing as radius changes.")),
    ("mixture", ("粒径分布怎样改变雨虹和雾虹", "How do size distributions shape rainbows and fogbows?"),
     ("宽带算例对粒径与波长积分。把角谱和共曝光颜色图对照着看，留意宽度和条纹对比度。",
      "The broadband example integrates over radius and wavelength. Compare spectral widths and fringe contrast alongside the colors under shared exposure.")),
    ("radius-scan", ("怎样从角扫描估计半径", "How can an angular scan reveal radius?"),
     ("虚拟探测器为单滴角扫描加入有限角响应和噪声。用合成真值核对拟合，再转到完整 Mie 与 Debye 的模型对照。",
      "A virtual detector adds finite angular response and noise to a single-drop scan. Compare the fit to synthetic truth, then explore full Mie and Debye model mismatch.")),
)

CHECKS = (
    ("sphere", ("角谱、闭合和独立理论", "Angular spectra, closure and independent theory"),
     ("对 1–13 级的代表工况核查角度、分阶功率及 S/P 闭合；按箱宽和样本量查收敛。",
      "Check angles, order-specific power and S/P closure over representative cases for orders 1–13, and convergence across bin and sample sizes.")),
    ("sampling", ("采样收敛及孔径", "Sampling convergence and aperture"),
     ("副虹角谱与偏轴孔径接收功率分别用独立参照核对；保存逐次样本以显示离散程度。",
      "Check the secondary spectrum and off-axis aperture power separately against independent references, with repeated estimates retained.")),
    ("hpc", ("同误差预算下的性能", "Performance under a common error budget"),
     ("查看各输入规模是否满足物理误差预算，并区分稳态、端到端及设备回传计时。",
      "Check the physics error budget at each workload and distinguish steady-state, end-to-end and device transfer timing.")),
    ("convergence", ("宽带积分收敛", "Broadband integration convergence"),
     ("在 0.125° 角箱下对照粒径求积加密与独立积分。", "Compare radius quadrature refinement and independent integration for 0.125° bins.")),
    ("matrix", ("反演对工况及网格的敏感性", "Inversion sensitivity to setup and search grid"),
     ("扩展矩阵有 378 个比较，其中 23 个的区间分类随半径搜索网格改变。各档 SNR 的判断限定于相应合成工况。",
      "In the expanded matrix, 23 of 378 comparisons change interval classification with the radius search grid. Interpret each SNR result within its synthetic setup.")),
    ("calibration", ("标定误差与区间覆盖率", "Calibration errors and interval coverage"),
     ("复现零偏差基线并保存正负偏差下的半径误差与区间覆盖率。查看拟合范围及嵌套半径网格对结果的影响。",
      "Reproduce the zero-offset baseline, then examine radius errors and interval coverage under positive and negative offsets, including the fit bounds and nested radius grids.")),
)

_LINK = re.compile(r"\[([^\[\]]+)\]\(([^)]+)\)")
_COMMAND = re.compile(r"`([^`]+)`")


def coursework_sources(root):
    """Read file and reproduction links from the canonical coursework index."""
    root = Path(root)
    index = root / "docs" / "results-index.md"
    by_title = {result.title[0]: result.key for result in RESULTS}
    sources = {}
    for line in index.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        cells = [cell.strip() for cell in line.split("|")[1:-1]]
        if len(cells) == 4 and cells[0] in by_title:
            files = tuple((label, url) for label, url in _LINK.findall(" ".join(cells[1:])))
            commands = tuple(_COMMAND.findall(cells[3]))
            sources[by_title[cells[0]]] = files, commands
    return sources


def install_coursework_evidence(root, archive):
    """Verify every declared asset before publishing missing local evidence."""
    root = Path(root).resolve()
    manifest = json.loads((root / "docs/evidence-manifest.json").read_text(encoding="utf-8"))["assets"]
    pending = []
    with ZipFile(archive) as package, TemporaryDirectory(dir=root / "docs") as directory:
        if sorted(name for name in package.namelist() if not name.endswith("/")) != sorted(manifest):
            raise ValueError("The archive entries differ from the coursework evidence manifest.")
        for relative, record in manifest.items():
            target = root / relative
            if not target.resolve().is_relative_to(root / "docs/evidence"):
                raise ValueError(f"Invalid evidence path: {relative}")
            if target.is_file():
                with target.open("rb") as existing:
                    if file_digest(existing, "sha256").hexdigest() != record["sha256"]:
                        raise ValueError(f"Existing local evidence differs: {relative}")
            staged = Path(directory) / str(len(pending))
            digest = sha256()
            info = package.getinfo(relative)
            if info.file_size != record["size_bytes"]:
                raise ValueError(f"Incorrect evidence size: {relative}")
            with package.open(info) as source, staged.open("wb") as output:
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
                    output.write(chunk)
            if digest.hexdigest() != record["sha256"]:
                raise ValueError(f"Incorrect evidence checksum: {relative}")
            if target.is_file():
                staged.unlink()
            else:
                pending.append((staged, target))
        installed = 0
        for staged, target in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(staged, target)
            except FileExistsError:
                with target.open("rb") as observed, staged.open("rb") as expected:
                    if file_digest(observed, "sha256").digest() != file_digest(expected, "sha256").digest():
                        raise ValueError(f"Local evidence changed during import: {target.name}")
            else:
                installed += 1
    return installed

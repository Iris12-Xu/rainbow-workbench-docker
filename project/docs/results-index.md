# RainbowMC-NN 结果索引

表中列出[《球形水滴彩虹角谱》](paper-draft.md)的图、数据和复算入口。表内标有“反演稿”的编号对应[独立反演正文](paper-radius-inversion.md)。反演图中使用自入射传播方向量起的散射角 $\theta$，部分几何角谱使用自其反方向量起的虹角 $\rho=180^\circ-\theta$。

## 使用配套归档

从[课程交付 Release](https://github.com/Iris12-Xu/RainbowMC-NN/releases/tag/coursework-v0.1.0)下载 `rainbowmc-paper-evidence.zip`，解压到仓库根目录，使原始文件位于 `docs/evidence/`。执行 `uv run --no-sync python docs/verify-evidence.py` 核对本地链接和[逐文件 SHA-256](evidence-manifest.json)。归档中的各跑次摘要保存计算工况和已有的软件版本记录。下面的命令使用当前源码重新计算，计时结果随设备变化。

论文图 2 和图 A1 可在任意新目录生成。`--font-file` 指向本机的中文字体文件，例如 Windows 的 `C:\Windows\Fonts\msyh.ttc`。

```bash
uv run --no-sync python docs/generate-paper-figures.py --results docs/evidence --font-file PATH_TO_CJK_FONT --out runs/repro-paper-figures
```

| 结果 | 图 | 数据与验收记录 | 复算入口 |
| --- | --- | --- | --- |
| 球滴光路和独立积分验证 | [主虹](figures/primary-rainbow.png)、[副虹](figures/secondary-rainbow.png) | [两幅图的角谱数组](evidence/readme-results-9cd22e2/sphere/far_field.npz)、[代表光路](evidence/readme-results-9cd22e2/sphere/rays.json)、[独立验证数组](evidence/raytrace-architecture-56411c4/validation/spectra.npz) | `python -B -m rainbowmc sphere --m 1.3333333333333333 --direction 0 0 1 --rays 524288 --max-order 2 --out runs/repro-sphere`。[绘图源码](evidence/readme-results-9cd22e2/render_readme_figures.py) · [独立验证命令](usage.md#球滴角谱与独立验证) |
| 水色散与参考太阳谱 | [平坦谱与太阳谱对照](evidence/03-solar-evidence/comparison.png) | [功率表](evidence/03-solar-evidence/power.csv)、[收敛与输入记录](evidence/03-solar-evidence/summary.json) | `rainbowmc spectrum`、`rainbowmc compare-spectra`。[波长节点和命令](usage.md#平坦谱与参考太阳谱) · [ASTM G173 输入文件](evidence/10-workspace/astmg173.zip) |
| 圆盘采样与 Fresnel 功率分束 | [角谱、孔径误差收敛](evidence/04-sampling-evidence/convergence.png) | [观测量](evidence/04-sampling-evidence/observables.csv)、[重复样本](evidence/04-sampling-evidence/replicates.csv)、[逐跑次数组](evidence/04-sampling-evidence/estimates.npz) | `python -B -m rainbowmc study-sampling --out runs/repro-sampling`。[工况和误差预算](research-plan.md#04-固定球滴对照) |
| CPU/CUDA 光线追迹 | [端到端计时与精度](figures/cpu-cuda-benchmark.png)、[论文计时对照](figures/paper-benchmarks.png) | [精度与性能](evidence/05-hpc-evidence/benchmarks.csv)、[逐次计时](evidence/05-hpc-evidence/timings.csv) | `rainbowmc.experiments.hpc`。[原 WSL 环境、编译和复算命令](stage05-hpc.md) |
| 直接积分、查表与 MLP 角谱代理 | [查询误差和耗时](figures/radial-surrogate-benchmark.png) | [留出集误差](evidence/06-surrogate-evidence/test_metrics.csv)、[计时](evidence/06-surrogate-evidence/timings.csv) | `rainbowmc.surrogate_study`。[输入划分和复算命令](stage06-surrogate.md) |
| 双观察者与有限滴群 | [虹弧](evidence/07-observer-scene-evidence/scene.png)、[两位观察者接收功率](evidence/07-observer-scene-evidence/power.png) | [正式工况与结果](evidence/07-observer-scene-evidence/summary.json)、[Windows 对照归档的逐波长像素功率](evidence/10-workspace/verification/windows-calculations/scene/runs/2c79fd40003d41b38418d0af67627c32/physical.npz) | `rainbowmc.experiments.observer_scene`。[两层滴群、相机配置和命令](stage07-scene.md) |
| 单色主虹波动模型 | [Debye 主虹项与 Airy 近似](evidence/08-wave-evidence/wave_comparison.png) | [单色峰位表](evidence/08-wave-evidence/peaks.csv)、[收敛摘要](evidence/08-wave-evidence/spherical-summary.json) | `rainbowmc.experiments.wave_validation`。[参数和命令](stage08-wave.md) |
| 宽带雨虹、雾虹与扁球几何 | [宽带角谱](evidence/08-wave-evidence/profiles.png)、[共曝光颜色](evidence/08-wave-evidence/colors.png) | [宽带摘要](evidence/08-wave-evidence/summary.json)、[宽带 Windows 对照功率数组](evidence/10-workspace/verification/windows-calculations/mixture/runs/2db2a214f1334728b28d2d022f7bbecd/physical.npz)、[扁球边界核查](evidence/08-wave-evidence/spheroid-summary.json) | `rainbowmc.experiments.wave_mixtures`、`rainbowmc.spheroid_boundary_check`。[模型、输入和命令](stage08-wave.md) |
| 球形与扁球形光路对照 | [球形与扁球形的光路和远场](figures/spheroid-ray-paths.png) | [图件工况](stage08-wave.md#扁球主平面与全反射)、[扁球边界核查](evidence/08-wave-evidence/spheroid-summary.json) | `python -B -m rainbowmc spheroid --aspect 0.96 --rays 1000000 --max-order 4 --seed 17 --out runs/repro-spheroid` |
| 宽带雨滴细角谱粒径收敛 | [细角箱收敛表](stage08-wave.md#0125-宽带雨滴收敛补算) | [分段积分摘要](evidence/wave-legendre-crosscheck/summary.json)、[加密原始角谱](evidence/wave-legendre-crosscheck/physical.npz)、[Gauss–Hermite 49 与 73 点功率数组](evidence/wave-gh49-73/physical.npz) | `rainbowmc.experiments.wave_radius_reference`。[独立核查和复跑](stage08-wave.md#0125-宽带雨滴收敛补算) |
| Debye 同模型单参数基准 | [残差剖面](evidence/09-inverse-evidence/inversion.png)、[区间覆盖](evidence/09-inverse-evidence/coverage.png) | [逐次估计](evidence/09-inverse-evidence/trials.csv)、[复算观测与剖面数组](evidence/verification-legacy-inverse/profiles.npz) | `python -B -m rainbowmc.experiments.inverse_radius --out runs/repro-debye-radius`。[既有验收](stage09-inverse.md) |
| 单滴合成角扫描与拟合 | [反演基准图](evidence/09-inverse-evidence/inversion.png) | [演示工况与输出格式](usage.md#单滴角扫描与粒径反演) | `uv run --locked --extra research python -m rainbowmc radius-scan demo --out runs/repro-single-scan` |
| Debye 半径和波长联合反演 | [联合可辨识性](evidence/09-inverse-evidence/identifiability.png) | [独立复查数组](evidence/09-architecture-independent-review/joint/profiles.npz)、[联合反演摘要](evidence/09-inverse-evidence/joint-summary.json) | `python -B -m rainbowmc.experiments.inverse_joint --out runs/repro-joint`。[固定折射率与水色散工况](stage09-inverse.md#半径和波长联合反演) |
| 完整 Mie 合成观测与 Debye 模型失配 | [半径残差与最低点轨迹，论文图 7，反演稿图 1](evidence/mie-inverse-recheck/radius_residuals.png) | [逐半径残差](evidence/mie-inverse-recheck/radius_residuals.csv)、[极小点轨迹](evidence/mie-inverse-recheck/minimum_tracking.csv)、[三种粒径的噪声对照](evidence/mie-inverse-recheck/noise_comparison.csv)、[角谱和种子](evidence/mie-inverse-recheck/angle_and_radius_profiles.npz) | `rainbowmc.experiments.inverse_mie`，见下方步骤 1。 |
| 同一 Mie 观测的两种单色拟合模板 | [全域与局部残差、配对噪声误差](evidence/mie-template-comparison-fine/template_residuals.png) | [无噪声与首组噪声残差](evidence/mie-template-comparison-fine/radius_residuals.csv)、[噪声汇总](evidence/mie-template-comparison-fine/noise_comparison.csv)、[配对拟合数组](evidence/mie-template-comparison-fine/paired_fits.npz) | `rainbowmc.experiments.fit_mie_reference`，见步骤 2。 |
| 五档激光线宽 | [线宽与残差、灵敏度和 RMSE](evidence/mie-laser-linewidth-verified/linewidth_residuals.png) | [无噪声诊断](evidence/mie-laser-linewidth-verified/linewidth_diagnostics.csv)、[正文表 1 的数据](evidence/mie-laser-linewidth-verified/noise_comparison.csv)、[全域曲线](evidence/mie-laser-linewidth-verified/radius_residuals.csv)、[观测与配对估计](evidence/mie-laser-linewidth-verified/linewidth_fits.npz) | `rainbowmc.experiments.laser_linewidth`，见步骤 3–4。 |
| 0.15–0.50 nm 线宽过渡区 | [最终 71 档细扫，论文图 8，反演稿图 2](evidence/mie-linewidth-transition-verified/linewidth_transition.png) | [配对 RMSE 与逐点区间](evidence/mie-linewidth-transition-verified/paired_rmse.csv)、[全部次级谷突出度](evidence/mie-linewidth-transition/secondary_valleys.csv)、[阈值附近积分加密](evidence/mie-linewidth-transition-verified/valley_refinement.csv)、[完整残差与逐次估计](evidence/mie-linewidth-transition-verified/full_scan_profiles.npz) | `rainbowmc.experiments.laser_linewidth_transition`、`rainbowmc.experiments.laser_linewidth_audit`，见步骤 5–6。 |
| 多半径、多角响应的线宽对照 | [六个高 SNR 工况](stage09-inverse.md#跨半径和角响应的线宽对照) | [配对估计统计](evidence/linewidth-matrix/paired_results.csv)、[逐次估计与噪声](evidence/linewidth-matrix/paired_observations.npz)、[工况摘要](evidence/linewidth-matrix/summary.json) | `uv run --no-sync python -m rainbowmc.experiments.linewidth_matrix --out runs/repro-linewidth-matrix` |
| 虚拟标定偏差与粒径反演 | [图表与数据说明](stage09-inverse.md#虚拟标定偏差) | [合成观测、偏差约定和复算范围](stage09-inverse.md#虚拟标定偏差) | `uv run --locked --extra research --extra mie python -m rainbowmc.experiments.calibration_bias --out runs/repro-calibration-bias` |
| 工作台与结果导出 | [Windows 单滴工作台](figures/workspace-single-drop.png) | [验收记录](evidence/10-workspace/acceptance.md)、[验收工作区清单](evidence/10-workspace/verification-final/workspace/workspace.json) | `rainbowmc.research_workspace`。[图形界面、归档和复算命令](stage10-workspace.md#运行) |

## 反演结果复算命令

从仓库根目录执行。环境使用项目的 Python 3.13、`research` 依赖及 `miepython 3.3.0`。下例用 PowerShell，把复算文件写入一个新目录。

```powershell
uv sync --locked --extra research --extra mie
$rainbowPython = (Resolve-Path ./.venv/Scripts/python.exe).Path
$rainbowRun = Join-Path (Get-Location).Path ('runs/repro-radius-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $rainbowRun | Out-Null

# 1. Debye 模板拟合完整 Mie 合成观测
& $rainbowPython -B -m rainbowmc.experiments.inverse_mie --out "$rainbowRun/mie-mismatch"

# 2. 对同一单色 Mie 观测比较两种拟合模板
& $rainbowPython -B -m rainbowmc.experiments.fit_mie_reference --input "$rainbowRun/mie-mismatch/angle_and_radius_profiles.npz" --out "$rainbowRun/matched-fit"

# 3. 计算后续复用的完整 Mie 分波库
& $rainbowPython -B -c "from pathlib import Path; import sys; from rainbowmc.experiments.laser_linewidth import save_library; save_library(Path(sys.argv[1]))" "$rainbowRun/linewidth-library.npz"

# 4. 五档线宽和配对噪声
& $rainbowPython -B -m rainbowmc.experiments.laser_linewidth --input "$rainbowRun/matched-fit/paired_fits.npz" --library "$rainbowRun/linewidth-library.npz" --out "$rainbowRun/linewidth"

# 5. 过渡区全半径搜索和次级谷分析
& $rainbowPython -B -m rainbowmc.experiments.laser_linewidth_transition --input "$rainbowRun/linewidth/linewidth_fits.npz" --library "$rainbowRun/linewidth-library.npz" --out "$rainbowRun/transition"

# 6. 补齐至 71 档，并加密波长积分和半径网格复查边界
& $rainbowPython -B -m rainbowmc.experiments.laser_linewidth_audit --input "$rainbowRun/transition/transition_profiles.npz" --library "$rainbowRun/linewidth-library.npz" --out "$rainbowRun/transition-verified"
```

后续复算可复用由步骤 3 生成的分波库。步骤 4–6 核对角坐标、光学参数、求和实现及软件版本。早期本地分波库缺少这些记录，从现有脚本复算时需为缓存指定新文件。历史细扫启用了 `miepython` 的 Numba 后端。要沿用该配置，在步骤 1 前设置以下环境变量。已锁定的依赖包含 Numba。各阶段的 `summary.json` 保存源码哈希和实际输入的校验值。

```powershell
$env:MIEPYTHON_USE_JIT = '1'
```

## 组稿核对

- 论文图 7（反演稿图 1）的 `132.75 µm` 来自 **Mie 生成观测、Debye 拟合**。原极小点移动的诊断始终采用 Debye 模板。完整 Mie 模板有多个窄谷，采用独立的配对拟合归档。
- 正文表 1 采用 `0.005 µm` 搜索网格。过渡区正文采用最终 71 档的逐点区间，并在转折处引用 `0.0025 µm` 半径网格和加密波长积分的结果。正文明示两种网格的比较位置。
- `mie-template-comparison-fine` 保留了生成当时的模板实现哈希，当前脚本随后优化了分波求和与角卷积。图表引用配套归档中的历史数据，复算命令使用当前脚本。
- 主虹环带加密曾按会话中的表 S1 参数抽查复算，本地索引目前只有[几何采样基线](research-plan.md#04-固定球滴对照)和[球滴积分实现](../rainbowmc/references/sphere.py)。全窗与局部窗的 RMSE 来自用户提供的增补表 S3。本次正文采用本地有图、数据和复算入口的反演结果。

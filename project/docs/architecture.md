# 光线追迹的代码结构

一次单色球滴运行，从折射率、入射方向和光线数开始。程序生成入射圆盘样本，追踪每条光线在滴内的折射和反射，再把出射光归入角箱或探测器孔径。独立参考用同一工况计算偏向角和标量积分，最后由验证程序对照两路结果。

```text
折射率、入射方向、最高内反射次数、入射点数
  ├─ raytrace/disk_sampling.py  → b²、方位角、面积权重、ray_id
  │      → raytrace/sphere.py   → 界面事件、出射分支、截断尾功率
  │      → observables/        → 远场角谱、分级 S/P 功率、孔径接收功率 ──┐
  └─ references/              → 独立偏向角、分级及角箱积分、孔径积分  ──┤
                                                                        ↓
                             球形验证、采样研究和性能基准（experiments/）
```

| 层 | 去哪里读 | 负责什么 |
| --- | --- | --- |
| 入射与传播 | [disk_sampling.py](../rainbowmc/raytrace/disk_sampling.py)、[sphere.py](../rainbowmc/raytrace/sphere.py)、[spheroid.py](../rainbowmc/raytrace/spheroid.py) | 圆盘采样与代表光线编号、球滴界面事件、扁球滴的复电场传播。球滴与扁球滴共用基本向量运算，各自保留偏振传播模型。 |
| 观测 | [far_field.py](../rainbowmc/observables/far_field.py)、[detector.py](../rainbowmc/observables/detector.py)、[sampled_power.py](../rainbowmc/observables/sampled_power.py) | 远场径向与方位分箱、三维孔径命中、按给定样本估计分级功率与角谱。探测与采样实验共用三维圆锥轴和命中判定。 |
| 独立参考 | [sphere.py](../rainbowmc/references/sphere.py)、[aperture.py](../rainbowmc/references/aperture.py) | 用球滴标量偏向角、独立 Fresnel 功率和一维积分计算对照量。孔径对照在每个径向环积分被接收的方位比例。与三维追迹只共用输入范围检查。 |
| 计算后端 | [meridional.py](../rainbowmc/backends/meridional.py)、[cuda.py](../rainbowmc/backends/cuda.py)、[hpc_cuda.cu](../rainbowmc/backends/hpc_cuda.cu) | Python、NumPy、Numba 和 CUDA 的球滴子午面计算。指定同一圆盘样本，比对路径、角箱与孔径输出。逐界面三维光路由球滴事件追迹生成。 |
| 验证与实验 | [sphere_validation.py](../rainbowmc/experiments/sphere_validation.py)、[sampling.py](../rainbowmc/experiments/sampling.py)、[hpc.py](../rainbowmc/experiments/hpc.py) | 调用计算和参考模块，运行独立验证、采样对照和性能基准，记录误差、通过状态与耗时。 |
| 输出与重放 | [output.py](../rainbowmc/output.py)、[scene_data.py](../rainbowmc/scene_data.py) | 写出报告和光路记录。读取跑次时按原采样规则及代表光线编号重放，共用同一套光路序列化。 |

## 改参数和复跑

- 算新球滴时，从命令行给出工况。用[运行手册](usage.md)中的命令查看远场文件、代表光路和独立验证报告。
- 做阶段 04 与 05 的固定工况对照时，在 [sampling_case.py](../rainbowmc/experiments/sampling_case.py) 查找折射率、斜入射、探测圆锥、角箱和共同的采样预算。采样重复次数和种子由 `study-sampling` 指定。性能工况、线程与计时策略由 `experiments/hpc.py` 管理。正式实验复现使用对应提交的参数和验收标准。
- 虹角以反入射轴为零。`p0` 是直接透射，`p1` 是一次内反射形成的主虹。功率按总入射归一，S/P 分列。远场文件单列未出射尾功率。采样和性能对照在 `path` 最后一行保存尾功率，`cone` 保存可出射的分支。

## 上层代码怎样使用结果

[波长计算](../rainbowmc/spectrum.py)逐波长调用单色远场。[滴群场景](../rainbowmc/experiments/observer_scene.py)使用球滴积分生成单滴角谱，再计算观察者像素接收功率。[径向查表](../rainbowmc/radial_table.py)和代理实验也有各自的独立积分对照。[波动正演](../rainbowmc/wave.py)直接计算主虹微分散射截面，[反演](../rainbowmc/inverse.py)用该模型拟合角谱。查看器和工作台读取保存的跑次。

原命令和常用 import 可以继续使用。例如 `rainbowmc.sphere.trace` 指向新的球滴追迹实现，`python -m rainbowmc.hpc_benchmark` 和 `python -m rainbowmc.experiments.hpc` 共用入口。早期 S 偏振随机追迹仍由 `simulate` 调用，位于 [physics.py](../rainbowmc/physics.py) 和 [dataset.py](../rainbowmc/dataset.py)。

## 上层实验

场景、波动和反演的工况和运行入口都在 `experiments/`。实验把工况传给领域计算，报告从实际输入与输出生成。各实验保留自己的单位、模型和验收标准。

| 实验 | 代码入口与工况 | 归档与验收 |
| --- | --- | --- |
| 观察者场景 | [scene_case.py](../rainbowmc/experiments/scene_case.py) 管两层滴群、相机和入瞳，[observer_scene.py](../rainbowmc/experiments/observer_scene.py) 组织运行和报告。[angular.py](../rainbowmc/observables/angular.py) 提供场景与波动验证共用的环带立体角。 | 复跑了默认 5 nm 场景，并用非默认层深、相机和入瞳复核功率和虹顶点。 |
| 波动实验 | [wave_validation.py](../rainbowmc/experiments/wave_validation.py) 组织单色峰位对照，[wave_mixtures.py](../rainbowmc/experiments/wave_mixtures.py) 组织宽带粒径加密。各自的波长、角网格、求积阶数和峰筛选参数在模块顶部，报告和导出标签从实际参数生成。 | 复跑全部单色和宽带工况，逐项核对角谱、峰位和收敛判据。 |
| 反演实验 | [inverse_radius.py](../rainbowmc/experiments/inverse_radius.py) 定义单半径工况，[inverse_joint.py](../rainbowmc/experiments/inverse_joint.py) 定义联合反演工况。报告从实际网格、噪声和参考半径、波长生成。 | 用同样的种子复跑合成观测、剖面似然和比例退化控制。 |

场景摘要记录执行文件和工况文件的哈希。波动与反演摘要用 `source_files_sha256` 保存参与实验的源码及其 SHA-256，键为仓库相对路径。旧命令继续转发到同一组入口。量值、复跑命令及前后核对记录见[波动光学](stage08-wave.md)、[参数反演](stage09-inverse.md)及[架构验收](maintenance-review.md)。

## 完整 Mie 与研究工作台

完整 Mie 对照依次包括模型失配、同一观测比较、五档线宽、过渡区扫描和加密复核。五个入口保留各自的半径网格与噪声工况，输入快照、结果类型和完成摘要由同一个归档模块处理。工作台从摘要和数组检查结果类型、半径坐标和残差，再复制资产并登记校验值。[流程、图表与命令](results-index.md) · [归档模块](../rainbowmc/experiments/mie_artifacts.py) · [工作台导入和导出](stage10-workspace.md#导入完整-mie-反演结果)

分波库的可复用条件由唯一的读取入口定义。库记录中心波长、折射率、仪器角响应、角度网格、求和相关源码和依赖版本。下游摘要记录实际读到的输入文件哈希。这里采用 Snakemake 对计算缓存输入身份的做法，以及 DVC 在阶段之间记录依赖和产物校验值的方式，服务于跨阶段复用分波结果和归档追溯。[Snakemake 缓存](https://snakemake.readthedocs.io/en/stable/executing/caching.html) · [DVC 锁文件](https://doc.dvc.org/user-guide/project-structure/dvcyaml-files#dvclock-file)

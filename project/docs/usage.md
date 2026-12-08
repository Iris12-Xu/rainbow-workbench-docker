# RainbowMC-NN 运行手册

命令从项目根目录执行。运行环境和第一个例子见[项目首页](../README.md)。每次计算为 `--out` 指定一个新目录。

## 球滴角谱与独立验证

```bash
uv run --locked python -m rainbowmc sphere --m 1.3333333333333333 --direction 2 -0.7 3 --rays 65536 --out runs/sphere-oblique
uv run --locked python -m rainbowmc validate-sphere --out runs/sphere-validation
```

球滴追迹默认沿 `+z` 入射，计算至 4 次内反射，最高可设 256 次。`--rays` 的范围是 1–67,108,863。入射圆盘使用确定性中点–黄金角采样。对于 `ray_id=i` 和样本数 `N`，入射角余弦为 `x=(i+0.5)/N`，采样权重为 `2x/N`，方位角为 `2π frac(i(√5−1)/2)`。外反射单列，`p0` 是直透射，`p1` 是主虹，`p2` 是副虹。达到最高阶后仍留在滴内的分支计入尾功率。

虹角 `rho` 从反入射轴量起。远场角箱功率按全部入射功率归一，除以各箱立体角可得每球面度的功率。轴上功率单列并计入径向角谱。复跑时沿用 `summary.json` 里的 `incidence_direction`、`refractive_index`、`sampling.count` 和 `stop.max_order`。分支的 P 轴由传播方向与 S 轴叉乘得到。

独立验证覆盖 1–13 级、三组折射率与入射方向、三档光线数及三种箱宽。标量基准逐箱积分偏向角原像，以 `2x dx` 积分圆盘功率。`angles.csv` 记录几何角差，`power.csv` 记录各路及尾功率，`convergence.csv` 记录不同角箱与采样量的误差。`spectra.npz` 保存原始验证数组，`summary.json` 保存验收阈值、各工况通过状态和参考积分加密结果。超限的验证仍写出报告并以状态码 1 退出。[角度、功率和收敛标准](../ROADMAP.md#验收量与误差标准)

| 量 | 阶段 02 阈值 |
| --- | --- |
| 逐光线虹角、驻点角 | 最大绝对差 `10⁻⁸°`，驻点两侧变化方向一致 |
| 三维几何与 S/P 闭合 | 最大绝对残差 `10⁻¹²` |
| 各阶及尾功率 | S、P 和总功率分别使用 `5×10⁻¹² + 10⁻⁹·P_ref` |
| 径向、方位角谱 | 最高采样量下分别为 `0.1%`、`0.2%`，分母为理论分级功率 |
| 理论参考值 | Gauss–Legendre 阶数 `32/64/128`，边界二分次数 `40/48/56`。参考值加密变化及闭合低于对应预算的十分之一 |

## 水色散、查看器与探测器

```bash
uv run --locked python -m rainbowmc spectrum --wavelengths 450 550 650 --max-order 32 --out runs/water-spectrum
uv run --locked python -m rainbowmc view --run runs/water-spectrum
uv run --locked python -m rainbowmc detect --run runs/water-spectrum --wavelength 550 --rho 42 --phi 57 --half-angle 8 --out runs/water-spectrum/detector.json
```

[IAPWS R9-97](https://iapws.org/technical-guidance/release/Rindex) 给出液态水折射率，计算条件为 `293.15 K`、`998.2 kg/m³`，外部折射率为 1。支持严格递增的 `200–1100 nm` 真空波长。默认网格为 `380–780 nm`、步长 `10 nm`。每个波长按各自的入射功率归一。默认入射谱在采样波段内平坦，以归一化梯形权重合成角谱。

| 光谱文件 | 内容 |
| --- | --- |
| `spectral_power.npz` | 折射率、波长权重、S/P 径向角箱、分级功率、尾功率和加权合成结果 |
| `far_field/*.npz` | 逐波长的方位角远场、轴上分量和立体角 |
| `display_rgb.npz` | XYZ、显示 sRGB 及共用曝光 |
| `summary.json` | 模型、采样、波长文件映射和显示设置 |

逐波长物理数组覆盖整个输入波段。显示只使用可见光颜色匹配，加权合成后再编码为 sRGB。[CIE 1931 色匹配近似](https://jcgt.org/published/0002/02/01/) · [sRGB 编码](https://www.w3.org/Graphics/Color/srgb)

查看器中拖动可旋转液滴，滚轮缩放，可切换波长、虹级和界面步号。`view --snapshot` 输出初始视图 PNG。探测器以球面方向及半开角给出接收锥，使用原样本重放，记录 S/P 功率和命中数。狭小孔径的分辨率随样本数变化。查看器的相机旋转只改变显示视角。

### 平坦谱与参考太阳谱

下载 [ASTM G173 太阳光谱原包](https://www.nlr.gov/grid/solar-resource/spectra-am1.5)。程序读取 `Direct+circumsolar`，比较相同入射总功率的两种光谱，并保存数据哈希。

下面是 Bash 中的正式网格与复核命令。把 `astmg173.zip` 改为下载的本地路径。

```bash
mapfile -t wavelengths < <(LC_ALL=C seq 380 2.5 780)
uv run --locked python -m rainbowmc spectrum --wavelengths "${wavelengths[@]}" --rays 65536 --out runs/solar-optical
uv run --locked python -m rainbowmc spectrum --wavelengths 450 550 650 --rays 131072 --out runs/solar-ray-check
uv run --locked python -m rainbowmc compare-spectra --run runs/solar-optical --solar-table astmg173.zip --convergence --ray-check runs/solar-ray-check --out runs/solar-comparison
```

`power.npz` 和 `power.csv` 保存功率，`color.npz` 保存共曝光颜色，`comparison.png` 展示主副虹。`summary.json` 保存光谱加密、射线加密和独立球形积分的核对结果。正式收敛比较使用 `2.5 nm` 或更细的均匀波长网格。

## 单滴角扫描与粒径反演

`radius-scan` 使用单色球滴的 Debye 主虹项。球滴正演输出 S/P 微分散射截面（`m²/sr`）。虚拟探测器对 S+P 截面施加一维高斯角响应，在 `136–146°` 的 251 个散射角采样。采样后的信号按峰值归一、加常数底值，再加入已知标准差的独立高斯噪声。角度用从入射传播方向量起的散射角 `θ`，波动求解器内部使用 `ρ = 180° − θ`。角响应 FWHM 是扫描模型的参数。三维圆锥收光使用上文的 `detect`。

```bash
uv run --locked --extra research python -m rainbowmc radius-scan simulate --out runs/single-scan
uv run --locked --extra research python -m rainbowmc radius-scan fit --scan runs/single-scan/scan.json --out runs/single-fit
```

每个命令使用新的输出目录。`scan.json` 记录观测、噪声、角响应、已知波长和折射率，并标记数据为合成观测。单独复制这一个文件即可拟合。`forward.npz` 另外保存无噪信号、S/P 截面和真值半径。拟合默认搜索 `65–160 µm`，可用 `--radius-range-um LOW HIGH` 调整。拟合目录保留原始扫描、SHA-256、拟合曲线、残差和完整 χ² 网格。摘要报告全部名义 95% 连通区间，包括区间是否触及搜索边界。

```bash
uv run --locked --extra research python -m rainbowmc radius-scan demo --out runs/radius-demo
```

`demo` 保存扫描后从磁盘读回再拟合。根目录的 `summary.json` 报告与合成真值的差，`fit/inversion.png` 显示角扫描、几何焦散位置、残差和半径似然。用 `--fwhm-deg 1 --sigma 0.1` 可以运行更宽角响应和更高噪声的算例。用 `--no-noise` 可生成无噪扫描，同时保留正的标准差供 χ² 计算。名义区间只反映指定角响应和噪声模型下的反演结果。重复采样的覆盖率见[粒径反演验收](stage09-inverse.md)。

工作台的 **Run…** 中选择 `radius-scan` 可运行同一个案例。CLI 工作台使用 `uv run --locked --extra research python -m rainbowmc.research_workspace --workspace runs/workspace run radius-scan`。

`demo` 和独立 `fit` 的根摘要都声明 `radius_scan_fit` 类型，并登记相对于结果目录的扫描、拟合数组和图件路径。工作台的 **Attach…** 选择 `radius-scan` 可导入两种结果，也兼容第一版两种归档。导入时核对扫描 SHA-256，并逐项核对拟合数组中的角度、信号和噪声。逐项比较需要相同的扫描文件校验值及半径网格；比较不同工况时，可查看各自的区间和残差。

## 性能、非球形液滴及其他研究

```bash
uv run --locked python -m rainbowmc benchmark-sphere --scene runs/water-spectrum --out runs/sphere-benchmark
uv run --locked python -m rainbowmc spheroid --out runs/spheroid --aspect 0.96 --max-order 4 --rays 1000000
```

`benchmark-sphere` 分别测量追迹、探测器、独立径向积分和确定性查表。提供 `--scene` 时也测 NPZ 读写与 Agg 渲染。`radial_table.npz` 适用于 `m=1.325–1.355` 的主虹至四级虹径向角谱，各阶总功率取自独立积分。三维路径、偏轴探测与高阶角谱由追迹引擎计算。[CPU/CUDA 完整基准与工具链](stage05-hpc.md)

`spheroid` 比较球形和绕 `y` 轴对称的扁球形液滴。扁球半轴为 `(1,c,1)`，默认 `c=0.96`。程序对两种形状采用相同的入射圆盘坐标，用几何光学记录各次出射和分级远场。图中每列是一个内反射阶次，两种形状使用同一相对色标。[独立非球形几何对照](stage08-wave.md)

观察者场景、波动、雾虹和反演的运行命令见[项目内容与复跑入口](../README.md#项目包含什么)。

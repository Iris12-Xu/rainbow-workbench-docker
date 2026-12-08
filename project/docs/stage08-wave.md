## 08 球滴波动、雾虹与非球形边界验收

以球滴一次内反射为主虹项，对应 Debye `p=2`。用 Riccati–Hankel 出行波、切向场边界系数及角向分波递推，保存独立 S、P 复振幅。非偏振入射下两路的绝对微分散射截面为 `|Sᵢ/k|²/2`，单位 `m²/sr`。几何主虹取同一散射角上的角箱平均。Airy 的绝对系数由几何焦散亮侧的振荡平均匹配给出，适用于远离散射轴、Fresnel 振幅变化缓慢的孤立折叠焦散。本章定量验收针对水滴。 [Hovenac 与 Lock 的分波及 Airy 公式](https://ntrs.nasa.gov/api/citations/19920009025/downloads/19920009025.pdf) · [Laven 的虹峰对照](https://www.philiplaven.com/Publications/AO-56-19-G104a.pdf)

### 单色球滴

| 半径（µm） | S 前四峰的最大 Airy–Debye 角差 | S 主峰 Airy/Debye 高度比 | P 的最大峰位差 |
| ---: | ---: | ---: | ---: |
| 100 | `0.10956°` | `1.01977` | `0.91586°` |
| 500 | `0.01278°` | `1.00675` | `0.27671°` |
| 1,000 | `0.00508°` | `1.00423` | `0.15754°` |

三组使用 `650 nm`、相对折射率 `1.333`，几何焦散散射角 `137.92189°`。S 偏振的峰位与强度通过预设验收。P 偏振接近 Brewster 条件，普通 Airy 的近似偏差保留。增多分波后，按每通道峰值归一的最大复振幅变化为 `8.20×10⁻⁹`。角步长减半后，两通道峰位的最大变动小于 `1.78×10⁻⁴σ`，`σ` 为 Airy 角尺度。折射率匹配时主虹散射消失。全角积分与基于分波正交性的功率一致。

独立审查通过 Miller 递推、切向边界的线性方程组及 Legendre–Clenshaw 求和复算。三个正式半径下扩展分波的最大绝对复幅差 `7.47×10⁻¹²`，抽查角度的复振幅最大归一差 `5.53×10⁻¹²`。独立复算 24 个 S/P 峰及 18 个几何焦散邻箱，峰位差小于 `0.00005°`。原始独立复核与正式复跑使用相同的核心 `wave.py`。

### 宽带与雾虹

从已验收的 G173 直射加环日谱取 `380–780 nm`，使用 IAPWS 水折射率，按粒数加权作非相干叠加，并在 `cosρ` 上积分环带。半径 `12 µm` 的单粒径雾滴与 `250 µm` 的单粒径雨滴，在 `0.125°` 角箱上的宽带主峰连通半高宽分别为 `6.678°`、`2.105°`。同径雨滴 `550 nm` 的首个峰间隔 `1.0°`，对相邻谷的可见度 `0.827`。宽带量保留绝对 `W/sr` 每滴。显示色的曝光在同一粒径族内共享。雨滴和雾滴之间的绝对强度对照使用物理数组。

| 宽带粒径加密（7→13 点） | 0.125° 的 S/P 归一 L1 | 0.5° 的 S/P 归一 L1 | 1.0° 的 S/P 归一 L1 |
| --- | --- | --- | --- |
| 雾滴对数正态 | `0.280%` / `0.574%` | `0.273%` / `0.564%` | `0.216%` / `0.438%` |
| 雨滴对数正态 | `4.015%` / `3.396%` | `0.620%` / `0.524%` | `0.490%` / `0.430%` |

雨滴混合在原有 7→13 点比较中，`0.5°` 和 `1.0°` 角箱达到 `1%` 门槛，`0.125°` 超限。雨滴宽带 `30–48°` 的角窗总功率在 7/13 粒径点分别为 `3.079996×10⁻⁶ W`、`3.079982×10⁻⁶ W`。三个单色检查中最坏归一 L1 达 `15.11%`，相应雨滴混合细条纹仍由求积预算限制。光谱从 `20 nm` 加密至 `10 nm`，最坏逐偏振形状差 `0.5183%`。独立审查用 Simpson 重算光谱权重，复得 `467.82394 W/m²`。逐半径重跑 `550 nm` 输入并用不同权重与组箱方法重建，最大归一差 `8.66×10⁻¹⁵`。

#### `0.125°` 宽带雨滴收敛补算

固定中值半径 `250 µm`、几何标准差 `1.18`、`380–780 nm` 的原光谱网格和 `30–48°` 观测窗，单独加密粒径积分。分段 Gauss–Legendre 将对数半径改写为标准正态变量，以宽度为 1 的区间分段。基准每段用 6 点并截在 `±6`，加密每段用 10 点并扩大至 `±7`。比较保持入射光谱、角箱和 Debye 波动求解相同。

| 粒径求积对照 | `0.125°` 的 S/P 归一 L1 差 | `1%` 门槛 |
| --- | ---: | --- |
| Gauss–Hermite 25→49 点 | `1.376%` / `1.593%` | 超限 |
| Gauss–Hermite 49→73 点 | `0.634%` / `0.856%` | 达标 |
| Gauss–Hermite 49 点与加密分段 Gauss–Legendre | `0.539%` / `0.721%` | 达标 |
| Gauss–Hermite 73 点与加密分段 Gauss–Legendre | `0.354%` / `0.514%` | 达标 |
| 分段 Gauss–Legendre 基准→加密 | `0.032%` / `0.055%` | 达标 |

`0.125°` 宽带角谱从加密分段积分的原始功率数组读取。结论对应上述球滴分布、光谱和角窗。原始波动图保留 7/13 点工况。单波长细条纹的收敛需要按波长和偏振另行评价。[25→49 点摘要](evidence/wave-gh25-49/summary.json) · [49→73 点摘要](evidence/wave-gh49-73/summary.json) · [分段积分摘要](evidence/wave-legendre-crosscheck/summary.json) · [角谱数组](evidence/wave-legendre-crosscheck/physical.npz)

```bash
uv run --no-sync python -m rainbowmc.experiments.wave_mixtures --solar docs/evidence/10-workspace/astmg173.zip --radius-degrees 25 49 --out runs/repro-wave-gh25-49
uv run --no-sync python -m rainbowmc.experiments.wave_mixtures --solar docs/evidence/10-workspace/astmg173.zip --radius-degrees 49 73 --out runs/repro-wave-gh49-73
uv run --no-sync python -m rainbowmc.experiments.wave_radius_reference --solar docs/evidence/10-workspace/astmg173.zip --hermite runs/repro-wave-gh25-49/physical.npz --out runs/repro-wave-reference --workers 6
```

### 扁球主平面与全反射

成果页的球形与扁球形光路图取自本地 `spheroid_v1` 仿真。短长轴比为 `0.96`，折射率为 `4/3`，每种形状使用 `1,000,000` 条光线，最高 `4` 阶，采样种子为 `17`。本节的边界核查是另一组数值验证工况。

独立仿射圆弦和标量 Fresnel 核对两个主平面、五个轴比、13 个撞击参数和至 13 阶的逐事件。交点、方向和功率的最大绝对差分别为 `2.41×10⁻¹³`、`1.71×10⁻¹³`、`1.60×10⁻¹³`。轴比 `0.96` 时，圆截面、椭圆截面主虹焦散为 `42.02966°`、`37.75264°`。近球椭圆截面的解析导数 `97.91588°` 每单位轴比，圆截面导数为零。局部全反射的复振幅最大差 `2.49×10⁻¹⁶`，透射功率为零。非球部分验证几何光路与局部界面相位。全分波波场和干涉的验收范围为球滴。

单色峰位与宽带粒径实验分别使用 [wave_validation.py](../rainbowmc/experiments/wave_validation.py) 和 [wave_mixtures.py](../rainbowmc/experiments/wave_mixtures.py) 中的工况。摘要记录实际角网格、求积阶数和参与计算的源码哈希。原有 `rainbowmc.wave_study` 和 `rainbowmc.wave_mixtures` 命令也可继续复跑。

原始数据保存在 `~/rainbow-research/results/08-spherical-verified/`、`08-wave-mixtures-verified/` 和 `08-spheroid-boundary/`。各目录摘要登记源提交和运行环境。最终球滴及宽带复跑与独立审查所用原始数组逐项逐位相等，完整测试 81 项通过。

```bash
cd ~/rainbow-research/RainbowMC-NN
export OPENBLAS_NUM_THREADS=1
../tools/research-python/bin/python -B -m rainbowmc.experiments.wave_validation --out ../results/08-spherical-repeat
../tools/research-python/bin/python -B -m rainbowmc.experiments.wave_mixtures \
  --solar ../data/astm-g173-03/astmg173.zip --out ../results/08-mixtures-repeat
../tools/research-python/bin/python -B -m rainbowmc.spheroid_boundary_check --out ../results/08-spheroid-repeat.json
```

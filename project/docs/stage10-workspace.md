# 10 交互式科学计算工作台验收

Windows 可双击仓库根目录的 `launch-workbench.cmd`。也可运行下面的命令。

```powershell
uv run --locked --extra research --extra mie python -B -m rainbowmc.research_workspace --workspace runs/workspace gui
```

打开后可从「成果」浏览粒径贯穿案例、验证汇总和完整目录，再从「计算」打开跑次。在右上角切换中文和英文。证据包和早期跑次可以通过成果页的「导入资料」接入。表单先显示常用参数，可展开「更多设置」或选择标准配置。虚拟标定偏差、合成角扫描及球滴孔径都能从计算表单运行。[虚拟标定偏差的输入与输出](stage09-inverse.md#虚拟标定偏差)

选中已完成的合成角扫描，在「更多」里可以用 Debye 和完整 Mie 拟合同一份保存的观测。球滴光线追迹结果也可以从「更多」打开三维查看器或复算圆锥孔径。

切换界面语言时，成果页、计算页、对比页、三维查看器和已放大的图表会同步切换坐标标签。重绘读取原始或已核对的归档数据。`docs/figure-data/` 保存太阳谱对照、滴群观察图、单色波动曲线和宽带显示色所需的绘图数组。原图可从结果索引和证据归档查看。

工作台在同一项目中保存计算输入、原始结果、图表和来源。当前目录收录前九项的 12 类正式结果，包含球滴追迹、独立验证、太阳谱、采样、CPU/CUDA、代理、观察者场景、波动光学、雾虹、非球几何和两类反演。桌面可查看图、摘要、表和原始文件清单，并打开已有的交互式三维单滴查看器。

桌面 `Run…` 和脚本 `run` 共用 `Workspace.run`。可新算单滴、色散、观察者场景、波动对照、宽带雾虹和粒径反演。采样、性能与代理基准可作为既有结果附加。`Repeat run` 和 `Resume` 保留原记录，用原参数新建续跑记录。修复或复算后的结果可同已有结果并排选中，按兼容的坐标轴比较物理数组。显示信息、物理观测量、参考太阳谱、软件计时、合成观测及外部实测声明均随原始结果保存。

工作区以 `workspace.json` 保存索引，每次计算有独立结果目录。运行记录带输入、算法版本、运行状态、复算来源和文件 SHA-256。采用太阳谱的计算保留输入快照，复算可从快照读取。ZIP 中的 `report.json` 定位每个结果、原始资产和输入快照。读取结果和导出时核对哈希，修改过的归档会提示失败。

| 验收点 | 实际证据 |
| --- | --- |
| 同一输入在两个入口计算 | 固定 `m=4/3`、入射方向 `(2, −0.7, 3)`、1,024 条光线及 3 级内反射。Windows 原生 Tk 与 Windows 命令行输出的 10 个 NPZ 数组精确相等，代表光线 JSON 逐字节相等。Windows Tk 对照独立 WSL 脚本时，物理数组最大绝对差为 `9.76×10⁻¹⁸`，代表光线数值字段完全相等。 |
| 保存、重载和继续计算 | 原生 Tk 覆盖运行、重载、复算及比较。独立 WSL 命令行审查实际停止并终止了审查用运行进程，随后沿原记录恢复。太阳谱快照在外部原始文件移走后继续支持相同输入复算。 |
| 展示和报告 | 12 类历史记录的 57 个源文件与复制品逐一核对。原生 Tk 显示观察者场景、波动图和反演图，可查看采样 CSV，并成功启动独立三维 Tk 窗口。独立导出验证了 ZIP 中 37 个成员和校验值。 |
| 参数和数据错误 | 已检验不合法折射率、同时写入、源资产修改后的阻断，以及失败后已有记录和 ZIP 的可读性。外部实测导入保留声明的来源，合成反演和实测软件计时保留各自类别。 |

源码验收提交为 `229bef8`，工作区的完整测试 93 项通过。原生界面使用此提交的独立 Windows 检出，运行 Tk 8.6。独立命令行审查覆盖 `20bae0d` 的运行和归档逻辑，该逻辑沿用至最终版本。Windows 另实跑了色散、观察者场景、波动对照、宽带雾虹、单参数和联合反演六个入口。研究结果和独立验收记录保存在 WSL `~/rainbow-research/results/10-platform/`。预装历史结果及桌面验收截图保存在 Windows `runs/10-workspace/`。

## 运行

Windows 可双击预装目录中的 `launch-workspace.cmd`。从左侧选实验，`Plot` 查看图，`Summary` 查看输入和结论，`Data` 查看表。`Run…` 可启动新计算。使用太阳谱时可选同目录的 `astmg173.zip`。

以下命令从 WSL 项目根目录打开同一结果库。桌面入口需要可连接的 Tk 图形会话。

```bash
../tools/research-python/bin/python -B -m rainbowmc.research_workspace --workspace ../results/10-platform/workspace list
../tools/research-python/bin/python -B -m rainbowmc.research_workspace --workspace ../results/10-platform/workspace gui
```

## 导入完整 Mie 反演结果

已有的 Mie 结果从各阶段命令行生成。工作台接受模型失配、同观测模板比较、五档线宽、线宽过渡区和过渡区加密复核，可显示图、CSV 与摘要并导出 ZIP。以下命令从独立工作树根目录运行，将已有的最终细扫归档导入新工作区。[各阶段的来源和复算顺序](results-index.md)

```powershell
python -B -m rainbowmc.research_workspace --workspace runs/mie-workspace init
python -B -m rainbowmc.research_workspace --workspace runs/mie-workspace attach mie-inversion ../mie-linewidth-transition-verified
python -B -m rainbowmc.research_workspace --workspace runs/mie-workspace export runs/mie-workspace-report.zip
```

"""Unit-aware calculation form with two-way JSON editing."""

from importlib.util import find_spec
import json
from math import isfinite
import os
import tkinter as tk
from tkinter import filedialog, ttk

from .research_workspace import RUN_DEFAULTS


PARAMETERS = {
    "m": ("相对折射率", "Relative refractive index"),
    "direction": ("入射方向 [x, y, z]", "Incident direction [x, y, z]"),
    "rays": ("光线数", "Ray count"), "max_order": ("最高内反射阶", "Max. internal reflections"),
    "wavelengths_nm": ("波长列表 (nm)", "Wavelengths (nm)"),
    "solar": ("太阳光谱文件", "Solar spectrum file"),
    "wavelength_step_nm": ("波长步长 (nm)", "Wavelength step (nm)"),
    "shape": ("图像 [高, 宽] (px)", "Image [height, width] (px)"),
    "repeats": ("噪声重复数", "Noise draws"), "snrs": ("信噪比列表", "Signal-to-noise ratios"),
    "fwhm_deg": ("角响应宽度 (°)", "Angular FWHM (°)"),
    "sigma": ("归一噪声标准差", "Normalized noise standard deviation"),
    "seed": ("随机种子", "Random seed"), "noise": ("添加噪声", "Add noise"),
    "theta_offsets_deg": ("角度零点偏差 (°)", "Angle zero offsets (°)"),
    "fwhm_offsets_deg": ("角响应宽度偏差 (°)", "Angular FWHM offsets (°)"),
    "wavelength_offsets_nm": ("中心波长偏差 (nm)", "Center wavelength offsets (nm)"),
    "radius_step_um": ("半径搜索步长 (µm)", "Radius search step (µm)"),
    "radius_bounds_um": ("半径搜索范围 (µm)", "Radius search bounds (µm)"),
    "radius_half_span_um": ("半径搜索半宽 (µm)", "Radius search half-span (µm)"),
    "source_run": ("来源跑次", "Source run"), "rho_deg": ("虹角中心 ρ (°)", "Center rainbow angle ρ (°)"),
    "phi_deg": ("方位角中心 φ (°)", "Center azimuth φ (°)"),
    "half_angle_deg": ("孔径半开角 (°)", "Aperture half-angle (°)"),
    "wavelength_nm": ("指定波长 (nm，留空取默认)", "Wavelength (nm, optional)"),
    "aspect": ("短长轴比", "Minor-to-major axis ratio"),
    "counts": ("样本量列表", "Sample counts"), "threads": ("CPU 线程数", "CPU threads"),
    "smoke": ("运行 NumPy 快速检查", "Run NumPy smoke check"),
}
QUICK_OPTIONS = {
    "sphere": {"rays": 1024, "max_order": 2}, "spectrum": {"rays": 1024, "max_order": 2},
    "scene": {"wavelength_step_nm": 10., "shape": [66, 100]}, "inverse": {"repeats": 8},
    "sampling": {"counts": [1024], "repeats": 2}, "hpc": {"smoke": True, "repeats": 3},
    "spheroid-shape": {"rays": 16384, "max_order": 2},
    "scan-compare": {"radius_step_um": .10},
    "calibration-bias": {"theta_offsets_deg": [-.05, .05], "fwhm_offsets_deg": [-.1, .1],
                         "wavelength_offsets_nm": [-.5, .5], "repeats": 8, "radius_step_um": .05},
}
BASIC_PARAMETERS = {
    "sphere": {"m", "rays", "max_order"}, "spectrum": {"wavelengths_nm", "rays"},
    "scene": {"solar", "shape"}, "sampling": {"counts", "repeats"},
    "hpc": {"threads", "smoke"}, "spheroid-shape": {"aspect", "rays", "max_order"},
    "radius-scan": {"fwhm_deg", "sigma", "noise"}, "calibration-bias": {"snrs", "repeats"},
    "scan-compare": {"source_run", "radius_step_um"},
}


class RunForm:
    def __init__(self, parent, callback, workspace, language, toggle_language, kind_label, initial_kind=None,
                 *, runs=(), source_run=None):
        self.window = tk.Toplevel(parent)
        self.window.transient(parent)
        self.window.resizable(True, False)
        self.callback = callback
        self.workspace = workspace
        self.language = language
        self.toggle_language = toggle_language
        self.kind_label = kind_label
        self.runs = runs
        self.source_run = source_run
        self.kinds = tuple(RUN_DEFAULTS)
        self.widgets = []
        self.variables = {}
        self.field_rows = {}
        self.source_ids = {}
        self.advanced = False
        self.show_details = False
        body = ttk.Frame(self.window, padding=16)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)

        self._label(ttk.Label(body), "实验", "Experiment").grid(row=0, column=0, sticky="w", padx=(0, 12))
        self.kind = ttk.Combobox(body, state="readonly", width=34)
        self.kind.grid(row=0, column=1, sticky="ew")
        self.language_button = ttk.Button(body, command=self._switch_language)
        self.language_button.grid(row=0, column=2, padx=(6, 0))
        self._label(ttk.Label(body), "跑次名称", "Run label").grid(row=1, column=0, sticky="w")
        self.run_label = ttk.Entry(body)
        self.run_label.grid(row=1, column=1, columnspan=2, sticky="ew", pady=6)
        self._label(ttk.Label(body), "参数预设", "Parameter preset").grid(row=2, column=0, sticky="w")
        self.preset = ttk.Combobox(body, state="readonly", width=23)
        self.preset.grid(row=2, column=1, sticky="w")
        self.mode = ttk.Button(body, command=self._toggle_advanced)
        self.mode.grid(row=5, column=0, sticky="w")
        self.details_button = ttk.Button(body, command=self._toggle_details)
        self.details_button.grid(row=2, column=2, sticky="e", pady=(0, 6))

        self.fields = ttk.Frame(body)
        self.fields.columnconfigure(1, weight=1)
        self.fields.grid(row=3, column=0, columnspan=3, sticky="ew")
        self.source_editor = tk.Text(body, width=65, height=13, padx=8, pady=7, wrap="none", font="TkFixedFont")
        self.source_editor.grid(row=3, column=0, columnspan=3, sticky="ew")
        self.source_editor.grid_remove()
        self.error = tk.StringVar(self.window)
        ttk.Label(body, textvariable=self.error, foreground="#9d2f30", wraplength=540).grid(
            row=4, column=0, columnspan=3, sticky="w", pady=5)
        self.command_button = ttk.Button(body, command=self._copy_hpc_command)
        self.command_button.grid(row=6, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.command_button.grid_remove()
        controls = ttk.Frame(body)
        controls.grid(row=5, column=0, columnspan=3, sticky="e")
        self._label(ttk.Button(controls, command=self.window.destroy), "关闭", "Close").pack(side="left", padx=(0, 5))
        self._label(ttk.Button(controls, style="Primary.TButton", command=self._accept), "运行", "Run").pack(side="left")

        self._translate(init=True)
        self.kind.current(self.kinds.index(initial_kind) if initial_kind in self.kinds else 0)
        self._select_kind()
        self.kind.bind("<<ComboboxSelected>>", self._select_kind)
        self.preset.bind("<<ComboboxSelected>>", self._load_preset)
        self.window.bind("<Escape>", lambda _event: self.window.destroy())
        self.window.grab_set()
        self.kind.focus_set()

    def _label(self, widget, zh, en):
        self.widgets.append((widget, (zh, en)))
        return widget

    def _tr(self, zh, en):
        return (zh, en)[self.language()]

    def _translate(self, init=False):
        lang = self.language()
        kind, preset = (0, 0) if init else (max(0, self.kind.current()), max(0, self.preset.current()))
        self.window.title(self._tr("新建计算", "New calculation"))
        self.language_button.configure(text=self._tr("English", "中文"))
        self.kind.configure(values=[self.kind_label(key, lang) for key in self.kinds])
        self.kind.current(kind)
        presets = [self._tr("标准配置", "Standard settings")]
        if self.kinds[kind] in QUICK_OPTIONS:
            presets.append(self._tr("快速演示", "Quick demonstration"))
        self.preset.configure(values=presets)
        preset = min(preset, len(presets) - 1)
        self.preset.current(preset)
        self.mode.configure(text=self._tr("参数表单", "Parameter form") if self.advanced else self._tr("高级 JSON", "Advanced JSON"))
        for widget, labels in self.widgets + self.field_labels:
            widget.configure(text=labels[lang])
        if kind >= 0 and self.kinds[kind] == "hpc" and not hasattr(os, "sched_getaffinity"):
            self.command_button.configure(text=self._tr("复制 WSL 复算命令", "Copy WSL reproduction command"))
            self.command_button.grid()
        else:
            self.command_button.grid_remove()

    def _select_kind(self, _event=None):
        self._translate()
        self.preset.current(1 if self._current_kind() in QUICK_OPTIONS else 0)
        self._load_preset()

    def _copy_hpc_command(self):
        self.window.clipboard_clear()
        self.window.clipboard_append("python -B -m rainbowmc.experiments.hpc --out runs/repro-stage05")
        self.error.set(self._tr("已复制基础命令。CUDA 库与原始环境见阶段 05 说明。",
                                "Base command copied. See Stage 05 for the CUDA library and original environment."))

    def _switch_language(self):
        self.toggle_language()
        self._translate()
        self._apply_details()

    @property
    def field_labels(self):
        return [item for _, _, labels in self.variables.values() for item in labels]

    def _current_kind(self):
        return self.kinds[self.kind.current()]

    def _load_preset(self, _event=None):
        kind = self._current_kind()
        values = RUN_DEFAULTS[kind] | (QUICK_OPTIONS.get(kind, {}) if self.preset.current() == 1 else {})
        if "source_run" in values and self.source_run:
            values["source_run"] = self.source_run
        self._populate(values)
        self._write_json(values)
        self.error.set("")

    def _populate(self, values):
        for child in self.fields.winfo_children():
            child.destroy()
        self.variables.clear()
        self.field_rows.clear()
        self.source_ids.clear()
        for row, (key, value) in enumerate(values.items()):
            label = ttk.Label(self.fields)
            label.grid(row=row, column=0, sticky="w", padx=(0, 12), pady=3)
            labels = [(label, PARAMETERS.get(key, (key, key)))]
            if key == "source_run":
                allowed = {"solar": ("spectrum",), "scan-compare": ("radius-scan",),
                           "aperture": ("sphere", "spectrum")}[self._current_kind()]
                options = [run for run in self.runs if run["status"] == "complete" and run["kind"] in allowed]
                self.source_ids = {f"{run['label']} [{run['id'][:8]}]": run["id"] for run in options}
                label_value = next((label for label, identity in self.source_ids.items() if identity == value), "")
                variable = tk.StringVar(self.fields, label_value)
                field = ttk.Combobox(self.fields, values=tuple(self.source_ids), textvariable=variable, state="readonly", width=37)
            elif type(value) is bool:
                variable = tk.BooleanVar(self.fields, value)
                field = ttk.Checkbutton(self.fields, variable=variable)
            else:
                display = json.dumps(value) if isinstance(value, list) else ("" if value is None else str(value))
                variable = tk.StringVar(self.fields, display)
                field = ttk.Entry(self.fields, textvariable=variable, width=38)
            field.grid(row=row, column=1, sticky="ew", pady=3)
            if key == "solar":
                browse = ttk.Button(self.fields, command=lambda var=variable: self._browse_solar(var))
                browse.grid(row=row, column=2, padx=(6, 0))
                labels.append((browse, ("浏览…", "Browse…")))
            self.variables[key] = variable, RUN_DEFAULTS[self._current_kind()][key], labels
            self.field_rows[key] = [widget for widget, _ in labels] + [field]
        self._translate()
        self._apply_details()

    def _toggle_details(self):
        if self.advanced:
            self._toggle_advanced()
            if self.advanced:
                return
        self.show_details = not self.show_details
        self._apply_details()

    def _apply_details(self):
        basic = BASIC_PARAMETERS.get(self._current_kind(), self.field_rows.keys())
        for key, widgets in self.field_rows.items():
            for widget in widgets:
                widget.grid() if self.show_details or key in basic else widget.grid_remove()
        self.details_button.configure(text=(self._tr("收起设置", "Fewer settings") if self.show_details
                                            else self._tr("更多设置", "More settings")))
        self.details_button.grid() if self.field_rows else self.details_button.grid_remove()
        self.mode.grid() if self.show_details and self.field_rows else self.mode.grid_remove()

    def _browse_solar(self, variable):
        path = filedialog.askopenfilename(parent=self.window, initialdir=self.workspace,
                                          filetypes=((self._tr("太阳光谱表", "Solar spectrum tables"), ("*.csv", "*.zip")),))
        if path:
            variable.set(path)

    def _write_json(self, values):
        self.source_editor.delete("1.0", "end")
        self.source_editor.insert("1.0", json.dumps(values, ensure_ascii=False, indent=2))

    def _values(self):
        if self.advanced:
            values = json.loads(self.source_editor.get("1.0", "end-1c"))
            defaults = RUN_DEFAULTS[self._current_kind()]
            if not isinstance(values, dict) or values.keys() - defaults.keys():
                raise ValueError(self._tr("请使用只含已知参数的 JSON 对象。", "Use a JSON object with known parameters."))
            return defaults | values
        values = {}
        for key, (variable, default, _labels) in self.variables.items():
            raw = variable.get()
            try:
                if key == "source_run":
                    values[key] = self.source_ids.get(raw, "")
                elif type(default) is bool:
                    values[key] = raw
                elif type(default) in (int, float):
                    values[key] = type(default)(raw)
                    if not isfinite(values[key]):
                        raise ValueError
                elif isinstance(default, list):
                    values[key] = json.loads(raw)
                    if not isinstance(values[key], list) or any(type(v) not in (int, float) or not isfinite(v) for v in values[key]):
                        raise ValueError
                else:
                    values[key] = raw.strip() or None
            except (TypeError, ValueError) as error:
                label = PARAMETERS.get(key, (key, key))[self.language()]
                raise ValueError(self._tr(f"请检查参数：{label}", f"Check this setting: {label}")) from error
        return values

    def _toggle_advanced(self):
        try:
            values = self._values()
            if self.advanced:
                self._populate(values)
                self.fields.grid()
                self.source_editor.grid_remove()
            else:
                self._write_json(values)
                self.fields.grid_remove()
                self.source_editor.grid()
        except ValueError as error:
            self.error.set(str(error))
            return
        self.error.set("")
        self.advanced = not self.advanced
        self._translate()
        self._apply_details()

    def _accept(self):
        kind = self._current_kind()
        try:
            values = self._values()
            if kind in {"calibration-bias", "scan-compare"} and find_spec("miepython") is None:
                raise ValueError(self._tr("请先安装完整 Mie 依赖：uv sync --locked --extra research --extra mie",
                                          "Install full Mie dependencies: uv sync --locked --extra research --extra mie"))
            if kind == "hpc" and not hasattr(os, "sched_getaffinity"):
                raise ValueError(self._tr("阶段 05 基准用 Linux/WSL。Windows 下可选择球滴与查表计时。",
                                          "Stage 05 requires Linux/WSL. For Windows choose the native sphere and lookup benchmark."))
            if kind == "hpc" and not values["smoke"] and any(find_spec(name) is None for name in ("numba", "psutil")):
                raise ValueError(self._tr("完整 CPU 基准需要 Numba 和 psutil；可使用快速演示。",
                                          "The full CPU benchmark requires Numba and psutil. The quick demo is available."))
            if "source_run" in values and not values["source_run"]:
                raise ValueError(self._tr("请选择一条已完成的来源跑次。", "Select a completed source run."))
        except ValueError as error:
            self.error.set(str(error))
            return
        label = self.run_label.get().strip() or None
        self.window.destroy()
        self.callback(kind, values, label)

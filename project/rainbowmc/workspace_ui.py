"""RainbowMC-NN 实验工作区的 Tk 界面。"""

import csv
import json
from math import isfinite
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
from time import monotonic
import tkinter as tk
from tkinter import filedialog, font as tkfont, ttk

import numpy as np
from PIL import Image, ImageTk

from .catalog_ui import CatalogView
from .catalog_figures import render_scientific_figure
from .figure_preview import open_large_figure
from .plot_recipes import resolve_run_plot
from .research_workspace import CalculationCancelled, LABELS, RUN_DEFAULTS, Workspace, WorkspaceBusy, _write_json
from .run_form import RunForm
from .result_curves import load_curves
from .workspace_worker import CalculationProcess
from .workspace_history import import_history
from .workspace_queue import RunQueue


BG = "#f1f4f7"
PANEL = "#ffffff"
INK = "#192c3a"
MUTED = "#4d6474"
LINE = "#cad4dc"
ACCENT = "#145e72"
SELECTION = "#dcecf0"
CSV_ROWS = 300

ACTION_LABELS = {
    "run": ("运行计算…", "Run…"), "attach": ("导入…", "Attach…"),
    "resume": ("继续计算", "Resume"), "compare": ("比较", "Compare"),
    "export": ("导出 ZIP…", "Export ZIP…"), "viewer": ("打开三维查看器", "Open 3D viewer"),
    "reload": ("重新加载", "Reload"),
    "aperture": ("探测孔径…", "Detector aperture…"),
    "scan_compare": ("用 Debye 和 Mie 拟合…", "Fit with Debye and Mie…"),
}
KIND_ZH = {
    "sphere": "球滴光线追迹", "spectrum": "单滴色散", "validation": "独立球滴验证",
    "solar": "参考太阳谱", "sampling": "蒙特卡洛采样", "hpc": "CPU 与 CUDA 基准",
    "surrogate": "角谱代理", "scene": "观察者场景", "wave": "Airy 与 Debye 对照",
    "mixture": "宽带雨虹与雾虹", "spheroid": "扁球边界核查", "inverse": "粒径反演",
    "joint": "半径与波长可辨识性", "measured": "外部观测归档", "radius-scan": "单滴角扫描与粒径拟合",
    "mie-inversion": "完整 Mie 粒径与线宽研究",
    "calibration-bias": "虚拟标定偏差",
    "aperture": "圆锥探测孔径", "spheroid-shape": "球形与扁球形对照",
    "sphere-bench": "本机球滴与查表计时",
    "historical": "历史探索记录",
    "scan-compare": "同一合成角扫描的 Debye/Mie 对照",
}
STATE_ZH = {"running": "运行中", "complete": "已完成", "failed": "失败", "cancelled": "已取消"}
DATA_ZH = {
    "numerical_simulation": "数值仿真", "synthetic_observation": "合成观测", "synthetic_scene": "合成场景",
    "published_reference_and_simulation": "公开参考与仿真", "measured_software_timing": "程序计时",
    "historical_exploratory_evidence": "历史探索材料", "external_measured_observation": "外部观测归档",
}


def _kind_label(kind, language):
    return (KIND_ZH if language == 0 else LABELS).get(kind, kind)


def _scrolled_tree(parent, **options):
    tree = ttk.Treeview(parent, **options)
    vertical = ttk.Scrollbar(parent, command=tree.yview)
    horizontal = ttk.Scrollbar(parent, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
    tree.grid(row=0, column=0, sticky="nsew")
    vertical.grid(row=0, column=1, sticky="ns")
    horizontal.grid(row=1, column=0, sticky="ew")
    parent.rowconfigure(0, weight=1)
    parent.columnconfigure(0, weight=1)
    return tree


def _json_text(data):
    return json.dumps(data, indent=2, ensure_ascii=False, default=str)


def _configure_columns(tree, headings, rows=()):
    columns = [f"field_{i}" for i in range(len(headings))]
    tree.configure(columns=columns, show="headings")
    measure = tkfont.nametofont("TkDefaultFont", root=tree).measure
    for index, (col, heading) in enumerate(zip(columns, headings)):
        tree.heading(col, text=heading, anchor="w")
        measured = max([measure(heading), *(measure(row[index]) for row in rows if index < len(row))])
        tree.column(col, width=max(95, min(300, measured + 24)), stretch=False)


def _clear_table(tree):
    items = tree.get_children()
    if items:
        tree.delete(*items)


def _flatten_comparison(data, prefix=()):
    if isinstance(data, dict):
        for key, value in data.items():
            yield from _flatten_comparison(value, (*prefix, str(key)))
    elif isinstance(data, list):
        for i, value in enumerate(data):
            yield from _flatten_comparison(value, (*prefix, str(i + 1)))
    else:
        display = f"{data:.8g}" if isinstance(data, float) else "—" if data is None else str(data)
        yield " / ".join(prefix), display


class _AttachDialog:
    def __init__(self, parent, callback, workspace_root, language):
        self.window = tk.Toplevel(parent)
        self.window.transient(parent)
        self.window.title(("导入已完成的结果", "Attach a completed run")[language])
        body = ttk.Frame(self.window, padding=16)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        kinds = tuple(kind for kind in LABELS if kind != "measured")
        kind_choice = ttk.Combobox(body, values=[_kind_label(kind, language) for kind in kinds], state="readonly", width=32)
        label = ttk.Entry(body, width=34)
        directory = tk.StringVar(self.window)
        source = ttk.Entry(body, textvariable=directory, width=34)
        for row, (caption, field) in enumerate(((("实验", "Experiment"), kind_choice),
                                                (("跑次名称", "Run label"), label), (("结果目录", "Run directory"), source))):
            ttk.Label(body, text=caption[language]).grid(row=row, column=0, sticky="w", padx=(0, 10))
            field.grid(row=row, column=1, sticky="ew", pady=3)
        kind_choice.current(0)

        def browse():
            folder = filedialog.askdirectory(parent=self.window, initialdir=workspace_root, mustexist=True)
            if folder:
                directory.set(folder)

        ttk.Button(body, text=("浏览…", "Browse…")[language], command=browse).grid(row=2, column=2, padx=(5, 0))
        error = tk.StringVar(self.window)
        ttk.Label(body, textvariable=error, foreground="#9d2f30").grid(row=3, column=0, columnspan=3, sticky="w")

        def accept():
            if not directory.get().strip():
                error.set(("请选择已完成的结果目录。", "Select the completed run directory.")[language])
                return
            selected = kinds[kind_choice.current()], Path(directory.get().strip()), label.get().strip() or None
            self.window.destroy()
            callback(*selected)

        ttk.Button(body, text=("取消", "Cancel")[language], command=self.window.destroy).grid(row=4, column=1, sticky="e", pady=(6, 0))
        ttk.Button(body, text=("导入", "Attach")[language], style="Primary.TButton", command=accept).grid(row=4, column=2, pady=(6, 0))
        self.window.bind("<Escape>", lambda _event: self.window.destroy())
        self.window.grab_set()


class WorkspaceUI:
    def __init__(self, root, workspace):
        self.root = root
        self.workspace = workspace
        self.preferences_path = workspace.root / "ui-preferences.json"
        try:
            preference = json.loads(self.preferences_path.read_text(encoding="utf-8"))
            self.language = int(preference.get("language") == "en")
        except (OSError, ValueError, AttributeError):
            self.language = 0
        self.busy = False
        self.last_error = None
        self.dialog = None
        self.viewer_processes = []
        self._records = {}
        self._current_id = None
        self._run_directory = None
        self._source_image = None
        self._tk_image = None
        self._image_timer = None
        self._completion = Queue()
        self._close_after_job = False
        self._job = None
        self._queue = RunQueue(workspace)
        self._progress_tick = 0.
        self._table_key = None
        self._table_rows = []
        self._table_headers = ()
        self._table_sort = None
        self._table_page = 0
        self._curve_data = []
        self._curve_record_id = None
        self._comparison_result = None
        self._redraw_comparison = None
        self._current_plot_loader = None
        self.raw_summary = False
        self.status = tk.StringVar(master=root)
        self._style()
        self._layout()
        self._update_language()
        try:
            self.workspace.recover_interrupted()
        except RuntimeError:
            # A different running process still owns the lock.
            pass
        self.refresh()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(500, self._poll_queue)

    def _style(self):
        self.root.geometry("1240x790")
        self.root.minsize(940, 610)
        self.root.configure(background=BG)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        default_font = tkfont.nametofont("TkDefaultFont", root=self.root)
        self._title_font = tkfont.Font(root=self.root, **default_font.actual())
        self._record_font = tkfont.Font(root=self.root, **default_font.actual())
        self._title_font.configure(size=19, weight="bold")
        self._record_font.configure(size=14, weight="bold")
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=INK)
        style.configure("Title.TLabel", font=self._title_font)
        style.configure("Record.TLabel", font=self._record_font)
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("TButton", padding=(10, 5))
        style.configure("Primary.TButton", foreground="white", background=ACCENT)
        style.map("Primary.TButton", background=[("disabled", "#9baeb7"), ("active", "#187084")])
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=INK,
                        rowheight=26, bordercolor=LINE)
        style.configure("Treeview.Heading", background="#e4ebef", foreground=INK)
        style.map("Treeview", background=[("selected", SELECTION)], foreground=[("selected", INK)])
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(12, 5))

    def _layout(self):
        header = ttk.Frame(self.root, padding=(18, 11, 18, 7))
        header.pack(fill="x")
        self.language_button = ttk.Button(header, command=self._toggle_language)
        self.language_button.pack(side="right", anchor="n")
        ttk.Label(header, text="RainbowMC-NN", style="Title.TLabel").pack(anchor="w")
        self.navigation = ttk.Notebook(self.root)
        self.navigation.pack(fill="both", expand=True, padx=10)
        self.catalog = CatalogView(self.navigation, lambda: self.language, lambda: self._records.values(),
                                   self._open_catalog_run, self._start_catalog_run, self._import_history,
                                   self.workspace.artifact)
        self.run_page = ttk.Frame(self.navigation)
        self.navigation.add(self.catalog)
        self.navigation.add(self.run_page)

        actions = ttk.Frame(self.run_page, padding=(18, 3, 18, 10))
        actions.pack(fill="x")
        self.action_buttons = {}
        self.menu_actions = {}
        self.more_button = ttk.Menubutton(actions)
        self.more_menu = tk.Menu(self.more_button, tearoff=False)
        self.more_button.configure(menu=self.more_menu)
        commands = (
            ("run", "Run…", lambda: self._task("run")), ("attach", "Attach…", lambda: self._task("attach")),
            ("resume", "Resume", self._resume), ("compare", "Compare", self._compare),
            ("export", "Export ZIP…", self._export), ("viewer", "Open 3D viewer", self._open_viewer),
            ("aperture", "Detector aperture…", self._start_aperture),
            ("scan_compare", "Fit with Debye and Mie…", self._start_scan_comparison),
            ("reload", "Reload", self.refresh),
        )
        for key, label, command in commands:
            if key in {"run", "compare"}:
                button = ttk.Button(actions, text=label, command=command,
                                    style="Primary.TButton" if key == "run" else "TButton")
                button.pack(side="left", padx=(0, 6))
                self.action_buttons[key] = button
            else:
                self.more_menu.add_command(label=label, command=command)
                self.menu_actions[key] = self.more_menu.index("end")
        self.more_menu.add_separator()
        self.more_menu.add_command(command=self._open_workspace_folder)
        self.more_button.pack(side="left")
        ttk.Separator(self.run_page).pack(fill="x", padx=18)

        shell = ttk.Frame(self.run_page, padding=(18, 12, 18, 8))
        shell.pack(fill="both", expand=True)
        shell.columnconfigure(1, weight=1)
        shell.rowconfigure(0, weight=1)
        library = ttk.Frame(shell)
        library.grid(row=0, column=0, sticky="nsew", padx=(0, 13))
        self.library_title = ttk.Label(library, style="Record.TLabel")
        self.library_title.pack(anchor="w", pady=(0, 6))
        library_body = ttk.Frame(library)
        library_body.pack(fill="both", expand=True)
        self.library = ttk.Treeview(library_body, columns=("status",), show="tree headings", selectmode="extended")
        self.library.heading("#0", text="Run", anchor="w")
        self.library.heading("status", text="Status", anchor="w")
        self.library.column("#0", width=208, minwidth=140)
        self.library.column("status", width=82, minwidth=72, stretch=False)
        library_scroll = ttk.Scrollbar(library_body, command=self.library.yview)
        self.library.configure(yscrollcommand=library_scroll.set)
        self.library.pack(side="left", fill="both", expand=True)
        library_scroll.pack(side="left", fill="y")
        self.library.bind("<<TreeviewSelect>>", self._selection_changed)

        details = ttk.Frame(shell)
        details.grid(row=0, column=1, sticky="nsew")
        self.record_title = tk.StringVar(master=self.root)
        self.record_detail = tk.StringVar(master=self.root)
        ttk.Label(details, textvariable=self.record_title, style="Record.TLabel").pack(anchor="w")
        ttk.Label(details, textvariable=self.record_detail, style="Muted.TLabel").pack(anchor="w", pady=(3, 7))
        self.tabs = ttk.Notebook(details)
        self.tabs.pack(fill="both", expand=True)
        self.plot_tab, self.summary_tab, self.data_tab, self.compare_tab, self.curve_tab = (
            ttk.Frame(self.tabs, padding=8) for _ in range(5))
        for tab in (self.plot_tab, self.summary_tab, self.data_tab, self.compare_tab, self.curve_tab):
            self.tabs.add(tab)
        self.tabs.hide(self.compare_tab)
        self.tabs.hide(self.curve_tab)
        self.tabs.bind("<<NotebookTabChanged>>", self._analysis_tab_changed)
        self.curve_choice = ttk.Combobox(self.curve_tab, state="readonly", width=45)
        self.curve_choice.pack(anchor="w")
        self.curve_choice.bind("<<ComboboxSelected>>", lambda _event: self._plot_curve())
        self.curve_pane = ttk.Frame(self.curve_tab)
        self.curve_pane.pack(expand=True, fill="both")

        plot_controls = ttk.Frame(self.plot_tab)
        plot_controls.pack(fill="x", pady=(0, 6))
        self.plot_choice = ttk.Combobox(plot_controls, state="disabled", width=34)
        self.plot_choice.pack(side="left")
        self.plot_choice.bind("<<ComboboxSelected>>", self._load_image)
        self.curves_button = ttk.Button(plot_controls, command=lambda: self._select_secondary_tab(self.curve_tab))
        self.curves_button.pack(side="left", padx=(6, 0))
        self.enlarge_plot = ttk.Button(plot_controls, command=self._open_large_plot)
        self.plot = tk.Canvas(self.plot_tab, background=PANEL, highlightthickness=1, highlightbackground=LINE)
        self.plot.pack(fill="both", expand=True)
        self.plot.bind("<Configure>", self._schedule_image)
        self.plot.bind("<Double-Button-1>", lambda _event: self._open_large_plot())

        self.summary = tk.Text(self.summary_tab, width=40, height=10, state="disabled", wrap="none", padx=10, pady=8,
                               background=PANEL, foreground=INK, highlightthickness=1, highlightbackground=LINE,
                               relief="flat", font="TkFixedFont")
        sy = ttk.Scrollbar(self.summary_tab, command=self.summary.yview)
        sx = ttk.Scrollbar(self.summary_tab, orient="horizontal", command=self.summary.xview)
        self.summary.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        self.summary_switch = ttk.Button(self.summary_tab, command=self._toggle_summary)
        self.summary_switch.grid(row=0, column=0, sticky="w", pady=(0, 5))
        self.summary.grid(row=1, column=0, sticky="nsew")
        sy.grid(row=1, column=1, sticky="ns")
        sx.grid(row=2, column=0, sticky="ew")
        self.summary_tab.rowconfigure(1, weight=1)
        self.summary_tab.columnconfigure(0, weight=1)

        data_tools = ttk.Frame(self.data_tab)
        data_tools.pack(fill="x", pady=(0, 6))
        self.data_choice = ttk.Combobox(data_tools, state="readonly", width=24)
        self.data_choice.pack(side="left")
        self.data_choice.bind("<<ComboboxSelected>>", self._show_data)
        self.search_label = ttk.Label(data_tools)
        self.search_label.pack(side="left", padx=(7, 3))
        self.table_search = tk.StringVar(self.root)
        ttk.Entry(data_tools, textvariable=self.table_search, width=20).pack(side="left")
        self.table_search.trace_add("write", self._filter_data)
        self.page_forward = ttk.Button(data_tools, text="›", width=2, command=lambda: self._advance_data(1))
        self.page_forward.pack(side="right")
        self.page_back = ttk.Button(data_tools, text="‹", width=2, command=lambda: self._advance_data(-1))
        self.page_back.pack(side="right")
        self.data_note = tk.StringVar(master=self.root)
        ttk.Label(self.data_tab, textvariable=self.data_note, style="Muted.TLabel").pack(side="bottom", anchor="w")
        table_area = ttk.Frame(self.data_tab)
        table_area.pack(fill="both", expand=True)
        self.data = _scrolled_tree(table_area, show="headings")

        self.compare_note = tk.StringVar(master=self.root, value="Select two completed runs and choose Compare.")
        ttk.Label(self.compare_tab, textvariable=self.compare_note, style="Muted.TLabel").pack(anchor="w", pady=(0, 6))
        self.export_comparison = ttk.Button(self.compare_tab, command=self._save_comparison)
        self.export_comparison.pack(anchor="w", pady=(0, 6))
        self.export_comparison.state(["disabled"])
        compare_area = ttk.Frame(self.compare_tab)
        compare_area.pack(fill="x")
        self.comparison = _scrolled_tree(compare_area, show="headings", height=5)
        _configure_columns(self.comparison, ("Metric", "Value"))
        self.comparison.column("field_0", width=415, stretch=True)
        self.comparison.column("field_1", width=153)
        self.compare_plot = ttk.Frame(self.compare_tab)
        self.compare_plot.pack(fill="both", expand=True, pady=(6, 0))

        ttk.Separator(self.run_page).pack(fill="x", padx=18)
        footer = ttk.Frame(self.run_page, padding=(18, 6, 18, 8))
        footer.pack(fill="x")
        ttk.Label(footer, textvariable=self.status, style="Muted.TLabel", wraplength=940).pack(side="left", fill="x")
        self.progress = ttk.Progressbar(footer, length=145, mode="indeterminate")
        self.cancel_button = ttk.Button(footer, command=self._cancel_calculation)
        self.log_button = ttk.Button(footer, command=self._show_log)
        self.queue_button = ttk.Button(footer, command=self._show_queue)

    def _update_language(self):
        language = self.language
        self.root.title(("RainbowMC-NN  |  成果与计算", "RainbowMC-NN  |  Results and runs")[language])
        self.language_button.configure(text=("English", "中文")[language])
        self.navigation.tab(self.catalog, text=("成果", "Results")[language])
        self.navigation.tab(self.run_page, text=("计算", "Runs")[language])
        self.library_title.configure(text=("实验库", "Experiment library")[language])
        self.library.heading("#0", text=("跑次", "Run")[language])
        self.library.heading("status", text=("状态", "Status")[language])
        for key, button in self.action_buttons.items():
            button.configure(text=ACTION_LABELS[key][language])
        for key in self.menu_actions:
            self._menu_label(key, ACTION_LABELS[key])
        self.more_button.configure(text=("更多…", "More…")[language])
        self.more_menu.entryconfigure("end", label=("打开工作区文件夹", "Open workspace folder")[language])
        local_tabs = ((self.plot_tab, ("图表", "Plot")), (self.summary_tab, ("摘要", "Summary")),
                      (self.data_tab, ("数据", "Data")), (self.compare_tab, ("比较", "Comparison")),
                      (self.curve_tab, ("交互曲线", "Interactive curves")))
        for tab, label in local_tabs:
            self.tabs.tab(tab, text=label[language])
        self.curves_button.configure(text=("交互曲线", "Interactive curves")[language])
        self.enlarge_plot.configure(text=("放大图", "Enlarge")[language])
        self.search_label.configure(text=("筛选", "Filter")[language])
        if not self.comparison.get_children():
            self.compare_note.set(("选择两个已完成的同类跑次，然后点击比较。",
                                   "Select two completed runs of the same kind and choose Compare.")[language])
        self.comparison.heading("field_0", text=("指标", "Metric")[language])
        self.comparison.heading("field_1", text=("值", "Value")[language])
        self.export_comparison.configure(text=("保存比较结果…", "Save comparison…")[language])
        self.cancel_button.configure(text=("取消计算", "Cancel calculation")[language])
        self.log_button.configure(text=("运行日志", "Run log")[language])
        self._update_queue_button()

    def _toggle_language(self):
        plot_index = self.plot_choice.current()
        curve_index = self.curve_choice.current()
        self.language = 1 - self.language
        try:
            _write_json(self.preferences_path, {"language": ("zh", "en")[self.language]})
        except OSError as error:
            self.status.set(str(error))
        self._update_language()
        self.refresh()
        if 0 < plot_index < len(self.plot_choice.cget("values")):
            self.plot_choice.current(plot_index)
            self._load_image()
        if 0 < curve_index < len(self._curve_data) and self.tabs.select() == str(self.curve_tab):
            self.curve_choice.current(curve_index)
            self._plot_curve()
        if self._redraw_comparison is not None:
            self._redraw_comparison()
        self.root.event_generate("<<PlotLanguageChanged>>")

    def _open_catalog_run(self, record_id):
        self.navigation.select(self.run_page)
        self.refresh(focus=record_id)

    def _menu_label(self, key, labels):
        self.more_menu.entryconfigure(self.menu_actions[key], label=labels[self.language])

    def _open_workspace_folder(self):
        if os.name == "nt":
            os.startfile(self.workspace.root)
        else:
            import webbrowser

            webbrowser.open(self.workspace.root.as_uri())

    def _select_secondary_tab(self, tab):
        self.tabs.add(tab)
        self.tabs.select(tab)

    def _import_history(self, source):
        def complete(records):
            count = len(records)
            self.catalog.material_note.set((f"已加入 {count} 条可核对的历史记录。",
                                            f"Imported {count} traceable historical records.")[self.language])

        self._work(("正在核对历史材料…", "Checking historical records…")[self.language],
                   lambda: import_history(self.workspace, source), complete)

    def _start_catalog_run(self, kind, *, check=False):
        available = kind in RUN_DEFAULTS and (not self.busy or self._job is not None)
        if check:
            return available
        if available:
            self.navigation.select(self.run_page)
            self._task("run", initial_kind=kind)

    def _selected(self):
        return [self._records[key] for key in self.library.selection() if key in self._records]

    def _update_buttons(self):
        selected = self._selected()
        complete = bool(selected) and all(r["status"] == "complete" for r in selected)
        repeat = len(selected) == 1 and selected[0].get("origin") == "generated" and selected[0]["kind"] in RUN_DEFAULTS
        repeat_label = ("重新计算", "Repeat run") if repeat and complete else ACTION_LABELS["resume"]
        self._menu_label("resume", repeat_label)
        allows = {"run": bool(RUN_DEFAULTS), "attach": bool(LABELS),
                  "resume": repeat,
                  "compare": len(selected) >= 2 and complete,
                  "export": complete or not selected and any(r["status"] == "complete" for r in self._records.values()),
                  "viewer": len(selected) == 1 and complete and self._is_sphere(),
                  "scan_compare": len(selected) == 1 and complete and selected[0]["kind"] == "radius-scan",
                  "aperture": len(selected) == 1 and complete and self._is_sphere(), "reload": True}
        for key in allows:
            available = not self.busy or (self._job is not None and key in {"run", "resume"})
            enabled = allows[key] and available
            if key in self.action_buttons:
                self.action_buttons[key].state(["!disabled" if enabled else "disabled"])
            else:
                self.more_menu.entryconfigure(self.menu_actions[key], state="normal" if enabled else "disabled")
        self._update_log_button()

    def refresh(self, focus=None):
        selected = self.library.selection() if focus is None else (focus,)
        try:
            records = self.workspace.records()
        except (ValueError, OSError) as error:
            self.last_error = str(error)
            self.status.set(self.last_error)
            return
        self._records = {record["id"]: record for record in records}
        _clear_table(self.library)
        for record in self._records.values():
            name = record["label"]
            if name == LABELS.get(record["kind"]):
                name = _kind_label(record["kind"], self.language)
            state = record["status"]
            status = STATE_ZH.get(state, state) if not self.language else state.title()
            self.library.insert("", "end", iid=record["id"], text=name, values=(status,))
        valid = [key for key in selected if key in self._records]
        if not valid and self._records:
            valid = [next(iter(self._records))]
        if valid:
            self.library.selection_set(valid)
            self.library.focus(valid[0])
            self.library.see(valid[0])
        complete = sum(r["status"] == "complete" for r in self._records.values())
        self.last_error = None
        count = len(self._records)
        self.status.set((f"已完成 {complete} 条 / 共 {count} 条", f"{complete} completed / {count} runs")[self.language])
        self._current_id = None
        self._selection_changed()
        self.catalog.refresh()

    def _selection_changed(self, _event=None):
        selected = self._selected()
        record = selected[0] if selected else None
        current = record["id"] if record else None
        if current != self._current_id or current is None:
            self._current_id = current
            self._render_record(record)
        self._update_buttons()

    def _is_sphere(self):
        geometry = self._saved_summary.get("geometry") if isinstance(self._saved_summary, dict) else None
        return isinstance(geometry, dict) and geometry.get("type") == "sphere"

    def _artifact(self, relative):
        if self._current_id is None:
            raise ValueError("Select a completed run.")
        return self.workspace.artifact(self._current_id, relative)

    def _render_record(self, record):
        self._run_directory = None
        self._saved_summary = None
        self._source_image = None
        self._curve_record_id = None
        self.plot_choice.configure(values=(), state="disabled")
        self.plot_choice.set("")
        all_files = ("归档文件", "Run files")[self.language]
        self.data_choice.configure(values=(all_files,))
        self.data_choice.current(0)
        if record is None:
            self.record_title.set(("未选择跑次", "No run selected")[self.language])
            self.record_detail.set("")
        else:
            name = record["label"]
            if name == LABELS.get(record["kind"]):
                name = _kind_label(record["kind"], self.language)
            self.record_title.set(name)
            state = record["status"]
            status = STATE_ZH.get(state, state) if not self.language else state.title()
            self.record_detail.set(f"{_kind_label(record['kind'], self.language)}  ·  {status}")
            if record["status"] == "complete":
                try:
                    summary_file = self._artifact("summary.json")
                    self._saved_summary = json.loads(summary_file.read_text(encoding="utf-8"))
                    self._run_directory = (self.workspace.directory(record["id"])
                                           if self._is_sphere() else summary_file.parent)
                except (ValueError, OSError) as error:
                    self._run_directory = None
                    self._saved_summary = None
                    self.last_error = str(error)
                    self.status.set(self.last_error)
                else:
                    files = [item["path"] for item in record.get("files", [])]
                    images = sorted((name for name in files if Path(name).suffix.lower() == ".png"), key=lambda name: (
                        name not in ("scene.png", "wave_comparison.png", "inversion.png"), name))
                    if self._is_sphere():
                        images.append(("单滴预览", "Single-drop preview")[self.language])
                    tables = [name for name in files if Path(name).suffix.lower() == ".csv"]
                    self.data_choice.configure(values=(all_files, *tables))
                    if images:
                        self.plot_choice.configure(values=images, state="readonly")
                        self.plot_choice.current(0)
                        self._load_image(verified=self._is_sphere())
        self._show_summary(record)
        self._show_data()
        self._render_image()
        self._analysis_tab_changed()

    def _load_image(self, _event=None, *, verified=False):
        self._source_image = None
        self._current_plot_loader = None
        try:
            choice = self.plot_choice.get()
            if choice == ("单滴预览", "Single-drop preview")[self.language]:
                if not verified:
                    self.workspace.directory(self._current_id)
                directory = self._run_directory
                self._current_plot_loader = lambda lang: self._sphere_preview(directory, lang)
            else:
                record = self._records[self._current_id]
                recipe = resolve_run_plot(record, choice, self.workspace.artifact)
                if recipe:
                    key, paths = recipe
                    self._current_plot_loader = lambda lang: render_scientific_figure(key, paths, lang)
                else:
                    original = self._artifact(choice)

                    def archived_image(_lang):
                        with Image.open(original) as image:
                            return image.convert("RGB")

                    self._current_plot_loader = archived_image
            self._source_image = self._current_plot_loader(self.language)
        except (ValueError, OSError, KeyError) as error:
            self.last_error = str(error)
            self.status.set(self.last_error)
        self._render_image()

    def _toggle_summary(self):
        self.raw_summary = not self.raw_summary
        self._show_summary(self._records.get(self._current_id))

    def _show_summary(self, record):
        lang = self.language
        self.summary_switch.configure(text=(("概览", "Overview") if self.raw_summary else ("原始摘要", "Raw summary"))[lang])
        if record is None:
            text = ("导入已完成的结果，或开始一次计算。", "Attach a completed run or start a calculation.")[lang]
        elif self.raw_summary:
            text = _json_text({"run": {k: v for k, v in record.items() if k != "files"}, "summary": self._saved_summary})
        else:
            provenance = record["provenance"]
            kind = provenance.get("data_type", "")
            data_type = DATA_ZH.get(kind, kind) if lang == 0 else kind.replace("_", " ")
            revision = provenance.get("algorithm_revision") or "—"
            information = [("数据类型", "Data type", data_type), ("算法版本", "Algorithm revision", revision),
                           ("可用文件", "Available files", str(len(record["files"])))]
            if record.get("error"):
                information.append(("运行状态", "Run status", record["error"]))
            text = "\n".join(f"{(zh, en)[lang]}  {value}" for zh, en, value in information if value)
            if record["inputs"]:
                text += f"\n\n{('输入参数', 'Inputs')[lang]}\n" + _json_text(record["inputs"])
        self.summary.configure(state="normal")
        self.summary.delete("1.0", "end")
        self.summary.insert("1.0", text)
        self.summary.configure(state="disabled")

    def _sphere_preview(self, directory, language):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from .scene_data import SceneData
        from .viewer import draw, wavelength_index

        scene = SceneData.open(directory)
        if not scene.orders:
            raise ValueError("The saved run does not include a rainbow order to preview.")
        figure = Figure(figsize=(9.7, 5.9), layout="constrained", facecolor="#f4f7fc")
        canvas = FigureCanvasAgg(figure)
        draw(figure, scene, wave=wavelength_index(scene), order=1, step=2, combined=False,
             language=("zh", "en")[language])
        canvas.draw()
        return Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba(), "raw", "RGBA", 0, 1).copy()

    def _schedule_image(self, _event):
        if self._image_timer is not None:
            self.root.after_cancel(self._image_timer)
        self._image_timer = self.root.after(45, self._render_image)

    def _render_image(self):
        self._image_timer = None
        self.plot.delete("all")
        width, height = self.plot.winfo_width(), self.plot.winfo_height()
        if self._source_image is None:
            self.enlarge_plot.pack_forget()
            self._tk_image = None
            self.plot.create_text(width / 2, height / 2, text=("此跑次暂无图件", "No saved plot for this run")[self.language], fill=MUTED)
        elif width > 20 and height > 20:
            if not self.enlarge_plot.winfo_manager():
                self.enlarge_plot.pack(side="left", padx=(6, 0))
            scaled = self._source_image.copy()
            scaled.thumbnail((width - 12, height - 12), Image.Resampling.LANCZOS)
            self._tk_image = ImageTk.PhotoImage(scaled, master=self.root)
            self.plot.create_image(width / 2, height / 2, image=self._tk_image)

    def _open_large_plot(self):
        if self._source_image is not None:
            open_large_figure(self.root, self._source_image, self.record_title.get(),
                              reload=self._current_plot_loader, language=lambda: self.language)

    def _show_data(self, _event=None):
        record = self._records.get(self._current_id)
        choice = self.data_choice.get()
        key = self._current_id, choice, self.language
        if key != self._table_key:
            self._table_key = key
            self._table_page, self._table_sort = 0, None
            if self.table_search.get():
                self.table_search.set("")
            try:
                if self.data_choice.current() == 0:
                    self._table_headers = (("文件", "字节数", "SHA-256"), ("Artifact", "Bytes", "SHA-256"))[self.language]
                    self._table_rows = [(item["path"], str(item["size"]), item["sha256"])
                                        for item in (record["files"] if record else ())]
                else:
                    with self._artifact(choice).open(encoding="utf-8-sig", newline="") as source:
                        rows = csv.reader(source)
                        self._table_headers = tuple(next(rows, ()))
                        self._table_rows = list(rows)
            except (ValueError, OSError, csv.Error) as error:
                self._table_headers, self._table_rows = (), []
                self.data_note.set(str(error))
                _clear_table(self.data)
                return
        self._draw_data()

    def _filter_data(self, *_args):
        self._table_page = 0
        self._draw_data()

    def _advance_data(self, delta):
        self._table_page += delta
        self._draw_data()

    def _sort_data(self, index):
        reverse = self._table_sort == (index, False)
        self._table_sort = index, reverse
        self._table_page = 0
        self._draw_data()

    def _draw_data(self):
        query = self.table_search.get().strip().casefold()
        rows = [row for row in self._table_rows if any(query in cell.casefold() for cell in row)] if query else self._table_rows
        if self._table_sort:
            column, reverse = self._table_sort

            def value(row):
                cell = row[column] if column < len(row) else ""
                try:
                    numeric = float(cell)
                    if isfinite(numeric):
                        return 0, numeric
                except ValueError:
                    pass
                return 1, cell.casefold()

            rows = sorted(rows, key=value, reverse=reverse)
        last = max(0, (len(rows) - 1) // CSV_ROWS)
        self._table_page = min(last, max(0, self._table_page))
        start = self._table_page * CSV_ROWS
        page = rows[start:start + CSV_ROWS]
        _clear_table(self.data)
        _configure_columns(self.data, self._table_headers, page)
        for index, heading in enumerate(self._table_headers):
            self.data.heading(f"field_{index}", text=heading, command=lambda i=index: self._sort_data(i))
        for row in page:
            self.data.insert("", "end", values=row)
        self.page_back.state(["!disabled" if start else "disabled"])
        self.page_forward.state(["!disabled" if self._table_page < last else "disabled"])
        self.data_note.set((f"第 {self._table_page + 1} / {last + 1} 页 · {len(rows)} 行",
                            f"Page {self._table_page + 1} / {last + 1} · {len(rows)} rows")[self.language])

    def _analysis_tab_changed(self, _event=None):
        if self.tabs.select() != str(self.curve_tab) or self._current_id == self._curve_record_id:
            return
        self._curve_record_id = self._current_id
        self._curve_data = []
        record = self._records.get(self._current_id)
        if record and record["status"] == "complete":
            try:
                self._curve_data = load_curves(self.workspace, record, self._saved_summary)
            except (ValueError, KeyError, OSError) as error:
                self.status.set(str(error))
        self.curve_choice.configure(values=[curve.name[self.language] for curve in self._curve_data])
        if self._curve_data:
            self.curve_choice.current(0)
        else:
            self.curve_choice.set("")
        self._plot_curve()

    def _plot_curve(self):
        for child in self.curve_pane.winfo_children():
            child.destroy()
        current = self.curve_choice.current()
        if current < 0:
            ttk.Label(self.curve_pane, text=("这一跑次的图请在图表页查看。", "See the Plot tab for this run's archived figures.")[self.language]).pack(anchor="center", pady=30)
            return
        curve = self._curve_data[current]
        self._draw_curve_plot(self.curve_pane, [(curve, curve.name[self.language])])

    def _draw_curve_plot(self, parent, series):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure

        figure = Figure(figsize=(6.6, 4.1), layout="constrained")
        axis = figure.add_subplot()
        lang = self.language
        for curve, name in series:
            axis.plot(curve.x, curve.y, linewidth=1.4, label=name)
        first = series[0][0]
        axis.set(xlabel=first.xlabel[lang], ylabel=first.ylabel[lang])
        if first.key.startswith("convergence."):
            axis.set_xscale("log")
        axis.legend(frameon=False)
        axis.grid(alpha=.18)
        if lang == 0:
            from matplotlib import font_manager

            installed = {font.name for font in font_manager.fontManager.ttflist}
            family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in installed), None)
            if family:
                for text in (axis.xaxis.label, axis.yaxis.label, *axis.legend_.get_texts()):
                    text.set_fontfamily(family)
        canvas = FigureCanvasTkAgg(figure, master=parent)
        canvas.draw()
        tool_labels = {
            "home": ("恢复初始视图", "Restore the original view"),
            "pan": ("拖动移动坐标范围", "Drag to move the view"),
            "zoom": ("框选要放大的区域", "Select a rectangular region"),
            "save_figure": ("保存当前图件", "Save the current figure"),
        }

        class PlotToolbar(NavigationToolbar2Tk):
            toolitems = tuple((name, tool_labels[callback][lang], image, callback)
                              for name, _, image, callback in NavigationToolbar2Tk.toolitems if callback in tool_labels)

        PlotToolbar(canvas, parent).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def _work(self, message, operation, on_complete=None):
        if self.busy:
            return
        self.busy = True
        self.last_error = None
        self.status.set(message)
        self.progress.configure(mode="indeterminate")
        self.progress.pack(side="right")
        self.progress.start(16)
        self._update_buttons()

        def worker():
            try:
                self._completion.put((operation(), None))
            except Exception as error:
                self._completion.put((None, error))

        Thread(target=worker, daemon=True).start()
        self.root.after(45, self._poll, on_complete)

    def _start_calculation(self, operation):
        if self.busy:
            return
        job = CalculationProcess()
        self._job = job
        self._progress_tick = 0.
        self.cancel_button.pack(side="right", padx=(6, 0))
        self.cancel_button.state(["!disabled"])
        self._work(("正在准备计算…", "Preparing calculation…")[self.language], lambda: operation(job.execute))

    def _update_queue_button(self):
        count = len(self._queue.entries())
        self.queue_button.configure(text=(f"队列 ({count})", f"Queue ({count})")[self.language])
        if count and not self.queue_button.winfo_manager():
            self.queue_button.pack(side="right", padx=(6, 0))
        elif not count:
            self.queue_button.pack_forget()

    def _update_log_button(self):
        if self._log_path() and not self.log_button.winfo_manager():
            self.log_button.pack(side="right", padx=(6, 0))
        elif not self._log_path():
            self.log_button.pack_forget()

    def _poll_queue(self):
        self._update_queue_button()
        if not self.busy and not self._close_after_job and self._queue.entries():
            self._start_calculation(self._queue.advance)
        self.root.after(500, self._poll_queue)

    def _enqueue(self, kind, *, options=None, label=None, previous=None):
        try:
            self._queue.enqueue(kind, options=options, label=label, previous=previous)
        except (ValueError, OSError, WorkspaceBusy) as error:
            self.status.set(str(error))
            return
        self.status.set(("已加入计算队列。", "Added to the calculation queue.")[self.language])
        self._update_queue_button()

    def _show_queue(self):
        window = tk.Toplevel(self.root)
        window.title(("计算队列", "Calculation queue")[self.language])
        entries = tk.Listbox(window, exportselection=False, width=58, height=8)
        entries.pack(fill="both", expand=True, padx=12, pady=12)
        message = tk.StringVar(window)
        ttk.Label(window, textvariable=message).pack(anchor="w", padx=12)
        previous = []

        def refresh():
            if not window.winfo_exists():
                return
            current = self._queue.entries()
            if current != previous:
                selected = entries.curselection()
                previous[:] = current
                entries.delete(0, "end")
                for item in current:
                    label = item["label"] or _kind_label(item["kind"], self.language)
                    entries.insert("end", f"{label} [{item['id'][:8]}]")
                if selected and selected[0] < len(current):
                    entries.selection_set(selected[0])
            window.after(500, refresh)

        def remove():
            selected = entries.curselection()
            if not selected:
                return
            try:
                self._queue.cancel_waiting(previous[selected[0]]["id"])
            except WorkspaceBusy:
                message.set(("此任务可能已在运行，请使用取消计算。", "This task may be running. Use Cancel calculation.")[self.language])

        ttk.Button(window, text=("移除等待任务", "Remove waiting task")[self.language], command=remove).pack(pady=9)
        refresh()

    def _cancel_calculation(self):
        if self._job is not None:
            self._job.cancel_requested.set()
            self.cancel_button.state(["disabled"])

    def _log_path(self):
        if self._job is not None and self._job.log_path:
            return self._job.log_path
        selected = self._selected()
        if len(selected) == 1:
            path = self.workspace.root / "jobs" / f"{selected[0]['id']}.log"
            if path.is_file():
                return path
        return None

    def _show_log(self):
        path = self._log_path()
        if path is None:
            return
        window = tk.Toplevel(self.root)
        window.title(("计算日志", "Calculation log")[self.language])
        window.geometry("780x440")
        contents = tk.Text(window, wrap="word", padx=8, pady=8, state="disabled")
        contents.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(window, command=contents.yview)
        scrollbar.pack(side="right", fill="y")
        contents.configure(yscrollcommand=scrollbar.set)
        displayed = None

        def refresh_log():
            if not window.winfo_exists():
                return
            nonlocal displayed
            try:
                with path.open("rb") as stream:
                    stream.seek(max(0, path.stat().st_size - 65536))
                    log = stream.read().decode("utf-8", errors="replace")
            except OSError as error:
                log = str(error)
            if log != displayed:
                contents.configure(state="normal")
                contents.delete("1.0", "end")
                contents.insert("1.0", log)
                contents.configure(state="disabled")
                contents.see("end")
                displayed = log
            if self._job and self._job.log_path == path:
                window.after(350, refresh_log)

        refresh_log()

    def _poll_progress(self):
        job = self._job
        now = monotonic()
        if job is None or now - self._progress_tick < .25:
            return
        self._progress_tick = now
        self._update_log_button()
        elapsed = round(now - job.started)
        if job.cancel_requested.is_set():
            message = ("正在取消", "Cancelling")[self.language]
        else:
            message = ("正在计算", "Calculating")[self.language]
        phase = job.progress()
        if phase is not None:
            current, total = phase
            self.progress.stop()
            self.progress.configure(mode="determinate", maximum=total, value=current)
            message += f" · {current}/{total}"
        self.status.set(f"{message} · {elapsed} s")

    def _poll(self, on_complete):
        try:
            value, error = self._completion.get_nowait()
        except Empty:
            self._poll_progress()
            self.root.after(45, self._poll, on_complete)
            return
        self.busy = False
        job = self._job
        self._job = None
        self.progress.stop()
        self.progress.pack_forget()
        self.cancel_button.pack_forget()
        focus = value.get("id") if isinstance(value, dict) else None
        if job and job.log_path:
            focus = job.log_path.stem
        self.refresh(focus=focus)
        if error is not None:
            if isinstance(error, CalculationCancelled):
                self.last_error = ("已取消计算", "Calculation cancelled")[self.language]
            elif isinstance(error, WorkspaceBusy):
                self.last_error = ("正在等待其他工作区任务结束。", "Waiting for another workspace task to finish.")[self.language]
            else:
                self.last_error = str(error)
            self.status.set(self.last_error)
        elif on_complete is not None:
            on_complete(value)
        if self._close_after_job:
            self.root.destroy()

    def _task(self, action, *, initial_kind=None, source_run=None):
        def submit(kind, value, label):
            self.dialog = None
            if action == "run":
                self._enqueue(kind, options=value, label=label)
            else:
                self._work(("正在导入结果…", "Attaching completed run…")[self.language],
                           lambda: self.workspace.attach(kind, value, label=label))

        if action == "run":
            self.dialog = RunForm(self.root, submit, self.workspace.root, lambda: self.language,
                                  self._toggle_language, _kind_label, initial_kind,
                                  runs=tuple(self._records.values()), source_run=source_run)
        else:
            self.dialog = _AttachDialog(self.root, submit, self.workspace.root, self.language)

    def _resume(self):
        run = self._selected()[0]
        self._enqueue(run["kind"], label=run["label"], previous=run["id"])

    def _start_aperture(self):
        self._task("run", initial_kind="aperture", source_run=self._selected()[0]["id"])

    def _start_scan_comparison(self):
        self._task("run", initial_kind="scan-compare", source_run=self._selected()[0]["id"])

    def _compare(self):
        records = tuple(self._selected())
        first, *others = records

        def analyze():
            pairs = []
            for other in others:
                try:
                    analysis = self.workspace.compare(first["id"], other["id"])
                    pairs.append({"run": other["label"], "analysis": analysis})
                except ValueError as error:
                    pairs.append({"run": other["label"], "reason": str(error)})
            curves = []
            for record in records:
                summary_file = self.workspace.artifact(record["id"], "summary.json")
                summary = json.loads(summary_file.read_text(encoding="utf-8"))
                curves.append(load_curves(self.workspace, record, summary))
            return pairs, curves

        def show(result, *, focus=True):
            pairs, curves = result
            _clear_table(self.comparison)
            for pair in pairs:
                label = pair["run"]
                if "analysis" in pair:
                    for key, value in _flatten_comparison(pair["analysis"]["differences"]):
                        self.comparison.insert("", "end", values=(f"{label} · {key}", value))
                else:
                    self.comparison.insert("", "end", values=(label, pair["reason"]))
            for child in self.compare_plot.winfo_children():
                child.destroy()

            reference = curves[0][0] if curves[0] else None
            matching = []
            if reference and all("analysis" in pair for pair in pairs):
                for record, available in zip(records, curves):
                    match = next((curve for curve in available if curve.key == reference.key
                                  and curve.xlabel == reference.xlabel and curve.ylabel == reference.ylabel
                                  and np.array_equal(curve.x, reference.x)), None)
                    if match is None:
                        break
                    matching.append((match, record["label"]))
            overlaid = len(matching) == len(records)
            if overlaid:
                self._draw_curve_plot(self.compare_plot, matching)
            else:
                panes = ttk.Notebook(self.compare_plot)
                panes.pack(fill="both", expand=True)
                for start in range(0, len(records), 2):
                    page = ttk.Frame(panes)
                    end = min(start + 2, len(records))
                    panes.add(page, text=f"{start + 1}–{end}" if end > start + 1 else str(end))
                    page.rowconfigure(0, weight=1)
                    for column, (record, available) in enumerate(zip(records[start:end], curves[start:end])):
                        page.columnconfigure(column, weight=1, uniform="comparison")
                        panel = ttk.Frame(page, padding=5)
                        panel.grid(row=0, column=column, sticky="nsew")
                        ttk.Label(panel, text=record["label"], style="Muted.TLabel", wraplength=275).pack(anchor="w")
                        if available:
                            self._draw_curve_plot(panel, [(available[0], available[0].name[self.language])])
                        else:
                            ttk.Button(panel, text=("打开结果", "Open result")[self.language],
                                       command=lambda run_id=record["id"]: self._open_catalog_run(run_id)).pack(pady=12)
            self._comparison_result = {"reference_run": first["id"], "compared_runs": [r["id"] for r in others],
                                       "pairs": pairs, "overlaid": overlaid}
            self.export_comparison.state(["!disabled"])
            self.compare_note.set((f"以 {first['label']} 为基准比较 {len(others)} 条记录",
                                   f"{first['label']} compared with {len(others)} other runs")[self.language])
            self._redraw_comparison = lambda: show(result, focus=False)
            if focus:
                self._select_secondary_tab(self.compare_tab)
                self.status.set(("比较完成", "Comparison ready")[self.language])

        self._work(("正在比较已完成的跑次…", "Comparing completed runs…")[self.language], analyze, show)

    def _save_comparison(self):
        if self._comparison_result is None:
            return
        destination = filedialog.asksaveasfilename(parent=self.root, initialfile="comparison.json", defaultextension=".json",
                                                   filetypes=(("JSON", "*.json"),))
        if destination:
            try:
                _write_json(Path(destination), self._comparison_result)
            except OSError as error:
                self.status.set(str(error))

    def _export(self):
        ids = [record["id"] for record in self._selected()] or None
        destination = filedialog.asksaveasfilename(parent=self.root, initialdir=self.workspace.root,
                                                   initialfile="rainbow-research.zip", defaultextension=".zip",
                                                   filetypes=(("ZIP archive", "*.zip"),))
        if destination:
            path = Path(destination)
            self._work(("正在导出结果和证据…", "Exporting report and artifacts…")[self.language],
                       lambda: self.workspace.export(path, run_ids=ids),
                       lambda _result: self.status.set((f"已导出 {path}", f"Exported {path}")[self.language]))

    def _open_viewer(self):
        if not self._run_directory:
            return
        try:
            verified = self.workspace.directory(self._current_id)
            command = [sys.executable, "-B", "-m", "rainbowmc", "view", "--run", str(verified),
                       "--language", ("zh", "en")[self.language], "--language-file", str(self.preferences_path)]
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                       text=True, encoding="utf-8", errors="replace",
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (ValueError, OSError) as error:
            self.last_error = str(error)
            self.status.set(self.last_error)
            return
        self.viewer_processes.append(process)
        self.status.set(("正在打开单滴查看器…", "Opening the single-drop viewer…")[self.language])
        self.root.after(650, self._viewer_started, process)

    def _viewer_started(self, process):
        result = process.poll()
        if result is None:
            self.status.set(("单滴查看器已打开", "Single-drop viewer opened")[self.language])
        elif result != 0:
            message = process.stderr.read().strip() if process.stderr is not None else ""
            self.last_error = message or f"Viewer exited with status {result}."
            self.status.set(self.last_error)

    def _close(self):
        if self.busy:
            self._close_after_job = True
            self.status.set(("当前任务结束后将关闭工作台。", "The workspace will close when the active operation finishes.")[self.language])
        else:
            self.root.destroy()


def main(workspace):
    window = tk.Tk()
    WorkspaceUI(window, workspace if isinstance(workspace, Workspace) else Workspace(workspace))
    window.mainloop()

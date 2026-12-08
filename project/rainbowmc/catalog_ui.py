"""Results presentation and navigation for the research workspace."""

import os
from hashlib import file_digest
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk
from urllib.parse import unquote, urlsplit
import webbrowser
from zipfile import BadZipFile

from PIL import Image

from .catalog_figures import LOCALIZED_ARCHIVED_FIGURES, SOURCES as PLOTTABLE_EVIDENCE, render_evidence_figure, render_scientific_figure
from .figure_preview import FigurePreview, open_large_figure
from .plot_recipes import CATALOG_PLOTS, CHINESE_ARCHIVED_IMAGES, resolve_run_plot
from .project_catalog import CHECKS, GROUPS, RESULTS, STORY, coursework_sources, install_coursework_evidence


class CatalogView(ttk.Frame):
    def __init__(self, parent, language, records, open_run, start_run, import_history, artifact):
        super().__init__(parent, padding=14)
        self.language = language
        self.records = records
        self.open_run = open_run
        self.start_run = start_run
        self.import_history = import_history
        self.artifact = artifact
        self.root_path = Path(__file__).resolve().parent.parent
        self.sources = coursework_sources(self.root_path)
        self.results = {result.key: result for result in RESULTS}
        self.entries = {}
        self.live_assets = {}
        self.derived_key = None
        self.figure_link = None
        self.entry_id = None
        self.sources_open = False
        self.search = tk.StringVar(master=self)
        self.note = tk.StringVar(master=self)
        self.material_note = tk.StringVar(master=self)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)

        navigation = ttk.Frame(self)
        navigation.grid(row=1, column=0, sticky="nsew", padx=(0, 14))
        navigation.columnconfigure(0, weight=1)
        navigation.rowconfigure(2, weight=1)
        self.search_label = ttk.Label(navigation)
        self.search_label.grid(row=0, column=0, sticky="w")
        ttk.Entry(navigation, textvariable=self.search, width=35).grid(row=1, column=0, sticky="ew", pady=(2, 7))
        self.tree = ttk.Treeview(navigation, show="tree", selectmode="browse", height=16)
        self.tree.column("#0", width=280, minwidth=190)
        self.tree.grid(row=2, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(navigation, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.grid(row=2, column=1, sticky="ns")
        self.tree.bind("<<TreeviewSelect>>", self._selection_changed)

        details = ttk.Frame(self)
        details.grid(row=1, column=1, sticky="nsew")
        details.columnconfigure(0, weight=1)
        details.rowconfigure(3, weight=1)
        self.heading = ttk.Label(details, style="Record.TLabel", wraplength=620)
        self.heading.grid(row=0, column=0, sticky="w")
        self.description = ttk.Label(details, wraplength=620, justify="left")
        self.description.grid(row=1, column=0, sticky="w", pady=(5, 8))
        actions = ttk.Frame(details)
        actions.grid(row=2, column=0, sticky="ew")
        self.start = ttk.Button(actions)
        self.start.grid(row=0, column=0, padx=(0, 5))
        self.history = ttk.Button(actions)
        self.history.grid(row=0, column=1, padx=(0, 5))
        self.sources_button = ttk.Button(actions, command=self._toggle_sources)
        self.sources_button.grid(row=0, column=2, padx=(0, 5))
        self.copy = ttk.Button(actions, command=self._copy_command)
        self.copy.grid(row=0, column=3)
        self.enlarge = ttk.Button(actions, command=self._enlarge)
        self.enlarge.grid(row=0, column=4, padx=(5, 0))
        self.materials = ttk.Menubutton(navigation)
        self.materials_menu = tk.Menu(self.materials, tearoff=False)
        self.materials_menu.add_command(command=self._import_bundle)
        self.materials_menu.add_command(command=self._import_history)
        self.materials.configure(menu=self.materials_menu)
        self.materials.grid(row=3, column=0, sticky="w", pady=(7, 0))
        ttk.Label(navigation, textvariable=self.material_note, wraplength=275).grid(row=4, column=0, sticky="w")
        self.figure = FigurePreview(details, background="white")
        self.figure.grid(row=3, column=0, sticky="nsew", pady=(9, 0))
        self.figure.bind("<Double-Button-1>", lambda _event: self._enlarge())
        self.evidence = ttk.Label(details, style="Muted.TLabel", textvariable=self.note, wraplength=620)
        self.evidence.grid(row=4, column=0, sticky="w", pady=(8, 2))
        listing = ttk.Frame(details)
        listing.grid(row=5, column=0, sticky="ew")
        listing.columnconfigure(0, weight=1)
        self.files = tk.Listbox(listing, exportselection=False, height=4)
        self.files.grid(row=0, column=0, sticky="ew")
        self.file_scroll = ttk.Scrollbar(listing, command=self.files.yview)
        self.files.configure(yscrollcommand=self.file_scroll.set)
        self.file_scroll.grid(row=0, column=1, sticky="ns")
        self.files.bind("<<ListboxSelect>>", self._preview)
        self.files.bind("<Double-Button-1>", self._open_source)
        self.files.bind("<Return>", self._open_source)
        self.source_list = listing
        self.search.trace_add("write", lambda *_args: self.refresh())
        self.refresh()

    def refresh(self):
        lang = self.language()
        selected = self.tree.selection()
        self.materials.configure(text=("导入资料…", "Import…")[lang])
        self.materials_menu.entryconfigure(0, label=("课程证据包…", "Coursework evidence…")[lang])
        self.materials_menu.entryconfigure(1, label=("历史材料…", "Project history…")[lang])
        self.search_label.configure(text=("搜索成果", "Search results")[lang])
        self.start.configure(text=("复算…", "Run…")[lang])
        self.history.configure(text=("打开跑次", "Open run")[lang])
        self.copy.configure(text=("复制复算入口", "Copy reproduction entry")[lang])
        self.enlarge.configure(text=("放大图", "Enlarge")[lang])
        hierarchy = ("story", "checks", "results", *GROUPS, "history")
        was_open = {key: bool(self.tree.item(f"group:{key}", "open")) for key in hierarchy
                    if self.tree.exists(f"group:{key}")}
        self.tree.delete(*self.tree.get_children())
        self.entries.clear()
        query = self.search.get().strip().casefold()
        sections = {
            "story": ("粒径贯穿案例", "Follow the radius"),
            "checks": ("验证结果汇总", "Verification results"),
            "results": ("全部成果", "All results"),
            **GROUPS,
            "history": ("历史附录", "Historical appendix"),
        }

        def group_for(section):
            group = f"group:{section}"
            if not self.tree.exists(group):
                parent = group_for("results") if section in GROUPS else ""
                self.tree.insert(parent, "end", iid=group, text=sections[section][lang],
                                 open=bool(query) or was_open.get(section, section == "story"))
            return group

        def insert(section, key, result, title, description, record_id=None):
            if query and query not in " ".join((*title, *description)).casefold():
                return
            self.tree.insert(group_for(section), "end", iid=key, text=title[lang])
            self.entries[key] = result, title[lang], description[lang], record_id

        for section, cases in (("story", STORY), ("checks", CHECKS)):
            for key, title, description in cases:
                insert(section, f"{section}:{key}", self.results[key], title, description)
        for result in RESULTS:
            insert(result.group, result.key, result, result.title, result.finding)
        for record in self.records():
            name = record["label"]
            state = record["status"]
            origin = record["origin"]
            if record["kind"] != "historical" and state not in {"failed", "cancelled"}:
                continue
            state_zh = {"complete": "已完成", "running": "运行中", "failed": "失败"}.get(state, state)
            origin_zh = {"generated": "工作台生成", "imported": "归档导入"}.get(origin, origin)
            title = (name, name)
            description = (f"{state_zh} · {origin_zh}", f"{state.title()} · {origin.title()}")
            if record["kind"] == "historical":
                provenance = record["provenance"]
                stage = provenance.get("historical_stage", "exploratory")
                category = {"exploratory": ("探索性跑次", "Exploratory run"),
                            "diagnostic": ("诊断材料", "Diagnostic evidence"),
                            "validation_only": ("验证集对照", "Validation-set comparison"),
                            "held_out_followup": ("留出测试复核", "Held-out follow-up")}.get(stage, (stage, stage))
                titles = provenance.get("historical_title", {})
                folder = provenance.get("historical_source_folder", "")
                title = (titles.get("zh", name), titles.get("en", name))
                description = (f"{category[0]} · 来源 {folder}", f"{category[1]} · Source {folder}")
            insert("history", f"history:{record['id']}", None, title, description, record["id"])
        focus = selected[0] if selected and selected[0] in self.entries else next(iter(self.entries), None)
        if focus:
            self.tree.selection_set(focus)
            self.tree.see(focus)
        self._selection_changed()

    def _selection_changed(self, _event=None):
        lang = self.language()
        selected = self.tree.selection()
        entry = self.entries.get(selected[0]) if selected else None
        if selected and not entry and self.tree.exists(selected[0]):
            section = selected[0]
            self.tree.item(section, open=True)
            children = self.tree.get_children(section)
            if children and children[0] in self.entries:
                self.tree.selection_set(children[0])
                entry = self.entries[children[0]]
            elif children:
                return
        result, title, description, record_id = entry or (None, "", "", None)
        selected_id = self.tree.selection()[0] if self.tree.selection() else None
        previous_figure = self.figure_link if selected_id == self.entry_id else None
        self.entry_id = selected_id
        self.heading.configure(text=title)
        self.description.configure(text=description)
        self.links, self.commands = self.sources.get(result.key, ((), ())) if result else ((), ())
        self.derived_key = result.key if result and result.key in PLOTTABLE_EVIDENCE else None
        if self.derived_key:
            archived = LOCALIZED_ARCHIVED_FIGURES.get(self.derived_key)
            if archived and (self.root_path / "docs" / PLOTTABLE_EVIDENCE[self.derived_key]).is_file():
                self.links = tuple((label, "derived-preview" if link == archived else link) for label, link in self.links)
            elif not archived:
                self.links = ((("从归档数据绘制的图", "Figure plotted from archived data")[lang], "derived-preview"), *self.links)
        related_id = record_id
        self.live_assets.clear()
        if result and result.kind:
            related = [r for r in self.records() if r["kind"] == result.kind and r["status"] == "complete"]
            if len(related) == 1 or (result.kind == "calibration-bias" and related):
                run = related[0]
                related_id = run["id"]
                if result.kind in {"calibration-bias", "radius-scan"}:
                    plot = "calibration_bias.png" if result.kind == "calibration-bias" else "fit/inversion.png"
                    if any(item["path"] == plot for item in run["files"]):
                        key = "run-preview"
                        self.live_assets[key] = related_id, plot
                        self.links = ((("当前跑次图件", "Current run figure")[lang], key), *self.links)
        self.files.delete(0, "end")
        missing = 0
        figure_links = 0
        first_figure = None
        previous_figure_index = None
        for index, (label, link) in enumerate(self.links):
            path = self._path(link)
            available = path is not None and path.is_file()
            missing += not available
            if self._is_figure(link, path):
                figure_links += 1
                if available and first_figure is None:
                    first_figure = index
                if available and link == previous_figure:
                    previous_figure_index = index
            self.files.insert("end", f"{label}  [{('缺失', 'Missing')[lang]}]" if not available else label)
        if self.links:
            self.note.set((f"{len(self.links)} 项来源 · {missing} 项缺失 · 双击打开",
                           f"{len(self.links)} sources · {missing} missing · double-click to open")[lang])
        else:
            self.note.set("")
        self.start.configure(command=lambda: self.start_run(result.kind) if result else None)
        can_start = result is not None and self.start_run(result.kind, check=True)
        self.start.grid() if can_start else self.start.grid_remove()
        self.history.configure(command=lambda: self.open_run(related_id))
        self.history.grid() if related_id else self.history.grid_remove()
        docs = [link for _label, link in self.links if urlsplit(link).path.endswith(".md")]
        self.copy.state(["!disabled" if self.commands or docs else "disabled"])
        self._layout_sources()
        if first_figure is not None:
            index = first_figure if previous_figure_index is None else previous_figure_index
            self.figure.show()
            self.figure_link = None
            self.files.selection_set(index)
            self.files.see(index)
            self._preview()
        else:
            if figure_links:
                message = ("本页的图或绘图数据缺失，可重新导入课程证据包。",
                           "The figure or its source data is missing. You can import the coursework evidence bundle.")[lang]
            elif related_id:
                message = ("本条目没有单独图件。可打开跑次查看归档数据或日志。",
                           "This entry has no standalone figure. Open the run to view archived data or logs.")[lang]
            elif self.links:
                message = ("本条目归档了数据或报告，可点击「查看资料」。",
                           "This entry is documented with data or reports. Select Sources to open them.")[lang]
            else:
                message = ""
            self.figure.show(message=message)
            self.figure_link = None
            self.enlarge.grid_remove()

    def _layout_sources(self):
        lang = self.language()
        visible = self.sources_open and bool(self.links)
        self.sources_button.configure(text=("隐藏资料", "Hide sources")[lang] if visible else ("查看资料", "Sources")[lang])
        self.sources_button.grid() if self.links else self.sources_button.grid_remove()
        for widget in (self.source_list, self.copy, self.evidence):
            widget.grid() if visible else widget.grid_remove()

    def _toggle_sources(self):
        self.sources_open = not self.sources_open
        self._layout_sources()

    def _path(self, link):
        if link == "derived-preview" and self.derived_key:
            return self.root_path / "docs" / PLOTTABLE_EVIDENCE[self.derived_key]
        if link in self.live_assets:
            try:
                return self.artifact(*self.live_assets[link])
            except (OSError, ValueError):
                return None
        url = urlsplit(link)
        if url.scheme or url.netloc:
            return None
        resolved = (self.root_path / "docs" / unquote(url.path)).resolve()
        return resolved if resolved.is_relative_to(self.root_path) else None

    @staticmethod
    def _is_figure(link, path):
        return link == "derived-preview" or bool(path and path.suffix.lower() == ".png")

    def _selected_link(self):
        chosen = self.files.curselection()
        return self.links[chosen[0]][1] if chosen else None

    def _preview(self, _event=None):
        link = self._selected_link()
        path = self._path(link) if link else None
        if not link or not self._is_figure(link, path):
            return
        lang = self.language()
        try:
            if path is None:
                raise FileNotFoundError(link)
            load = self._image_loader(link, path)
            image = load(lang)
        except (OSError, ValueError, KeyError) as error:
            self.figure.show(message=("图或绘图数据无法读取。请查看资料中的来源文件。",
                                      "Unable to read the figure or its data. See Sources for the original files.")[lang])
            self.note.set(str(error))
            self.enlarge.grid_remove()
            self.figure_link = None
        else:
            self.figure.show(image)
            self.figure_link = link
            self.enlarge.grid()

    def _image_loader(self, link, original):
        if link == "derived-preview":
            key = self.derived_key
            return lambda lang: render_evidence_figure(original, key, lang)
        recipe = None
        if link in self.live_assets:
            identifier, name = self.live_assets[link]
            record = next((record for record in self.records() if record["id"] == identifier), None)
            if record:
                recipe = resolve_run_plot(record, name, self.artifact)
        elif link in CATALOG_PLOTS:
            key, names, candidate = CATALOG_PLOTS[link]
            paths = tuple(self.root_path / "docs" / name for name in names)
            if paths and all(path.is_file() for path in paths):
                recipe = key, paths
            if candidate:
                kind, name = candidate
                with original.open("rb") as stream:
                    checksum = file_digest(stream, "sha256").hexdigest()
                for record in self.records():
                    if record["kind"] != kind or record["status"] != "complete":
                        continue
                    exact = any(item["path"] == name and item["sha256"] == checksum for item in record["files"])
                    if exact:
                        local = resolve_run_plot(record, name, self.artifact)
                        if local:
                            recipe = local
                            break
        if recipe:
            key, paths = recipe
            return lambda lang: render_scientific_figure(key, paths, lang)

        def archived(lang):
            variant = CHINESE_ARCHIVED_IMAGES.get(link)
            path = self.root_path / "docs" / variant if variant and lang == 0 else original
            if not path.is_file():
                path = original
            with Image.open(path) as image:
                return image.copy()

        return archived

    def _enlarge(self):
        if self.figure.source is not None and self.figure_link:
            path = self._path(self.figure_link)
            if path is not None:
                open_large_figure(self, self.figure.source, self.heading.cget("text"),
                                  reload=self._image_loader(self.figure_link, path), language=self.language)

    def _copy_command(self):
        docs = [link for _label, link in self.links if urlsplit(link).path.endswith(".md")]
        commands = [command for command in self.commands if command.startswith(("python ", "uv "))]
        value = "\n".join(commands) if commands else (f"docs/{docs[-1]}" if docs else "")
        if value:
            self.clipboard_clear()
            self.clipboard_append(value)
            self.note.set(("已复制复算入口", "Reproduction entry copied")[self.language()])

    def _import_bundle(self):
        path = filedialog.askopenfilename(parent=self, filetypes=(("ZIP", "*.zip"),))
        if not path:
            return
        try:
            installed = install_coursework_evidence(self.root_path, path)
            self.refresh()
            self.material_note.set((f"已核对证据包，补齐 {installed} 份文件。",
                                    f"Evidence verified. {installed} missing files installed.")[self.language()])
        except (OSError, ValueError, BadZipFile) as error:
            self.material_note.set(str(error))

    def _import_history(self):
        path = filedialog.askdirectory(parent=self, mustexist=True)
        if path:
            self.import_history(path)

    def _open_source(self, _event=None):
        link = self._selected_link()
        path = self._path(link) if link else None
        if not path or not path.is_file():
            self.note.set(("请导入课程证据包后重新打开本页。", "Extract the coursework evidence archive, then reload this page.")[self.language()])
            return
        if self._is_figure(link, path):
            self._preview()
            self._enlarge()
            return
        try:
            if path.suffix.lower() in {".md", ".txt", ".json"} and path.stat().st_size < 1_000_000:
                window = tk.Toplevel(self)
                window.title(path.name)
                window.geometry("850x570")
                article = tk.Text(window, wrap="word", padx=12, pady=12)
                article.pack(side="left", expand=True, fill="both")
                bar = ttk.Scrollbar(window, command=article.yview)
                bar.pack(side="right", fill="y")
                article.configure(yscrollcommand=bar.set)
                article.insert("1.0", path.read_text(encoding="utf-8"))
                anchor = unquote(urlsplit(link).fragment).replace("-", " ")
                if anchor:
                    for i in range(1, int(article.index("end").split(".")[0])):
                        line = article.get(f"{i}.0", f"{i}.end")
                        if line.startswith("#") and anchor.casefold() in line.casefold():
                            article.see(f"{i}.0")
                            break
                article.configure(state="disabled")
            elif os.name == "nt":
                os.startfile(path)
            else:
                webbrowser.open(path.as_uri())
        except (OSError, UnicodeError) as error:
            self.note.set(str(error))

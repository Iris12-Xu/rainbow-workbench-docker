"""Display an archived figure at the size of its Tk viewport."""

import tkinter as tk

from PIL import Image, ImageTk


class FigurePreview(tk.Canvas):
    def __init__(self, parent, **options):
        super().__init__(parent, width=1, height=1, highlightthickness=0, **options)
        self.source = None
        self.photo = None
        self.size = None
        self.message = ""
        self.item = self.create_image(0, 0)
        self.caption = self.create_text(0, 0, justify="center", fill="#4b6174")
        self.bind("<Configure>", self._paint)

    def show(self, source=None, *, message=""):
        if source is not self.source:
            self.size = None
        self.source = source
        self.message = message
        self._paint()

    def _paint(self, _event=None):
        width, height = self.winfo_width(), self.winfo_height()
        self.coords(self.item, width / 2, height / 2)
        self.coords(self.caption, width / 2, height / 2)
        self.itemconfigure(self.caption, text=self.message, width=max(1, width - 36))
        if self.source is None or width <= 20 or height <= 20:
            self.itemconfigure(self.item, image="")
            self.photo = None
            self.size = None
            return
        scale = min((width - 12) / self.source.width, (height - 12) / self.source.height)
        size = max(1, round(self.source.width * scale)), max(1, round(self.source.height * scale))
        if size != self.size:
            image = self.source.resize(size, Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(image, master=self)
            self.itemconfigure(self.item, image=self.photo)
            self.size = size


def open_large_figure(parent, source, title, *, reload=None, language=None):
    window = tk.Toplevel(parent)
    window.title(title)
    window.geometry(f"{int(window.winfo_screenwidth() * .88)}x{int(window.winfo_screenheight() * .82)}")
    window.minsize(440, 300)
    preview = FigurePreview(window, background="white")
    preview.pack(fill="both", expand=True)
    preview.show(source)
    if reload is not None and language is not None:
        root = parent.winfo_toplevel()

        def translate(_event):
            try:
                preview.show(reload(language()))
            except (OSError, ValueError, KeyError):
                preview.show(message=("图或绘图数据无法读取。", "Unable to load the plot or its data.")[language()])

        binding = root.bind("<<PlotLanguageChanged>>", translate, add="+")

        def detach(event):
            if event.widget is window and root.winfo_exists():
                root.unbind("<<PlotLanguageChanged>>", binding)

        window.bind("<Destroy>", detach, add="+")
    window.bind("<Escape>", lambda _event: window.destroy())
    window.focus_set()
    return window

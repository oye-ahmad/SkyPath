"""SkyPath desktop GUI (Tkinter, ships with Python).

    python gui.py

1. Open an image: a GeoTIFF (georeferencing is read from the file), a benchmark image
   (corner GPS filled in from parsed_coordinates.csv) or any north-up image plus its corner
   coordinates.
2. Type a command or click an example, e.g. "fly over the buildings at 80 m".
3. Press Plan mission (Ctrl+Enter). Every processing step appears as soon as it is computed,
   then the detections, the route, the report and the .waypoints file. The summary cards
   show targets, waypoints, distance, flight time and the saving over an unoptimised route.

Images: mouse wheel zooms, drag pans, double-click fits the image to the window.
"""
from __future__ import annotations
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
from uavmission import config  # noqa: E402
from uavmission.dataset import load_corners  # noqa: E402
from uavmission.geo import GeoBounds  # noqa: E402
from uavmission.geotiff import is_geotiff, read_geotiff  # noqa: E402
from uavmission import llm  # noqa: E402  (also loads .env)
from uavmission.mission_pipeline import run  # noqa: E402

EXAMPLES = [
    ("Buildings", "fly over the buildings at 80 m"),
    ("Lakes", "visit all lakes and ponds and come back"),
    ("Roads", "follow the roads at 60 m"),
    ("Trees", "survey the trees at 120 m"),
    ("Fields", "map the farm fields at 120 m"),
    ("Roundabouts", "fly over the roundabouts and hover 5 seconds over each"),
]

# ------------------------------------------------------------------ palette
BG = "#0f1419"          # window
PANEL = "#171d24"       # sidebar / cards
CARD = "#1e252e"
LINE = "#2b343f"
TEXT = "#e6edf3"
MUTED = "#8b98a5"
ACCENT = "#2f9bff"
ACCENT_D = "#1f7ad6"
OK = "#3fb950"
WARN = "#d29922"
BAD = "#f85149"
FONT = "Segoe UI" if sys.platform.startswith("win") else "Helvetica"
MONO = "Consolas" if sys.platform.startswith("win") else "Menlo"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


# ================================================================== image viewer
class ImageView(tk.Frame):
    """Shows one image fitted to the window; wheel = zoom at the cursor, drag = pan,
    double-click = fit again. A placeholder text is shown when there is no image."""

    def __init__(self, master, placeholder="", **kw):
        super().__init__(master, bg=BG, **kw)
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0, cursor="fleur")
        self.canvas.pack(fill="both", expand=True)
        self.placeholder = placeholder
        self.path = None
        self.src: Image.Image | None = None
        self.zoom = None            # None = fit to window
        self.off = [0.0, 0.0]       # image offset of the top-left corner (canvas px)
        self._tk = None
        self._drag = None
        c = self.canvas
        c.bind("<Configure>", lambda e: self._draw())
        c.bind("<MouseWheel>", self._wheel)                       # Windows / macOS
        c.bind("<Button-4>", lambda e: self._wheel(e, 120))       # Linux
        c.bind("<Button-5>", lambda e: self._wheel(e, -120))
        c.bind("<ButtonPress-1>", lambda e: setattr(self, "_drag", (e.x, e.y)))
        c.bind("<B1-Motion>", self._pan)
        c.bind("<Double-Button-1>", lambda e: self.fit())

    def show(self, path):
        self.path = path
        self.src = None
        if path and Path(path).exists():
            try:
                self.src = Image.open(path).convert("RGB")
            except Exception:
                self.src = None
        self.fit()

    def fit(self):
        self.zoom = None
        self._draw()

    def _fit_scale(self):
        w, h = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        return min(w / self.src.width, h / self.src.height) * 0.97

    def _wheel(self, e, delta=None):
        if self.src is None:
            return
        d = delta if delta is not None else e.delta
        old = self.zoom or self._fit_scale()
        new = min(max(old * (1.2 if d > 0 else 1 / 1.2), 0.1), 16)
        if self.zoom is None:
            self._center_offsets(old)
        # keep the image point under the cursor fixed
        self.off[0] = e.x - (e.x - self.off[0]) * new / old
        self.off[1] = e.y - (e.y - self.off[1]) * new / old
        self.zoom = new
        self._draw()

    def _center_offsets(self, s):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.off = [(w - self.src.width * s) / 2, (h - self.src.height * s) / 2]

    def _pan(self, e):
        if self.src is None or self._drag is None:
            return
        if self.zoom is None:
            self.zoom = self._fit_scale()
            self._center_offsets(self.zoom)
        self.off[0] += e.x - self._drag[0]
        self.off[1] += e.y - self._drag[1]
        self._drag = (e.x, e.y)
        self._draw()

    def _draw(self):
        c = self.canvas
        c.delete("all")
        w, h = max(c.winfo_width(), 50), max(c.winfo_height(), 50)
        if self.src is None:
            if self.placeholder:
                c.create_text(w // 2, h // 2, text=self.placeholder, fill=MUTED,
                              font=(FONT, 11), justify="center", width=w - 60)
            return
        s = self.zoom or self._fit_scale()
        if self.zoom is None:
            self._center_offsets(s)
        # crop the visible part only, so deep zoom stays fast
        x0, y0 = max(0.0, -self.off[0] / s), max(0.0, -self.off[1] / s)
        x1 = min(self.src.width, (w - self.off[0]) / s)
        y1 = min(self.src.height, (h - self.off[1]) / s)
        if x1 <= x0 or y1 <= y0:
            return
        crop = self.src.crop((int(x0), int(y0), int(x1 + 1), int(y1 + 1)))
        size = (max(int(crop.width * s), 1), max(int(crop.height * s), 1))
        crop = crop.resize(size, Image.NEAREST if s >= 2 else Image.LANCZOS)
        self._tk = ImageTk.PhotoImage(crop)
        c.create_image(self.off[0] + int(x0) * s, self.off[1] + int(y0) * s,
                       image=self._tk, anchor="nw")
        if self.zoom is not None:
            c.create_text(w - 10, h - 10, anchor="se", fill=MUTED, font=(FONT, 9),
                          text=f"{s * 100:.0f} %   double-click to fit")


# ================================================================== small widgets
class Card(tk.Frame):
    """A sidebar section with a numbered title."""

    def __init__(self, master, number, title, **kw):
        super().__init__(master, bg=CARD, highlightthickness=1, highlightbackground=LINE, **kw)
        head = tk.Frame(self, bg=CARD)
        head.pack(fill="x", padx=12, pady=(10, 4))
        if number:
            tk.Label(head, text=str(number), bg=ACCENT, fg="white", width=2,
                     font=(FONT, 9, "bold")).pack(side="left", padx=(0, 8))
        tk.Label(head, text=title, bg=CARD, fg=TEXT, font=(FONT, 11, "bold")).pack(side="left")
        self.body = tk.Frame(self, bg=CARD)
        self.body.pack(fill="x", padx=12, pady=(0, 12))


class Stat(tk.Frame):
    """A summary number with a caption (targets, distance, ...)."""

    def __init__(self, master, caption):
        super().__init__(master, bg=CARD, highlightthickness=1, highlightbackground=LINE)
        self.value = tk.Label(self, text="-", bg=CARD, fg=TEXT, font=(FONT, 18, "bold"))
        self.value.pack(anchor="w", padx=14, pady=(10, 0))
        tk.Label(self, text=caption, bg=CARD, fg=MUTED, font=(FONT, 9)).pack(anchor="w",
                                                                         padx=14, pady=(0, 10))

    def set(self, text, colour=TEXT):
        self.value.configure(text=text, fg=colour)


def flat_button(master, text, command, primary=False, **kw):
    bg = ACCENT if primary else CARD
    b = tk.Button(master, text=text, command=command, bg=bg, fg="white" if primary else TEXT,
                  activebackground=ACCENT_D if primary else LINE, activeforeground="white",
                  relief="flat", bd=0, cursor="hand2", highlightthickness=1,
                  highlightbackground=ACCENT if primary else LINE,
                  font=(FONT, 12 if primary else 9, "bold" if primary else "normal"),
                  padx=10, pady=10 if primary else 5, **kw)
    b.bind("<Enter>", lambda e: b.configure(bg=ACCENT_D if primary else LINE)
           if str(b["state"]) != "disabled" else None)
    b.bind("<Leave>", lambda e: b.configure(bg=bg))
    return b


# ================================================================== application
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SkyPath: satellite image to UAV mission")
        self.geometry("1480x900")
        self.minsize(1180, 740)
        self.configure(bg=BG)
        self.q: queue.Queue = queue.Queue()
        self.corners = load_corners()
        self.image_path: str | None = None
        self.geo = None                 # GeoTransform when a GeoTIFF is loaded
        self.geo_img = None
        self.report = None
        self.out_dir = None
        self.steps: list[tuple[str, str]] = []
        self.running = False
        self._style()
        self._build()
        self.bind("<Control-Return>", lambda e: (self.start(), "break")[1])
        self.bind("<Control-o>", lambda e: self.choose_image())
        self.after(100, self._poll)

    # ------------------------------------------------------------ styling
    def _style(self):
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure(".", background=BG, foreground=TEXT, fieldbackground=PANEL,
                     bordercolor=LINE, lightcolor=LINE, darkcolor=LINE, font=(FONT, 10))
        st.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
        st.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(16, 8),
                     borderwidth=0, font=(FONT, 10))
        st.map("TNotebook.Tab", background=[("selected", CARD)],
               foreground=[("selected", TEXT)])
        st.configure("TCombobox", fieldbackground=PANEL, background=CARD, foreground=TEXT,
                     arrowcolor=TEXT, selectbackground=PANEL, selectforeground=TEXT)
        st.map("TCombobox", fieldbackground=[("readonly", PANEL)],
               foreground=[("readonly", TEXT)])
        self.option_add("*TCombobox*Listbox.background", PANEL)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        st.configure("Horizontal.TProgressbar", troughcolor=PANEL, background=ACCENT,
                     bordercolor=PANEL, lightcolor=ACCENT, darkcolor=ACCENT, thickness=6)
        st.configure("Vertical.TScrollbar", background=CARD, troughcolor=PANEL,
                     bordercolor=PANEL, arrowcolor=MUTED)
        st.configure("Horizontal.TScrollbar", background=CARD, troughcolor=PANEL,
                     bordercolor=PANEL, arrowcolor=MUTED)

    def _entry(self, master, var, width=14):
        return tk.Entry(master, textvariable=var, width=width, bg=PANEL, fg=TEXT,
                        insertbackground=TEXT, relief="flat", highlightthickness=1,
                        highlightbackground=LINE, highlightcolor=ACCENT,
                        disabledbackground=BG, disabledforeground=MUTED, font=(MONO, 9))

    # ------------------------------------------------------------ layout
    def _build(self):
        # ---- header
        head = tk.Frame(self, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
        head.pack(fill="x")
        tk.Label(head, text="SkyPath", bg=PANEL, fg=TEXT, font=(FONT, 17, "bold")).pack(
            side="left", padx=(18, 8), pady=10)
        tk.Label(head, text="satellite image  ->  detections  ->  optimised route  ->  "
                 "ArduPilot waypoints", bg=PANEL, fg=MUTED, font=(FONT, 10)).pack(side="left")
        self.key_pill = tk.Label(head, bg=PANEL, font=(FONT, 9, "bold"), padx=10, pady=3,
                                 cursor="hand2")
        self.key_pill.pack(side="right", padx=18)
        self.key_pill.bind("<Button-1>", lambda e: self.set_key())
        self._update_key_label()

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)

        # ---- sidebar (scrollable so it fits small screens)
        side_wrap = tk.Frame(body, bg=BG, width=400)
        side_wrap.pack(side="left", fill="y")
        side_wrap.pack_propagate(False)
        sc = tk.Canvas(side_wrap, bg=BG, highlightthickness=0, width=390)
        sb = ttk.Scrollbar(side_wrap, orient="vertical", command=sc.yview)
        side = tk.Frame(sc, bg=BG)
        side.bind("<Configure>", lambda e: sc.configure(scrollregion=sc.bbox("all")))
        sc.create_window((0, 0), window=side, anchor="nw", width=382)
        sc.configure(yscrollcommand=sb.set)
        sc.pack(side="left", fill="both", expand=True, padx=(12, 0), pady=12)
        sb.pack(side="left", fill="y", pady=12)
        side.bind("<Enter>", lambda e: sc.bind_all(
            "<MouseWheel>", lambda ev: sc.yview_scroll(int(-ev.delta / 120), "units")))
        side.bind("<Leave>", lambda e: sc.unbind_all("<MouseWheel>"))

        # 1. image
        c1 = Card(side, 1, "Image")
        c1.pack(fill="x", pady=(0, 10))
        b = c1.body
        flat_button(b, "Open image or GeoTIFF...   (Ctrl+O)", self.choose_image).pack(fill="x")
        row = tk.Frame(b, bg=CARD)
        row.pack(fill="x", pady=(8, 0))
        tk.Label(row, text="or a benchmark image", bg=CARD, fg=MUTED).pack(side="left")
        self.bench = ttk.Combobox(row, width=6, state="readonly",
                                  values=[str(i) for i in sorted(self.corners)])
        self.bench.pack(side="right")
        self.bench.bind("<<ComboboxSelected>>", lambda e: self.choose_benchmark())
        self.img_label = tk.Label(b, text="No image yet", bg=CARD, fg=MUTED, anchor="w",
                                  justify="left", wraplength=340, font=(FONT, 9))
        self.img_label.pack(fill="x", pady=(8, 0))
        self.geo_label = tk.Label(b, text="", bg=CARD, fg=MUTED, anchor="w", justify="left",
                                  wraplength=340, font=(FONT, 9))
        self.geo_label.pack(fill="x", pady=(2, 0))

        grid = tk.Frame(b, bg=CARD)
        grid.pack(fill="x", pady=(8, 0))
        tk.Label(grid, text="", bg=CARD).grid(row=0, column=0)
        for j, t in enumerate(("latitude", "longitude"), 1):
            tk.Label(grid, text=t, bg=CARD, fg=MUTED, font=(FONT, 8)).grid(row=0, column=j)
        self.cvars = {k: tk.StringVar() for k in ("nw_lat", "nw_lon", "se_lat", "se_lon")}
        self.centries = []
        for r, (lab, a, bb) in enumerate((("NW", "nw_lat", "nw_lon"),
                                          ("SE", "se_lat", "se_lon")), 1):
            tk.Label(grid, text=lab, bg=CARD, fg=MUTED, width=4, anchor="w").grid(row=r, column=0)
            for j, k in enumerate((a, bb), 1):
                e = self._entry(grid, self.cvars[k], 16)
                e.grid(row=r, column=j, padx=2, pady=2, ipady=3)
                self.centries.append(e)

        # 2. command
        c2 = Card(side, 2, "Mission command")
        c2.pack(fill="x", pady=(0, 10))
        self.cmd = tk.Text(c2.body, height=3, wrap="word", bg=PANEL, fg=TEXT,
                           insertbackground=TEXT, relief="flat", highlightthickness=1,
                           highlightbackground=LINE, highlightcolor=ACCENT, font=(FONT, 11),
                           padx=8, pady=6)
        self.cmd.pack(fill="x")
        self.cmd.insert("1.0", EXAMPLES[0][1])
        chips = tk.Frame(c2.body, bg=CARD)
        chips.pack(fill="x", pady=(8, 0))
        for i, (lab, text) in enumerate(EXAMPLES):
            chip = tk.Label(chips, text=lab, bg=PANEL, fg=TEXT, padx=9, pady=3,
                            font=(FONT, 9), cursor="hand2", highlightthickness=1,
                            highlightbackground=LINE)
            chip.grid(row=i // 3, column=i % 3, sticky="ew", padx=2, pady=2)
            chip.bind("<Button-1>", lambda e, t=text: self._set_command(t))
            chip.bind("<Enter>", lambda e, w=chip: w.configure(bg=LINE))
            chip.bind("<Leave>", lambda e, w=chip: w.configure(bg=PANEL))
        for j in range(3):
            chips.columnconfigure(j, weight=1)
        tk.Label(c2.body, text="Altitude, hover time and return-home are read from the text.",
                 bg=CARD, fg=MUTED, font=(FONT, 8), wraplength=340, justify="left").pack(
            anchor="w", pady=(6, 0))

        # 3. AI assist
        c3 = Card(side, 3, "Gemini assist (optional)")
        c3.pack(fill="x", pady=(0, 10))
        self.vlm = tk.StringVar(value="off")
        seg = tk.Frame(c3.body, bg=CARD)
        seg.pack(fill="x")
        self.seg_btns = {}
        for v, t in (("off", "Image processing only"), ("verify", "Verify dots"),
                     ("fuse", "Verify + add")):
            lb = tk.Label(seg, text=t, bg=PANEL, fg=MUTED, pady=5, cursor="hand2",
                          font=(FONT, 9), highlightthickness=1, highlightbackground=LINE)
            lb.pack(side="left", fill="x", expand=True)
            lb.bind("<Button-1>", lambda e, v=v: self._set_vlm(v))
            self.seg_btns[v] = lb
        self._set_vlm("off")

        # run
        self.run_btn = flat_button(side, "Plan mission   (Ctrl+Enter)", self.start, primary=True)
        self.run_btn.pack(fill="x", pady=(2, 8))
        self.pbar = ttk.Progressbar(side, mode="determinate", maximum=100)
        self.pbar.pack(fill="x")
        self.status = tk.Label(side, text="Choose an image to begin.", bg=BG, fg=MUTED,
                               anchor="w", justify="left", wraplength=370, font=(FONT, 9))
        self.status.pack(fill="x", pady=(6, 10))

        c4 = Card(side, 0, "Results")
        c4.pack(fill="x")
        self.res_btns = [
            flat_button(c4.body, "Open folder", self.open_folder),
            flat_button(c4.body, "Save .waypoints", self.save_wp),
            flat_button(c4.body, "Copy SITL command", self.copy_sitl),
            flat_button(c4.body, "Fly in SITL", self.fly),
        ]
        for i, bt in enumerate(self.res_btns):
            bt.grid(row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2)
            bt.configure(state="disabled")
        c4.body.columnconfigure(0, weight=1)
        c4.body.columnconfigure(1, weight=1)

        # ---- main area: summary cards + tabs
        main = tk.Frame(body, bg=BG)
        main.pack(side="left", fill="both", expand=True, padx=12, pady=12)
        stats = tk.Frame(main, bg=BG)
        stats.pack(fill="x", pady=(0, 10))
        self.stats = {}
        for k, cap in (("targets", "targets found"), ("wps", "waypoints"),
                       ("dist", "route length"), ("time", "est. flight time"),
                       ("save", "shorter than unoptimised")):
            s = Stat(stats, cap)
            s.pack(side="left", fill="x", expand=True, padx=(0, 8))
            self.stats[k] = s

        self.tabs = ttk.Notebook(main)
        self.tabs.pack(fill="both", expand=True)
        self.v_input = ImageView(self.tabs, "Open an image, a GeoTIFF or a benchmark image.")
        self.tabs.add(self.v_input, text="Input")

        steps = tk.Frame(self.tabs, bg=BG)
        self.tabs.add(steps, text="Processing steps")
        lf = tk.Frame(steps, bg=PANEL, width=330)
        lf.pack(side="left", fill="y")
        lf.pack_propagate(False)
        self.follow = tk.BooleanVar(value=True)
        tk.Checkbutton(lf, text="follow the newest step", variable=self.follow, bg=PANEL,
                       fg=MUTED, selectcolor=PANEL, activebackground=PANEL,
                       activeforeground=TEXT, font=(FONT, 9)).pack(anchor="w", padx=6, pady=4)
        self.step_list = tk.Listbox(lf, activestyle="none", font=(FONT, 9), bg=PANEL, fg=TEXT,
                                    selectbackground=ACCENT, selectforeground="white",
                                    relief="flat", highlightthickness=0, bd=0)
        sb2 = ttk.Scrollbar(lf, command=self.step_list.yview)
        self.step_list.configure(yscrollcommand=sb2.set)
        self.step_list.pack(side="left", fill="both", expand=True, padx=(6, 0))
        sb2.pack(side="left", fill="y")
        self.step_list.bind("<<ListboxSelect>>", self._step_selected)
        self.v_step = ImageView(steps, "Every intermediate image appears here while it runs.")
        self.v_step.pack(side="left", fill="both", expand=True)

        self.v_det = ImageView(self.tabs, "Detected targets appear here.")
        self.tabs.add(self.v_det, text="Detections")
        self.v_route = ImageView(self.tabs, "The optimised route appears here.")
        self.tabs.add(self.v_route, text="Route")
        self.t_report = self._text_tab("Report", wrap="word")
        self.t_wp = self._text_tab("Waypoints")
        self.t_log = self._text_tab("Log")
        self.TAB = dict(input=0, steps=1, det=2, route=3, report=4, wp=5, log=6)

    def _text_tab(self, title, wrap="none"):
        f = tk.Frame(self.tabs, bg=PANEL)
        t = tk.Text(f, wrap=wrap, font=(MONO, 10), bg=PANEL, fg=TEXT, insertbackground=TEXT,
                    relief="flat", padx=14, pady=10, highlightthickness=0)
        ys = ttk.Scrollbar(f, command=t.yview)
        t.configure(yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        if wrap == "none":
            xs = ttk.Scrollbar(f, orient="horizontal", command=t.xview)
            t.configure(xscrollcommand=xs.set)
            xs.pack(side="bottom", fill="x")
        t.pack(fill="both", expand=True)
        t.tag_configure("h1", font=(FONT, 15, "bold"), foreground=TEXT, spacing3=6)
        t.tag_configure("h2", font=(FONT, 12, "bold"), foreground=ACCENT, spacing1=10,
                        spacing3=4)
        t.tag_configure("muted", foreground=MUTED)
        t.tag_configure("err", foreground=BAD)
        self.tabs.add(f, text=title)
        return t

    # ------------------------------------------------------------ small helpers
    def _set_command(self, text):
        self.cmd.delete("1.0", "end")
        self.cmd.insert("1.0", text)

    def _set_vlm(self, v):
        if v != "off" and not llm.api_key():
            messagebox.showinfo("Gemini key needed",
                                "Verify / add needs a Gemini API key. Click the key badge "
                                "in the top right to add one.")
            return
        self.vlm.set(v)
        for k, lb in self.seg_btns.items():
            lb.configure(bg=ACCENT if k == v else PANEL, fg="white" if k == v else MUTED)

    def _set_status(self, text, colour=MUTED):
        self.status.configure(text=text, fg=colour)

    def _corners_editable(self, editable: bool):
        for e in self.centries:
            e.configure(state="normal" if editable else "disabled")

    # ------------------------------------------------------------ inputs
    def _set_image(self, path, corners=None, show=None, info="", editable=True):
        self.image_path = path
        self.img_label.configure(text=Path(path).name, fg=TEXT)
        self.geo_label.configure(text=info, fg=OK if not editable else MUTED)
        self._corners_editable(True)
        if corners:
            for k, v in zip(("nw_lat", "nw_lon", "se_lat", "se_lon"), corners[:4]):
                self.cvars[k].set(f"{v:.8f}")
        else:
            for v in self.cvars.values():
                v.set("")
        self._corners_editable(editable)
        self.v_input.show(show or path)
        self.tabs.select(self.TAB["input"])
        self._set_status("Image ready. Type a command and press Plan mission.")

    def choose_image(self):
        p = filedialog.askopenfilename(
            title="Choose a satellite image or GeoTIFF", initialdir=str(config.IMAGES_DIR),
            filetypes=[("Images and GeoTIFFs", "*.tif *.tiff *.jpg *.jpeg *.png *.bmp"),
                       ("GeoTIFF", "*.tif *.tiff"), ("All files", "*.*")])
        if not p:
            return
        self.geo = self.geo_img = None
        self.bench.set("")
        if is_geotiff(p):
            try:
                img, geo = read_geotiff(p)
            except Exception as e:
                messagebox.showerror("GeoTIFF", str(e))
                return
            self.geo, self.geo_img = geo, img
            preview = Path(config.OUTPUT_DIR) / "runs" / "_geotiff_preview.png"
            preview.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(preview), img)
            i = geo.info
            note = (f"GeoTIFF georeferencing: {i['crs']}\n{i['native_size_px'][0]}x"
                    f"{i['native_size_px'][1]} px at {i['native_gsd_m'][0]} m/px")
            if i["native_size_px"] != i["working_size_px"]:
                note += (f", resampled to {i['working_size_px'][0]}x{i['working_size_px'][1]}"
                         f" at {i['working_gsd_m'][0]} m/px")
            c = (geo.nw_lat, geo.nw_lon, geo.se_lat, geo.se_lon)
            self._set_image(p, c, show=str(preview), info=note, editable=False)
            return
        stem = Path(p).stem
        c = self.corners.get(int(stem)) if stem.isdigit() else None
        if c is not None:
            self._set_image(p, c, info="Corner GPS from the benchmark list")
        else:
            self._set_image(p, None, info="Plain image: enter its NW and SE corner lat/lon "
                                          "(north-up).")
            self.geo_label.configure(fg=WARN)

    def choose_benchmark(self):
        i = int(self.bench.get())
        self.geo = self.geo_img = None
        self._set_image(str(config.IMAGES_DIR / f"{i}.jpg"), self.corners[i],
                        info=f"Benchmark image {i}: corner GPS from parsed_coordinates.csv")

    def _update_key_label(self):
        ok = bool(llm.api_key())
        self.key_pill.configure(text="Gemini key: on" if ok else "Gemini key: off (click to add)",
                                fg=OK if ok else WARN, bg=PANEL)

    def set_key(self):
        win = tk.Toplevel(self, bg=CARD, padx=16, pady=14)
        win.title("Gemini API key")
        win.transient(self)
        tk.Label(win, text="Paste your key from aistudio.google.com/apikey.\nIt is saved only "
                 "in the local .env file, which git ignores.", bg=CARD, fg=TEXT,
                 justify="left").pack(anchor="w")
        var = tk.StringVar()
        e = self._entry(win, var, 56)
        e.configure(show="*")
        e.pack(fill="x", pady=10, ipady=4)
        e.focus_set()

        def save():
            k = var.get().strip()
            if not k:
                return
            env = ROOT / ".env"
            lines = [ln for ln in (env.read_text().splitlines() if env.exists() else [])
                     if not ln.startswith("GEMINI_API_KEY=")]
            env.write_text("\n".join(lines + [f"GEMINI_API_KEY={k}"]) + "\n")
            os.environ["GEMINI_API_KEY"] = k
            self._update_key_label()
            win.destroy()
        flat_button(win, "Save key", save, primary=True).pack(fill="x")
        win.bind("<Return>", lambda ev: save())

    # ------------------------------------------------------------ run
    def start(self):
        if self.running:
            return
        if not self.image_path:
            messagebox.showwarning("No image", "Open an image first.")
            return
        command = self.cmd.get("1.0", "end").strip()
        if not command:
            messagebox.showwarning("No command", "Type a mission command.")
            return
        if self.geo is not None:
            img, bounds = self.geo_img, self.geo
        else:
            try:
                c = [float(self.cvars[k].get()) for k in ("nw_lat", "nw_lon", "se_lat", "se_lon")]
            except ValueError:
                messagebox.showwarning("Corner GPS", "Enter the four corner coordinates "
                                       "(NW and SE latitude, longitude).")
                return
            img = cv2.imread(self.image_path)
            if img is None:
                messagebox.showerror("Image", f"Cannot read {self.image_path}")
                return
            bounds = GeoBounds(c[0], c[1], c[2], c[3], img.shape[1], img.shape[0])
        name = Path(self.image_path).stem
        name = f"img{name}" if name.isdigit() else slug(name)
        out = config.OUTPUT_DIR / "runs" / f"{name}__{slug(command)}_{time.strftime('%H%M%S')}"
        self.out_dir = out
        self.steps.clear()
        self.step_list.delete(0, "end")
        for t in (self.t_report, self.t_wp, self.t_log):
            t.delete("1.0", "end")
        for v in (self.v_det, self.v_route, self.v_step):
            v.show(None)
        for s in self.stats.values():
            s.set("-")
        for b in self.res_btns:
            b.configure(state="disabled")
        self.pbar["value"] = 0
        self.running = True
        self.run_btn.configure(state="disabled", text="Planning...")
        self.tabs.select(self.TAB["steps"])
        self._log(f"Output folder: {out}")
        args = (img, bounds, command, out, name, self.vlm.get())
        threading.Thread(target=self._worker, args=args, daemon=True).start()

    def _worker(self, img, bounds, command, out, name, vlm):
        try:
            rep = run(img, bounds, command, out, name, vlm=vlm,
                      progress=lambda *a: self.q.put(("event", a)))
            self.q.put(("done", rep))
        except Exception as e:  # show any error in the GUI
            import traceback
            self.q.put(("error", f"{e}\n\n{traceback.format_exc()}"))

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "event":
                    self._event(*payload)
                elif kind == "done":
                    self._done(payload)
                elif kind == "error":
                    self._error(payload)
                elif kind == "fly":
                    self._log(payload, tag=False)
        except queue.Empty:
            pass
        self.after(80, self._poll)

    def _add_step(self, title, path, highlight=False):
        self.steps.append((title, path))
        self.step_list.insert("end", f"{len(self.steps):>3}   {title}")
        if highlight:
            self.step_list.itemconfigure("end", fg=ACCENT)

    def _event(self, kind, title, path, text):
        if kind == "log":
            self._set_status(title)
            self._log(title + (f"\n    {text}" if text else ""))
            self.pbar["value"] = min(self.pbar["value"] + 4, 95)
        elif kind == "stage":
            if not path:
                return
            self._add_step(title, path)
            self.pbar["value"] = min(self.pbar["value"] + 1.5, 95)
            if self.follow.get():
                self.step_list.selection_clear(0, "end")
                self.step_list.selection_set("end")
                self.step_list.see("end")
                self.v_step.show(path)
        elif kind == "detections":
            self._add_step(title, path, highlight=True)
            self.v_det.show(path)
            self._log(f"{title}  {text or ''}")
        elif kind == "route":
            self._add_step("Planned route", path, highlight=True)
            self.v_route.show(path)
        elif kind == "report":
            self._show_report(text or "")

    def _show_report(self, md):
        t = self.t_report
        t.delete("1.0", "end")
        for line in md.splitlines():
            if line.startswith("# "):
                t.insert("end", line[2:] + "\n", "h1")
            elif line.startswith("## "):
                t.insert("end", line[3:] + "\n", "h2")
            else:
                t.insert("end", line.replace("**", "").replace("`", "") + "\n")

    def _done(self, rep):
        self.report = rep
        self.running = False
        self.run_btn.configure(state="normal", text="Plan mission   (Ctrl+Enter)")
        self.pbar["value"] = 100
        m = rep["metrics"]["optimised"]
        n_t = sum(d["count"] for d in rep["detections"].values())
        self.stats["targets"].set(str(n_t))
        self.stats["wps"].set(str(m["n_waypoints"]))
        self.stats["dist"].set(f"{m['distance_m'] / 1000:.2f} km")
        self.stats["time"].set(f"{m['flight_time_s'] / 60:.1f} min")
        sv = rep["metrics"]["distance_saving_pct"]
        self.stats["save"].set(f"{sv:.0f} %", OK if sv > 0 else TEXT)
        if m["n_waypoints"] == 0:
            msg = "No target of that class was found, so the mission is only take-off and return."
            self._set_status(msg, WARN)
        else:
            msg = (f"Mission ready: {m['n_waypoints']} waypoints, {m['distance_m'] / 1000:.2f} km,"
                   f" about {m['flight_time_s'] / 60:.1f} min.")
            self._set_status(msg, OK)
        self._log(msg)
        self._log(f"Start SITL with:\n    {rep['files']['sitl_command']}")
        self.t_wp.insert("1.0", Path(rep["files"]["waypoints"]).read_text())
        for b in self.res_btns:
            b.configure(state="normal")
        self.tabs.select(self.TAB["route"])

    def _error(self, text):
        self.running = False
        self.run_btn.configure(state="normal", text="Plan mission   (Ctrl+Enter)")
        self._set_status("Something went wrong: see the Log tab.", BAD)
        self.t_log.insert("end", "ERROR: " + text + "\n", "err")
        self.tabs.select(self.TAB["log"])
        messagebox.showerror("Error", text.split("\n")[0])

    def _log(self, text, tag=True):
        self.t_log.insert("end", (time.strftime("%H:%M:%S  ") if tag else "") + text + "\n")
        self.t_log.see("end")

    def _step_selected(self, _e):
        sel = self.step_list.curselection()
        if sel:
            self.v_step.show(self.steps[sel[0]][1])

    # ------------------------------------------------------------ result actions
    def open_folder(self):
        p = str(self.out_dir)
        if sys.platform.startswith("win"):
            os.startfile(p)  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", p])
        else:
            subprocess.Popen(["xdg-open", p])

    def save_wp(self):
        src = Path(self.report["files"]["waypoints"])
        dst = filedialog.asksaveasfilename(defaultextension=".waypoints", initialfile=src.name,
                                           filetypes=[("Waypoints", "*.waypoints")])
        if dst:
            Path(dst).write_text(src.read_text())
            self._set_status(f"Saved {dst}", OK)

    def copy_sitl(self):
        self.clipboard_clear()
        self.clipboard_append(self.report["files"]["sitl_command"])
        self._set_status("SITL start command copied to the clipboard.", OK)

    def fly(self):
        if not messagebox.askokcancel(
                "Fly in SITL", "Start ArduPilot SITL first with:\n\n"
                f"{self.report['files']['sitl_command']}\n\nthen press OK."):
            return
        wp = self.report["files"]["waypoints"]
        self.tabs.select(self.TAB["log"])
        self._log(f"Running fly_sitl.py {wp}")

        def worker():
            p = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "fly_sitl.py"), wp],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                self.q.put(("fly", line.rstrip()))
            p.wait()
            png = Path(wp).with_suffix(".track.png")
            if png.exists():
                self.q.put(("event", ("route", "SITL track vs plan", str(png), None)))
        threading.Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    App().mainloop()

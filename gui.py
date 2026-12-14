"""Desktop GUI for the UAV mission planner (Tkinter, ships with Python on Windows).

    python gui.py

1. Choose an image (any north-up satellite image; benchmark images fill in their corner
   GPS automatically, other images need the four corner values).
2. Type a command, e.g. "fly over the buildings at 80 m".
3. Press RUN. Every processing step appears in the "Processing steps" tab as soon as it is
   computed (and is saved to the output folder), followed by the detections (dots), the
   planned path, the report and the .waypoints file.
4. Optional: "Fly in SITL" runs scripts/fly_sitl.py on the new waypoint file once you have
   started ArduPilot SITL with the command shown.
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
from uavmission import llm  # noqa: E402  (also loads .env)
from uavmission.mission_pipeline import run  # noqa: E402

EXAMPLES = [
    "fly over the buildings at 80 m",
    "visit all lakes and ponds and come back",
    "follow the roads at 60 m",
    "survey the trees at 120 m",
    "map the farm fields at 120 m",
    "fly over the roundabouts and hover 5 seconds over each",
]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


class ImageView(ttk.Frame):
    """A canvas that shows one image scaled to fit, re-scaled when the window resizes."""

    def __init__(self, master, **kw):
        super().__init__(master, **kw)
        self.canvas = tk.Canvas(self, bg="#202124", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.path = None
        self._img = None
        self.canvas.bind("<Configure>", lambda e: self._draw())

    def show(self, path):
        self.path = path
        self._draw()

    def _draw(self):
        self.canvas.delete("all")
        if not self.path or not Path(self.path).exists():
            return
        w, h = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        im = Image.open(self.path)
        im.thumbnail((w, h), Image.LANCZOS if max(im.size) > max(w, h) else Image.NEAREST)
        if im.width < w * 0.6 and im.height < h * 0.6:       # enlarge small images
            s = min(w / im.width, h / im.height) * 0.95
            im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
        self._img = ImageTk.PhotoImage(im)
        self.canvas.create_image(w // 2, h // 2, image=self._img)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("UAV mission planner: image + command -> waypoints")
        self.geometry("1400x860")
        self.minsize(1100, 700)
        self.q: queue.Queue = queue.Queue()
        self.corners = load_corners()
        self.image_path: str | None = None
        self.report = None
        self.steps: list[tuple[str, str]] = []
        self.running = False
        self._build()
        self.after(100, self._poll)

    # ------------------------------------------------------------ layout
    def _build(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Run.TButton", font=("Segoe UI", 11, "bold"), padding=8)

        left = ttk.Frame(self, padding=(8, 6), width=420)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        right = ttk.Frame(self, padding=(0, 10, 10, 10))
        right.pack(side="left", fill="both", expand=True)

        # 1. image
        box = ttk.LabelFrame(left, text="1. Image", padding=8)
        box.pack(fill="x")
        ttk.Button(box, text="Choose image file...", command=self.choose_image).pack(fill="x")
        row = ttk.Frame(box); row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="or benchmark image #").pack(side="left")
        self.bench = ttk.Combobox(row, width=5, state="readonly",
                                  values=[str(i) for i in sorted(self.corners)])
        self.bench.pack(side="left", padx=4)
        self.bench.bind("<<ComboboxSelected>>", lambda e: self.choose_benchmark())
        self.img_label = ttk.Label(box, text="no image", foreground="#666", wraplength=390)
        self.img_label.pack(fill="x", pady=(6, 0))

        cbox = ttk.LabelFrame(left, text="Corner GPS of the image (north-up)", padding=8)
        cbox.pack(fill="x", pady=(8, 0))
        self.cvars = {k: tk.StringVar() for k in ("nw_lat", "nw_lon", "se_lat", "se_lon")}
        for r, (a, b) in enumerate((("nw_lat", "nw_lon"), ("se_lat", "se_lon"))):
            ttk.Label(cbox, text="NW" if r == 0 else "SE").grid(row=r, column=0, sticky="w")
            ttk.Entry(cbox, textvariable=self.cvars[a], width=16).grid(row=r, column=1, padx=2, pady=1)
            ttk.Entry(cbox, textvariable=self.cvars[b], width=16).grid(row=r, column=2, padx=2, pady=1)
        ttk.Label(cbox, text="lat, lon (filled automatically for benchmark images)",
                  foreground="#666").grid(row=2, column=0, columnspan=3, sticky="w")

        # 2. command
        box = ttk.LabelFrame(left, text="2. Command", padding=8)
        box.pack(fill="x", pady=(8, 0))
        self.cmd = tk.Text(box, height=2, wrap="word", font=("Segoe UI", 10))
        self.cmd.pack(fill="x")
        self.cmd.insert("1.0", EXAMPLES[0])
        ex = ttk.Combobox(box, values=EXAMPLES, state="readonly")
        ex.set("examples...")
        ex.pack(fill="x", pady=(4, 0))
        ex.bind("<<ComboboxSelected>>",
                lambda e: (self.cmd.delete("1.0", "end"), self.cmd.insert("1.0", ex.get())))

        # 3. options
        box = ttk.LabelFrame(left, text="3. LLM / VLM (Gemini)", padding=6)
        box.pack(fill="x", pady=(8, 0))
        self.key_label = ttk.Label(box)
        self.key_label.pack(anchor="w")
        self._update_key_label()
        ttk.Button(box, text="Set Gemini API key...", command=self.set_key).pack(fill="x", pady=2)
        self.vlm = tk.StringVar(value="off")
        for v, t in (("off", "IPA only (no VLM)"), ("verify", "VLM verifies each dot"),
                     ("fuse", "VLM verifies + adds missed objects")):
            ttk.Radiobutton(box, text=t, value=v, variable=self.vlm).pack(anchor="w")

        # run
        self.run_btn = ttk.Button(left, text="RUN", style="Run.TButton", command=self.start)
        self.run_btn.pack(fill="x", pady=(8, 3))
        self.pbar = ttk.Progressbar(left, mode="determinate", maximum=100)
        self.pbar.pack(fill="x")
        self.status = ttk.Label(left, text="ready", foreground="#333", wraplength=390)
        self.status.pack(fill="x", pady=4)

        box = ttk.LabelFrame(left, text="Results", padding=8)
        box.pack(fill="x", pady=(4, 0))
        self.res_btns = [
            ttk.Button(box, text="Open output folder", command=self.open_folder),
            ttk.Button(box, text="Save waypoints file as...", command=self.save_wp),
            ttk.Button(box, text="Copy SITL start command", command=self.copy_sitl),
            ttk.Button(box, text="Fly in SITL (fly_sitl.py)", command=self.fly),
        ]
        for i, b in enumerate(self.res_btns):
            b.grid(row=i // 2, column=i % 2, sticky="ew", padx=1, pady=1)
            b.state(["disabled"])
        box.columnconfigure(0, weight=1)
        box.columnconfigure(1, weight=1)

        # right side: tabs
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill="both", expand=True)
        self.v_input = ImageView(self.tabs)
        self.tabs.add(self.v_input, text="Input image")

        steps = ttk.Frame(self.tabs)
        self.tabs.add(steps, text="Processing steps")
        lf = ttk.Frame(steps, width=340)
        lf.pack(side="left", fill="y")
        lf.pack_propagate(False)
        self.follow = tk.BooleanVar(value=True)
        ttk.Checkbutton(lf, text="show newest step automatically",
                        variable=self.follow).pack(anchor="w")
        self.step_list = tk.Listbox(lf, activestyle="none", font=("Consolas", 9))
        sb = ttk.Scrollbar(lf, command=self.step_list.yview)
        self.step_list.configure(yscrollcommand=sb.set)
        self.step_list.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.step_list.bind("<<ListboxSelect>>", self._step_selected)
        self.v_step = ImageView(steps)
        self.v_step.pack(side="left", fill="both", expand=True)

        self.v_det = ImageView(self.tabs)
        self.tabs.add(self.v_det, text="Detections (dots)")
        self.v_route = ImageView(self.tabs)
        self.tabs.add(self.v_route, text="Planned path")
        self.t_report = self._text_tab("Report")
        self.t_wp = self._text_tab("Waypoints file")
        self.t_log = self._text_tab("Log")

    def _text_tab(self, title):
        f = ttk.Frame(self.tabs)
        t = tk.Text(f, wrap="none", font=("Consolas", 9))
        ys = ttk.Scrollbar(f, command=t.yview)
        xs = ttk.Scrollbar(f, orient="horizontal", command=t.xview)
        t.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        t.pack(fill="both", expand=True)
        self.tabs.add(f, text=title)
        return t

    # ------------------------------------------------------------ inputs
    def _set_image(self, path, corners=None):
        self.image_path = path
        self.img_label.configure(text=path, foreground="#000")
        if corners:
            for k, v in zip(("nw_lat", "nw_lon", "se_lat", "se_lon"), corners[:4]):
                self.cvars[k].set(f"{v:.8f}")
        self.v_input.show(path)
        self.tabs.select(0)

    def choose_image(self):
        p = filedialog.askopenfilename(
            title="Choose a satellite image", initialdir=str(config.IMAGES_DIR),
            filetypes=[("Images", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp"), ("All", "*.*")])
        if not p:
            return
        stem = Path(p).stem
        c = self.corners.get(int(stem)) if stem.isdigit() else None
        self._set_image(p, c)
        if c is None:
            for v in self.cvars.values():
                v.set("")
            messagebox.showinfo("Corner GPS needed",
                                "This image is not in parsed_coordinates.csv.\n"
                                "Enter its north-west and south-east corner lat/lon.")

    def choose_benchmark(self):
        i = int(self.bench.get())
        self._set_image(str(config.IMAGES_DIR / f"{i}.jpg"), self.corners[i])

    def _update_key_label(self):
        ok = bool(llm.api_key())
        self.key_label.configure(
            text="Gemini key: found" if ok else "Gemini key: not set (keyword parser)",
            foreground="#0a7d28" if ok else "#a15c00")

    def set_key(self):
        win = tk.Toplevel(self)
        win.title("Gemini API key")
        ttk.Label(win, text="Paste your key (saved only in the local .env file):",
                  padding=8).pack()
        var = tk.StringVar()
        ttk.Entry(win, textvariable=var, width=60, show="*").pack(padx=8)

        def save():
            k = var.get().strip()
            if not k:
                return
            env = ROOT / ".env"
            lines = [l for l in (env.read_text().splitlines() if env.exists() else [])
                     if not l.startswith("GEMINI_API_KEY=")]
            env.write_text("\n".join(lines + [f"GEMINI_API_KEY={k}"]) + "\n")
            os.environ["GEMINI_API_KEY"] = k
            self._update_key_label()
            win.destroy()
        ttk.Button(win, text="Save", command=save).pack(pady=8)

    # ------------------------------------------------------------ run
    def start(self):
        if self.running:
            return
        if not self.image_path:
            messagebox.showwarning("No image", "Choose an image first.")
            return
        command = self.cmd.get("1.0", "end").strip()
        if not command:
            messagebox.showwarning("No command", "Type a command.")
            return
        try:
            c = [float(self.cvars[k].get()) for k in ("nw_lat", "nw_lon", "se_lat", "se_lon")]
        except ValueError:
            messagebox.showwarning("Corners", "Enter the four corner coordinates.")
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
        for b in self.res_btns:
            b.state(["disabled"])
        self.pbar["value"] = 0
        self.running = True
        self.run_btn.state(["disabled"])
        self.tabs.select(1)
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

    def _event(self, kind, title, path, text):
        if kind == "log":
            self.status.configure(text=title)
            self._log(title + (f"\n    {text}" if text else ""))
            self.pbar["value"] = min(self.pbar["value"] + 4, 95)
        elif kind == "stage":
            if not path:
                return
            self.steps.append((title, path))
            self.step_list.insert("end", f"{len(self.steps):>2}  {title}")
            self.pbar["value"] = min(self.pbar["value"] + 1.5, 95)
            if self.follow.get():
                self.step_list.selection_clear(0, "end")
                self.step_list.selection_set("end")
                self.step_list.see("end")
                self.v_step.show(path)
        elif kind == "detections":
            self.steps.append((title, path))
            self.step_list.insert("end", f"{len(self.steps):>2}  >> {title}")
            self.v_det.show(path)
            self._log(f"{title}  {text or ''}")
        elif kind == "route":
            self.steps.append(("Planned path", path))
            self.step_list.insert("end", f"{len(self.steps):>2}  >> Planned path")
            self.v_route.show(path)
        elif kind == "report":
            self.t_report.insert("1.0", text or "")

    def _done(self, rep):
        self.report = rep
        self.running = False
        self.run_btn.state(["!disabled"])
        self.pbar["value"] = 100
        m = rep["metrics"]["optimised"]
        msg = (f"Done: {m['n_waypoints']} waypoints, {m['distance_m'] / 1000:.2f} km, "
               f"~{m['flight_time_s'] / 60:.1f} min, coverage {m['coverage_pct']}")
        if m["n_waypoints"] == 0:
            msg = "No target of that class found: mission is only take-off + return."
        self.status.configure(text=msg)
        self._log(msg)
        self._log(f"Start SITL with:\n    {rep['files']['sitl_command']}")
        self.t_wp.insert("1.0", Path(rep["files"]["waypoints"]).read_text())
        for b in self.res_btns:
            b.state(["!disabled"])
        self.tabs.select(4)

    def _error(self, text):
        self.running = False
        self.run_btn.state(["!disabled"])
        self.status.configure(text="Error, see Log tab")
        self._log("ERROR: " + text)
        self.tabs.select(6)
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

    def copy_sitl(self):
        self.clipboard_clear()
        self.clipboard_append(self.report["files"]["sitl_command"])
        self.status.configure(text="SITL command copied to the clipboard")

    def fly(self):
        if not messagebox.askokcancel(
                "Fly in SITL", "Start ArduPilot SITL first with:\n\n"
                f"{self.report['files']['sitl_command']}\n\nthen press OK."):
            return
        wp = self.report["files"]["waypoints"]
        self.tabs.select(6)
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

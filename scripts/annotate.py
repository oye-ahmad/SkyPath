"""Minimal point-annotation tool for ground truth (click object centres).

    python scripts/annotate.py --cls water --out data/labels/water_labels_memberA.csv
    python scripts/annotate.py --cls roundabout --images 13 24 --out data/labels/rb.csv

Controls (matplotlib window):
  left click   add a point at the object centre
  right click  remove the nearest point
  n / space    save and go to the next image
  q            save and quit
Points already in the output file are loaded, so you can stop and continue later.
Both members label independently; scripts/compare_annotators.py reports agreement.
"""
import _path  # noqa: F401
import argparse
import csv
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from uavmission.dataset import load_benchmark


def load(out):
    pts = {}
    if out.exists():
        with open(out) as f:
            for r in csv.DictReader(f):
                if r["image"].startswith("#"):
                    continue
                pts.setdefault((int(r["image"]), r["class"]), []).append((float(r["x"]), float(r["y"])))
    return pts


def save(out, pts):
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "class", "x", "y"])
        for (iid, cls), lst in sorted(pts.items()):
            for x, y in lst:
                w.writerow([iid, cls, f"{x:.1f}", f"{y:.1f}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--images", type=int, nargs="*")
    a = ap.parse_args()
    pts = load(a.out)
    samples = [s for s in load_benchmark() if not a.images or s.image_id in a.images]
    for s in samples:
        key = (s.image_id, a.cls)
        cur = pts.setdefault(key, [])
        img = cv2.cvtColor(s.load(), cv2.COLOR_BGR2RGB)
        fig, ax = plt.subplots(figsize=(9, 9))
        state = {"quit": False}

        def redraw():
            ax.clear()
            ax.imshow(img)
            if cur:
                xs, ys = zip(*cur)
                ax.plot(xs, ys, "r+", markersize=14, mew=2)
            ax.set_title(f"Image {s.image_id} - class '{a.cls}' - {len(cur)} points  "
                         f"(L: add, R: delete, n: next, q: quit)")
            fig.canvas.draw_idle()

        def on_click(ev):
            if ev.inaxes != ax or ev.xdata is None:
                return
            if ev.button == 1:
                cur.append((ev.xdata, ev.ydata))
            elif ev.button == 3 and cur:
                i = min(range(len(cur)), key=lambda k: (cur[k][0] - ev.xdata) ** 2 + (cur[k][1] - ev.ydata) ** 2)
                cur.pop(i)
            redraw()

        def on_key(ev):
            if ev.key in ("n", " "):
                plt.close(fig)
            elif ev.key == "q":
                state["quit"] = True
                plt.close(fig)

        fig.canvas.mpl_connect("button_press_event", on_click)
        fig.canvas.mpl_connect("key_press_event", on_key)
        redraw()
        plt.show()
        save(a.out, pts)
        if state["quit"]:
            break
    print(f"saved {sum(len(v) for v in pts.values())} points to {a.out}")


if __name__ == "__main__":
    main()

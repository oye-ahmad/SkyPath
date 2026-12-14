"""Ablation and parameter-sensitivity experiments (proposal Table 7).

    python scripts/ablation.py --labels data/labels/water_labels_DRAFT.csv --tau 30

1. Preprocessing ablation for the water detector: CLAHE on/off x blur type
2. Sensitivity: sweep the darkness threshold and the texture threshold and plot the
   precision-recall trade-off (outputs/ablation/pr_curve_water.png)
3. Same preprocessing ablation for the building detector (GT = operator's points)
"""
import _path  # noqa: F401
import argparse
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from uavmission import config
from uavmission.benchmark import run_benchmark


def row(name, r):
    t = r.total
    return dict(setting=name, tp=t.tp, fp=t.fp, fn=t.fn, precision=round(t.precision, 3),
                recall=round(t.recall, 3), f1=round(t.f1, 3),
                mean_err_m=round(t.mean_error_m, 1), runtime_s=round(r.runtime_s, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--tau", type=float, default=30.0)
    a = ap.parse_args()
    out = config.OUTPUT_DIR / "ablation"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for cls, labels in (("water", a.labels), ("building", None)):
        for clahe in (True, False):
            for blur in ("gaussian", "median", "none"):
                name = f"{cls} | CLAHE={'on' if clahe else 'off'} | blur={blur}"
                r = run_benchmark(cls, labels, pre_params=dict(use_clahe=clahe, blur=blur),
                                  tau_m=a.tau)
                rows.append(row(name, r))
                print(rows[-1])

    # sensitivity sweeps (water)
    curves = {}
    for tex in (6, 9, 12, 15):
        pts = []
        for dv in (50, 60, 70, 80, 90, 100, 115):
            r = run_benchmark("water", a.labels,
                              det_params=dict(dark_v_max=dv, texture_max=tex), tau_m=a.tau)
            pts.append((r.total.recall, r.total.precision, dv))
            rows.append(row(f"water | dark_v_max={dv} | texture_max={tex}", r))
        curves[tex] = pts
    for area in (100, 200, 300, 500, 800):
        r = run_benchmark("water", a.labels, det_params=dict(min_area_px=area), tau_m=a.tau)
        rows.append(row(f"water | min_area_px={area}", r))
    for k in (3, 5, 9, 13):
        r = run_benchmark("water", a.labels, det_params=dict(morph_ksize=k), tau_m=a.tau)
        rows.append(row(f"water | morph_ksize={k}", r))

    with open(out / "ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    plt.figure(figsize=(5.5, 4.2))
    for tex, pts in curves.items():
        rec, prec, dv = zip(*pts)
        plt.plot(rec, prec, marker="o", label=f"texture_max = {tex}")
        for x, y, d in pts:
            plt.annotate(str(d), (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Water detector: precision-recall vs dark_v_max (tau={a.tau:g} m)")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "pr_curve_water.png", dpi=150)
    print(f"Wrote {out/'ablation.csv'} and {out/'pr_curve_water.png'}")


if __name__ == "__main__":
    main()

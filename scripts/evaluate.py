"""Evaluate one class on all 30 benchmark images.

    python scripts/evaluate.py --cls water --labels data/labels/water_labels_DRAFT.csv
    python scripts/evaluate.py --cls building          # GT = human operator's points
    python scripts/evaluate.py --cls roundabout --labels data/labels/my_labels.csv

Writes outputs/eval_<cls>/per_image.csv and an overlay per image
(green crosses = ground truth, coloured dots = detections, yellow = route).
"""
import _path  # noqa: F401
import argparse
import csv
from pathlib import Path
from uavmission import config
from uavmission.benchmark import run_benchmark


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True, choices=["water", "roundabout", "building"])
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--tau", type=float, default=config.MATCH_THRESHOLD_M)
    a = ap.parse_args()
    out = config.OUTPUT_DIR / f"eval_{a.cls}"
    r = run_benchmark(a.cls, a.labels, tau_m=a.tau, overlay_dir=out / "overlays")
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=r.per_image[0].keys())
        w.writeheader()
        w.writerows(r.per_image)
    t = r.total
    print(f"Class {a.cls}  (tau = {a.tau:g} m)")
    print(f"  TP {t.tp}  FP {t.fp}  FN {t.fn}")
    print(f"  Precision {t.precision:.3f}  Recall {t.recall:.3f}  F1 {t.f1:.3f}")
    print(f"  Mean localisation error of matches: {t.mean_error_m:.1f} m")
    print(f"  KNN error (UAV-VLA definition): mean {r.knn['mean']:.1f}  median "
          f"{r.knn['median']:.1f}  max {r.knn['max']:.1f} m")
    pk = r.path_km
    print(f"  Total path (closed, 30 imgs): detection order {pk['detection_order']:.2f} km, "
          f"NN {pk['nn']:.2f} km, NN+2-opt {pk['nn_2opt']:.2f} km "
          f"({100*(1-pk['nn_2opt']/max(pk['detection_order'],1e-9)):.1f}% shorter)")
    print(f"  Runtime for all images: {r.runtime_s:.2f} s")
    print(f"  Per-image results and overlays in {out}")


if __name__ == "__main__":
    main()

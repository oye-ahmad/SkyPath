"""Inter-annotator agreement: fraction of points that the two members both marked
(matched within tau metres), per class. Proposal section 5.4.

    python scripts/compare_annotators.py data/labels/a.csv data/labels/b.csv --tau 15
"""
import _path  # noqa: F401
import argparse
from pathlib import Path
from uavmission.dataset import load_benchmark, load_point_labels
from uavmission.evaluation import match_points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--tau", type=float, default=15.0)
    args = ap.parse_args()
    A, B = load_point_labels(args.a), load_point_labels(args.b)
    classes = sorted({c for d in (A, B) for v in d.values() for c in v})
    for cls in classes:
        tot = None
        for s in load_benchmark():
            pa = [s.bounds.pixel_to_gps(*p) for p in A.get(s.image_id, {}).get(cls, [])]
            pb = [s.bounds.pixel_to_gps(*p) for p in B.get(s.image_id, {}).get(cls, [])]
            m = match_points(pa, pb, args.tau)
            tot = m if tot is None else tot + m
        n = tot.tp + tot.fp + tot.fn
        print(f"{cls:11s} A={tot.tp + tot.fp:4d} B={tot.tp + tot.fn:4d} agreed={tot.tp:4d} "
              f"agreement={tot.tp / n if n else 0:.2f} (matched/union)  "
              f"mean offset={tot.mean_error_m:.1f} m")


if __name__ == "__main__":
    main()

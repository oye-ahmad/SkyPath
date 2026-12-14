"""Experiment: route optimiser on the HUMAN operator's building points (Table 6 row 3).

Uses the operator's Mission Planner plans released with UAV-VLA
(data/reference/human_coordinates.txt) as hand-labelled building centres, so the effect
of route ORDER is isolated from detection quality. Also re-computes the published
human (63.89 km) and UAV-VLA (77.74 km, KNN 34.22 m) numbers to validate the metrics.

    python scripts/route_on_reference.py
"""
import _path  # noqa: F401
import csv
from uavmission import config
from uavmission.dataset import load_reference_plans
from uavmission.evaluation import knn_error_uavvla, summary_stats
from uavmission.route import plan_route, path_length_m


def uavvla_length_m(points):
    """Length exactly as the UAV-VLA script computes it: flat-earth, open path."""
    import numpy as np
    from uavmission.evaluation import _to_local_m
    P = _to_local_m(points)
    return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))) if len(P) > 1 else 0.0


def main():
    human = load_reference_plans(config.REFERENCE_DIR / "human_coordinates.txt")
    vlm = load_reference_plans(config.REFERENCE_DIR / "uavvla_vlm_coordinates.txt")
    rows, knn = [], []
    tot = dict(h_open_flat=0, v_open_flat=0, h_open=0, h_closed=0, v_closed=0,
               ours_open=0, ours_closed=0, ours_v_closed=0,
               ours_open_flat=0, v_open=0)
    for iid in sorted(human):
        H, V = human[iid], vlm.get(iid)
        hp = [H["home"]] + H["points"]
        tot["h_open_flat"] += uavvla_length_m(hp)
        tot["h_open"] += path_length_m(hp)
        tot["h_closed"] += path_length_m(hp, closed=True)
        r_open = plan_route(H["home"], H["points"], closed=False)
        r_closed = plan_route(H["home"], H["points"], closed=True)
        tot["ours_open"] += r_open.length_m
        tot["ours_open_flat"] += uavvla_length_m([H["home"]] + [H["points"][i] for i in r_open.order])
        tot["ours_closed"] += r_closed.length_m
        row = dict(image=iid, n_buildings=len(H["points"]),
                   human_open_km=path_length_m(hp) / 1000,
                   human_closed_km=path_length_m(hp, closed=True) / 1000,
                   ours_open_km=r_open.length_m / 1000,
                   ours_closed_km=r_closed.length_m / 1000)
        if V:
            vp = [V["home"]] + V["points"]
            tot["v_open_flat"] += uavvla_length_m(vp)
            tot["v_closed"] += path_length_m(vp, closed=True)
            tot["v_open"] += path_length_m(vp)
            tot["ours_v_closed"] += plan_route(V["home"], V["points"], closed=True).length_m
            k = knn_error_uavvla(hp, vp)
            knn.append(k)
            row.update(uavvla_open_km=uavvla_length_m(vp) / 1000, uavvla_knn_m=k)
        rows.append(row)

    out = config.OUTPUT_DIR / "reference_route_comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["uavvla_open_km", "uavvla_knn_m"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    s = summary_stats(knn)
    km = {k: v / 1000 for k, v in tot.items()}
    print("=== Validation against the paper (their flat-earth formula, open path) ===")
    print(f"Human operator total     : {km['h_open_flat']:.2f} km   (paper: 63.89 km)")
    print(f"UAV-VLA total            : {km['v_open_flat']:.2f} km   (paper: 77.74 km)")
    print(f"UAV-VLA KNN error        : mean {s['mean']:.2f} / median {s['median']:.2f} / "
          f"max {s['max']:.2f} m   (paper: 34.22 / 26.05 / 112.49)")
    print(f"Ours (NN+2-opt on human points), same formula: {km['ours_open_flat']:.2f} km "
          f"({100*(1-km['ours_open_flat']/km['h_open_flat']):.1f}% shorter than the human)")
    print("NOTE: the paper's formula multiplies the absolute longitude (~-85 deg) by cos(lat)"
          " per point, which inflates north-south legs; haversine numbers below are the true lengths.")
    print("\n=== Route optimiser on the human building points (haversine) ===")
    print(f"UAV-VLA open path (haversine): {km['v_open']:.2f} km")
    print(f"Open path  (paper protocol, no return): human order {km['h_open']:.2f} km -> "
          f"NN+2-opt {km['ours_open']:.2f} km  ({100*(1-km['ours_open']/km['h_open']):.1f}% shorter)")
    print(f"Closed tour (with return-to-home)     : human order {km['h_closed']:.2f} km -> "
          f"NN+2-opt {km['ours_closed']:.2f} km  ({100*(1-km['ours_closed']/km['h_closed']):.1f}% shorter)")
    print(f"UAV-VLA points re-ordered (closed)    : {km['v_closed']:.2f} km -> "
          f"{km['ours_v_closed']:.2f} km")
    print(f"\nPer-image table written to {out}")


if __name__ == "__main__":
    main()

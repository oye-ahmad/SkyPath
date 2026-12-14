"""Generate a mission for every benchmark image with one command and time it
(compare with 5 min 24 s for UAV-VLA and 35 min for the human operator).

    python scripts/run_all_missions.py --command "Fly over all lakes and ponds at 100 m and return home"
"""
import _path  # noqa: F401
import argparse
import time
from uavmission import config
from uavmission.dataset import load_benchmark
from uavmission.pipeline import plan_mission


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--command", required=True)
    ap.add_argument("--out", default=str(config.OUTPUT_DIR / "all_missions"))
    a = ap.parse_args()
    t0 = time.perf_counter()
    tot_len = tot_base = 0.0
    n_wp = 0
    stage = dict(parse=0.0, detect=0.0, route=0.0)
    for s in load_benchmark():
        p = plan_mission(s.load(), s.bounds, a.command, a.out, f"img{s.image_id}")
        tot_len += p.route.length_m
        tot_base += p.route.baseline_length_m
        n_wp += len(p.targets_gps)
        for k in stage:
            stage[k] += p.timings_s[k]
        print(f"image {s.image_id:2d}: {len(p.targets_gps):3d} waypoints, "
              f"{p.route.length_m / 1000:5.2f} km  {s.note}")
    dt = time.perf_counter() - t0
    print(f"\n30 missions, {n_wp} waypoints, total route {tot_len / 1000:.2f} km "
          f"(detection order {tot_base / 1000:.2f} km)")
    print(f"Planning time incl. file I/O: {dt:.1f} s  | per stage: "
          + ", ".join(f"{k} {v:.2f} s" for k, v in stage.items()))
    print(f"Files in {a.out}")


if __name__ == "__main__":
    main()

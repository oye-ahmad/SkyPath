"""Plan one mission from a benchmark image and a text command.

    python scripts/run_mission.py --image 3 --command "Visit all lakes at 80 m and come back"
    python scripts/run_mission.py --image-file my.jpg --corners 42.88,-85.41,42.87,-85.40 \
        --command "fly over every pond"

Outputs (in outputs/missions/): <name>.waypoints (load in Mission Planner / MAVProxy /
SITL) and <name>_overlay.png (detections + route).
"""
import _path  # noqa: F401
import argparse
import cv2
from uavmission import config
from uavmission.dataset import get_sample
from uavmission.geo import GeoBounds
from uavmission.pipeline import plan_mission


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=int, help="benchmark image id (1-30)")
    ap.add_argument("--image-file", help="any north-up image instead of a benchmark image")
    ap.add_argument("--corners", help="nw_lat,nw_lon,se_lat,se_lon for --image-file")
    ap.add_argument("--command", required=True)
    ap.add_argument("--out", default=str(config.OUTPUT_DIR / "missions"))
    a = ap.parse_args()

    if a.image:
        s = get_sample(a.image)
        img, bounds, name = s.load(), s.bounds, f"img{a.image}"
    else:
        img = cv2.imread(a.image_file)
        nw_lat, nw_lon, se_lat, se_lon = map(float, a.corners.split(","))
        bounds = GeoBounds(nw_lat, nw_lon, se_lat, se_lon, img.shape[1], img.shape[0])
        name = "custom"
    plan = plan_mission(img, bounds, a.command, a.out, name)
    r = plan.request
    print(f"Command      : {r.raw}")
    print(f"Parsed       : classes={r.classes} alt={r.altitude_m:g} m return={r.return_home} "
          f"loiter={r.loiter_s:g} s order={r.order}")
    print(f"Detections   : {len(plan.detections)}")
    for k, (lat, lon) in enumerate(plan.targets_gps, 1):
        print(f"  WP{k:<3} {lat:.7f}, {lon:.7f}")
    rt = plan.route
    print(f"Route        : detection order {rt.baseline_length_m:.0f} m | NN {rt.nn_length_m:.0f} m "
          f"| NN+2-opt {rt.length_m:.0f} m ({rt.improvement_pct:.1f}% shorter)")
    print(f"Time         : {plan.timings_s['total']*1000:.1f} ms")
    print(f"Waypoints    : {plan.waypoint_file}")
    print(f"Overlay      : {plan.overlay_file}")


if __name__ == "__main__":
    main()

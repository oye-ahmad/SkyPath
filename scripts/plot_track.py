"""Draw the SITL flight track (from fly_sitl.py) over the satellite image.

    python scripts/plot_track.py --image 3 outputs/missions/img3.track.csv
"""
import _path  # noqa: F401
import argparse
import csv
import cv2
import numpy as np
from uavmission.dataset import get_sample
from uavmission.mission import read_waypoints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("track")
    ap.add_argument("--image", type=int, required=True)
    ap.add_argument("--waypoints", help="planned .waypoints file (default: same stem)")
    a = ap.parse_args()
    s = get_sample(a.image)
    img = s.load()
    with open(a.track) as f:
        pts = [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(f)]
    px = np.array([s.bounds.gps_to_pixel(la, lo) for la, lo in pts], np.int32)
    cv2.polylines(img, [px], False, (0, 0, 255), 2)
    wp_file = a.waypoints or a.track.replace(".track.csv", ".waypoints")
    for r in read_waypoints(wp_file):
        if r["cmd"] in (16, 19) and r["seq"] > 0:
            x, y = s.bounds.gps_to_pixel(r["lat"], r["lon"])
            cv2.circle(img, (int(x), int(y)), 7, (0, 255, 255), 2)
    out = a.track.replace(".csv", ".png")
    cv2.imwrite(out, img)
    print("wrote", out)


if __name__ == "__main__":
    main()

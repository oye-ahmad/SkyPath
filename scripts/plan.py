"""MAIN ENTRY POINT: image + natural-language command -> waypoints file (+ report).

    # a benchmark image (corner GPS read from parsed_coordinates.csv)
    python scripts/plan.py --image 14 --command "fly over the buildings at 80 m"

    # any image file; corners given explicitly (north-west lat,lon then south-east lat,lon)
    python scripts/plan.py --image-file my.jpg --corners 42.88,-85.41,42.87,-85.40 \
        --command "survey the trees"

    # a GeoTIFF: georeferencing (affine transform + CRS) is read from the file itself
    python scripts/plan.py --image-file scene.tif --command "fly over the buildings"

    # an image path whose file name is in parsed_coordinates.csv (e.g. .../images/3.jpg)
    python scripts/plan.py --image-file ../benchmark-UAV-VLPA-nano-30/images/3.jpg \
        --command "visit all lakes and come back"

    --vlm verify  : Gemini checks every dot and removes wrong ones   (needs GEMINI_API_KEY)
    --vlm fuse    : verify + add objects that Gemini points at and IPA missed

Outputs go to outputs/runs/<name>/ : 1_detections.png (dots), 2_route.png (path),
<name>.waypoints, report.md / report.json, sitl_command.txt, ipa_contact_sheet.png and
stages/ (every intermediate image of the IPA chain and of the detector).
"""
import _path  # noqa: F401
import argparse
import re
from pathlib import Path
import cv2
from uavmission import config
from uavmission.dataset import get_sample, load_corners
from uavmission.geo import GeoBounds
from uavmission.geotiff import DEFAULT_GSD_M, is_geotiff, read_geotiff
from uavmission.mission_pipeline import run


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=int, help="benchmark image id (1-30)")
    ap.add_argument("--image-file", help="path to a GeoTIFF or any north-up image")
    ap.add_argument("--corners", help="nw_lat,nw_lon,se_lat,se_lon (for a plain image; "
                    "overrides a GeoTIFF's own georeferencing)")
    ap.add_argument("--gsd", type=float, default=DEFAULT_GSD_M,
                    help="GeoTIFF only: resample to this many metres per pixel (the detector "
                         "is tuned for ~1.5 m/px); 0 keeps the native resolution")
    ap.add_argument("--command", "-c", help="e.g. 'fly over the buildings'")
    ap.add_argument("--vlm", choices=["off", "verify", "fuse"], default="off")
    ap.add_argument("--no-ortools", action="store_true")
    ap.add_argument("--out", default=None, help="output folder (default outputs/runs/<name>)")
    a = ap.parse_args()
    if not a.command:
        a.command = input("Command (e.g. 'fly over the buildings'): ").strip()

    if a.image:
        s = get_sample(a.image)
        img, bounds, name = s.load(), s.bounds, f"img{a.image}"
    elif a.image_file and not a.corners and is_geotiff(a.image_file):
        img, bounds = read_geotiff(a.image_file, target_gsd_m=a.gsd or None)
        name = Path(a.image_file).stem
        print(f"GeoTIFF    : {bounds.describe()}")
        if bounds.info["native_size_px"] != bounds.info["working_size_px"]:
            print(f"             resampled from {bounds.info['native_size_px']} px at "
                  f"{bounds.info['native_gsd_m']} m/px")
    elif a.image_file:
        img = cv2.imread(a.image_file)
        if img is None:
            raise SystemExit(f"cannot read {a.image_file}")
        h, w = img.shape[:2]
        if a.corners:
            nw_lat, nw_lon, se_lat, se_lon = map(float, a.corners.split(","))
        else:
            stem = Path(a.image_file).stem
            corners = load_corners()
            if not stem.isdigit() or int(stem) not in corners:
                raise SystemExit("give --corners nw_lat,nw_lon,se_lat,se_lon for this image")
            nw_lat, nw_lon, se_lat, se_lon, _ = corners[int(stem)]
        bounds = GeoBounds(nw_lat, nw_lon, se_lat, se_lon, w, h)
        name = Path(a.image_file).stem
    else:
        raise SystemExit("give --image N or --image-file PATH")

    out = Path(a.out) if a.out else config.OUTPUT_DIR / "runs" / f"{name}__{slug(a.command)}"
    r = run(img, bounds, a.command, out, name, vlm=a.vlm, use_ortools=not a.no_ortools)

    m = r["metrics"]["optimised"]
    if m["n_waypoints"] == 0:
        print("\nWARNING: no target of that class was found in this image, so the mission is "
              "only take-off + return. Look at 1_detections.png and stages/, try another image, "
              "or add --vlm fuse (needs GEMINI_API_KEY).")
    print(f"\nCommand    : {r['command']}   (parsed by {r['parser']})")
    print(f"Targets    : " + ", ".join(f"{c}={d['count']} ({d['kind']})"
                                       for c, d in r["detections"].items()))
    for c, d in r["planning"]["per_class"].items():
        print(f"Plan {c:<6}: {d}")
    print(f"Route      : {m['distance_m'] / 1000:.2f} km, est. {m['flight_time_s'] / 60:.1f} min, "
          f"{m['n_waypoints']} waypoints, {m['n_turns']} turns, coverage {m['coverage_pct']} %")
    print(f"vs. unoptimised: {r['metrics']['distance_saving_pct']} % shorter, "
          f"{r['metrics']['time_saving_pct']} % faster")
    print(f"Waypoints  : {r['files']['waypoints']}")
    print(f"Pictures   : {r['files']['detections']}\n             {r['files']['route']}")
    print(f"Report     : {out / 'report.md'}")
    print(f"\nStart SITL : {r['files']['sitl_command']}")
    print(f"Then fly   : python scripts/fly_sitl.py {r['files']['waypoints']}")


if __name__ == "__main__":
    main()

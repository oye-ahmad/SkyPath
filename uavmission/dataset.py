"""Loading the UAV-VLPA-nano-30 benchmark: images, corner coordinates, reference plans."""
from __future__ import annotations
import csv
import re
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from . import config
from .geo import GeoBounds

# Image 18 in parsed_coordinates.csv lists the same latitude for NW and SE (a metadata
# error). The original metadata file in the UAV-VLA repository
# (archive/img_lat_long_data.txt) gives the correct south-east latitude:
IMAGE18_SE_LAT_FIX = 43.18763333333333
# Fallback if you do not want to use that file: estimate from a square footprint,
# i.e. keep the same metres-per-pixel north-south as east-west.


@dataclass
class Sample:
    image_id: int
    path: Path
    bounds: GeoBounds
    note: str = ""

    def load(self) -> np.ndarray:
        img = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.path)
        return img


def _square_footprint_se_lat(nw_lat, nw_lon, se_lon, w, h):
    """Estimate the SE latitude assuming square pixels on the ground."""
    import math
    deg_lon_m = 111_320.0 * math.cos(math.radians(nw_lat))
    width_m = abs(se_lon - nw_lon) * deg_lon_m
    height_m = width_m * h / w
    return nw_lat - height_m / 110_574.0


def load_corners(csv_path: Path = config.CORNERS_CSV, fix18: str = "repo") -> dict[int, tuple]:
    """Read parsed_coordinates.csv -> {image_id: (nw_lat, nw_lon, se_lat, se_lon, note)}.

    fix18: "repo"   - use the SE latitude from the original UAV-VLA metadata (default)
           "square" - estimate it from a square footprint
           "drop"   - exclude image 18
    """
    out = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row = {k.strip(): v.strip() for k, v in row.items()}
            iid = int(Path(row["Image"]).stem)
            nw_lat, nw_lon = float(row["NW Corner Lat"]), float(row["NW Corner Long"])
            se_lat, se_lon = float(row["SE Corner Lat"]), float(row["SE Corner Long"])
            note = ""
            if abs(nw_lat - se_lat) < 1e-9:          # broken entry (image 18)
                if fix18 == "drop":
                    continue
                if fix18 == "repo" and iid == 18:
                    se_lat = IMAGE18_SE_LAT_FIX
                    note = "SE lat taken from UAV-VLA img_lat_long_data.txt"
                else:
                    se_lat = _square_footprint_se_lat(nw_lat, nw_lon, se_lon, 512, 512)
                    note = "SE lat estimated from square footprint"
            out[iid] = (nw_lat, nw_lon, se_lat, se_lon, note)
    return out


def load_benchmark(fix18: str = "repo") -> list[Sample]:
    samples = []
    for iid, (a, b, c, d, note) in sorted(load_corners(fix18=fix18).items()):
        path = config.IMAGES_DIR / f"{iid}.jpg"
        h, w = cv2.imread(str(path)).shape[:2]
        samples.append(Sample(iid, path, GeoBounds(a, b, c, d, w, h), note))
    return samples


def get_sample(image_id: int, fix18: str = "repo") -> Sample:
    for s in load_benchmark(fix18):
        if s.image_id == image_id:
            return s
    raise KeyError(image_id)


# ------------------------------------------------------------------ reference plans
def load_reference_plans(path: Path) -> dict[int, dict]:
    """Parse the UAV-VLA text format ("Image N: / Home Position: / Building k: Latitude ...")
    used by human_coordinates.txt (operator) and uavvla_vlm_coordinates.txt (UAV-VLA).
    Returns {image_id: {"home": (lat, lon), "points": [(lat, lon), ...]}} in file order."""
    plans: dict[int, dict] = {}
    cur, pending_lat, is_home = None, None, False
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        m = re.match(r"Image\s+(\d+)", line)
        if m:
            cur = int(m.group(1)); plans[cur] = {"home": None, "points": []}; continue
        if line.startswith("Home"):
            is_home = True; continue
        if line.startswith("Building"):
            is_home = False; continue
        m = re.match(r"(Latitude|Longitude)\s*[:=]\s*(-?[\d.]+)", line)
        if m and cur is not None:
            if m.group(1) == "Latitude":
                pending_lat = float(m.group(2))
            else:
                pt = (pending_lat, float(m.group(2)))
                if is_home:
                    plans[cur]["home"] = pt
                else:
                    plans[cur]["points"].append(pt)
    return plans


def load_point_labels(csv_path: Path) -> dict[int, dict[str, list[tuple[float, float]]]]:
    """Read a label CSV with columns image,class,x,y (pixel coordinates)."""
    labels: dict[int, dict[str, list]] = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("image") or row["image"].startswith("#"):
                continue
            labels.setdefault(int(row["image"]), {}).setdefault(row["class"], []).append(
                (float(row["x"]), float(row["y"])))
    return labels

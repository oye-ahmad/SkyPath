"""Central configuration. Every tunable number lives here so ablations can change it."""
from pathlib import Path

# ---------------------------------------------------------------- paths
REPO_ROOT = Path(__file__).resolve().parents[1]
# The benchmark folder sits inside this folder (zip layout) or next to it
# ("IPA Project/benchmark-UAV-VLPA-nano-30").
# Override with the environment variable UAV_BENCHMARK_DIR if you keep it elsewhere.
import os
_BENCH = "benchmark-UAV-VLPA-nano-30"
BENCHMARK_DIR = Path(os.environ.get(
    "UAV_BENCHMARK_DIR",
    REPO_ROOT / _BENCH if (REPO_ROOT / _BENCH).is_dir() else REPO_ROOT.parent / _BENCH))
IMAGES_DIR = BENCHMARK_DIR / "images"
CORNERS_CSV = BENCHMARK_DIR / "parsed_coordinates.csv"
DATA_DIR = REPO_ROOT / "data"
LABELS_DIR = DATA_DIR / "labels"
REFERENCE_DIR = DATA_DIR / "reference"
OUTPUT_DIR = REPO_ROOT / "outputs"

# ---------------------------------------------------------------- mission defaults
DEFAULT_ALTITUDE_M = 100.0          # the reference paper flies at 100 m
HOME_FRACTION = 0.10                # home = 10 % of width and height from the NW corner
EARTH_RADIUS_M = 6_371_000.0

# ---------------------------------------------------------------- preprocessing
PRE = dict(
    use_clahe=True, clahe_clip=2.0, clahe_tile=8,
    blur="gaussian",                # "gaussian" | "median" | "none"
    blur_ksize=5,
)

# ---------------------------------------------------------------- water detector
WATER = dict(
    dark_v_max=80,          # HSV value below which a smooth pixel counts as water
    blue_margin=8,          # B must exceed R by this much for the "blue water" cue
    blue_v_max=160,         # ...and be darker than this (rejects white/blue roofs)
    texture_win=11,         # window for the local standard deviation (texture) map
    texture_max=9.0,        # water is smooth: local std of grey level below this
    morph_ksize=9,          # elliptical kernel for opening/closing (9 merges lake fragments)
    min_area_px=300,        # ~680 m2 at 1.5 m/px; removes shadows, cars and small dark roofs
    max_extent=0.97,        # area / bounding-box area: perfect rectangles are roofs
    use_otsu=False,         # if True, replace dark_v_max by Otsu's threshold on V
)

# ---------------------------------------------------------------- roundabout detector
ROUNDABOUT = dict(
    dp=1.2, min_dist_px=40,
    hough_param1=120,       # upper Canny threshold used inside HoughCircles
    hough_param2=22,        # accumulator threshold: lower = more candidate circles
    min_radius_px=8,        # ~12 m radius at 1.5 m/px
    max_radius_px=30,       # ~45 m radius
    ring_width_px=3,
    road_s_max=40, road_v_min=150, road_v_max=235,   # asphalt/concrete: grey and light
    ring_min_road_frac=0.60,   # fraction of ring pixels that must look like road
    ring_texture_max=10.0,     # local std (5x5) below which a ring pixel is "smooth"
    ring_min_smooth_frac=0.60,
    island_min_contrast=20.0,  # |mean V(ring) - mean V(island)|
)

# ---------------------------------------------------------------- building detector (stretch goal)
BUILDING = dict(
    bright_v_min=175,       # roofs in this benchmark are mostly bright and grey/white
    sat_max=45,
    canny_low=60, canny_high=160,
    min_area_px=60, max_area_px=40000,
    min_rectangularity=0.65,  # contour area / min-area-rect area
    max_aspect=6.0,
    morph_ksize=3,
)

# ---------------------------------------------------------------- evaluation
MATCH_THRESHOLD_M = 15.0   # tau in the proposal: a detection within 15 m is a TP

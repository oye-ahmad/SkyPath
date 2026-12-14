"""Regenerate the figures used in the implementation guide (outputs/figures/)."""
import _path  # noqa: F401
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from uavmission import config
from uavmission.dataset import get_sample, load_reference_plans, load_point_labels
from uavmission.detectors import detect_water, detect_buildings, detect_roundabouts
from uavmission.detectors.water import water_mask
from uavmission.preprocess import apply_clahe
from uavmission.route import plan_route, path_length_m
from uavmission.visualize import draw_overlay

OUT = config.OUTPUT_DIR / "figures"
OUT.mkdir(parents=True, exist_ok=True)
LABELS = config.LABELS_DIR / "water_labels_DRAFT.csv"


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def pipeline_diagram():
    steps = ["Text command\n+ satellite image\n+ corner GPS", "Keyword\nparser", "Preprocessing\n(CLAHE, blur)",
             "Class detector\n(water / roundabout\n/ building)", "Centroids\n(moments)",
             "Pixel to GPS\n(linear)", "Route: NN + 2-opt\n(haversine)", "Waypoint file\n(QGC WPL 110)",
             "ArduPilot SITL\n(MAVProxy)"]
    fig, ax = plt.subplots(figsize=(12, 2.3))
    ax.set_xlim(0, len(steps) * 1.35)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, s in enumerate(steps):
        x = i * 1.35 + 0.05
        ax.add_patch(FancyBboxPatch((x, 0.15), 1.1, 0.7, boxstyle="round,pad=0.02",
                                    fc="#dbe9f6" if i not in (0, 8) else "#f6e7d2", ec="#2b4c6f"))
        ax.text(x + 0.55, 0.5, s, ha="center", va="center", fontsize=7.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 1.33, 0.5), xytext=(x + 1.12, 0.5),
                        arrowprops=dict(arrowstyle="->", color="#2b4c6f"))
    plt.tight_layout()
    plt.savefig(OUT / "pipeline.png", dpi=200)
    plt.close()


def preprocessing_figure(iid=12):
    s = get_sample(iid)
    img = s.load()
    cl = apply_clahe(img)
    m = water_mask(img)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6))
    for a, im, t in zip(axs, [rgb(img), rgb(cl), m], ["Original", "CLAHE on L channel",
                                                      "Water mask (after morphology)"]):
        a.imshow(im, cmap="gray")
        a.set_title(t, fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "preprocessing.png", dpi=150)
    plt.close()


def water_montage(ids, name):
    labels = load_point_labels(LABELS)
    tiles = []
    for iid in ids:
        s = get_sample(iid)
        img = s.load()
        dets = detect_water(img)
        gt = labels.get(iid, {}).get("water", [])
        tiles.append(rgb(draw_overlay(img, dets, gt_px=gt, title=f"Image {iid}")))
    fig, axs = plt.subplots(1, len(tiles), figsize=(3.2 * len(tiles), 3.4))
    for a, t in zip(axs, tiles):
        a.imshow(t)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()


def building_figure(ids=(2, 6)):
    human = load_reference_plans(config.REFERENCE_DIR / "human_coordinates.txt")
    fig, axs = plt.subplots(1, len(ids), figsize=(4 * len(ids), 4.2))
    for a, iid in zip(axs, ids):
        s = get_sample(iid)
        img = s.load()
        gt = [s.bounds.gps_to_pixel(*p) for p in human[iid]["points"]]
        a.imshow(rgb(draw_overlay(img, detect_buildings(img), gt_px=gt, title=f"Image {iid}")))
        a.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "buildings.png", dpi=150)
    plt.close()


def route_figure(iid=29):
    human = load_reference_plans(config.REFERENCE_DIR / "human_coordinates.txt")[iid]
    s = get_sample(iid)
    img = s.load()
    home_px = s.bounds.gps_to_pixel(*human["home"])
    pts = human["points"]
    r = plan_route(human["home"], pts, closed=True)
    hum_len = path_length_m([human["home"]] + pts, closed=True)
    a_img = draw_overlay(img, route_px=[s.bounds.gps_to_pixel(*p) for p in pts], home_px=home_px,
                         title=f"Operator order: {hum_len / 1000:.2f} km")
    b_img = draw_overlay(img, route_px=[s.bounds.gps_to_pixel(*pts[i]) for i in r.order],
                         home_px=home_px, title=f"NN + 2-opt: {r.length_m / 1000:.2f} km")
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.6))
    for a, t in zip(axs, [a_img, b_img]):
        a.imshow(rgb(t))
        a.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "route_comparison.png", dpi=150)
    plt.close()


def roundabout_figure():
    import sys
    sys.path.insert(0, str(config.REPO_ROOT / "tests"))
    from synthetic import roundabout_scene
    img = roundabout_scene()
    dets, cands = detect_roundabouts(img, return_candidates=True)
    ov = draw_overlay(img, dets, title=f"{len(dets)} roundabouts")
    for d in dets:
        x, y, w, h = d.bbox
        cv2.circle(ov, (int(d.x), int(d.y)), w // 2, (0, 0, 255), 2)
    cv2.imwrite(str(OUT / "roundabout_synthetic.png"), ov)


if __name__ == "__main__":
    pipeline_diagram()
    preprocessing_figure()
    water_montage([3, 12, 17, 25], "water_success.png")
    water_montage([10, 11, 20, 22], "water_failures.png")
    building_figure()
    route_figure()
    roundabout_figure()
    print("figures in", OUT)

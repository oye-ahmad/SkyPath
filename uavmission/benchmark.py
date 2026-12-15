"""Run one detector class over the whole benchmark and score it.

Ground truth:
  water / roundabout -> a label CSV (image,class,x,y in pixels), e.g. made with annotate.py
  building           -> the human operator's waypoints released with UAV-VLA
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from pathlib import Path
import cv2
from . import config
from .dataset import load_benchmark, load_point_labels, load_reference_plans
from .detectors import DETECTORS
from .evaluation import MatchResult, match_points, knn_error_uavvla, summary_stats
from .route import plan_route
from .visualize import draw_overlay


@dataclass
class BenchmarkResult:
    cls: str
    per_image: list = field(default_factory=list)
    total: MatchResult = field(default_factory=lambda: MatchResult(0, 0, 0, []))
    knn: dict = field(default_factory=dict)
    path_km: dict = field(default_factory=dict)
    runtime_s: float = 0.0


def load_ground_truth(cls: str, labels_csv: Path | None, samples):
    """Return {image_id: [(lat, lon), ...]}."""
    gt = {}
    if cls == "building":
        plans = load_reference_plans(config.REFERENCE_DIR / "human_coordinates.txt")
        return {iid: p["points"] for iid, p in plans.items()}
    labels = load_point_labels(labels_csv) if labels_csv else {}
    for s in samples:
        pts = labels.get(s.image_id, {}).get(cls, [])
        gt[s.image_id] = [s.bounds.pixel_to_gps(x, y) for x, y in pts]
    return gt


def run_benchmark(cls: str, labels_csv: Path | None = None, det_params=None, pre_params=None,
                  tau_m: float = config.MATCH_THRESHOLD_M, overlay_dir: Path | None = None,
                  image_ids=None, detector=None) -> BenchmarkResult:
    """detector(img_bgr, det_params, pre_params) -> detections; default DETECTORS[cls]."""
    detector = detector or DETECTORS[cls]
    samples = [s for s in load_benchmark() if image_ids is None or s.image_id in image_ids]
    gt = load_ground_truth(cls, labels_csv, samples)
    if cls == "building":           # image 31 has no human labels: do not count it
        samples = [s for s in samples if s.image_id in gt]
    res = BenchmarkResult(cls)
    knn_vals = []
    km = dict(detection_order=0.0, nn=0.0, nn_2opt=0.0)
    t_all = time.perf_counter()
    for s in samples:
        img = s.load()
        t0 = time.perf_counter()
        dets = detector(img, det_params, pre_params)
        dt = time.perf_counter() - t0
        pred = [s.bounds.pixel_to_gps(d.x, d.y) for d in dets]
        g = gt.get(s.image_id, [])
        m = match_points(pred, g, tau_m)
        res.total = res.total + m
        home = s.bounds.home()
        route = plan_route(home, pred, closed=True)
        km["detection_order"] += route.baseline_length_m / 1000
        km["nn"] += route.nn_length_m / 1000
        km["nn_2opt"] += route.length_m / 1000
        k = knn_error_uavvla([home] + g, [home] + pred) if (g and pred) else float("nan")
        knn_vals.append(k)
        res.per_image.append(dict(image=s.image_id, n_pred=len(pred), n_gt=len(g), tp=m.tp,
                                  fp=m.fp, fn=m.fn, mean_err_m=m.mean_error_m, knn_m=k,
                                  route_km=route.length_m / 1000, detect_ms=dt * 1000))
        if overlay_dir is not None:
            overlay_dir.mkdir(parents=True, exist_ok=True)
            route_px = [s.bounds.gps_to_pixel(*pred[i]) for i in route.order]
            gt_px = [s.bounds.gps_to_pixel(*p) for p in g]
            ov = draw_overlay(img, dets, route_px, s.bounds.gps_to_pixel(*home), gt_px,
                              title=f"#{s.image_id} {cls}: TP{m.tp} FP{m.fp} FN{m.fn}")
            cv2.imwrite(str(overlay_dir / f"{s.image_id}.png"), ov)
    res.runtime_s = time.perf_counter() - t_all
    res.knn = summary_stats(knn_vals)
    res.path_km = km
    return res

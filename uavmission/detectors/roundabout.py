"""Roundabout detector (core class).

A roundabout seen from above is a ring of asphalt (grey, low saturation, smooth) around
a central island that looks different from the ring (usually grass). Steps:
  1. preprocess; grey image (HoughCircles runs Canny internally with param1 as the
     upper threshold)
  2. Hough circle transform (HOUGH_GRADIENT) restricted to a plausible radius range
     (8-30 px = 12-45 m at 1.5 m/px); minDist suppresses duplicate centres
  3. verification of every candidate circle (this is what removes the many false
     circles that Hough finds in tree crowns and field texture):
       a. ring pixels look like road: low saturation, medium brightness
       b. ring is smooth: low local standard deviation (forest is rough)
       c. the central island contrasts with the ring
"""
from __future__ import annotations
import cv2
import numpy as np
from ..config import ROUNDABOUT
from ..preprocess import preprocess, local_std
from .common import Detection


def _ring_and_disc(shape, cx, cy, r, w):
    h, wid = shape[:2]
    yy, xx = np.ogrid[:h, :wid]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ring = (d >= r - w / 2) & (d <= r + w / 2)
    island = d <= max(r - w, 2)
    return ring, island


def _road_fraction(hsv, ring, p):
    s, v = hsv[:, :, 1][ring], hsv[:, :, 2][ring]
    return float(((s <= p["road_s_max"]) & (v >= p["road_v_min"]) & (v <= p["road_v_max"])).mean())


def verify_circle(hsv, texture, cx, cy, r, p) -> dict:
    """Hough often locks onto the inner or outer EDGE of the asphalt ring, so first search
    radii r-6 .. r+6 for the one whose thin ring is most road-like, then test it."""
    radii = np.arange(max(r - 6, 4), r + 7, 1.0)
    fracs = np.array([_road_fraction(hsv, _ring_and_disc(hsv.shape, cx, cy, rr, 3)[0], p)
                      for rr in radii])
    # the asphalt band is several px wide: take the middle of the best-scoring radii
    r = float(np.median(radii[fracs >= fracs.max() - 0.02]))
    ring, island = _ring_and_disc(hsv.shape, cx, cy, r, p["ring_width_px"])
    if ring.sum() == 0 or island.sum() == 0:
        return dict(r=r, road=0.0, smooth=0.0, contrast=0.0, ok=False)
    v = hsv[:, :, 2][ring]
    road = _road_fraction(hsv, ring, p)
    smooth = float((texture[ring] < p["ring_texture_max"]).mean())
    contrast = float(abs(v.astype(float).mean() - hsv[:, :, 2][island].astype(float).mean()))
    ok = (road >= p["ring_min_road_frac"] and smooth >= p["ring_min_smooth_frac"]
          and contrast >= p["island_min_contrast"])
    return dict(r=float(r), road=road, smooth=smooth, contrast=contrast, ok=ok)


def detect_roundabouts(img_bgr: np.ndarray, params: dict | None = None,
                       pre_params: dict | None = None, return_candidates: bool = False):
    p = {**ROUNDABOUT, **(params or {})}
    pre = preprocess(img_bgr, pre_params)
    gray = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(pre, cv2.COLOR_BGR2HSV)
    texture = local_std(gray, 5)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=p["dp"], minDist=p["min_dist_px"],
                               param1=p["hough_param1"], param2=p["hough_param2"],
                               minRadius=p["min_radius_px"], maxRadius=p["max_radius_px"])
    dets, cands = [], []
    if circles is not None:
        for cx, cy, r in circles[0]:
            v = verify_circle(hsv, texture, cx, cy, r, p)
            cands.append((float(cx), float(cy), float(r), v))
            if v["ok"]:
                dets.append(Detection("roundabout", float(cx), float(cy), float(np.pi * r * r),
                                      v["road"], (int(cx - r), int(cy - r), int(2 * r), int(2 * r))))
    return (dets, cands) if return_candidates else dets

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
  4. ISLAND pass for sharp imagery (<= 0.6 m/px, e.g. 0.1 m/px Google Earth screenshots):
     the kerb of the central island is a near-perfect circle, which the more accurate
     HOUGH_GRADIENT_ALT transform finds (param2 = how perfect the circle must be). The
     candidate is kept if the annulus just outside it looks like a road (grey, smooth,
     brightness judged relative to the image, not with fixed thresholds) and the island
     differs from that road in CIELAB colour.
  Radii are given in metres and converted with the image's ground resolution gsd_m.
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


ISLAND = dict(max_gsd_m=0.6,  # only on sharp imagery: at NAIP 1.5 m/px the island is a few px
              min_radius_m=4.0, max_radius_m=40.0, ring_inner_m=1.0, ring_outer_m=7.0,
              perfectness=0.65, road_s_max=45, road_frac_min=0.85, smooth_frac_min=0.75,
              min_colour_diff=8.0)


def _scaled(p: dict, gsd_m: float) -> dict:
    """The NAIP-tuned pixel sizes are for 1.5 m/px; convert them for another resolution."""
    f = 1.5 / gsd_m
    if abs(f - 1) < 0.15:
        return p
    q = dict(p)
    for k in ("min_radius_px", "max_radius_px", "min_dist_px"):
        q[k] = max(int(round(p[k] * f)), 2)
    q["ring_width_px"] = max(int(round(p["ring_width_px"] * f)), 3)
    return q


def detect_islands(img_bgr: np.ndarray, gsd_m: float = 1.5, params: dict | None = None,
                   return_candidates: bool = False):
    p = {**ISLAND, **(params or {})}
    if gsd_m > p["max_gsd_m"]:
        return ([], []) if return_candidates else []
    h, w = img_bgr.shape[:2]
    px = lambda m: m / gsd_m                                     # noqa: E731
    rmin, rmax = max(int(px(p["min_radius_m"])), 4), int(min(px(p["max_radius_m"]), min(h, w) / 2))
    if rmax <= rmin:
        return ([], []) if return_candidates else []
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(gray, (0, 0), 1.5)
    circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=max(rmin * 2, 10),
                               param1=150, param2=p["perfectness"], minRadius=rmin,
                               maxRadius=rmax)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    tex = local_std(gray, max(int(px(1.5)) | 1, 3))
    v_lo, v_hi = np.percentile(hsv[:, :, 2], (10, 99.5))
    tex_thr = np.percentile(tex, 50)
    yy, xx = np.ogrid[:h, :w]
    dets, cands = [], []
    for cx, cy, r in (circles[0] if circles is not None else []):
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        ring = (d >= r + px(p["ring_inner_m"])) & (d <= r + px(p["ring_outer_m"]))
        island = d <= r * 0.85
        if ring.sum() < 20 or island.sum() < 10:
            continue
        S, V = hsv[:, :, 1][ring], hsv[:, :, 2][ring]
        road = float(((S <= p["road_s_max"]) & (V >= v_lo) & (V <= v_hi)).mean())
        smooth = float((tex[ring] <= tex_thr).mean())
        colour = float(np.linalg.norm(lab[ring].mean(0) - lab[island].mean(0)))
        ok = road >= p["road_frac_min"] and smooth >= p["smooth_frac_min"] and \
            colour >= p["min_colour_diff"]
        info = dict(r=float(r), road=road, smooth=smooth, contrast=colour, ok=ok)
        cands.append((float(cx), float(cy), float(r), info))
        if ok:
            R = r + px(p["ring_outer_m"])
            dets.append(Detection("roundabout", float(cx), float(cy), float(np.pi * R * R),
                                  road, (int(cx - R), int(cy - R), int(2 * R), int(2 * R))))
    return (dets, cands) if return_candidates else dets


def detect_roundabouts(img_bgr: np.ndarray, params: dict | None = None,
                       pre_params: dict | None = None, return_candidates: bool = False,
                       gsd_m: float = 1.5):
    """Hough-gradient pass (tuned on NAIP 1.5 m/px imagery) + island pass; detections
    closer than one island radius are merged."""
    d1, c1 = _detect_hough(img_bgr, _scaled({**ROUNDABOUT, **(params or {})}, gsd_m),
                           pre_params)
    d2, c2 = detect_islands(img_bgr, gsd_m, return_candidates=True)
    dets = list(d1)
    for d in d2:
        if all(np.hypot(d.x - e.x, d.y - e.y) > np.sqrt(d.area_px / np.pi) for e in dets):
            dets.append(d)
    return (dets, c1 + c2) if return_candidates else dets


def _detect_hough(img_bgr, p, pre_params):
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
    return dets, cands

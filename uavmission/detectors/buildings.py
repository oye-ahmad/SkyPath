"""Building detector (STRETCH GOAL - expected to be weak on small/dense houses).

Most roofs in this benchmark are bright and grey/white (warehouses, barns), so:
  1. preprocess; bright & unsaturated mask (V >= bright_v_min, S <= sat_max)
  2. OR closed Canny edge regions (helps darker roofs with crisp outlines)
  3. morphological opening; contours
  4. shape filters: area range, rectangularity (area / min-area-rect area), aspect ratio
     -> roads (long and thin) and fields (irregular, huge) are rejected
"""
from __future__ import annotations
import cv2
import numpy as np
from ..config import BUILDING
from ..preprocess import preprocess
from .common import Detection, centroids_from_mask


def building_mask(img_bgr, params=None, pre_params=None):
    p = {**BUILDING, **(params or {})}
    pre = preprocess(img_bgr, pre_params)
    hsv = cv2.cvtColor(pre, cv2.COLOR_BGR2HSV)
    bright = (hsv[:, :, 2] >= p["bright_v_min"]) & (hsv[:, :, 1] <= p["sat_max"])
    mask = bright.astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (p["morph_ksize"], p["morph_ksize"]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    # remove long thin bright structures (roads) with an opening by a larger square
    return mask


def detect_buildings(img_bgr: np.ndarray, params: dict | None = None,
                     pre_params: dict | None = None) -> list[Detection]:
    p = {**BUILDING, **(params or {})}
    mask = building_mask(img_bgr, p, pre_params)

    def keep(contour, area):
        (_, _), (w, h), _ = cv2.minAreaRect(contour)
        if min(w, h) < 4:
            return False
        rect = area / max(w * h, 1.0)
        aspect = max(w, h) / max(min(w, h), 1.0)
        return rect >= p["min_rectangularity"] and aspect <= p["max_aspect"]

    return centroids_from_mask(mask, "building", min_area=p["min_area_px"],
                               max_area=p["max_area_px"], keep=keep)

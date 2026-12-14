"""Water-body detector (core class).

Idea: in this NAIP imagery, water is either (a) blue-dominant and not bright, or
(b) very dark, and in both cases it is SMOOTH. Dark forest and shadows are also dark,
but forest is strongly textured, so a local-standard-deviation test separates them.

  1. preprocess (CLAHE + blur)
  2. colour cues in HSV / BGR:  blue = B > R + margin and B >= G - 4 and V < blue_v_max
                                 dark = V < dark_v_max   (or Otsu threshold on V)
  3. texture cue: local std of the grey image < texture_max
  4. mask = (blue OR dark) AND smooth
  5. morphological opening (remove specks) then closing (fill holes)
  6. connected components, area filter, rectangularity filter (rejects flat dark roofs)
  7. centroid of each component from image moments
"""
from __future__ import annotations
import cv2
import numpy as np
from ..config import WATER
from ..preprocess import preprocess, local_std
from .common import Detection, centroids_from_mask


def water_mask(img_bgr: np.ndarray, params: dict | None = None,
               pre_params: dict | None = None) -> np.ndarray:
    p = {**WATER, **(params or {})}
    pre = preprocess(img_bgr, pre_params)
    hsv = cv2.cvtColor(pre, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    b, g, r = [c.astype(np.int16) for c in cv2.split(pre)]

    blue = (b > r + p["blue_margin"]) & (b >= g - 4) & (v < p["blue_v_max"])
    if p["use_otsu"]:
        t, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark = v < min(t, p["dark_v_max"] + 20)
    else:
        dark = v < p["dark_v_max"]

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)   # texture on the raw image
    smooth = local_std(gray, p["texture_win"]) < p["texture_max"]

    mask = ((blue | dark) & smooth).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["morph_ksize"], p["morph_ksize"]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def detect_water(img_bgr: np.ndarray, params: dict | None = None,
                 pre_params: dict | None = None) -> list[Detection]:
    p = {**WATER, **(params or {})}
    mask = water_mask(img_bgr, p, pre_params)

    def keep(contour, area):
        # a filled axis-aligned rectangle is almost always a dark roof, not a pond
        (_, _), (w, h), _ = cv2.minAreaRect(contour)
        extent = area / max(w * h, 1.0)
        return extent <= p["max_extent"]

    return centroids_from_mask(mask, "water", min_area=p["min_area_px"], keep=keep)

"""Shared detection data type and centroid extraction from image moments."""
from __future__ import annotations
from dataclasses import dataclass, field
import cv2
import numpy as np


@dataclass
class Detection:
    cls: str
    x: float                 # centroid, pixels (column)
    y: float                 # centroid, pixels (row)
    area_px: float = 0.0
    score: float = 1.0
    bbox: tuple = ()         # (x, y, w, h)
    contour: np.ndarray | None = field(default=None, repr=False)


def centroids_from_mask(mask: np.ndarray, cls: str, min_area: int = 1,
                        max_area: int | None = None, keep=None) -> list[Detection]:
    """Connected components of a binary mask -> one Detection per region.

    The centroid is computed from image moments: cx = M10 / M00, cy = M01 / M00.
    `keep(contour, area, stats) -> bool` is an optional extra shape filter.
    """
    dets = []
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        M = cv2.moments(c)
        area = M["m00"]
        if area < min_area or (max_area is not None and area > max_area):
            continue
        if keep is not None and not keep(c, area):
            continue
        cx, cy = M["m10"] / area, M["m01"] / area
        dets.append(Detection(cls, cx, cy, area, 1.0, cv2.boundingRect(c), c))
    return dets

"""Drawing helpers: detections, ground truth, home and route on top of the image."""
from __future__ import annotations
import cv2
import numpy as np

COLORS = {"water": (255, 160, 0), "roundabout": (0, 200, 255), "building": (0, 0, 255),
          "gt": (0, 255, 0), "home": (255, 0, 255), "route": (0, 255, 255)}


def draw_overlay(img_bgr, detections=(), route_px=None, home_px=None, gt_px=(),
                 mask=None, title=None):
    out = img_bgr.copy()
    if mask is not None:
        tint = out.copy()
        tint[mask > 0] = (255, 120, 0)
        out = cv2.addWeighted(tint, 0.45, out, 0.55, 0)
    for d in detections:
        col = COLORS.get(d.cls, (255, 255, 255))
        if d.contour is not None:
            cv2.drawContours(out, [d.contour], -1, col, 1)
        cv2.circle(out, (int(round(d.x)), int(round(d.y))), 5, col, -1)
        cv2.circle(out, (int(round(d.x)), int(round(d.y))), 5, (0, 0, 0), 1)
    for (x, y) in gt_px:
        cv2.drawMarker(out, (int(round(x)), int(round(y))), COLORS["gt"],
                       cv2.MARKER_CROSS, 12, 2)
    if route_px:
        pts = np.array([home_px] + list(route_px) + [home_px], dtype=np.int32) if home_px \
            else np.array(route_px, dtype=np.int32)
        cv2.polylines(out, [pts], False, COLORS["route"], 2)
        for k, (x, y) in enumerate(route_px, 1):
            cv2.putText(out, str(k), (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 2)
            cv2.putText(out, str(k), (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 0), 1)
    if home_px:
        cv2.drawMarker(out, (int(home_px[0]), int(home_px[1])), COLORS["home"],
                       cv2.MARKER_STAR, 16, 2)
    if title:
        cv2.putText(out, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3)
        cv2.putText(out, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    return out

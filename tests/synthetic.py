"""Synthetic test scenes (used by the unit tests and to sanity-check the roundabout
detector, because the benchmark contains almost no roundabouts)."""
import cv2
import numpy as np


def roundabout_scene(size=512, centres=((180, 200, 18), (380, 330, 24)), seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = (80, 150, 165)                                         # dry field (BGR)
    img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
    road = (185, 185, 185)                                          # light asphalt
    for cx, cy, r in centres:
        cv2.line(img, (0, cy), (size, cy), road, 10)                # straight roads
        cv2.line(img, (cx, 0), (cx, size), road, 10)
    for cx, cy, r in centres:
        cv2.circle(img, (cx, cy), r + 5, road, -1)                  # asphalt ring
        cv2.circle(img, (cx, cy), r - 5, (60, 130, 70), -1)         # grass island
    return cv2.GaussianBlur(img, (3, 3), 0)


def pond_scene(size=512):
    img = np.full((size, size, 3), (90, 160, 170), np.uint8)
    cv2.ellipse(img, (150, 150), (40, 25), 20, 0, 360, (110, 80, 50), -1)   # dark blue pond
    cv2.circle(img, (380, 360), 30, (60, 60, 55), -1)                          # dark pond
    cv2.rectangle(img, (300, 60), (360, 100), (235, 235, 235), -1)            # white roof
    return img


def sharp_roundabout_scene(size=900, centre=(420, 460), island_r=90, seed=0):
    """A 0.12 m/px 'Google Earth' style roundabout: textured surroundings, smooth grey
    asphalt ring and approach roads, a brown dirt island with a white kerb."""
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal((70, 110, 120), 22, (size, size, 3)), 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 0)                         # trees / roofs / soil
    road = np.zeros((size, size), np.uint8)
    cx, cy = centre
    cv2.line(road, (0, cy - 200), (size, cy + 150), 255, 110)
    cv2.line(road, (cx - 150, 0), (cx + 100, size), 255, 100)
    cv2.circle(road, centre, island_r + 70, 255, -1)
    asphalt = np.clip(rng.normal(140, 3, (size, size)), 0, 255).astype(np.uint8)
    for c in range(3):
        img[:, :, c][road > 0] = asphalt[road > 0]
    cv2.circle(img, centre, island_r, (245, 245, 245), 6)          # kerb
    cv2.circle(img, centre, island_r - 4, (95, 125, 150), -1)       # dirt island
    return cv2.GaussianBlur(img, (3, 3), 0)

"""Preprocessing: CLAHE on luminance + optional Gaussian/median denoising.
Each step can be switched off so the ablation study can measure its effect."""
from __future__ import annotations
import cv2
import numpy as np
from .config import PRE


def apply_clahe(img_bgr: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE on the L channel of CIELAB: improves local contrast without shifting colours."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def denoise(img: np.ndarray, method: str = "gaussian", ksize: int = 5) -> np.ndarray:
    if method == "gaussian":
        return cv2.GaussianBlur(img, (ksize, ksize), 0)
    if method == "median":
        return cv2.medianBlur(img, ksize)
    return img


def preprocess(img_bgr: np.ndarray, params: dict | None = None) -> np.ndarray:
    p = {**PRE, **(params or {})}
    out = img_bgr
    if p["use_clahe"]:
        out = apply_clahe(out, p["clahe_clip"], p["clahe_tile"])
    return denoise(out, p["blur"], p["blur_ksize"])


def local_std(gray: np.ndarray, win: int) -> np.ndarray:
    """Local standard deviation (texture) via box filters: sqrt(E[x^2] - E[x]^2)."""
    g = gray.astype(np.float32)
    m = cv2.blur(g, (win, win))
    m2 = cv2.blur(g * g, (win, win))
    return np.sqrt(np.maximum(m2 - m * m, 0))

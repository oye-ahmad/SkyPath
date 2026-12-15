"""Building detector v2: classical region proposals + a learned classifier.

The first SkyPath detector used one white top-hat (61 px) and fixed shape rules, so it
only saw bright roofs of one size range. This detector works in three stages:

1. PROPOSALS (high recall, all classical morphology / segmentation)
   - multi-scale white top-hat on CIELAB L (15, 31, 61 px discs): bright roofs of
     different sizes
   - multi-scale black top-hat (same scales): dark and red roofs, which are darker than
     their surroundings
   - Morphological Building Index (Huang & Zhang 2011): mean differential morphological
     profile of white top-hats by reconstruction with linear structuring elements in four
     directions and six lengths; responds to bright, compact, roof-sized structures
   - MSER (maximally stable extremal regions) of L, both polarities: stable blobs of any
     contrast, near-duplicates removed
2. FEATURES per proposal (101 numbers): shape (area, solidity, rectangularity, aspect,
   circularity, side lengths), colour and texture inside the region and contrast to the
   ring around it (L, S, a*, b*, excess green, water index, local std, entropy, Gabor,
   LBP variance, Sobel, Sato ridge, MBI, Canny density), boundary sharpness, SHADOW
   evidence (darkest of four bands just outside the region: buildings cast shadows), a
   4-cell HOG of a 32x32 patch, and which proposal method produced it.
3. CLASSIFIER + NMS: gradient-boosted decision trees (``boosting.py``) score every
   proposal; greedy non-maximum suppression keeps the best-scoring proposal per building
   (radius ``nms_radius_px``) and a score threshold removes the rest.

The classifier, NMS radius and threshold are learned by ``scripts/train_building_detector.py``
from the human-operator labels, and evaluated with 5-fold cross-validation by image.
"""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
from skimage.morphology import reconstruction
from .detectors.common import Detection
from .ipa_chain import IPAResult, to_u8

MODEL_PATH = Path(__file__).resolve().parent / "models" / "building_gbt.json"
SE = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))  # noqa: E731

TOPHAT_SCALES = (15, 31, 61)
MBI_SCALES = (5, 11, 17, 23, 29, 35)
MBI_ANGLES = (0, 45, 90, 135)
SOURCES = ["wth15", "bth15", "wth31", "bth31", "wth61", "bth61", "mbi", "mser"]
MIN_AREA, MAX_AREA = 20, 6000
FEATURE_MAPS = ["L", "S", "a", "b", "exg", "water_idx", "std11", "entropy", "gabor",
                "lbp_var", "sobel", "ridge", "mbi", "canny"]


# ================================================================== proposals
def line_se(length: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), np.uint8)
    c = length // 2
    dx, dy = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    cv2.line(k, (int(round(c - dx * c)), int(round(c - dy * c))),
             (int(round(c + dx * c)), int(round(c + dy * c))), 1, 1)
    return k


def morphological_building_index(brightness: np.ndarray, scales=MBI_SCALES,
                                 angles=MBI_ANGLES) -> np.ndarray:
    """MBI = mean over directions and scales of |TH(s_i+1) - TH(s_i)|, where TH is the white
    top-hat by reconstruction (b - opening-by-reconstruction with a linear SE)."""
    b = brightness.astype(np.float32)
    acc, n = np.zeros_like(b), 0
    for a in angles:
        prev = None
        for s in scales:
            rec = reconstruction(cv2.erode(brightness, line_se(s, a)).astype(np.float32), b,
                                 method="dilation")
            th = b - rec
            if prev is not None:
                acc += np.abs(th - prev)
                n += 1
            prev = th
    return acc / max(n, 1)


def proposal_masks(F: dict, enhanced: np.ndarray) -> dict:
    """Binary proposal masks by method. Adds F['mbi'] (the MBI map) as a side effect."""
    L = F["L"]
    props = {}
    for s in TOPHAT_SCALES:
        for name, op in (("w", cv2.MORPH_TOPHAT), ("b", cv2.MORPH_BLACKHAT)):
            th = cv2.morphologyEx(L, op, SE(s))
            otsu = cv2.threshold(th, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
            m = (th >= max(12.0, 0.8 * otsu)).astype(np.uint8)
            props[f"{name}th{s}"] = cv2.morphologyEx(m, cv2.MORPH_OPEN, SE(3))
    if "mbi" not in F:
        F["mbi"] = morphological_building_index(enhanced.max(axis=2))
    M = F["mbi"]
    t = cv2.threshold(np.clip(M * 4, 0, 255).astype(np.uint8), 0, 255,
                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0] / 4
    props["mbi"] = cv2.morphologyEx((M >= max(4.0, t)).astype(np.uint8), cv2.MORPH_OPEN, SE(3))
    return props


def mser_regions(L: np.ndarray) -> list:
    ms = cv2.MSER_create(5, MIN_AREA, 4000, 0.25)
    regs = list(ms.detectRegions(L)[0]) + list(ms.detectRegions(255 - L)[0])
    seen, out = set(), []
    for r in regs:                      # nested MSERs repeat: keep one per (centre, size)
        if len(r) < MIN_AREA:
            continue
        c = r.mean(0)
        key = (int(c[0] // 3), int(c[1] // 3), int(np.log(len(r)) * 5))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def candidates(F: dict, enhanced: np.ndarray, sources=None) -> list:
    """-> list of (source, boolean mask crop, (y0, x0))."""
    out = []
    for name, m in proposal_masks(F, enhanced).items():
        if sources and name not in sources:
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        for k in range(1, n):
            x, y, w, h, a = st[k]
            if MIN_AREA <= a <= MAX_AREA:
                out.append((name, lab[y:y + h, x:x + w] == k, (y, x)))
    if not sources or "mser" in sources:
        for r in mser_regions(F["L"]):
            x0, y0 = r[:, 0].min(), r[:, 1].min()
            m = np.zeros((r[:, 1].max() - y0 + 1, r[:, 0].max() - x0 + 1), bool)
            m[r[:, 1] - y0, r[:, 0] - x0] = True
            out.append(("mser", m, (int(y0), int(x0))))
    return out


# ================================================================== features
def hog_cells(patch: np.ndarray, cell: int = 16, bins: int = 9) -> np.ndarray:
    """Histogram of oriented gradients (Dalal & Triggs 2005): one magnitude-weighted,
    L2-normalised 9-bin unsigned orientation histogram per 16x16 cell."""
    p = patch.astype(np.float32)
    gx = cv2.Sobel(p, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(p, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = np.hypot(gx, gy), np.degrees(np.arctan2(gy, gx)) % 180.0
    b = np.minimum((ang / (180.0 / bins)).astype(int), bins - 1)
    out = []
    for y in range(0, p.shape[0], cell):
        for x in range(0, p.shape[1], cell):
            h = np.bincount(b[y:y + cell, x:x + cell].ravel(),
                            mag[y:y + cell, x:x + cell].ravel(), bins)
            out.append(h / (np.linalg.norm(h) + 1e-6))
    return np.concatenate(out)


def feature_names() -> list[str]:
    n = ["area", "log_area", "solidity", "rectangularity", "aspect", "min_side", "max_side",
         "circularity"]
    for m in FEATURE_MAPS:
        n += [f"{m}_mean", f"{m}_std", f"{m}_contrast"]
    n += ["boundary_L", "boundary_sobel", "shadow_L_minus_median", "shadow_side_spread",
          "shadow_dark", "roof_minus_shadow", "outer_ring_L"]
    n += [f"hog{c}_{b}" for c in range(4) for b in range(9)]
    n += [f"src_{s}" for s in SOURCES]
    return n


def region_features(F: dict, cands: list) -> tuple[np.ndarray, np.ndarray, list]:
    """-> (features N x 101, centroids N x 2 (x, y), contours in image coordinates)."""
    L = F["L"].astype(np.float32)
    lab = F["lab"]
    maps = [L, F["S"].astype(np.float32), lab[:, :, 1].astype(np.float32),
            lab[:, :, 2].astype(np.float32), F["exg"], F["water_idx"], F["std11"],
            F["entropy"], F["gabor"], F["lbp_var"], F["sobel_mag"], F["ridge"], F["mbi"],
            (F["canny"] > 0).astype(np.float32)]
    stack = np.dstack([np.asarray(m, np.float32) for m in maps])     # H x W x 14
    H, W = L.shape
    Lmed, Lp20 = float(np.median(L)), float(np.percentile(L, 20))
    Lpad = cv2.copyMakeBorder(F["L"], 16, 16, 16, 16, cv2.BORDER_REFLECT)
    feats, cents, contours = [], [], []
    for src, m, (y0, x0) in cands:
        h, w = m.shape
        pad = 8
        ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
        yb, xb = min(y0 + h + pad, H), min(x0 + w + pad, W)
        R = np.zeros((yb - ya, xb - xa), np.uint8)
        R[y0 - ya:y0 - ya + h, x0 - xa:x0 - xa + w] = m
        cs, _ = cv2.findContours(R, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        ca = max(cv2.contourArea(c), 1.0)
        hull = max(cv2.contourArea(cv2.convexHull(c)), 1e-6)
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        per = cv2.arcLength(c, True)
        Mo = cv2.moments(R, True)
        cx, cy = Mo["m10"] / Mo["m00"] + xa, Mo["m01"] / Mo["m00"] + ya
        inn = R > 0
        d7 = cv2.dilate(R, SE(7)) > 0
        ring = d7 & ~inn
        ring2 = (cv2.dilate(R, SE(15)) > 0) & ~d7
        bnd = inn & ~(cv2.erode(R, SE(3)) > 0)
        area = float(inn.sum())
        f = [area, np.log(area), ca / hull, ca / max(rw * rh, 1e-6),
             max(rw, rh) / max(min(rw, rh), 1e-6), min(rw, rh), max(rw, rh),
             4 * np.pi * ca / max(per * per, 1e-6)]
        crop = stack[ya:yb, xa:xb]
        vi = crop[inn]                                   # pixels inside: n x 14
        mi = vi.mean(0)
        mr = crop[ring].mean(0) if ring.any() else mi
        f += np.column_stack([mi, vi.std(0), mi - mr]).ravel().tolist()
        Lc = L[ya:yb, xa:xb]
        f += [float(Lc[bnd].mean()) if bnd.any() else 0.0,
              float(crop[:, :, 10][bnd].mean()) if bnd.any() else 0.0]
        sh = []
        for dx, dy in ((0, 5), (0, -5), (5, 0), (-5, 0)):     # shadow side unknown: try 4
            shifted = cv2.warpAffine(R, np.float32([[1, 0, dx], [0, 1, dy]]),
                                     (R.shape[1], R.shape[0])) > 0
            band = shifted & ~inn
            sh.append(float(Lc[band].mean()) if band.any() else Lmed)
        sh = np.array(sh)
        f += [sh.min() - Lmed, sh.max() - sh.min(), float(sh.min() < Lp20),
              float(Lc[inn].mean()) - sh.min(),
              float(Lc[ring2].mean()) if ring2.any() else Lmed]
        px, py = int(round(cx)), int(round(cy))
        f += list(hog_cells(Lpad[py:py + 32, px:px + 32]))
        f += [float(src == s) for s in SOURCES]
        feats.append(f)
        cents.append((cx, cy))
        contours.append(c + np.array([[xa, ya]], np.int32))
    X = np.array(feats, np.float32).reshape(-1, len(feature_names()))
    return X, np.array(cents, np.float32).reshape(-1, 2), contours


# ================================================================== scoring
def nms_order(cents: np.ndarray, scores: np.ndarray, radius: float,
              min_score: float = 0.0) -> np.ndarray:
    """Greedy non-maximum suppression: indices kept, best score first. Thresholding the
    result at t gives the same set as running NMS on the proposals scoring >= t."""
    order = np.argsort(-scores)
    order = order[scores[order] >= min_score]
    suppressed = np.zeros(len(scores), bool)
    keep = []
    for k in order:
        if suppressed[k]:
            continue
        keep.append(k)
        suppressed |= ((cents - cents[k]) ** 2).sum(1) <= radius * radius
    return np.array(keep, int)


_MODEL_CACHE: dict = {}


def load_detector(path: Path = MODEL_PATH):
    from .boosting import load_model
    key = str(path)
    if key not in _MODEL_CACHE:
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} is missing: run scripts/train_building_detector.py")
        _MODEL_CACHE[key] = load_model(path)
    return _MODEL_CACHE[key]


def detect_buildings_v2(ipa: IPAResult, params: dict | None = None):
    """-> (detections, stages, notes). params may override nms_radius_px / threshold."""
    model, meta = load_detector()
    p = {**meta.get("operating_point", {}), **(params or {})}
    F = dict(ipa.feats)
    cands = candidates(F, ipa.enhanced)
    X, cents, contours = region_features(F, cands)
    scores = model.predict_proba(X) if len(X) else np.zeros(0)
    keep = [k for k in nms_order(cents, scores, p["nms_radius_px"], p["threshold"])]
    st = {}
    union = np.zeros(F["L"].shape, np.uint8)
    for _, m, (y0, x0) in cands:
        h, w = m.shape
        union[y0:y0 + h, x0:x0 + w] |= m.astype(np.uint8) * 255
    st["building_1_mbi"] = cv2.applyColorMap(to_u8(F["mbi"]), cv2.COLORMAP_INFERNO)
    st["building_2_all_proposals"] = union
    heat = np.zeros(F["L"].shape, np.float32)
    for k in np.argsort(scores):                       # paint low scores first
        cv2.drawContours(heat, [contours[k]], -1, float(scores[k]), -1)
    st["building_3_classifier_score"] = cv2.applyColorMap((heat * 255).astype(np.uint8),
                                                          cv2.COLORMAP_JET)
    dets = []
    final = np.zeros(F["L"].shape, np.uint8)
    for k in keep:
        c = contours[k]
        cv2.drawContours(final, [c], -1, 255, -1)
        dets.append(Detection("building", float(cents[k][0]), float(cents[k][1]),
                              float(cv2.contourArea(c)), round(float(scores[k]), 3),
                              cv2.boundingRect(c), c))
    st["building_4_after_nms"] = final
    notes = dict(method="proposals + boosted trees", proposals=len(cands),
                 kept=len(dets), threshold=p["threshold"], nms_radius_px=p["nms_radius_px"])
    return dets, final, st, notes

"""Class-specific target extraction on top of the IPA chain (``ipa_chain.run_ipa_chain``).

Every extractor returns a ``TargetResult``:
  kind = "points" -> visit each detection (buildings, water bodies, roundabouts)
  kind = "lines"  -> fly along line segments (roads)
  kind = "area"   -> cover the whole mask with a lawn-mower pattern (vegetation, fields)
and a dict of intermediate masks that the report saves, so each decision can be shown.

Techniques used here: adaptive (Otsu / percentile) thresholding, colour and texture
fusion, morphological opening / closing / hole filling / opening-by-reconstruction,
distance transform + marker-based watershed (splits touching roofs), connected components,
contour shape descriptors (area, solidity, rectangularity, aspect ratio, circularity),
superpixel majority voting (SLIC), skeletonisation and probabilistic Hough lines (roads),
image moments for centroids.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import cv2
import numpy as np
from scipy import ndimage as ndi
from .detectors.common import Detection
from .ipa_chain import IPAResult, to_u8

# ------------------------------------------------------------------ parameters
TARGETS = dict(
    building=dict(sat_max=50, l_pct=80, tophat_min=25, tophat_otsu_frac=0.7, tophat_se_px=61, max_hole_px=150,
                  max_component_aspect=7.0, min_mean_width_px=5.0, min_area_px=50, max_area_px=40000,
                  min_solidity=0.70, min_rectangularity=0.55, max_aspect=5.0,
                  min_thickness_px=2.5, ws_min_dist_px=12, split_below_solidity=0.85,
                  min_side_px=5, max_ridge_frac=0.6, region_sat_max=35, min_boundary_contrast=60.0),
    water=dict(min_area_px=300, max_extent=0.97, entropy_max=4.6, slic_vote=0.5),
    road=dict(sat_max=60, ridge_pct=88, min_len_px=40, min_final_len_px=70, hough_thresh=30,
              hough_gap_px=15, merge_angle_deg=6, merge_dist_px=6, flank_px=7.0,
              side_contrast=12.0, side_sat_contrast=10.0, min_support=0.75,
              min_distinct=0.6, max_along_std=60.0, max_flank_texture=16.0),
    vegetation=dict(s_min=28, std_min=20.0, win_px=21, l_pct_max=40, exg_min=0.04, open_px=7, close_px=15,
                    min_area_px=1500),
    field=dict(std_max=9.0, min_area_px=6000, open_px=15, roof_s_max=30),
)
STRUCT = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))  # noqa: E731


@dataclass
class TargetResult:
    cls: str
    kind: str                                  # points | lines | area
    mask: np.ndarray
    detections: list[Detection] = field(default_factory=list)
    segments: list[tuple] = field(default_factory=list)   # [((x1,y1),(x2,y2)), ...]
    stages: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)


# ------------------------------------------------------------------ helpers
def fill_holes(mask: np.ndarray) -> np.ndarray:
    return (ndi.binary_fill_holes(mask > 0).astype(np.uint8) * 255)


def fill_small_holes(mask: np.ndarray, max_hole: int) -> np.ndarray:
    holes = cv2.subtract(fill_holes(mask), mask)
    big = remove_small(holes, max_hole + 1)
    return cv2.subtract(fill_holes(mask), big)


def filter_components(mask: np.ndarray, keep) -> np.ndarray:
    """Keep connected components whose shape descriptors pass `keep(d)`; d also has
    skel_len (skeleton length in px), so area / skel_len = mean width."""
    from skimage.morphology import skeletonize
    lab, n = ndi.label(mask > 0)
    out = np.zeros_like(mask)
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        comp = (lab[sl] == i).astype(np.uint8)
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        d = shape_descriptors(max(cs, key=cv2.contourArea))
        d["area"] = float(comp.sum())
        d["skel_len"] = float(skeletonize(comp > 0).sum())
        if keep(d):
            out[sl][comp > 0] = 255
    return out


def remove_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab].astype(np.uint8) * 255


def open_by_reconstruction(mask: np.ndarray, k: int) -> np.ndarray:
    """Erode to remove thin parts, then grow back inside the original (geodesic dilation):
    removes thin objects completely but keeps the exact shape of the thick ones."""
    from skimage.morphology import reconstruction
    seed = cv2.erode(mask, STRUCT(k))
    return reconstruction(seed, mask, method="dilation").astype(np.uint8)


def shape_descriptors(c: np.ndarray) -> dict:
    area = cv2.contourArea(c)
    hull = cv2.convexHull(c)
    (_, _), (w, h), ang = cv2.minAreaRect(c)
    per = cv2.arcLength(c, True)
    return dict(area=area,
                solidity=area / max(cv2.contourArea(hull), 1e-6),
                rectangularity=area / max(w * h, 1e-6),
                aspect=max(w, h) / max(min(w, h), 1e-6),
                circularity=4 * np.pi * area / max(per * per, 1e-6),
                min_side=min(w, h))


def detections_from_labels(labels: np.ndarray, cls: str, filt=None) -> list[Detection]:
    dets = []
    for lab in range(1, int(labels.max()) + 1):
        m = (labels == lab).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        M = cv2.moments(c)
        if M["m00"] <= 0:
            continue
        d = shape_descriptors(c)
        if filt is not None and not filt(d):
            continue
        dets.append(Detection(cls, M["m10"] / M["m00"], M["m01"] / M["m00"], d["area"],
                              round(d["solidity"], 3), cv2.boundingRect(c), c))
    return dets


def _ridge_fraction(d: Detection, ridge_mask: np.ndarray) -> float:
    m = np.zeros(ridge_mask.shape, np.uint8)
    cv2.drawContours(m, [d.contour], -1, 1, -1)
    return float(ridge_mask[m > 0].mean()) if m.any() else 0.0


def slic_majority(mask: np.ndarray, seg: np.ndarray, frac: float) -> np.ndarray:
    """Superpixel voting: a superpixel is ON if at least `frac` of its pixels are ON.
    Snaps the mask to colour-homogeneous regions (cleaner boundaries)."""
    on = np.bincount(seg.ravel(), weights=(mask.ravel() > 0), minlength=seg.max() + 1)
    cnt = np.bincount(seg.ravel(), minlength=seg.max() + 1)
    return ((on / np.maximum(cnt, 1))[seg] >= frac).astype(np.uint8) * 255


# ================================================================== BUILDINGS
def extract_buildings(ipa: IPAResult, params: dict | None = None) -> TargetResult:
    """Default: proposals + boosted-tree classifier (building_detector.py). With
    params={"method": "tophat"} (or when the trained model file is missing) the original
    single top-hat rule-based detector below is used."""
    method = (params or {}).get("method", "ml")
    if method == "ml":
        from .building_detector import MODEL_PATH, detect_buildings_v2
        if MODEL_PATH.exists():
            extra = {k: v for k, v in (params or {}).items() if k != "method"}
            dets, final, st, notes = detect_buildings_v2(ipa, extra)
            return TargetResult("building", "points", final, dets, stages=st, notes=notes)
    return extract_buildings_tophat(ipa, params)


def extract_buildings_tophat(ipa: IPAResult, params: dict | None = None) -> TargetResult:
    p = {**TARGETS["building"], **{k: v for k, v in (params or {}).items() if k != "method"}}
    F = ipa.feats
    L, S = F["L"], F["S"]
    st = {}
    # 1. roof cue: bright in L (adaptive percentile threshold) OR strong white top-hat,
    #    and unsaturated (grey / white roofs; fields are tan = saturated)
    l_thr = max(F["otsu_L_thr"], float(np.percentile(L, p["l_pct"])))
    # white top-hat with a structuring element larger than most roofs: bright RELATIVE to
    # the surroundings, so large bright fields (flat background) are not selected
    th = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, STRUCT(p["tophat_se_px"]))
    th_thr = max(p["tophat_min"], p["tophat_otsu_frac"] * cv2.threshold(
        th, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    cand = ((L >= l_thr) & (th >= th_thr) & (S <= p["sat_max"])).astype(np.uint8) * 255
    st["building_1_tophat_bright_unsaturated"] = cand
    # 2. morphology: open (specks), close (roof texture gaps), fill only SMALL holes
    m = cv2.morphologyEx(cand, cv2.MORPH_OPEN, STRUCT(3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, STRUCT(5))
    m = fill_small_holes(m, p["max_hole_px"])
    # 3. opening by reconstruction removes thin bright structures (roads, paths, fences)
    m = open_by_reconstruction(m, int(2 * p["min_thickness_px"] + 1))
    # 4. component-level shape test BEFORE splitting: long thin objects are roads
    m = filter_components(m, lambda d: d["aspect"] <= p["max_component_aspect"]
                          and d["area"] / max(d["skel_len"], 1) >= p["min_mean_width_px"])
    m = remove_small(m, p["min_area_px"])
    st["building_2_morphology"] = m
    # 5. distance transform + marker watershed, only for NON-CONVEX components (two
    #    roofs touching); a convex component is one building and is not split
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    st["building_3_distance_transform"] = to_u8(dist, 0, 100)
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    comp, n = ndi.label(m > 0)
    labels = np.zeros(m.shape, np.int32)
    nxt = 1
    for i, sl in enumerate(ndi.find_objects(comp), 1):
        cm = comp[sl] == i
        cs, _ = cv2.findContours(cm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        d = shape_descriptors(max(cs, key=cv2.contourArea))
        if d["solidity"] >= p["split_below_solidity"]:
            labels[sl][cm] = nxt; nxt += 1
            continue
        dl = dist[sl] * cm
        pk = peak_local_max(dl, min_distance=p["ws_min_dist_px"], threshold_abs=3.0,
                            labels=cm.astype(int), exclude_border=False)
        if len(pk) < 2:
            labels[sl][cm] = nxt; nxt += 1
            continue
        mk = np.zeros(cm.shape, np.int32)
        for k, (r, c) in enumerate(pk, 1):
            mk[r, c] = k
        ws = watershed(-dl, mk, mask=cm)
        for k in range(1, ws.max() + 1):
            labels[sl][ws == k] = nxt; nxt += 1
    ws_vis = cv2.applyColorMap(((labels * 47) % 255).astype(np.uint8), cv2.COLORMAP_HSV)
    ws_vis[labels == 0] = 0
    st["building_4_watershed"] = ws_vis
    ridge_hi = F["ridge"] >= max(np.percentile(F["ridge"], 96), 0.25 * F["ridge"].max())

    def ok(d):
        return (p["min_area_px"] <= d["area"] <= p["max_area_px"]
                and d["solidity"] >= p["min_solidity"]
                and d["rectangularity"] >= p["min_rectangularity"]
                and d["aspect"] <= p["max_aspect"] and d["min_side"] >= p["min_side_px"])

    def region_ok(d):
        rm = np.zeros(L.shape, np.uint8)
        cv2.drawContours(rm, [d.contour], -1, 1, -1)
        ring = (cv2.dilate(rm, STRUCT(7)) > 0) & (rm == 0)
        # step-edge contrast: a roof is much brighter than the ground right around it,
        # bare soil / sand patches fade gradually into the field
        contrast = float(L[rm > 0].mean()) - float(L[ring].mean())
        d.score = round(contrast, 1)
        return (ridge_hi[rm > 0].mean() <= p["max_ridge_frac"]       # road fragments
                and np.median(S[rm > 0]) <= p["region_sat_max"]       # bare soil is tan
                and contrast >= p["min_boundary_contrast"])

    dets = [d for d in detections_from_labels(labels, "building", ok) if region_ok(d)]

    final = np.zeros_like(m)
    cv2.drawContours(final, [d.contour for d in dets], -1, 255, -1)
    st["building_5_shape_filtered"] = final
    return TargetResult("building", "points", final, dets, stages=st,
                        notes=dict(L_threshold=round(l_thr, 1), tophat_threshold=round(float(th_thr), 1),
                                   regions_after_watershed=int(labels.max())))


# ================================================================== WATER
def extract_water(ipa: IPAResult, params: dict | None = None) -> TargetResult:
    """Reuses the evaluated colour+texture water detector (detectors/water.py) on the raw
    image, then refines it with the IPA features: blue-water index, entropy (water is
    the lowest-entropy surface) and SLIC superpixel voting for clean shorelines."""
    from .detectors.water import water_mask
    p = {**TARGETS["water"], **(params or {})}
    F = ipa.feats
    st = {}
    base = water_mask(ipa.original)
    st["water_1_colour_texture"] = base
    blue = (F["water_idx"] > np.percentile(F["water_idx"], 97)) & (F["std11"] < 9)
    m = base | (blue.astype(np.uint8) * 255)
    m[F["entropy"] > p["entropy_max"] + 1.0] = 0          # very busy texture is not water
    st["water_2_index_entropy"] = m
    m = slic_majority(m, F["slic"], p["slic_vote"]) | (m & base)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, STRUCT(5))
    m = fill_holes(cv2.morphologyEx(m, cv2.MORPH_CLOSE, STRUCT(9)))
    m = remove_small(m, p["min_area_px"])
    st["water_3_superpixel_refined"] = m
    lab = ndi.label(m > 0)[0]

    def ok(d):
        return d["area"] >= p["min_area_px"] and d["rectangularity"] <= p["max_extent"]

    dets = detections_from_labels(lab, "water", ok)
    final = np.zeros_like(m)
    cv2.drawContours(final, [d.contour for d in dets], -1, 255, -1)
    return TargetResult("water", "points", final, dets, stages=st)


# ================================================================== ROADS
def _merge_segments(segs, angle_deg, dist_px):
    """Greedy merge of near-collinear Hough segments into longer ones."""
    segs = [np.array(s, float) for s in segs]
    merged = True
    while merged:
        merged = False
        out = []
        used = [False] * len(segs)
        for i, a in enumerate(segs):
            if used[i]:
                continue
            for j in range(i + 1, len(segs)):
                if used[j]:
                    continue
                b = segs[j]
                da, db = a[1] - a[0], b[1] - b[0]
                ang = np.degrees(np.arccos(abs(da @ db) / (np.linalg.norm(da) * np.linalg.norm(db) + 1e-9)))
                if ang > angle_deg:
                    continue
                # perpendicular distance of b's endpoints to a's line, and gap along it
                n = np.array([-da[1], da[0]]) / (np.linalg.norm(da) + 1e-9)
                if max(abs((b[0] - a[0]) @ n), abs((b[1] - a[0]) @ n)) > dist_px:
                    continue
                u = da / (np.linalg.norm(da) + 1e-9)
                ts = [0, da @ u, (b[0] - a[0]) @ u, (b[1] - a[0]) @ u]
                if min(ts[2], ts[3]) > ts[1] + 3 * dist_px or max(ts[2], ts[3]) < -3 * dist_px:
                    continue
                lo, hi = min(ts), max(ts)
                a = np.array([a[0] + lo * u, a[0] + hi * u])
                used[j] = merged = True
            out.append(a)
            used[i] = True
        segs = out
    return [((float(s[0][0]), float(s[0][1])), (float(s[1][0]), float(s[1][1]))) for s in segs]


def _sample_segment(img: np.ndarray, a, b, offset: float = 0.0, step: float = 2.0):
    """Bilinear samples of `img` along segment a->b, shifted `offset` px sideways."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = max(int(np.hypot(*d) / step), 2)
    u = d / (np.hypot(*d) + 1e-9)
    nrm = np.array([-u[1], u[0]])
    t = np.linspace(0, 1, n)[:, None]
    pts = (a + t * d + offset * nrm).astype(np.float32)
    h, w = img.shape[:2]
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    mapx = pts[:, 0].reshape(1, -1)
    mapy = pts[:, 1].reshape(1, -1)
    return cv2.remap(img.astype(np.float32), mapx, mapy, cv2.INTER_LINEAR).ravel()


def validate_road_segment(F: dict, a, b, p: dict, ridge_mask: np.ndarray) -> dict:
    """Profile test of a candidate road segment.
    support : fraction of the segment lying on the Hessian ridge mask (continuity)
    distinct: fraction of samples where the centre differs from BOTH flanks, in brightness
              or in saturation (grey asphalt vs tan field); a roof edge or field boundary
              differs from one side only
    along_std: brightness variation along the segment (tree lines and shadows are patchy)
    flank_texture: the smoother side must be smooth (rejects forest and parking lots)"""
    sup = _sample_segment(ridge_mask.astype(np.float32), a, b)
    c = _sample_segment(F["L"], a, b)
    cs = _sample_segment(F["S"], a, b)
    flank = []
    for o in (-p["flank_px"], p["flank_px"]):
        flank.append((_sample_segment(F["L"], a, b, o), _sample_segment(F["S"], a, b, o)))
    diff = [(np.abs(c - fl) > p["side_contrast"]) | (fs - cs > p["side_sat_contrast"])
            for fl, fs in flank]
    tex = [float(np.median(_sample_segment(F["std11"], a, b, o)))
           for o in (-2 * p["flank_px"], 2 * p["flank_px"])]
    res = dict(flank_texture=round(min(tex), 1),
               support=round(float((sup > 0.5).mean()), 2),
               distinct=round(float((diff[0] & diff[1]).mean()), 2),
               sat=float(np.median(cs)),
               along_std=round(float(np.std(cv2.GaussianBlur(c.reshape(1, -1), (5, 1), 0))), 1))
    res["ok"] = (res["support"] >= p["min_support"] and res["distinct"] >= p["min_distinct"]
                 and res["sat"] <= p["sat_max"] and res["along_std"] <= p["max_along_std"]
                 and res["flank_texture"] <= p["max_flank_texture"])   # not inside forest / car park
    return res


def extract_roads(ipa: IPAResult, params: dict | None = None,
                  exclude: np.ndarray | None = None) -> TargetResult:
    from skimage.morphology import skeletonize
    p = {**TARGETS["road"], **(params or {})}
    F = ipa.feats
    st = {}
    # 1. Hessian ridge response (bright linear structures), adaptive percentile threshold
    ridge = F["ridge"] >= np.percentile(F["ridge"], p["ridge_pct"])
    # 2. asphalt / gravel colour: low saturation, not dark (rejects shadows, tree lines)
    road_col = (F["S"] <= p["sat_max"]) & (F["L"] >= np.percentile(F["L"], 35))
    m = (ridge & road_col).astype(np.uint8) * 255
    if exclude is not None:                      # e.g. building roofs (their edges ridge too)
        m[cv2.dilate(exclude, STRUCT(9)) > 0] = 0
    st["road_1_ridge_and_colour"] = m
    # 3. close small gaps along the road
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, STRUCT(5))
    m = remove_small(m, p["min_len_px"])
    st["road_2_cleaned"] = m
    # 4. skeleton -> probabilistic Hough line segments -> merge collinear pieces
    sk = skeletonize(m > 0).astype(np.uint8) * 255
    st["road_3_skeleton"] = sk
    lines = cv2.HoughLinesP(sk, 1, np.pi / 180, p["hough_thresh"],
                            minLineLength=p["min_len_px"], maxLineGap=p["hough_gap_px"])
    raw = np.asarray(lines).reshape(-1, 4) if lines is not None else np.zeros((0, 4))
    segs = [((x1, y1), (x2, y2)) for x1, y1, x2, y2 in raw]
    segs = _merge_segments(segs, p["merge_angle_deg"], p["merge_dist_px"])
    segs = [s for s in segs if np.hypot(s[1][0] - s[0][0], s[1][1] - s[0][1]) >= p["min_final_len_px"]]
    # 5. profile validation of every merged segment
    vis = cv2.cvtColor(sk, cv2.COLOR_GRAY2BGR) // 3
    kept = []
    for (a, b) in segs:
        v = validate_road_segment(F, a, b, p, cv2.dilate(m, STRUCT(3)) > 0)
        cv2.line(vis, tuple(map(int, a)), tuple(map(int, b)),
                 (0, 255, 0) if v["ok"] else (0, 0, 255), 2)
        if v["ok"]:
            kept.append((a, b))
    st["road_4_hough_validated"] = vis
    kept = _merge_segments(kept, p["merge_angle_deg"], p["merge_dist_px"] * 2)
    dets = []
    for (a, b) in kept:
        dets.append(Detection("road", (a[0] + b[0]) / 2, (a[1] + b[1]) / 2,
                              float(np.hypot(b[0] - a[0], b[1] - a[1])), 1.0, ()))
    final = np.zeros(F["L"].shape, np.uint8)
    for (a, b) in kept:
        cv2.line(final, tuple(map(int, a)), tuple(map(int, b)), 255, 5)
    return TargetResult("road", "lines", final, dets, kept, st,
                        notes=dict(hough_raw=len(raw), merged=len(segs), validated=len(kept)))


# ================================================================== VEGETATION (trees)
def extract_vegetation(ipa: IPAResult, params: dict | None = None) -> TargetResult:
    """Trees / woodland: strongly textured (crowns and shadows) AND greenish or dark-ish.
    In this early-spring imagery many trees are leafless, so texture is the main cue and
    the excess-green index adds green lawns / crops close to the canopy."""
    p = {**TARGETS["vegetation"], **(params or {})}
    F = ipa.feats
    st = {}
    k = (p["win_px"], p["win_px"])
    textured = cv2.blur(F["std11"], k) >= p["std_min"]          # regional texture energy
    darkish = cv2.blur(F["L"].astype(np.float32), k) <= np.percentile(F["L"], p["l_pct_max"])
    green = (F["exg"] >= p["exg_min"] + np.median(F["exg"])) & (F["S"] > 40)
    coloured = cv2.blur(F["S"].astype(np.float32), k) >= p["s_min"]   # asphalt / car parks are grey
    cand = ((textured & darkish & coloured) | green).astype(np.uint8) * 255
    st["veg_0_texture_energy"] = to_u8(cv2.blur(F["std11"], k))
    st["veg_1_texture_or_green"] = cand
    m = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, STRUCT(p["close_px"]))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, STRUCT(p["open_px"]))
    # exclude water, roofs and roads detected elsewhere is done by the caller if needed
    m = remove_small(fill_small_holes(m, 400), p["min_area_px"])
    st["veg_2_regions"] = m
    lab = ndi.label(m > 0)[0]
    dets = detections_from_labels(lab, "vegetation")
    return TargetResult("vegetation", "area", m, dets, stages=st,
                        notes=dict(cover_pct=round(100 * float((m > 0).mean()), 1)))


# ================================================================== FIELDS (farmland)
def extract_fields(ipa: IPAResult, params: dict | None = None) -> TargetResult:
    """Agricultural fields: large, smooth, homogeneous regions. Mean-shift / k-means clusters
    plus low texture; roads and buildings break the regions apart."""
    p = {**TARGETS["field"], **(params or {})}
    F = ipa.feats
    st = {}
    smooth = cv2.blur(F["std11"], (15, 15)) <= p["std_max"]
    not_water = F["water_idx"] < np.percentile(F["water_idx"], 95)
    # big flat roofs are smooth too, but they are bright and grey (fields are tan / green)
    not_roof = ~((F["L"] >= np.percentile(F["L"], 90)) & (F["S"] <= p["roof_s_max"]))
    not_roof = cv2.erode(not_roof.astype(np.uint8), STRUCT(7)) > 0
    m = (smooth & not_water & not_roof).astype(np.uint8) * 255
    st["field_1_smooth"] = m
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, STRUCT(p["open_px"]))
    m = remove_small(fill_holes(m), p["min_area_px"])
    st["field_2_regions"] = m
    dets = detections_from_labels(ndi.label(m > 0)[0], "field")
    return TargetResult("field", "area", m, dets, stages=st)


# ================================================================== ROUNDABOUTS
def extract_roundabouts(ipa: IPAResult, params: dict | None = None) -> TargetResult:
    from .detectors.roundabout import detect_roundabouts
    dets = detect_roundabouts(ipa.original, params, gsd_m=getattr(ipa, "gsd_m", 1.5))
    m = np.zeros(ipa.original.shape[:2], np.uint8)
    for d in dets:
        cv2.circle(m, (int(d.x), int(d.y)), int(np.sqrt(d.area_px / np.pi)), 255, -1)
    return TargetResult("roundabout", "points", m, dets)


EXTRACTORS = {
    "building": extract_buildings, "water": extract_water, "road": extract_roads,
    "vegetation": extract_vegetation, "field": extract_fields, "roundabout": extract_roundabouts,
}

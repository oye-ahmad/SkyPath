"""Flight-path optimisation for the three kinds of targets, plus the metrics that report
flight time and coverage.

POINTS (buildings, water bodies, roundabouts)
  1. camera-footprint clustering: targets closer together than the camera footprint are
     photographed from ONE waypoint (complete-linkage hierarchical clustering), which cuts
     waypoints and flight time without losing coverage
  2. travelling-salesman tour from home: nearest neighbour -> 2-opt -> Or-opt
     (OR-Tools guided local search is used as well if it is installed; the best tour wins)

LINES (roads)
  segment routing: every road segment must be flown end to end, in either direction.
  Greedy nearest-end construction, then 2-opt on the segment order with orientation flips
  (minimises the "dead-head" transit between segments)

AREA (vegetation, fields, or any class with "survey / cover / map")
  boustrophedon (lawn-mower) coverage: for each region pick the sweep angle that needs the
  fewest passes (rotating the region, testing 0..170 deg), cut the region with parallel
  lines spaced by the camera footprint minus the side overlap, keep the runs inside the
  region, then join all runs with the segment router above -> alternating sweeps

All planning is done in a local metric frame (pixels x metres-per-pixel), which is exact
for a north-up image of ~800 m; final waypoints are converted to GPS by geo.GeoBounds.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import cv2
import numpy as np

# ------------------------------------------------------------------ flight model
FLIGHT = dict(
    cruise_speed_mps=10.0,      # WPNAV_SPEED used in SITL
    climb_rate_mps=2.5,         # WPNAV_SPEED_UP
    descent_rate_mps=1.5,       # LAND / RTL descent
    accel_mps2=2.5,             # WPNAV_ACCEL: every stop costs v/a extra seconds
    turn_cost_s_per_rad=0.6,    # extra time for heading changes at waypoints
    camera_hfov_deg=70.0,       # typical small-drone camera
    side_overlap=0.2,           # 20 % overlap between neighbouring sweeps
)


def footprint_m(alt_m: float, hfov_deg: float = FLIGHT["camera_hfov_deg"]) -> float:
    """Ground width seen by a nadir camera: w = 2 h tan(FOV / 2)."""
    return 2 * alt_m * math.tan(math.radians(hfov_deg) / 2)


# ================================================================== TSP for points
def dist_matrix(P: np.ndarray) -> np.ndarray:
    d = P[:, None, :] - P[None, :, :]
    return np.sqrt((d ** 2).sum(-1))


def tour_len(t, D, closed=True) -> float:
    s = sum(D[t[i], t[i + 1]] for i in range(len(t) - 1))
    return float(s + (D[t[-1], t[0]] if closed and len(t) > 1 else 0.0))


def nearest_neighbour(D, start=0):
    n = len(D)
    t, seen = [start], {start}
    while len(t) < n:
        j = min((k for k in range(n) if k not in seen), key=lambda k: D[t[-1], k])
        t.append(j); seen.add(j)
    return t


def two_opt(t, D, closed=True):
    t = list(t)
    n = len(t)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                a, b, c = t[i - 1], t[i], t[k]
                if k + 1 < n:
                    d = t[k + 1]
                    delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
                elif closed:
                    d = t[0]
                    delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
                else:
                    delta = D[a, c] - D[a, b]
                if delta < -1e-9:
                    t[i:k + 1] = t[i:k + 1][::-1]
                    improved = True
    return t


def or_opt(t, D, closed=True):
    """Move chains of 1-3 consecutive nodes to a better position (keeps node 0 fixed)."""
    t = list(t)
    improved = True
    while improved:
        improved = False
        base = tour_len(t, D, closed)
        for L in (1, 2, 3):
            for i in range(1, len(t) - L + 1):
                chain = t[i:i + L]
                rest = t[:i] + t[i + L:]
                for j in range(1, len(rest) + 1):
                    for ch in (chain, chain[::-1]):
                        cand = rest[:j] + ch + rest[j:]
                        if tour_len(cand, D, closed) < base - 1e-9:
                            t, improved = cand, True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
    return t


def ortools_tour(D, closed=True, seconds=2):
    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    except Exception:
        return None
    n = len(D)
    Di = (np.asarray(D) * 100).astype(int)
    if not closed:                                   # open path: free return to depot
        Di[:, 0] = 0
    man = pywrapcp.RoutingIndexManager(n, 1, 0)
    rt = pywrapcp.RoutingModel(man)
    cb = rt.RegisterTransitCallback(lambda i, j: int(Di[man.IndexToNode(i), man.IndexToNode(j)]))
    rt.SetArcCostEvaluatorOfAllVehicles(cb)
    prm = pywrapcp.DefaultRoutingSearchParameters()
    prm.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    prm.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    prm.time_limit.seconds = seconds
    sol = rt.SolveWithParameters(prm)
    if sol is None:
        return None
    idx, t = rt.Start(0), []
    while not rt.IsEnd(idx):
        t.append(man.IndexToNode(idx)); idx = sol.Value(rt.NextVar(idx))
    return t


def cluster_by_footprint(P: np.ndarray, radius_m: float):
    """Complete-linkage clustering: every target of a cluster lies within `radius_m` of
    every other one, so one waypoint at the cluster centre images them all."""
    if len(P) < 2 or radius_m <= 0:
        return P.copy(), [[i] for i in range(len(P))]
    from scipy.cluster.hierarchy import fcluster, linkage
    lab = fcluster(linkage(P, "complete"), t=radius_m, criterion="distance")
    groups = [list(np.where(lab == k)[0]) for k in sorted(set(lab))]
    return np.array([P[g].mean(0) for g in groups]), groups


def solve_points(home: np.ndarray, P: np.ndarray, closed=True, use_ortools=True) -> dict:
    """P: (n,2) metres. Returns visiting order (indices into P) and the tour lengths of
    each optimisation stage, for the report."""
    if len(P) == 0:
        return dict(order=[], stages={})
    X = np.vstack([home, P])
    D = dist_matrix(X)
    stages = {"detection_order": tour_len(list(range(len(X))), D, closed)}
    t = nearest_neighbour(D); stages["nearest_neighbour"] = tour_len(t, D, closed)
    t = two_opt(t, D, closed); stages["2opt"] = tour_len(t, D, closed)
    if len(X) <= 60:
        t = or_opt(t, D, closed); t = two_opt(t, D, closed)
        stages["2opt_oropt"] = tour_len(t, D, closed)
    best = t
    if use_ortools and len(X) >= 4:
        o = ortools_tour(D, closed)
        if o is not None:
            stages["ortools_gls"] = tour_len(o, D, closed)
            if stages["ortools_gls"] < tour_len(best, D, closed) - 1e-6:
                best = o
    return dict(order=[i - 1 for i in best[1:]], stages=stages)


# ================================================================== segment routing
def route_segments(start: np.ndarray, segs: list, closed=True) -> list:
    """segs: list of (a, b) points (metres). Returns ordered list of (a, b) with the
    chosen flying direction. Greedy nearest end + 2-opt with orientation flips."""
    if not segs:
        return []
    segs = [(np.asarray(a, float), np.asarray(b, float)) for a, b in segs]
    left = list(range(len(segs)))
    pos, order = np.asarray(start, float), []
    while left:
        best = min([(np.linalg.norm(pos - segs[i][0]), i, False) for i in left]
                   + [(np.linalg.norm(pos - segs[i][1]), i, True) for i in left])
        _, i, flip = best
        a, b = segs[i]
        order.append((b, a) if flip else (a, b))
        pos = order[-1][1]
        left.remove(i)

    def cost(seq):
        c, p = 0.0, np.asarray(start, float)
        for a, b in seq:
            c += np.linalg.norm(p - a); p = b
        return c + (np.linalg.norm(p - start) if closed else 0.0)

    improved = True
    while improved:
        improved = False
        base = cost(order)
        for i in range(len(order) - 1):
            for k in range(i + 1, len(order)):
                cand = order[:i] + [(b, a) for a, b in order[i:k + 1][::-1]] + order[k + 1:]
                c = cost(cand)
                if c < base - 1e-6:
                    order, base, improved = cand, c, True
    return order


# ================================================================== boustrophedon coverage
def _sweep_runs(mask: np.ndarray, angle_deg: float, spacing_px: float, min_run_px: float,
                gap_px: float):
    """Rotate the mask by -angle, cut it with horizontal lines `spacing_px` apart, return
    runs (in ORIGINAL pixel coordinates) of the line that lie inside the mask."""
    h, w = mask.shape
    diag = int(math.ceil(math.hypot(h, w)))
    pad = np.zeros((diag, diag), np.uint8)
    oy, ox = (diag - h) // 2, (diag - w) // 2
    pad[oy:oy + h, ox:ox + w] = mask
    c = (diag / 2, diag / 2)
    R = cv2.getRotationMatrix2D(c, angle_deg, 1.0)
    rot = cv2.warpAffine(pad, R, (diag, diag), flags=cv2.INTER_NEAREST)
    Rinv = cv2.invertAffineTransform(R)
    ys = np.where(rot.any(1))[0]
    if len(ys) == 0:
        return []
    runs = []
    y = ys[0] + spacing_px / 2
    while y <= ys[-1]:
        row = rot[int(round(y))] > 0
        xs = np.where(row)[0]
        if len(xs):
            # split where the gap is larger than gap_px
            br = np.where(np.diff(xs) > gap_px)[0]
            starts = np.r_[xs[0], xs[br + 1]]
            ends = np.r_[xs[br], xs[-1]]
            for s, e in zip(starts, ends):
                if e - s >= min_run_px:
                    pts = np.array([[s, y, 1], [e, y, 1]], float) @ Rinv.T
                    pts -= [ox, oy]
                    runs.append((pts[0], pts[1]))
        y += spacing_px
    return runs


def best_sweep_angle(mask: np.ndarray, spacing_px: float) -> float:
    """Fewest passes = sweep parallel to the region's long side. Test 0..170 deg and pick the
    angle with the smallest extent perpendicular to the sweep (min number of turns)."""
    pts = np.column_stack(np.where(mask > 0))[:, ::-1].astype(float)
    if len(pts) < 3:
        return 0.0
    best, best_a = 1e18, 0.0
    for a in range(0, 180, 10):
        t = math.radians(a)
        perp = -pts[:, 0] * math.sin(t) + pts[:, 1] * math.cos(t)
        ext = perp.max() - perp.min()
        if ext < best - 1e-6:
            best, best_a = ext, float(a)
    return -best_a    # OpenCV rotates counter-clockwise for positive angles


def coverage_runs(mask: np.ndarray, spacing_px: float, min_region_px: int = 500,
                  angle: float | None = None):
    """Per-region boustrophedon runs (each region gets its own best angle)."""
    n, lab = cv2.connectedComponents((mask > 0).astype(np.uint8))
    runs, angles = [], []
    for k in range(1, n):
        reg = (lab == k).astype(np.uint8)
        if reg.sum() < min_region_px:
            continue
        a = best_sweep_angle(reg, spacing_px) if angle is None else angle
        angles.append(-a)
        runs += _sweep_runs(reg, a, spacing_px, min_run_px=spacing_px * 0.3,
                            gap_px=spacing_px * 0.5)
    return runs, angles


# ================================================================== metrics
@dataclass
class PathMetrics:
    distance_m: float
    flight_time_s: float
    n_waypoints: int
    n_turns: int
    total_turn_deg: float
    coverage_pct: float | None = None
    extra: dict = field(default_factory=dict)


def path_metrics(path_m: np.ndarray, alt_m: float, loiter_s: float = 0.0,
                 n_targets: int = 0, closed=True, fl: dict = FLIGHT) -> PathMetrics:
    """path_m: (k,2) metres, home first. Simple kinematic flight-time model:
    climb + cruise + per-waypoint stop/turn penalties + loiters + descent."""
    P = np.asarray(path_m, float)
    if closed and len(P) > 1:
        P = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1) if len(P) > 1 else np.zeros(0)
    dist = float(seg.sum())
    turns, tot = 0, 0.0
    for i in range(1, len(P) - 1):
        v1, v2 = P[i] - P[i - 1], P[i + 1] - P[i]
        if np.linalg.norm(v1) < 1e-6 or np.linalg.norm(v2) < 1e-6:
            continue
        ang = math.acos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1))
        tot += ang
        if ang > math.radians(15):
            turns += 1
    v = fl["cruise_speed_mps"]
    t = (alt_m / fl["climb_rate_mps"] + dist / v
         + max(len(P) - 2, 0) * v / fl["accel_mps2"]
         + tot * fl["turn_cost_s_per_rad"]
         + n_targets * loiter_s
         + alt_m / fl["descent_rate_mps"])
    return PathMetrics(round(dist, 1), round(t, 1), max(len(P) - 2, 0), turns,
                       round(math.degrees(tot), 1))


def coverage_of_mask(mask: np.ndarray, path_px: np.ndarray, swath_px: float,
                     closed=False) -> float:
    """% of target pixels inside the camera swath along the flown path (rasterised)."""
    if mask is None or not (mask > 0).any() or len(path_px) == 0:
        return 0.0
    cov = np.zeros(mask.shape, np.uint8)
    pts = np.round(np.asarray(path_px)).astype(np.int32)
    th = max(int(round(swath_px)), 1)
    if len(pts) == 1:
        cv2.circle(cov, tuple(pts[0]), th // 2, 255, -1)
    cv2.polylines(cov, [pts], closed, 255, th)
    return round(100.0 * float(((cov > 0) & (mask > 0)).sum()) / float((mask > 0).sum()), 1)


def coverage_of_points(mask: np.ndarray, waypoints_px: np.ndarray, swath_px: float) -> float:
    """% of target pixels seen from at least one waypoint (square nadir footprint)."""
    if mask is None or not (mask > 0).any() or len(waypoints_px) == 0:
        return 0.0
    cov = np.zeros(mask.shape, np.uint8)
    h = swath_px / 2
    for x, y in waypoints_px:
        cv2.rectangle(cov, (int(x - h), int(y - h)), (int(x + h), int(y + h)), 255, -1)
    return round(100.0 * float(((cov > 0) & (mask > 0)).sum()) / float((mask > 0).sum()), 1)

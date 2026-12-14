"""Route optimisation: home + targets as a travelling-salesman problem.

* distances: haversine (metres), see geo.distance_matrix
* initial tour: nearest neighbour from home
* improvement: 2-opt (reverse a segment whenever that shortens the tour) until no
  improving move exists (a local optimum)
* closed=True  -> the tour returns home (what the drone actually flies with RTL)
  closed=False -> open path home -> ... -> last target (the length the UAV-VLA
                  evaluation scripts report)
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .geo import distance_matrix


def tour_length(tour: list[int], D: np.ndarray, closed: bool = True) -> float:
    length = sum(D[tour[i], tour[i + 1]] for i in range(len(tour) - 1))
    if closed and len(tour) > 1:
        length += D[tour[-1], tour[0]]
    return float(length)


def nearest_neighbour(D: np.ndarray, start: int = 0) -> list[int]:
    n = len(D)
    tour, visited = [start], {start}
    while len(tour) < n:
        last = tour[-1]
        nxt = min((j for j in range(n) if j not in visited), key=lambda j: D[last, j])
        tour.append(nxt)
        visited.add(nxt)
    return tour


def two_opt(tour: list[int], D: np.ndarray, closed: bool = True, max_rounds: int = 1000) -> list[int]:
    """Classic 2-opt with the first node (home) fixed.

    Removing edges (a,b) and (c,d) and reconnecting as (a,c) and (b,d) is the same as
    reversing the segment b..c. For an open path the last node has no outgoing edge.
    """
    t = list(tour)
    n = len(t)
    if n < 4 and closed or n < 3:
        return t
    improved, rounds = True, 0
    while improved and rounds < max_rounds:
        improved, rounds = False, rounds + 1
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                a, b = t[i - 1], t[i]
                c = t[k]
                if k + 1 < n:
                    d = t[k + 1]
                    old = D[a, b] + D[c, d]
                    new = D[a, c] + D[b, d]
                elif closed:
                    d = t[0]
                    old = D[a, b] + D[c, d]
                    new = D[a, c] + D[b, d]
                else:                       # open path: segment runs to the end
                    old = D[a, b]
                    new = D[a, c]
                if new < old - 1e-9:
                    t[i:k + 1] = reversed(t[i:k + 1])
                    improved = True
    return t


@dataclass
class RouteResult:
    order: list[int]              # indices into the target list, in visiting order
    length_m: float               # length of the optimised route
    baseline_length_m: float      # targets visited in detection order
    nn_length_m: float            # nearest neighbour only
    closed: bool

    @property
    def improvement_pct(self) -> float:
        if self.baseline_length_m == 0:
            return 0.0
        return 100.0 * (self.baseline_length_m - self.length_m) / self.baseline_length_m


def plan_route(home: tuple[float, float], targets: list[tuple[float, float]],
               closed: bool = True, order: str = "shortest") -> RouteResult:
    """home and targets are (lat, lon). Returns the visiting order of the targets."""
    if not targets:
        return RouteResult([], 0.0, 0.0, 0.0, closed)
    pts = [home] + list(targets)
    D = distance_matrix(pts)
    baseline = list(range(len(pts)))                       # detection order
    if order in ("north_to_south", "south_to_north", "west_to_east", "east_to_west"):
        key = {"north_to_south": lambda i: -pts[i][0], "south_to_north": lambda i: pts[i][0],
               "west_to_east": lambda i: pts[i][1], "east_to_west": lambda i: -pts[i][1]}[order]
        tour = [0] + sorted(range(1, len(pts)), key=key)
        nn_len = tour_length(tour, D, closed)
    elif order == "as_listed":
        tour = baseline
        nn_len = tour_length(tour, D, closed)
    else:
        nn = nearest_neighbour(D, 0)
        nn_len = tour_length(nn, D, closed)
        tour = two_opt(nn, D, closed)
    return RouteResult([i - 1 for i in tour[1:]], tour_length(tour, D, closed),
                       tour_length(baseline, D, closed), nn_len, closed)


def path_length_m(points: list[tuple[float, float]], closed: bool = False) -> float:
    """Length of a polyline through (lat, lon) points in the given order."""
    if len(points) < 2:
        return 0.0
    D = distance_matrix(points)
    return tour_length(list(range(len(points))), D, closed)

"""Evaluation metrics.

* match_points: one-to-one matching of detections to ground truth within tau metres
  (Hungarian assignment on the distance matrix, pairs farther than tau are not allowed)
  -> TP, FP, FN, precision, recall, F1, mean localisation error
* knn_error_uavvla: EXACT re-implementation of the 'KNN' metric of the UAV-VLA
  evaluation script (archive/experiments/rmse_data.py): mean nearest-neighbour distance
  from A to B and from B to A, averaged; the home point is included in both lists.
* knn_rmse: the proposal's wording (RMS of each system point's distance to its nearest
  ground-truth point).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from .geo import distance_matrix


@dataclass
class MatchResult:
    tp: int
    fp: int
    fn: int
    distances_m: list

    @property
    def precision(self):
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self):
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self):
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def mean_error_m(self):
        return float(np.mean(self.distances_m)) if self.distances_m else float("nan")

    def __add__(self, o):
        return MatchResult(self.tp + o.tp, self.fp + o.fp, self.fn + o.fn,
                           self.distances_m + o.distances_m)


def match_points(pred: list[tuple[float, float]], gt: list[tuple[float, float]],
                 tau_m: float) -> MatchResult:
    """pred and gt are (lat, lon) lists."""
    if not pred or not gt:
        return MatchResult(0, len(pred), len(gt), [])
    D = distance_matrix(list(pred) + list(gt))[: len(pred), len(pred):]
    cost = np.where(D <= tau_m, D, 1e9)
    r, c = linear_sum_assignment(cost)
    dists = [float(D[i, j]) for i, j in zip(r, c) if D[i, j] <= tau_m]
    tp = len(dists)
    return MatchResult(tp, len(pred) - tp, len(gt) - tp, dists)


def _to_local_m(points):
    """Same flat-earth projection as the UAV-VLA scripts (111 320 m per degree)."""
    p = np.asarray(points, dtype=float)
    return np.c_[p[:, 0] * 111_320.0, p[:, 1] * 111_320.0 * np.cos(np.radians(p[:, 0]))]


def knn_error_uavvla(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    A, B = _to_local_m(a), _to_local_m(b)
    d1, _ = cKDTree(A).query(B)
    d2, _ = cKDTree(B).query(A)
    return float((d1.mean() + d2.mean()) / 2)


def knn_rmse(system: list[tuple[float, float]], gt: list[tuple[float, float]]) -> float:
    S, G = _to_local_m(system), _to_local_m(gt)
    d, _ = cKDTree(G).query(S)
    return float(np.sqrt(np.mean(d ** 2)))


def summary_stats(values):
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return dict(mean=float("nan"), median=float("nan"), max=float("nan"))
    return dict(mean=float(v.mean()), median=float(np.median(v)), max=float(v.max()))

"""Small classical classifiers in plain NumPy (no scikit-learn needed).

* ``GradientBoostedTrees``: gradient boosting of shallow regression trees on the logistic
  loss (Friedman 2001), with histogram split finding (features quantised to 32 bins, as
  in LightGBM) and row subsampling. Saved to / loaded from JSON, so the trained model is
  a readable text file in the repository.
* ``LogisticRegression``: standardised features, L2-regularised gradient descent. Used as
  the simpler baseline in the detector study.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


class GradientBoostedTrees:
    def __init__(self, n_trees=150, depth=3, lr=0.1, n_bins=32, min_leaf=20, subsample=0.8,
                 l2=1.0, seed=0):
        self.params = dict(n_trees=n_trees, depth=depth, lr=lr, n_bins=n_bins,
                           min_leaf=min_leaf, subsample=subsample, l2=l2, seed=seed)
        self.edges: list[np.ndarray] = []
        self.trees: list = []
        self.base = 0.0

    # ---------------------------------------------------------------- training
    def _bin(self, X):
        B = np.empty(X.shape, np.uint8)
        for j, e in enumerate(self.edges):
            B[:, j] = np.searchsorted(e, X[:, j], side="right")
        return B

    def fit(self, X, y, w=None):
        p = self.params
        rng = np.random.default_rng(p["seed"])
        X = np.asarray(X, np.float32)
        y = np.asarray(y, np.float64)
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        qs = np.linspace(0, 100, p["n_bins"] + 1)[1:-1]
        self.edges = [np.unique(np.percentile(X[:, j], qs)) for j in range(X.shape[1])]
        B = self._bin(X)
        p0 = np.clip(np.average(y, weights=w), 1e-4, 1 - 1e-4)
        self.base = float(np.log(p0 / (1 - p0)))
        F = np.full(len(y), self.base)
        self.trees = []
        for _ in range(p["n_trees"]):
            prob = _sigmoid(F)
            g, h = (prob - y) * w, prob * (1 - prob) * w      # gradient and Hessian
            idx = np.flatnonzero(rng.random(len(y)) < p["subsample"])
            tree = self._grow(B, g, h, idx, 0)
            self.trees.append(tree)
            F += p["lr"] * self._eval_tree(tree, B)
        return self

    def _grow(self, B, g, h, idx, depth):
        p = self.params
        G, H = g[idx].sum(), h[idx].sum()
        leaf = ["L", float(-G / (H + p["l2"]))]
        if depth >= p["depth"] or len(idx) < 2 * p["min_leaf"]:
            return leaf
        parent = G * G / (H + p["l2"])
        Bi, gi, hi = B[idx], g[idx], h[idx]
        best_gain, best = 0.0, None
        for j in range(B.shape[1]):
            cg = np.cumsum(np.bincount(Bi[:, j], gi, p["n_bins"]))[:-1]
            ch = np.cumsum(np.bincount(Bi[:, j], hi, p["n_bins"]))[:-1]
            cc = np.cumsum(np.bincount(Bi[:, j], minlength=p["n_bins"]))[:-1]
            ok = (cc >= p["min_leaf"]) & (len(idx) - cc >= p["min_leaf"])
            if not ok.any():
                continue
            gain = cg ** 2 / (ch + p["l2"]) + (G - cg) ** 2 / (H - ch + p["l2"]) - parent
            gain[~ok] = -1
            k = int(np.argmax(gain))
            if gain[k] > best_gain:
                best_gain, best = float(gain[k]), (j, k)
        if best is None:
            return leaf
        j, k = best
        left, right = idx[B[idx, j] <= k], idx[B[idx, j] > k]
        return ["S", j, k, self._grow(B, g, h, left, depth + 1),
                self._grow(B, g, h, right, depth + 1)]

    # ---------------------------------------------------------------- prediction
    @staticmethod
    def _eval_tree(tree, B):
        out = np.empty(len(B))
        stack = [(tree, np.arange(len(B)))]
        while stack:
            node, ix = stack.pop()
            if node[0] == "L":
                out[ix] = node[1]
                continue
            _, j, k, left, right = node
            m = B[ix, j] <= k
            stack.append((left, ix[m]))
            stack.append((right, ix[~m]))
        return out

    def decision_function(self, X):
        X = np.asarray(X, np.float32)
        if len(X) == 0:
            return np.zeros(0)
        B = self._bin(X)
        F = np.full(len(B), self.base)
        for t in self.trees:
            F += self.params["lr"] * self._eval_tree(t, B)
        return F

    def predict_proba(self, X):
        return _sigmoid(self.decision_function(X))

    def feature_importance(self) -> np.ndarray:
        """Number of splits on each feature, summed over all trees."""
        imp = np.zeros(len(self.edges))
        stack = list(self.trees)
        while stack:
            n = stack.pop()
            if n[0] == "S":
                imp[n[1]] += 1
                stack += [n[3], n[4]]
        return imp

    # ---------------------------------------------------------------- persistence
    def to_dict(self):
        return dict(type="GradientBoostedTrees", params=self.params, base=self.base,
                    edges=[e.tolist() for e in self.edges], trees=self.trees)

    @classmethod
    def from_dict(cls, d):
        m = cls(**d["params"])
        m.base = d["base"]
        m.edges = [np.asarray(e, np.float32) for e in d["edges"]]
        m.trees = d["trees"]
        return m


class LogisticRegression:
    def __init__(self, l2=1e-2, iters=300, lr=0.5):
        self.l2, self.iters, self.lr = l2, iters, lr

    def fit(self, X, y, w=None):
        X = np.asarray(X, float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        self.w, self.b = np.zeros(Z.shape[1]), 0.0
        for _ in range(self.iters):
            g = (_sigmoid(Z @ self.w + self.b) - y) * w
            self.w -= self.lr * (Z.T @ g / w.sum() + self.l2 * self.w)
            self.b -= self.lr * g.sum() / w.sum()
        return self

    def predict_proba(self, X):
        return _sigmoid(((np.asarray(X, float) - self.mu) / self.sd) @ self.w + self.b)


def save_model(path, model, **meta):
    Path(path).write_text(json.dumps(dict(model=model.to_dict(), **meta), separators=(",", ":")))


def load_model(path):
    d = json.loads(Path(path).read_text())
    return GradientBoostedTrees.from_dict(d["model"]), {k: v for k, v in d.items() if k != "model"}

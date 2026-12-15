"""Train and evaluate the building detector (proposals + boosted trees) honestly.

    python scripts/train_building_detector.py              # CV study + final model
    python scripts/train_building_detector.py --ablation   # also every proposal subset

Protocol
  * Ground truth: the human operator's building points (data/reference/human_coordinates.txt),
    images 1-30. A detection is correct if it is within 30 m of an unused GT point
    (one-to-one Hungarian matching), as in the README.
  * 5-fold cross-validation BY IMAGE (folds = ids 1,6,11,.. / 2,7,12,.. / ...). For each fold
    the classifier is trained on the 24 other images, and the NMS radius and score threshold
    are chosen by grid search on those same 24 training images. The 6 test images are never
    used for training or tuning. The held-out detections of the 5 folds are pooled and scored.
  * The two earlier detectors (bright mask, single top-hat) have no learned parts and are
    scored on the same 30 images.
  * Finally the classifier is retrained on all 30 images (operating point tuned on them)
    and saved to uavmission/models/building_gbt.json for the pipeline. Scores of that final
    model on these images would be in-sample, so the report uses the CV numbers only.

Writes outputs/building_detector_study.txt (+ .json) and the model file.
"""
import _path  # noqa: F401
import argparse
import json
import time
import numpy as np
from uavmission import config
from uavmission.boosting import GradientBoostedTrees, LogisticRegression, save_model
from uavmission.building_detector import (MODEL_PATH, SOURCES, candidates, feature_names,
                                          nms_order, region_features)
from uavmission.dataset import load_benchmark, load_reference_plans
from uavmission.evaluation import MatchResult, knn_error_uavvla, match_points
from uavmission.ipa_chain import run_ipa_chain

TAU_M = 30.0
POS_PX = 8.0               # a proposal is a positive example if its centre is <= 8 px from GT
NEG_KEEP = 0.15            # fraction of negative proposals used for training
RADII = (10, 14, 18, 22)
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)
CACHE = config.OUTPUT_DIR / "cache" / "building_ds"


# ------------------------------------------------------------------ data
def build_dataset(samples, gt_px):
    CACHE.mkdir(parents=True, exist_ok=True)
    ds = {}
    for s in samples:
        f = CACHE / f"{s.image_id}.npz"
        if f.exists():
            z = np.load(f)
            ds[s.image_id] = dict(X=z["X"], cen=z["cen"], src=z["src"], dmin=z["dmin"])
            continue
        t = time.perf_counter()
        ipa = run_ipa_chain(s.load())
        F = dict(ipa.feats)
        cands = candidates(F, ipa.enhanced)
        X, cen, _ = region_features(F, cands)
        g = gt_px[s.image_id]
        d = np.sqrt(((cen[:, None, :] - g[None]) ** 2).sum(-1)).min(1)
        src = np.array([c[0] for c in cands])
        np.savez_compressed(f, X=X, cen=cen, src=src, dmin=d)
        ds[s.image_id] = dict(X=X, cen=cen, src=src, dmin=d)
        print(f"  image {s.image_id:>2}: {len(cands):>5} proposals "
              f"({time.perf_counter() - t:.1f} s)", flush=True)
    return ds


# ------------------------------------------------------------------ scoring
class Scorer:
    def __init__(self, samples, gt):
        self.b = {s.image_id: s.bounds for s in samples}
        self.gt = gt

    def __call__(self, dets_px: dict, ids) -> dict:
        tot, knn = MatchResult(0, 0, 0, []), []
        for i in ids:
            b = self.b[i]
            pred = [b.pixel_to_gps(x, y) for x, y in dets_px.get(i, [])]
            tot = tot + match_points(pred, self.gt[i], TAU_M)
            home = b.home()
            knn.append(knn_error_uavvla([home] + self.gt[i], [home] + pred) if pred else np.nan)
        return dict(precision=round(tot.precision, 3), recall=round(tot.recall, 3),
                    f1=round(tot.f1, 3), tp=tot.tp, fp=tot.fp, fn=tot.fn,
                    knn_m=round(float(np.nanmean(knn)), 1),
                    loc_err_m=round(tot.mean_error_m, 1))


def select(d, sources):
    m = np.ones(len(d["src"]), bool) if sources is None else np.isin(d["src"], sources)
    return d["X"][m], d["cen"][m], d["dmin"][m]


def train(ds, ids, sources, kind="gbt"):
    parts = [select(ds[i], sources) for i in ids]
    X = np.vstack([p[0] for p in parts])
    y = (np.concatenate([p[2] for p in parts]) <= POS_PX).astype(float)
    keep = (y > 0) | (np.random.default_rng(0).random(len(y)) < NEG_KEEP)
    X, y = X[keep], y[keep]
    w = np.where(y > 0, np.sqrt((y == 0).sum() / max(y.sum(), 1)), 1.0)
    model = GradientBoostedTrees() if kind == "gbt" else LogisticRegression()
    return model.fit(X, y, w)


def tune(model, ds, ids, sources, score):
    S = {}
    for i in ids:
        X, c, _ = select(ds[i], sources)
        S[i] = (c, model.predict_proba(X) if len(X) else np.zeros(0))
    best = None
    for r in RADII:
        K = {i: nms_order(c, p, r, THRESHOLDS[0]) for i, (c, p) in S.items()}
        for t in THRESHOLDS:
            dets = {i: [tuple(c[k]) for k in K[i] if p[k] >= t] for i, (c, p) in S.items()}
            s = score(dets, ids)
            if best is None or s["f1"] > best[0]["f1"]:
                best = (s, int(r), float(t))
    return best


def cross_validate(ds, ids, score, sources=None, kind="gbt", verbose=True):
    folds = [ids[k::5] for k in range(5)]
    held = {}
    for k, test in enumerate(folds):
        tr = [i for i in ids if i not in test]
        model = train(ds, tr, sources, kind)
        s_tr, r, t = tune(model, ds, tr, sources, score)
        for i in test:
            X, c, _ = select(ds[i], sources)
            p = model.predict_proba(X) if len(X) else np.zeros(0)
            held[i] = [tuple(c[j]) for j in nms_order(c, p, r, t)]
        if verbose:
            print(f"    fold {k + 1}: tuned on train r={r} px t={t:.2f} (train F1 "
                  f"{s_tr['f1']}), test F1 {score(held, test)['f1']}", flush=True)
    return score(held, ids)


def baselines(samples, score):
    from uavmission.detectors.buildings import detect_buildings
    from uavmission.targets import extract_buildings
    old, th = {}, {}
    for s in samples:
        img = s.load()
        old[s.image_id] = [(d.x, d.y) for d in detect_buildings(img)]
        th[s.image_id] = [(d.x, d.y) for d in extract_buildings(run_ipa_chain(img),
                                                                dict(method="tophat")).detections]
    ids = [s.image_id for s in samples]
    return score(old, ids), score(th, ids)


def row(name, s):
    return (f"| {name} | {s['precision']:.2f} | {s['recall']:.2f} | {s['f1']:.2f} | "
            f"{s['tp']} / {s['fp']} / {s['fn']} | {s['knn_m']:.1f} m |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", action="store_true", help="also CV every proposal subset")
    ap.add_argument("--skip-baselines", action="store_true")
    a = ap.parse_args()
    plans = load_reference_plans(config.REFERENCE_DIR / "human_coordinates.txt")
    samples = [s for s in load_benchmark() if s.image_id in plans]
    gt = {s.image_id: plans[s.image_id]["points"] for s in samples}
    gt_px = {s.image_id: np.array([s.bounds.gps_to_pixel(*p) for p in gt[s.image_id]])
             for s in samples}
    ids = [s.image_id for s in samples]
    score = Scorer(samples, gt)

    print("1. Proposals and features for every image (cached in outputs/cache)")
    t0 = time.perf_counter()
    ds = build_dataset(samples, gt_px)
    n = sum(len(d["src"]) for d in ds.values())
    print(f"   {n} proposals, {sum((d['dmin'] <= POS_PX).sum() for d in ds.values())} positive")

    rows, results = [], {}
    if not a.skip_baselines:
        print("2. Earlier detectors (no learned parts) on the same 30 images")
        b_old, b_th = baselines(samples, score)
        results.update(bright_mask=b_old, single_tophat=b_th)
        rows += [row("Bright-mask rules (README v1 numbers)", b_old),
                 row("Single 61 px white top-hat rules (old GUI/CLI detector)", b_th)]
    configs = [("All proposals + boosted trees (adopted)", None, "gbt"),
               ("All proposals + logistic regression", None, "logistic")]
    if a.ablation:
        configs += [
            ("Single white top-hat (61 px) + boosted trees", ["wth61"], "gbt"),
            ("Multi-scale white top-hat + boosted trees", ["wth15", "wth31", "wth61"], "gbt"),
            ("+ black top-hat (dark roofs)", SOURCES[:6], "gbt"),
            ("+ Morphological Building Index", SOURCES[:7], "gbt"),
            ("MSER only + boosted trees", ["mser"], "gbt"),
        ]
    print("3. 5-fold cross-validation by image")
    for name, src, kind in configs:
        print(f"  {name}")
        s = cross_validate(ds, ids, score, src, kind)
        results[name] = s
        rows.append(row(name, s))
        print(f"    -> {s}")

    print("4. Final model on all 30 images -> " + str(MODEL_PATH))
    model = train(ds, ids, None, "gbt")
    s_in, r, t = tune(model, ds, ids, None, score)
    imp = model.feature_importance()
    names = feature_names()
    top = [names[j] for j in np.argsort(-imp)[:15]]
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_model(MODEL_PATH, model, operating_point=dict(nms_radius_px=r, threshold=t),
               feature_names=names, trained_on_images=ids, positive_radius_px=POS_PX,
               cv_heldout=results.get(configs[0][0]))
    print(f"   operating point: NMS radius {r} px, threshold {t:.2f}; most used features: {top}")

    lines = ["# Building detector study (5-fold CV by image, held-out scores)", "",
             f"Match radius {TAU_M:g} m, one-to-one. Ground truth: human operator, images 1-30 "
             f"({sum(len(v) for v in gt.values())} points).", "",
             "| Detector | Precision | Recall | F1 | TP / FP / FN | KNN error |",
             "|---|---|---|---|---|---|"] + rows + [
             "", f"Final model: NMS radius {r} px, threshold {t:.2f}.",
             f"Most used features: {', '.join(top)}.",
             f"Total time {time.perf_counter() - t0:.0f} s."]
    out = config.OUTPUT_DIR / "building_detector_study.txt"
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps(results, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Tests for the IPA chain, the planners and the full pipeline (python -m pytest -q tests)."""
import os
import sys
os.environ["GEMINI_API_KEY"] = ""      # tests are offline and deterministic
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import itertools
import numpy as np
import cv2
from uavmission import planner as PL
from uavmission.command_parser import parse_command
from uavmission.geo import GeoBounds
from uavmission.ipa_chain import run_ipa_chain, guided_filter
from uavmission.mission import read_waypoints
from uavmission.mission_pipeline import run

B = GeoBounds(42.88093888888889, -85.41462222222223, 42.87416666666667, -85.40518055555556)


def scene():
    """Synthetic 512x512 'satellite' image: tan field, two white roofs, a pond, a road."""
    rng = np.random.default_rng(0)
    img = np.full((512, 512, 3), (140, 165, 180), np.uint8)          # tan field (BGR)
    img = cv2.add(img, rng.integers(0, 12, img.shape, dtype=np.uint8))
    cv2.line(img, (0, 300), (511, 300), (150, 150, 150), 5)           # grey road
    cv2.rectangle(img, (100, 100), (140, 130), (245, 245, 245), -1)   # roofs
    cv2.rectangle(img, (350, 380), (400, 420), (240, 240, 240), -1)
    cv2.ellipse(img, (380, 150), (45, 30), 0, 0, 360, (90, 60, 30), -1)  # pond
    return img


def test_parser_new_classes_and_modes():
    r = parse_command("Survey the forest at 60 m")
    assert r.classes == ["vegetation"] and r.mode_for("vegetation") == "area"
    assert parse_command("follow the roads").mode_for("road") == "lines"
    r = parse_command("fly over the buildings")
    assert r.classes == ["building"] and r.mode_for("building") == "points"
    assert parse_command("map all fields").mode_for("field") == "area"


def test_ipa_chain_keeps_shapes_and_saves_stages():
    res = run_ipa_chain(scene())
    assert res.enhanced.shape == (512, 512, 3)
    for k in ("B1_nlm_denoised", "B3_homomorphic", "B5_clahe", "R1_hessian_ridge_sato",
              "G5_slic_superpixels"):
        assert k in res.stages
    assert len(res.stages) >= 25


def test_guided_filter_preserves_step_edge():
    I = np.zeros((40, 40), np.float32); I[:, 20:] = 1.0
    q = guided_filter(I, I, 4, 1e-4)
    assert q[20, 10] < 0.05 and q[20, 30] > 0.95


def test_or_opt_and_2opt_reach_brute_force_optimum():
    rng = np.random.default_rng(3)
    for _ in range(5):
        X = rng.uniform(0, 1000, (7, 2))
        D = PL.dist_matrix(X)
        best = min(PL.tour_len([0, *p], D) for p in itertools.permutations(range(1, 7)))
        t = PL.or_opt(PL.two_opt(PL.nearest_neighbour(D), D), D)
        assert PL.tour_len(t, D) <= best * 1.05


def test_footprint_clustering_merges_close_targets():
    P = np.array([[0, 0], [10, 0], [500, 500], [505, 505]], float)
    C, groups = PL.cluster_by_footprint(P, 50)
    assert len(C) == 2 and sorted(len(g) for g in groups) == [2, 2]


def test_boustrophedon_covers_a_rectangle():
    m = np.zeros((300, 300), np.uint8); m[50:250, 40:260] = 255
    runs, _ = PL.coverage_runs(m, 40)
    order = PL.route_segments(np.array([0, 0]), runs, True)
    path = np.array([np.array([0, 0])] + [p for a, b in order for p in (a, b)])
    assert PL.coverage_of_mask(m, path, 40) > 95


def test_full_pipeline_writes_valid_waypoints(tmp_path):
    # a real benchmark image: the trained building detector is meant for real roofs
    from uavmission.dataset import get_sample
    s = get_sample(14)
    b = s.bounds
    rep = run(s.load(), b, "fly over the buildings at 70 m", tmp_path, "t", save_ipa=False)
    rows = read_waypoints(rep["files"]["waypoints"])
    assert rows[1]["cmd"] == 22 and rows[1]["alt"] == 70
    assert rows[-1]["cmd"] == 20                         # return to launch
    assert rep["detections"]["building"]["count"] >= 8
    for r in rows[2:-1]:                                  # all waypoints inside the image
        assert b.se_lat <= r["lat"] <= b.nw_lat and b.nw_lon <= r["lon"] <= b.se_lon
    assert (tmp_path / "2_route.png").exists() and (tmp_path / "report.md").exists()

"""Unit tests. Run:  python -m pytest -q tests     (or: python tests/test_core.py)"""
import os
import sys
os.environ["GEMINI_API_KEY"] = ""      # tests are offline and deterministic
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import itertools
import numpy as np
from uavmission.command_parser import parse_command
from uavmission.detectors import detect_roundabouts, detect_water
from uavmission.evaluation import match_points, knn_error_uavvla
from uavmission.geo import GeoBounds, haversine_m, distance_matrix
from uavmission.mission import write_waypoints, read_waypoints
from uavmission.route import plan_route, tour_length, nearest_neighbour, two_opt
from synthetic import roundabout_scene, pond_scene

B = GeoBounds(42.88093888888889, -85.41462222222223, 42.87416666666667, -85.40518055555556)


def test_pixel_gps_roundtrip():
    for x, y in [(0, 0), (512, 512), (100.5, 333.25)]:
        lat, lon = B.pixel_to_gps(x, y)
        x2, y2 = B.gps_to_pixel(lat, lon)
        assert abs(x - x2) < 1e-6 and abs(y - y2) < 1e-6
    assert B.pixel_to_gps(0, 0) == (B.nw_lat, B.nw_lon)


def test_image_scale_is_about_1_5_m_per_px():
    mx, my = B.metres_per_pixel()
    assert 1.4 < mx < 1.6 and 1.4 < my < 1.6


def test_haversine_known_value():
    # one degree of latitude is ~111.2 km on a 6371 km sphere
    assert abs(haversine_m(0, 0, 1, 0) - 111_194.9) < 1.0


def test_two_opt_never_worse_than_nn_and_matches_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(20):
        pts = [B.pixel_to_gps(*xy) for xy in rng.uniform(0, 512, (7, 2))]
        D = distance_matrix(pts)
        nn = nearest_neighbour(D)
        opt = two_opt(nn, D)
        assert tour_length(opt, D) <= tour_length(nn, D) + 1e-6
        best = min(tour_length([0, *p], D) for p in itertools.permutations(range(1, 7)))
        assert tour_length(opt, D) <= best * 1.10       # 2-opt is within 10 % here


def test_route_visits_every_target_once():
    pts = [B.pixel_to_gps(x, y) for x, y in [(400, 400), (60, 60), (300, 50), (50, 400)]]
    r = plan_route(B.home(), pts)
    assert sorted(r.order) == [0, 1, 2, 3]
    assert r.length_m <= r.baseline_length_m + 1e-6


def test_parser():
    r = parse_command("Fly over all lakes and roundabouts at 80 m, hover 10 seconds, don't return")
    assert r.classes == ["water", "roundabout"]
    assert r.altitude_m == 80 and r.loiter_s == 10 and not r.return_home
    assert parse_command("inspect the houses at 300 ft").altitude_m == 300 * 0.3048
    assert parse_command("go somewhere").classes == []


def test_waypoint_file_roundtrip(tmp_path=Path("/tmp")):
    f = write_waypoints(tmp_path / "t.waypoints", (42.88, -85.41), [(42.879, -85.409)], 90)
    rows = read_waypoints(f)
    assert [r["cmd"] for r in rows] == [16, 22, 16, 20]
    assert rows[2]["alt"] == 90 and abs(rows[2]["lat"] - 42.879) < 1e-9
    assert f.read_text().startswith("QGC WPL 110")


def test_matching_and_knn():
    gt = [B.pixel_to_gps(100, 100), B.pixel_to_gps(300, 300)]
    pred = [B.pixel_to_gps(103, 100), B.pixel_to_gps(450, 450)]
    m = match_points(pred, gt, 15)
    assert (m.tp, m.fp, m.fn) == (1, 1, 1)
    assert knn_error_uavvla(gt, gt) == 0


def test_detectors_on_synthetic_scenes():
    w = detect_water(pond_scene())
    assert len(w) == 2
    rb = detect_roundabouts(roundabout_scene())
    found = {(round(d.x / 10), round(d.y / 10)) for d in rb}
    assert len(rb) == 2 and (18, 20) in found and (38, 33) in found


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)


def test_island_pass_finds_a_sharp_roundabout_at_its_real_scale():
    from synthetic import sharp_roundabout_scene
    img = sharp_roundabout_scene()
    rb = detect_roundabouts(img, gsd_m=0.12)
    assert len(rb) == 1 and abs(rb[0].x - 420) < 10 and abs(rb[0].y - 460) < 10

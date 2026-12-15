"""Tests for GeoTIFF input, the NumPy classifier and the building detector parts."""
import os
import sys
os.environ["GEMINI_API_KEY"] = ""      # tests are offline and deterministic
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import cv2
import numpy as np
import pytest
from uavmission.boosting import GradientBoostedTrees, load_model, save_model
from uavmission.building_detector import nms_order, morphological_building_index
from uavmission.geo import GeoBounds, haversine_m
from uavmission.geotiff import (_TransverseMercator, affine_from_corners, is_geotiff,
                                read_geotiff, write_geotiff)
from uavmission.mission import read_waypoints

B = GeoBounds(42.88093888888889, -85.41462222222223, 42.87416666666667, -85.40518055555556)


def _img(w=512, h=512):
    rng = np.random.default_rng(0)
    img = rng.integers(60, 200, (h, w, 3), dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (140, 130), (245, 245, 245), -1)
    return img


def test_transverse_mercator_known_value_and_roundtrip():
    tm = _TransverseMercator(15)                      # UTM zone 33
    x, y = tm.forward(42.0, 15.0)
    assert abs(x - 500000.0) < 1e-6 and abs(y - 4649776.22) < 0.01
    lat, lon = tm.inverse(*tm.forward(42.3, 16.7))
    assert abs(lat - 42.3) < 1e-8 and abs(lon - 16.7) < 1e-8


def test_wgs84_geotiff_matches_corner_georeference(tmp_path):
    img = _img()
    p = write_geotiff(tmp_path / "a.tif", img, affine_from_corners(
        B.nw_lat, B.nw_lon, B.se_lat, B.se_lon, 512, 512), epsg=4326)
    assert is_geotiff(p)
    im, g = read_geotiff(p, target_gsd_m=None)
    assert np.array_equal(im, img)
    for x, y in [(0, 0), (100.5, 333.25), (512, 512)]:
        a, b = B.pixel_to_gps(x, y), g.pixel_to_gps(x, y)
        assert abs(a[0] - b[0]) < 1e-10 and abs(a[1] - b[1]) < 1e-10
    assert np.allclose(B.home(), g.home())


def test_pixel_is_point_is_shifted_half_a_pixel(tmp_path):
    aff = affine_from_corners(B.nw_lat, B.nw_lon, B.se_lat, B.se_lon, 512, 512)
    p = write_geotiff(tmp_path / "p.tif", _img(), aff, epsg=4326, pixel_is_point=True)
    _, g = read_geotiff(p, target_gsd_m=None)
    assert np.allclose(g.affine, aff, atol=1e-12)


def test_utm_geotiff_roundtrip_and_resampling(tmp_path):
    tm = _TransverseMercator(-87)                     # UTM 16N, as for the benchmark
    e0, n0 = tm.forward(B.nw_lat, B.nw_lon)
    aff = (0.75, 0.0, float(e0), 0.0, -0.75, float(n0))
    p = write_geotiff(tmp_path / "u.tif", _img(1000, 900), aff, epsg=32616)
    im, g = read_geotiff(p, target_gsd_m=None)
    assert g.crs.epsg == 32616 and im.shape[:2] == (900, 1000)
    lat, lon = g.pixel_to_gps(0, 0)
    assert haversine_m(lat, lon, B.nw_lat, B.nw_lon) < 0.01
    x, y = g.gps_to_pixel(*g.pixel_to_gps(321.5, 654.25))
    assert abs(x - 321.5) < 1e-3 and abs(y - 654.25) < 1e-3     # < 1 mm
    mx, my = g.metres_per_pixel()
    assert abs(mx - 0.75) < 0.01 and abs(my - 0.75) < 0.01
    # resampled to 1.5 m/px: half the size, same ground position for the same place
    im2, g2 = read_geotiff(p)
    h2, w2 = im2.shape[:2]
    assert abs(h2 - 450) <= 2 and abs(w2 - 500) <= 2 and (g2.width, g2.height) == (w2, h2)
    a, b = g.pixel_to_gps(400, 300), g2.pixel_to_gps(400 * w2 / 1000, 300 * h2 / 900)
    assert haversine_m(*a, *b) < 0.01


def test_plain_tiff_is_not_a_geotiff(tmp_path):
    p = tmp_path / "plain.tif"
    cv2.imwrite(str(p), _img(64, 64))
    assert not is_geotiff(p)
    with pytest.raises(ValueError):
        read_geotiff(p)


def test_pipeline_on_a_utm_geotiff(tmp_path):
    from test_pipeline import scene
    from uavmission.mission_pipeline import run
    tm = _TransverseMercator(-87)
    e0, n0 = tm.forward(B.nw_lat, B.nw_lon)
    p = write_geotiff(tmp_path / "s.tif", scene(), (1.5, 0.0, float(e0), 0.0, -1.5, float(n0)),
                      epsg=32616)
    img, geo = read_geotiff(p)
    rep = run(img, geo, "visit the lakes", tmp_path / "out", "g", save_ipa=False)
    assert rep["image"]["georef"]["crs"].startswith("EPSG:32616")
    rows = read_waypoints(rep["files"]["waypoints"])
    corners = geo.corners()
    for r in rows[2:-1]:
        assert min(c[0] for c in corners) <= r["lat"] <= max(c[0] for c in corners)
        assert min(c[1] for c in corners) <= r["lon"] <= max(c[1] for c in corners)


def test_boosted_trees_learn_xor_and_save(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (3000, 3)).astype(np.float32)
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(float)
    m = GradientBoostedTrees(n_trees=60, depth=3).fit(X, y)
    acc = ((m.predict_proba(X) > 0.5) == y).mean()
    assert acc > 0.95
    save_model(tmp_path / "m.json", m, operating_point=dict(threshold=0.5))
    m2, meta = load_model(tmp_path / "m.json")
    assert np.allclose(m.predict_proba(X), m2.predict_proba(X))
    assert meta["operating_point"]["threshold"] == 0.5


def test_nms_keeps_best_per_cluster():
    c = np.array([[0, 0], [3, 0], [50, 50], [52, 50]], np.float32)
    s = np.array([0.6, 0.9, 0.4, 0.8])
    assert list(nms_order(c, s, 10)) == [1, 3]
    assert list(nms_order(c, s, 10, 0.85)) == [1]


def test_mbi_responds_to_a_compact_bright_roof():
    img = np.full((120, 120), 80, np.uint8)
    cv2.rectangle(img, (50, 50), (65, 62), 220, -1)                    # roof
    cv2.line(img, (0, 100), (119, 100), 220, 3)                          # long road
    M = morphological_building_index(img)
    assert M[56, 57] > M[100, 60] and M[56, 57] > 10 * (M[20, 20] + 1)

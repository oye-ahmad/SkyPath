"""Make sample GeoTIFFs from a benchmark image, to try the GeoTIFF input path.

    python scripts/make_sample_geotiffs.py --image 14

Writes data/samples/<id>_wgs84.tif  (EPSG:4326, the image as it is, georeferenced
                                      from its corner coordinates)
   and data/samples/<id>_utm.tif    (re-projected to its WGS 84 / UTM zone at 1.0 m/px,
                                      i.e. a projected, finer raster like real orthophotos)
Both should give the same lat/lon waypoints (within a pixel or two) when planned with
    python scripts/plan.py --image-file data/samples/14_utm.tif --command "fly over the buildings"
"""
import _path  # noqa: F401
import argparse
import math
import cv2
import numpy as np
from uavmission import config
from uavmission.dataset import get_sample
from uavmission.geotiff import _TransverseMercator, affine_from_corners, write_geotiff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=int, default=14)
    ap.add_argument("--utm-gsd", type=float, default=1.0)
    a = ap.parse_args()
    s = get_sample(a.image)
    img, b = s.load(), s.bounds
    out = config.DATA_DIR / "samples"
    out.mkdir(parents=True, exist_ok=True)

    p1 = write_geotiff(out / f"{a.image}_wgs84.tif", img,
                       affine_from_corners(b.nw_lat, b.nw_lon, b.se_lat, b.se_lon,
                                           b.width, b.height), epsg=4326)

    # re-project to UTM: for every output pixel, UTM -> lat/lon -> source pixel (remap)
    zone = int(math.floor((b.nw_lon + 180) / 6)) + 1
    north = b.nw_lat >= 0
    epsg = (32600 if north else 32700) + zone
    tm = _TransverseMercator(-183 + 6 * zone, fn=0.0 if north else 10_000_000.0)
    lat_c = [b.nw_lat, b.nw_lat, b.se_lat, b.se_lat]
    lon_c = [b.nw_lon, b.se_lon, b.nw_lon, b.se_lon]
    E, N = tm.forward(np.array(lat_c), np.array(lon_c))
    g = a.utm_gsd
    e0, n0 = math.floor(E.min()), math.ceil(N.max())
    W, H = int((E.max() - e0) / g), int((n0 - N.min()) / g)
    xs, ys = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    lat, lon = tm.inverse(e0 + xs * g, n0 - ys * g)
    mapx = ((lon - b.nw_lon) / (b.se_lon - b.nw_lon) * b.width - 0.5).astype(np.float32)
    mapy = ((lat - b.nw_lat) / (b.se_lat - b.nw_lat) * b.height - 0.5).astype(np.float32)
    utm = cv2.remap(img, mapx, mapy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0))
    p2 = write_geotiff(out / f"{a.image}_utm.tif", utm, (g, 0.0, e0, 0.0, -g, n0), epsg=epsg)
    print(f"wrote {p1}\n      {p2}  (EPSG:{epsg}, {W}x{H} px at {g} m/px)")


if __name__ == "__main__":
    main()

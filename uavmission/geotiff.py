"""GeoTIFF input: read the pixels and take the georeferencing from the file itself.

    img, geo = read_geotiff("scene.tif")          # BGR uint8 image + georeference
    lat, lon = geo.pixel_to_gps(x, y)              # exact, through the file's affine + CRS

The georeference comes from the GeoTIFF tags (affine transform + coordinate reference
system), so no corner CSV is needed and rotated or projected rasters (UTM, Web Mercator)
are handled exactly instead of by linear interpolation of lat/lon corners.

Reading uses rasterio when it is installed and importable, otherwise the pure-Python
``tifffile`` package plus a small built-in GeoKey parser. Without pyproj, the built-in
projections are WGS84 geographic (EPSG 4326 and other lat/lon CRSs), Web Mercator
(EPSG 3857) and WGS84 / NAD83 UTM zones (EPSG 326xx, 327xx, 269xx); pyproj (when
importable) adds every other CRS.

The building detector was trained at the benchmark's ground resolution (about 1.5 m per
pixel), so ``read_geotiff`` resamples the raster to ``target_gsd_m`` and caps its size;
the georeference is rescaled with it.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np
from .config import HOME_FRACTION
from .geo import haversine_m

GEOTIFF_SUFFIXES = (".tif", ".tiff", ".gtif", ".geotiff")
DEFAULT_GSD_M = 1.5          # ground resolution of the benchmark (what the detector expects)
MAX_SIDE_PX = 2048           # keeps the IPA chain at a few seconds per image


# ================================================================== projections
_WGS84_A, _WGS84_F = 6378137.0, 1 / 298.257223563


class _TransverseMercator:
    """Snyder (1987) transverse Mercator series, millimetre-accurate within a UTM zone."""

    def __init__(self, lon0_deg, k0=0.9996, fe=500000.0, fn=0.0, a=_WGS84_A, f=_WGS84_F):
        self.lon0, self.k0, self.fe, self.fn, self.a = math.radians(lon0_deg), k0, fe, fn, a
        self.e2 = f * (2 - f)
        self.ep2 = self.e2 / (1 - self.e2)

    def _m(self, phi):
        e2 = self.e2
        return self.a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
                         - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * phi)
                         + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * phi)
                         - (35 * e2 ** 3 / 3072) * np.sin(6 * phi))

    def forward(self, lat, lon):
        phi, lam = np.radians(lat), np.radians(lon)
        e2, ep2, k0 = self.e2, self.ep2, self.k0
        N = self.a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
        T, C = np.tan(phi) ** 2, ep2 * np.cos(phi) ** 2
        A = (lam - self.lon0) * np.cos(phi)
        x = k0 * N * (A + (1 - T + C) * A ** 3 / 6 + (5 - 18 * T + T ** 2 + 72 * C - 58 * ep2) * A ** 5 / 120)
        y = k0 * (self._m(phi) + N * np.tan(phi) * (A ** 2 / 2 + (5 - T + 9 * C + 4 * C ** 2) * A ** 4 / 24
                                                   + (61 - 58 * T + T ** 2 + 600 * C - 330 * ep2) * A ** 6 / 720))
        return x + self.fe, y + self.fn

    def inverse(self, x, y):
        e2, ep2, k0, a = self.e2, self.ep2, self.k0, self.a
        x, y = np.asarray(x, float) - self.fe, np.asarray(y, float) - self.fn
        mu = (y / k0) / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
        e1 = (1 - np.sqrt(1 - e2)) / (1 + np.sqrt(1 - e2))
        phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu)
                + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
                + (151 * e1 ** 3 / 96) * np.sin(6 * mu) + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
        N1 = a / np.sqrt(1 - e2 * np.sin(phi1) ** 2)
        R1 = a * (1 - e2) / (1 - e2 * np.sin(phi1) ** 2) ** 1.5
        T1, C1 = np.tan(phi1) ** 2, ep2 * np.cos(phi1) ** 2
        D = x / (N1 * k0)
        lat = phi1 - (N1 * np.tan(phi1) / R1) * (
            D ** 2 / 2 - (5 + 3 * T1 + 10 * C1 - 4 * C1 ** 2 - 9 * ep2) * D ** 4 / 24
            + (61 + 90 * T1 + 298 * C1 + 45 * T1 ** 2 - 252 * ep2 - 3 * C1 ** 2) * D ** 6 / 720)
        lon = self.lon0 + (D - (1 + 2 * T1 + C1) * D ** 3 / 6
                           + (5 - 2 * C1 + 28 * T1 - 3 * C1 ** 2 + 8 * ep2 + 24 * T1 ** 2) * D ** 5 / 120) / np.cos(phi1)
        return np.degrees(lat), np.degrees(lon)


class CRS:
    """Minimal coordinate reference system: lat/lon <-> CRS coordinates."""

    def __init__(self, epsg: int | None, geographic: bool, name: str, wkt: str | None = None):
        self.epsg, self.geographic, self.name, self.wkt = epsg, geographic, name, wkt
        self._fwd = self._inv = None
        if geographic:
            self._fwd = lambda lat, lon: (np.asarray(lon, float), np.asarray(lat, float))
            self._inv = lambda x, y: (np.asarray(y, float), np.asarray(x, float))
        elif epsg in (3857, 900913, 3785):
            R = _WGS84_A
            self._fwd = lambda lat, lon: (R * np.radians(lon),
                                          R * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)))
            self._inv = lambda x, y: (np.degrees(2 * np.arctan(np.exp(np.asarray(y) / R)) - np.pi / 2),
                                      np.degrees(np.asarray(x) / R))
        elif epsg and (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760 or 26901 <= epsg <= 26923):
            zone = epsg % 100
            south = 32701 <= epsg <= 32760
            tm = _TransverseMercator(-183 + 6 * zone, fn=10_000_000.0 if south else 0.0)
            self._fwd = lambda lat, lon: tm.forward(lat, lon)
            self._inv = lambda x, y: tm.inverse(x, y)
        else:
            self._use_pyproj()

    def _use_pyproj(self):
        try:
            from pyproj import CRS as PCRS, Transformer
            src = PCRS.from_epsg(self.epsg) if self.epsg else PCRS.from_wkt(self.wkt)
            to_ll = Transformer.from_crs(src, 4326, always_xy=True)
            from_ll = Transformer.from_crs(4326, src, always_xy=True)
            self._fwd = lambda lat, lon: from_ll.transform(lon, lat)
            self._inv = lambda x, y: tuple(reversed(to_ll.transform(x, y)))
        except Exception as e:      # pyproj missing or blocked
            raise ValueError(
                f"Coordinate system {self.name} is not built in and pyproj is not available "
                f"({type(e).__name__}). Re-project the GeoTIFF to EPSG:4326, EPSG:3857 or a "
                "UTM zone (e.g. gdalwarp -t_srs EPSG:4326 in.tif out.tif).") from None

    def to_latlon(self, x, y):
        return self._inv(x, y)

    def from_latlon(self, lat, lon):
        return self._fwd(lat, lon)


# ================================================================== georeference
@dataclass
class GeoTransform:
    """Pixel (col x, row y) -> CRS through a GDAL-style affine transform
    X = c + a*x + b*y,  Y = f + d*x + e*y  (pixel corner convention), then CRS -> lat/lon.

    Offers the same interface as ``geo.GeoBounds`` (pixel_to_gps, gps_to_pixel, home,
    metres_per_pixel, size_m, nw_lat ... se_lon) so the planner can use either."""
    affine: tuple                   # (a, b, c, d, e, f)
    crs: CRS
    width: int
    height: int
    source: str = ""
    info: dict = field(default_factory=dict)

    def pixel_to_crs(self, x, y):
        a, b, c, d, e, f = self.affine
        return c + a * x + b * y, f + d * x + e * y

    def crs_to_pixel(self, X, Y):
        a, b, c, d, e, f = self.affine
        det = a * e - b * d
        X, Y = X - c, Y - f
        return (e * X - b * Y) / det, (-d * X + a * Y) / det

    def pixel_to_gps(self, x, y):
        lat, lon = self.crs.to_latlon(*self.pixel_to_crs(x, y))
        return float(lat), float(lon)

    def gps_to_pixel(self, lat, lon):
        X, Y = self.crs.from_latlon(lat, lon)
        x, y = self.crs_to_pixel(float(X), float(Y))
        return float(x), float(y)

    def home(self, frac: float = HOME_FRACTION):
        return self.pixel_to_gps(frac * self.width, frac * self.height)

    def size_m(self):
        nw, ne = self.pixel_to_gps(0, 0), self.pixel_to_gps(self.width, 0)
        sw = self.pixel_to_gps(0, self.height)
        return haversine_m(*nw, *ne), haversine_m(*nw, *sw)

    def metres_per_pixel(self):
        w, h = self.size_m()
        return w / self.width, h / self.height

    def corners(self):
        """lat/lon of the four image corners: NW, NE, SE, SW (top-left clockwise)."""
        W, H = self.width, self.height
        return [self.pixel_to_gps(x, y) for x, y in ((0, 0), (W, 0), (W, H), (0, H))]

    # bounding box in lat/lon, for reports and the GUI (the planner never uses these)
    @property
    def nw_lat(self):
        return max(p[0] for p in self.corners())

    @property
    def se_lat(self):
        return min(p[0] for p in self.corners())

    @property
    def nw_lon(self):
        return min(p[1] for p in self.corners())

    @property
    def se_lon(self):
        return max(p[1] for p in self.corners())

    def scaled(self, sx: float, sy: float, width: int, height: int) -> "GeoTransform":
        """Georeference of the same raster resampled by sx, sy (new pixel = old / s)."""
        a, b, c, d, e, f = self.affine
        return GeoTransform((a / sx, b / sy, c, d / sx, e / sy, f), self.crs, width, height,
                            self.source, dict(self.info))

    def describe(self) -> str:
        mx, my = self.metres_per_pixel()
        return (f"{self.crs.name}, {self.width}x{self.height} px, {mx:.2f} x {my:.2f} m/px, "
                f"NW corner {self.corners()[0][0]:.6f}, {self.corners()[0][1]:.6f}")


# ================================================================== reading
_GEOGCS_NAMES = {4326: "WGS 84", 4269: "NAD83", 4258: "ETRS89", 4979: "WGS 84 (3D)"}


def _crs_from_geokeys(keys: dict, ascii_params: str = "") -> CRS:
    model = keys.get(1024)                       # 1 projected, 2 geographic
    proj = keys.get(3072)
    geog = keys.get(2048)
    if model == 2 or (model is None and proj is None):
        code = geog if isinstance(geog, int) and geog != 32767 else 4326
        return CRS(code, True, f"EPSG:{code} ({_GEOGCS_NAMES.get(code, 'geographic lat/lon')})")
    if isinstance(proj, int) and proj != 32767:
        name = f"EPSG:{proj}"
        if 32601 <= proj <= 32660:
            name += f" (WGS 84 / UTM {proj % 100}N)"
        elif 32701 <= proj <= 32760:
            name += f" (WGS 84 / UTM {proj % 100}S)"
        elif proj == 3857:
            name += " (Web Mercator)"
        return CRS(proj, False, name)
    raise ValueError("The GeoTIFF uses a user-defined projection that SkyPath cannot read "
                     "without rasterio/pyproj. Re-project it to EPSG:4326 or a UTM zone.")


def _parse_geokeys(directory) -> dict:
    d = list(map(int, directory))
    keys = {}
    for i in range(int(d[3])):
        key, loc, count, value = d[4 + 4 * i: 8 + 4 * i]
        keys[key] = value if loc == 0 else (loc, count, value)
    return keys


def _affine_from_tags(tags: dict, keys: dict) -> tuple:
    if 34264 in tags:                           # ModelTransformationTag (4x4, row-major)
        m = list(map(float, tags[34264]))
        a, b, c, d, e, f = m[0], m[1], m[3], m[4], m[5], m[7]
    elif 33550 in tags and 33922 in tags:      # ModelPixelScale + ModelTiepoint
        sx, sy = float(tags[33550][0]), float(tags[33550][1])
        tp = list(map(float, tags[33922]))
        i, j, X, Y = tp[0], tp[1], tp[3], tp[4]
        a, b, d, e = sx, 0.0, 0.0, -sy
        c, f = X - i * sx, Y + j * sy
    else:
        raise ValueError("This TIFF has no georeferencing tags (not a GeoTIFF). Use "
                         "--corners, or export it as a GeoTIFF.")
    if keys.get(1025) == 2:                     # PixelIsPoint: tie point = pixel centre
        c, f = c - 0.5 * a - 0.5 * b, f - 0.5 * d - 0.5 * e
    return (a, b, c, d, e, f)


def _read_with_tifffile(path: Path):
    import tifffile
    with tifffile.TiffFile(str(path)) as tf:
        page = tf.pages[0]
        tags = {t.code: t.value for t in page.tags.values()}
        arr = page.asarray()
    if 34735 not in tags and 34264 not in tags and 33922 not in tags:
        raise ValueError("This TIFF has no georeferencing tags (not a GeoTIFF). Use "
                         "--corners, or export it as a GeoTIFF.")
    keys = _parse_geokeys(tags[34735]) if 34735 in tags else {}
    crs = _crs_from_geokeys(keys, tags.get(34737, ""))
    if arr.ndim == 3 and arr.shape[0] in (1, 2, 3, 4) and arr.shape[-1] > 4:
        arr = np.moveaxis(arr, 0, -1)          # planar (bands, rows, cols) -> interleaved
    return arr, _affine_from_tags(tags, keys), crs, "tifffile"


def _read_with_rasterio(path: Path):
    import rasterio
    with rasterio.open(str(path)) as ds:
        if ds.crs is None:
            raise ValueError("This TIFF has no coordinate reference system (not a GeoTIFF).")
        arr = ds.read()
        t = ds.transform
        epsg = ds.crs.to_epsg()
        crs = CRS(epsg, bool(ds.crs.is_geographic), f"EPSG:{epsg}" if epsg else ds.crs.to_string(),
                  None if epsg else ds.crs.to_wkt())
    arr = np.moveaxis(arr, 0, -1) if arr.shape[0] > 1 else arr[0]
    return arr, (t.a, t.b, t.c, t.d, t.e, t.f), crs, "rasterio"


def to_bgr_u8(arr: np.ndarray) -> np.ndarray:
    """Any band layout / bit depth -> 3-channel BGR uint8 (RGB order assumed in the file;
    a 4th band such as near-infrared or alpha is ignored; 16-bit data is stretched
    between the 2nd and 98th percentiles)."""
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    if a.ndim == 3 and a.shape[2] == 2:
        a = a[:, :, 0]
    if a.ndim == 3:
        a = a[:, :, :3]
    if a.dtype != np.uint8:
        f = a.astype(np.float32)
        valid = f[np.isfinite(f)]
        lo, hi = (np.percentile(valid, 2), np.percentile(valid, 98)) if valid.size else (0, 1)
        a = np.clip((np.nan_to_num(f) - lo) * 255.0 / max(hi - lo, 1e-6), 0, 255).astype(np.uint8)
    if a.ndim == 2:
        return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2BGR)


def is_geotiff(path) -> bool:
    """True if the file is a TIFF that carries georeferencing tags."""
    path = Path(path)
    if path.suffix.lower() not in GEOTIFF_SUFFIXES:
        return False
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as tf:
            codes = {t.code for t in tf.pages[0].tags.values()}
        return bool(codes & {34735, 34264, 33922})
    except Exception:
        return False


def read_geotiff(path, target_gsd_m: float | None = DEFAULT_GSD_M,
                 max_side_px: int | None = MAX_SIDE_PX) -> tuple[np.ndarray, GeoTransform]:
    """Read a GeoTIFF -> (BGR uint8 image, GeoTransform).

    target_gsd_m: resample to this ground resolution (None keeps the native one).
    max_side_px : then shrink further if the longer side is still larger than this."""
    path = Path(path)
    errors = []
    for reader in (_read_with_rasterio, _read_with_tifffile):
        try:
            arr, affine, crs, used = reader(path)
            break
        except ImportError as e:
            errors.append(f"{reader.__name__}: {e}")
        except ValueError:
            raise
        except Exception as e:      # a reader that cannot decode this file: try the next
            errors.append(f"{reader.__name__}: {type(e).__name__}: {e}")
    else:
        raise RuntimeError("Could not read the GeoTIFF. Install tifffile (pip install "
                           "tifffile; imagecodecs adds LZW/JPEG compression). Details: "
                           + " | ".join(errors))
    img = to_bgr_u8(arr)
    h, w = img.shape[:2]
    geo = GeoTransform(affine, crs, w, h, used)
    native = geo.metres_per_pixel()
    geo.info = dict(file=str(path), reader=used, crs=crs.name, native_size_px=[w, h],
                    native_gsd_m=[round(native[0], 3), round(native[1], 3)])
    scale = 1.0
    if target_gsd_m:
        scale = min(native) / target_gsd_m        # < 1 shrinks a finer raster
    if max_side_px and max(w, h) * scale > max_side_px:
        scale = max_side_px / max(w, h)
    if abs(scale - 1.0) > 0.10:            # within 10 % of the training GSD: keep pixels
        nw_, nh_ = max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        img = cv2.resize(img, (nw_, nh_), interpolation=interp)
        geo = geo.scaled(nw_ / w, nh_ / h, nw_, nh_)
    mx, my = geo.metres_per_pixel()
    geo.info.update(working_size_px=[geo.width, geo.height],
                    working_gsd_m=[round(mx, 3), round(my, 3)])
    return img, geo


# ================================================================== writing (tests, demos)
def write_geotiff(path, img_bgr: np.ndarray, affine: tuple, epsg: int = 4326,
                  pixel_is_point: bool = False) -> Path:
    """Write an RGB GeoTIFF with ModelPixelScale/Tiepoint (or ModelTransformation for a
    rotated affine) and a GeoKey directory. Used to make sample files and in the tests."""
    import tifffile
    a, b, c, d, e, f = affine
    geographic = epsg in _GEOGCS_NAMES
    keys = [(1024, 0, 1, 2 if geographic else 1), (1025, 0, 1, 2 if pixel_is_point else 1)]
    keys.append((2048, 0, 1, epsg) if geographic else (3072, 0, 1, epsg))
    gkd = [1, 1, 0, len(keys)] + [v for k in keys for v in k]
    if pixel_is_point:
        c, f = c + 0.5 * a + 0.5 * b, f + 0.5 * d + 0.5 * e
    if b == 0 and d == 0:
        extratags = [(33550, "d", 3, (a, -e, 0.0), False),
                     (33922, "d", 6, (0.0, 0.0, 0.0, c, f, 0.0), False)]
    else:
        extratags = [(34264, "d", 16, (a, b, 0, c, d, e, 0, f, 0, 0, 0, 0, 0, 0, 0, 1), False)]
    extratags.append((34735, "H", len(gkd), gkd, False))
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tifffile.imwrite(str(path), rgb, photometric="rgb", extratags=extratags)
    return Path(path)


def affine_from_corners(nw_lat, nw_lon, se_lat, se_lon, width, height) -> tuple:
    """EPSG:4326 affine for a north-up image given its NW/SE corners."""
    a = (se_lon - nw_lon) / width
    e = (se_lat - nw_lat) / height
    return (a, 0.0, nw_lon, 0.0, e, nw_lat)

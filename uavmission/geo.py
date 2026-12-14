"""Geodesy helpers: pixel <-> GPS for a north-up image, haversine distance."""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from .config import EARTH_RADIUS_M, HOME_FRACTION


@dataclass(frozen=True)
class GeoBounds:
    """Corner coordinates of a north-up image (NW = top-left, SE = bottom-right)."""
    nw_lat: float
    nw_lon: float
    se_lat: float
    se_lon: float
    width: int = 512
    height: int = 512

    # ---- pixel -> GPS (linear interpolation, proposal section 4.6)
    def pixel_to_gps(self, x: float, y: float) -> tuple[float, float]:
        lat = self.nw_lat + (y / self.height) * (self.se_lat - self.nw_lat)
        lon = self.nw_lon + (x / self.width) * (self.se_lon - self.nw_lon)
        return lat, lon

    # ---- GPS -> pixel (inverse, used to draw ground truth / references on the image)
    def gps_to_pixel(self, lat: float, lon: float) -> tuple[float, float]:
        y = (lat - self.nw_lat) / (self.se_lat - self.nw_lat) * self.height
        x = (lon - self.nw_lon) / (self.se_lon - self.nw_lon) * self.width
        return x, y

    def home(self, frac: float = HOME_FRACTION) -> tuple[float, float]:
        """Home position used by the reference paper: 10 % in from the NW corner."""
        return self.pixel_to_gps(frac * self.width, frac * self.height)

    def size_m(self) -> tuple[float, float]:
        """Ground width and height of the image in metres."""
        w = haversine_m(self.nw_lat, self.nw_lon, self.nw_lat, self.se_lon)
        h = haversine_m(self.nw_lat, self.nw_lon, self.se_lat, self.nw_lon)
        return w, h

    def metres_per_pixel(self) -> tuple[float, float]:
        w, h = self.size_m()
        return w / self.width, h / self.height


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance in metres between two (lat, lon) points in degrees."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def distance_matrix(points: list[tuple[float, float]]) -> np.ndarray:
    """Symmetric matrix of haversine distances (metres) between (lat, lon) points."""
    pts = np.radians(np.asarray(points, dtype=float))
    lat, lon = pts[:, 0][:, None], pts[:, 1][:, None]
    dlat, dlon = lat - lat.T, lon - lon.T
    a = np.sin(dlat / 2) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

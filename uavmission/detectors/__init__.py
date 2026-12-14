"""One classical detector per target class. Each returns a list of Detection objects."""
from .common import Detection, centroids_from_mask
from .water import detect_water
from .roundabout import detect_roundabouts
from .buildings import detect_buildings

DETECTORS = {
    "water": detect_water,
    "roundabout": detect_roundabouts,
    "building": detect_buildings,
}

__all__ = ["Detection", "centroids_from_mask", "detect_water", "detect_roundabouts",
           "detect_buildings", "DETECTORS"]

"""uavmission: classical-CV UAV mission generation from georeferenced satellite images.

Pipeline: command -> parser -> preprocessing -> per-class detector -> centroids
-> pixel-to-GPS -> route optimisation (NN + 2-opt, haversine) -> QGC waypoint file.
"""
__version__ = "1.0.0"

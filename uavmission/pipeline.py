"""End-to-end pipeline: (image, corner GPS, text command) -> waypoint file + overlay."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from pathlib import Path
import cv2
from .command_parser import parse_command, MissionRequest
from .detectors import DETECTORS, Detection
from .geo import GeoBounds
from .mission import write_waypoints
from .route import plan_route, RouteResult
from .visualize import draw_overlay


@dataclass
class MissionPlan:
    request: MissionRequest
    detections: list[Detection]
    targets_gps: list[tuple[float, float]]       # in visiting order
    home_gps: tuple[float, float]
    route: RouteResult
    timings_s: dict = field(default_factory=dict)
    waypoint_file: Path | None = None
    overlay_file: Path | None = None


def plan_mission(img_bgr, bounds: GeoBounds, command: str, out_dir=None, name="mission",
                 det_params: dict | None = None, pre_params: dict | None = None) -> MissionPlan:
    t0 = time.perf_counter()
    req = parse_command(command)
    if not req.classes:
        raise ValueError(f"No known target class in command: {command!r}. "
                         f"Known keywords: lake, pond, water, roundabout, building, house ...")
    t1 = time.perf_counter()

    dets: list[Detection] = []
    for cls in req.classes:
        params = (det_params or {}).get(cls)
        dets += DETECTORS[cls](img_bgr, params, pre_params)
    t2 = time.perf_counter()

    gps = [bounds.pixel_to_gps(d.x, d.y) for d in dets]
    home = bounds.home()
    route = plan_route(home, gps, closed=req.return_home, order=req.order)
    order = route.order[: req.max_targets] if req.max_targets else route.order
    targets = [gps[i] for i in order]
    t3 = time.perf_counter()

    plan = MissionPlan(req, dets, targets, home, route,
                       dict(parse=t1 - t0, detect=t2 - t1, route=t3 - t2))
    if out_dir is not None:
        out_dir = Path(out_dir)
        plan.waypoint_file = write_waypoints(out_dir / f"{name}.waypoints", home, targets,
                                             req.altitude_m, req.loiter_s,
                                             req.return_home, req.land_at_home)
        route_px = [bounds.gps_to_pixel(*p) for p in targets]
        ov = draw_overlay(img_bgr, dets, route_px, bounds.gps_to_pixel(*home),
                          title=f"{', '.join(req.classes)}: {len(dets)} found, "
                                f"{route.length_m / 1000:.2f} km")
        plan.overlay_file = out_dir / f"{name}_overlay.png"
        cv2.imwrite(str(plan.overlay_file), ov)
    plan.timings_s["total"] = time.perf_counter() - t0
    return plan

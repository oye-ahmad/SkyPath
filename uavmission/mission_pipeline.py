"""Full pipeline: (image, text command) -> IPA chain -> target dots -> optimised path ->
QGC .waypoints file, with every intermediate result saved for the report.

    from uavmission.mission_pipeline import run
    result = run(img, bounds, "fly over the buildings at 80 m", out_dir="outputs/runs/demo")
"""
from __future__ import annotations
import json
import time
from dataclasses import asdict
from pathlib import Path
import cv2
import numpy as np
from .detectors.common import Detection
from .geo import GeoBounds
from .geotiff import GeoTransform
from .ipa_chain import run_ipa_chain, save_stages, _caption
from .llm import parse_command_llm, vlm_verify, vlm_point, api_key
from . import llm as LLM
from .mission import write_waypoints
from . import planner as PL
from .targets import EXTRACTORS, TargetResult

CLASS_COLOURS = {"building": (0, 0, 255), "water": (255, 120, 0), "road": (0, 220, 255),
                 "vegetation": (0, 200, 0), "field": (0, 140, 255), "roundabout": (255, 0, 255)}


# ------------------------------------------------------------------ drawing
def draw_detections(img, results: list[TargetResult]) -> np.ndarray:
    out = img.copy()
    tint = out.copy()
    for r in results:
        col = CLASS_COLOURS.get(r.cls, (255, 255, 255))
        if r.kind == "area":
            tint[r.mask > 0] = col
    out = cv2.addWeighted(tint, 0.35, out, 0.65, 0)
    for r in results:
        col = CLASS_COLOURS.get(r.cls, (255, 255, 255))
        for d in r.detections:
            if d.contour is not None and r.kind == "points":
                cv2.drawContours(out, [d.contour], -1, col, 1)
        for a, b in r.segments:
            cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), col, 2)
        for d in r.detections:
            p = (int(round(d.x)), int(round(d.y)))
            cv2.circle(out, p, 5, col, -1)
            cv2.circle(out, p, 5, (255, 255, 255), 1)
            if getattr(d, "source", "") == "vlm":
                cv2.circle(out, p, 8, (255, 255, 255), 1)
    return out


def draw_route(img, path_px, home_px, swath_px, results, title) -> np.ndarray:
    out = draw_detections(img, results)
    if len(path_px) > 1:
        sw = np.zeros(out.shape[:2], np.uint8)
        cv2.polylines(sw, [np.round(path_px).astype(np.int32)], False, 255,
                      max(int(swath_px), 1))
        tint = out.copy()
        tint[sw > 0] = (255, 255, 0)
        out = cv2.addWeighted(tint, 0.18, out, 0.82, 0)
        pts = np.round(path_px).astype(np.int32)
        for i in range(len(pts) - 1):
            cv2.arrowedLine(out, tuple(pts[i]), tuple(pts[i + 1]), (0, 255, 255), 2,
                            tipLength=min(0.25, 12 / max(np.linalg.norm(pts[i + 1] - pts[i]), 1)))
        for k, p in enumerate(pts[1:-1] if np.allclose(pts[0], pts[-1]) else pts[1:], 1):
            cv2.putText(out, str(k), (int(p[0]) + 5, int(p[1]) - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (0, 0, 0), 3)
            cv2.putText(out, str(k), (int(p[0]) + 5, int(p[1]) - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (255, 255, 255), 1)
    cv2.drawMarker(out, tuple(map(int, home_px)), (255, 0, 255), cv2.MARKER_STAR, 22, 2)
    return _caption(out, title)


# ------------------------------------------------------------------ VLM
def apply_vlm(img, res: TargetResult, mode: str, log: dict) -> TargetResult:
    if mode == "off" or not api_key():
        if mode != "off":
            log["vlm"] = "skipped: GEMINI_API_KEY not set"
        return res
    pts = [(d.x, d.y) for d in res.detections]
    info = {}
    if res.kind != "points":
        return res
    if mode in ("verify", "fuse") and pts:
        ok = vlm_verify(img, res.cls, pts)
        if ok is not None:
            info["verified_kept"] = int(sum(ok))
            info["verified_rejected"] = int(len(ok) - sum(ok))
            res.detections = [d for d, k in zip(res.detections, ok) if k]
    if mode == "fuse" and res.kind == "points":
        vp = vlm_point(img, res.cls)
        if vp:
            added = 0
            for x, y in vp:
                if all(np.hypot(d.x - x, d.y - y) > 15 for d in res.detections):
                    d = Detection(res.cls, x, y, 0.0, 0.5, ())
                    d.source = "vlm"
                    res.detections.append(d)
                    added += 1
            info["vlm_points"] = len(vp)
            info["vlm_added"] = added
    # rebuild the target mask from the detections that survived (coverage uses it)
    m = np.zeros(res.mask.shape, np.uint8)
    for d in res.detections:
        if d.contour is not None:
            cv2.drawContours(m, [d.contour], -1, 255, -1)
        else:
            cv2.circle(m, (int(d.x), int(d.y)), 6, 255, -1)
    res.mask = m
    log.setdefault("vlm", {})[res.cls] = info
    return res


# ------------------------------------------------------------------ main
def run(img_bgr: np.ndarray, bounds: GeoBounds | GeoTransform, command: str, out_dir, name: str = "mission",
        vlm: str = "off", use_ortools: bool = True, save_ipa: bool = True,
        progress=None) -> dict:
    """progress(kind, title, path, text) is called as results appear (used by the GUI):
    kind = "log" | "stage" | "detections" | "route" | "report"."""
    def emit(kind, title, path=None, text=None):
        if progress is not None:
            try:
                progress(kind, title, str(path) if path else None, text)
            except Exception:
                pass

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    T = {}
    t0 = time.perf_counter()

    # 1. command understanding (Gemini LLM if a key is set, else keyword parser)
    emit("log", "Understanding the command" + (" with Gemini" if api_key() else " (keyword parser)"))
    req, parser_used = parse_command_llm(command)
    if not req.classes:
        raise ValueError(f"No target class understood in {command!r}. Try words like "
                         "buildings, lakes, roads, trees/vegetation, fields, roundabouts.")
    T["parse_s"] = time.perf_counter() - t0
    emit("log", "Command parsed", text=f"parser={parser_used}  classes={req.classes}  "
         f"modes={ {c: req.mode_for(c) for c in req.classes} }  altitude={req.altitude_m:g} m  "
         f"return_home={req.return_home}  loiter={req.loiter_s:g} s")
    emit("log", "Running the IPA chain (analysis, enhancement, feature maps)")

    # 2. IPA chain
    t = time.perf_counter()
    def on_stage(k, im):                      # save + show each stage the moment it exists
        if not save_ipa:
            return
        f = out_dir / "stages" / f"{k}.png"
        f.parent.mkdir(parents=True, exist_ok=True)
        from .ipa_chain import CAPTIONS
        cv2.imwrite(str(f), _caption(im, CAPTIONS.get(k, k)))
        emit("stage", f"{k}: {CAPTIONS.get(k, k)}", f)

    ipa = run_ipa_chain(img_bgr, on_stage=on_stage if progress is not None else None)
    T["ipa_s"] = time.perf_counter() - t
    ipa.gsd_m = float(np.mean(bounds.metres_per_pixel()))     # scale-aware detectors use it
    files = {}
    if save_ipa:
        files.update({k: str(v) for k, v in save_stages(ipa, out_dir / "stages").items()})
        emit("stage", "A2: RGB histograms before / after", files.get("histograms"))
        emit("stage", "Overview: all IPA stages (contact sheet)", files.get("contact_sheet"))
    emit("log", "Image quality before -> after", text=json.dumps(ipa.metrics))
    emit("log", "Detecting targets: " + ", ".join(req.classes)
         + (f" (VLM mode: {vlm})" if vlm != "off" else ""))
    cv2.imwrite(str(out_dir / "enhanced.png"), ipa.enhanced)

    # 3. class-specific extraction (+ optional VLM check)
    t = time.perf_counter()
    log: dict = {}
    results: list[TargetResult] = []
    building_mask = None
    # no-data border of a re-projected GeoTIFF (pure black): nothing there is a target, and
    # its edge creates strong false top-hat / edge responses, so drop detections near it
    nodata = np.all(img_bgr == 0, axis=2).astype(np.uint8)
    valid = None
    if nodata.any():
        n, lab = cv2.connectedComponents(nodata)
        border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        border = border[border > 0]
        if border.size:
            valid = cv2.dilate(np.isin(lab, border).astype(np.uint8), np.ones((15, 15), np.uint8)) == 0
    for cls in req.classes:
        if cls == "road":
            if building_mask is None:
                building_mask = EXTRACTORS["building"](ipa).mask
            r = EXTRACTORS["road"](ipa, exclude=building_mask)
        else:
            r = EXTRACTORS[cls](ipa)
            if cls == "building":
                building_mask = r.mask
        if valid is not None:
            h, w = valid.shape
            r.detections = [d for d in r.detections
                            if valid[min(max(int(d.y), 0), h - 1), min(max(int(d.x), 0), w - 1)]]
            r.segments = [sg for sg in r.segments
                          if all(valid[min(max(int(q[1]), 0), h - 1), min(max(int(q[0]), 0), w - 1)]
                                 for q in sg)]
            r.mask = (r.mask * valid).astype(r.mask.dtype)
        if cls == "field":             # roofs and water are not fields
            excl = EXTRACTORS["building"](ipa).mask | EXTRACTORS["water"](ipa).mask
            r.mask[cv2.dilate(excl, np.ones((9, 9), np.uint8)) > 0] = 0
        r = apply_vlm(img_bgr, r, vlm, log)
        results.append(r)
        for k, im in r.stages.items():
            p = out_dir / "stages" / f"{k}.png"
            p.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(p), _caption(im, k))
            emit("stage", f"{k}", p)
    T["detect_s"] = time.perf_counter() - t
    det_img = draw_detections(img_bgr, results)
    n_det = sum(len(r.detections) for r in results)
    cv2.imwrite(str(out_dir / "1_detections.png"),
                _caption(det_img, f"{', '.join(req.classes)}: {n_det} targets marked"))

    emit("detections", f"Targets marked: {n_det}", out_dir / "1_detections.png",
         json.dumps({r.cls: len(r.detections) for r in results}))
    emit("log", "Planning the optimised route")
    # 4. path planning (metric frame)
    t = time.perf_counter()
    mx, my = bounds.metres_per_pixel()
    to_m = lambda p: np.array([p[0] * mx, p[1] * my])          # noqa: E731
    to_px = lambda q: np.array([q[0] / mx, q[1] / my])         # noqa: E731
    home_px = np.array(bounds.gps_to_pixel(*bounds.home()))
    home_m = to_m(home_px)
    fp = PL.footprint_m(req.altitude_m)
    spacing = fp * (1 - PL.FLIGHT["side_overlap"])
    tasks = []            # (a_m, b_m, cls) ; points are degenerate segments a == b
    base_tasks = []       # unoptimised baseline: every raw detection, detection order
    plan_info = {}
    for r in results:
        mode = req.mode_for(r.cls)
        if mode == "points":
            P = np.array([to_m((d.x, d.y)) for d in r.detections]).reshape(-1, 2)
            base_tasks += [(c, c) for c in P]
            C, groups = PL.cluster_by_footprint(P, fp * 0.7) if len(P) else (P, [])
            info = dict(mode="points", targets=len(P), waypoints_after_clustering=len(C))
            if len(results) == 1:                               # full TSP comparison
                sol = PL.solve_points(home_m, C, req.return_home, use_ortools)
                info["tour_length_by_method_m"] = {k: round(v, 1) for k, v in sol["stages"].items()}
                C = C[sol["order"]] if len(C) else C
            if req.max_targets:
                C = C[: req.max_targets]
            tasks += [(c, c, r.cls) for c in C]
        elif mode == "lines":
            segs = [(to_m(a), to_m(b)) for a, b in r.segments]
            info = dict(mode="lines", segments=len(segs),
                        road_length_m=round(float(sum(np.linalg.norm(b - a) for a, b in segs)), 1))
            tasks += [(a, b, r.cls) for a, b in segs]
            base_tasks += segs
        else:
            sp_px = spacing / ((mx + my) / 2)
            runs, angles = PL.coverage_runs(r.mask, sp_px)
            info = dict(mode="area", sweep_spacing_m=round(spacing, 1), sweeps=len(runs),
                        sweep_angles_deg=[round(a, 1) for a in angles],
                        target_area_m2=round(float((r.mask > 0).sum()) * mx * my, 0))
            tasks += [(to_m(a), to_m(b), r.cls) for a, b in runs]
            # baseline = raster scan: every sweep flown in the same direction (no alternation)
            base_tasks += [(to_m(a), to_m(b)) for a, b in runs]
        plan_info[r.cls] = info

    single_points = len(results) == 1 and req.mode_for(results[0].cls) == "points"
    if single_points:
        ordered = [(a, b) for a, b, _ in tasks]          # already TSP-ordered
    else:
        ordered = PL.route_segments(home_m, [(a, b) for a, b, _ in tasks], req.return_home)
    path_m = [home_m]
    for a, b in ordered:
        path_m.append(a)
        if np.linalg.norm(b - a) > 1e-6:
            path_m.append(b)
    path_m = np.array(path_m)
    # baseline for the report: same tasks in detection order, no optimisation
    base_m = [home_m] + [p for a, b in base_tasks for p in ((a,) if np.allclose(a, b) else (a, b))]
    T["plan_s"] = time.perf_counter() - t

    # 5. metrics
    n_pts = sum(1 for a, b in ordered if np.allclose(a, b))
    met = PL.path_metrics(path_m, req.altitude_m, req.loiter_s, n_pts, req.return_home)
    n_base_pts = sum(1 for a, b in base_tasks if np.allclose(a, b))
    met_base = PL.path_metrics(np.array(base_m), req.altitude_m, req.loiter_s, n_base_pts,
                               req.return_home)
    path_px = np.array([to_px(q) for q in path_m])
    swath_px = fp / ((mx + my) / 2)
    cov = {}
    for r in results:
        mode = req.mode_for(r.cls)
        if mode == "points":
            cov[r.cls] = PL.coverage_of_points(r.mask, path_px[1:], swath_px)
        else:
            cov[r.cls] = PL.coverage_of_mask(r.mask, path_px, swath_px)
    met.coverage_pct = cov

    # 6. waypoint file (GPS)
    wps = [bounds.pixel_to_gps(*to_px(q)) for q in path_m[1:]]
    wp_file = write_waypoints(out_dir / f"{name}.waypoints", bounds.home(), wps,
                              req.altitude_m, req.loiter_s if n_pts else 0.0,
                              req.return_home, req.land_at_home)
    hl = bounds.home()
    sitl_cmd = (f"sim_vehicle.py -v ArduCopter --console --map "
                f"-l {hl[0]:.8f},{hl[1]:.8f},0,0")
    (out_dir / "sitl_command.txt").write_text(sitl_cmd + "\n")

    closed_px = np.vstack([path_px, path_px[:1]]) if req.return_home else path_px
    title = (f"{command[:60]} | {met.distance_m / 1000:.2f} km, "
             f"{met.flight_time_s / 60:.1f} min, {met.n_waypoints} WP")
    cv2.imwrite(str(out_dir / "2_route.png"),
                draw_route(img_bgr, closed_px, home_px, swath_px, results, title))
    T["total_s"] = time.perf_counter() - t0

    report = dict(
        command=command, parser=parser_used,
        llm_model=LLM.last_model_used, vlm_mode=vlm,
        request=dict(classes=req.classes, modes={c: req.mode_for(c) for c in req.classes},
                     altitude_m=req.altitude_m, return_home=req.return_home,
                     loiter_s=req.loiter_s, order=req.order, max_targets=req.max_targets),
        image=dict(size_px=list(img_bgr.shape[1::-1]),
                   metres_per_pixel=[round(mx, 3), round(my, 3)],
                   nw=[bounds.nw_lat, bounds.nw_lon], se=[bounds.se_lat, bounds.se_lon],
                   georef=getattr(bounds, "info", None) or "corner coordinates (linear)"),
        image_quality=ipa.metrics,
        detections={r.cls: dict(count=len(r.detections), kind=r.kind,
                                notes=r.notes) for r in results},
        vlm=log.get("vlm"),
        planning=dict(camera_footprint_m=round(fp, 1), per_class=plan_info),
        metrics=dict(optimised=asdict(met), unoptimised_detection_order=asdict(met_base),
                     distance_saving_pct=round(100 * (1 - met.distance_m / met_base.distance_m), 1)
                     if met_base.distance_m else 0.0,
                     time_saving_pct=round(100 * (1 - met.flight_time_s / met_base.flight_time_s), 1)
                     if met_base.flight_time_s else 0.0),
        home=dict(lat=hl[0], lon=hl[1]),
        waypoints=[dict(lat=round(a, 8), lon=round(b, 8)) for a, b in wps],
        files=dict(folder=str(out_dir), waypoints=str(wp_file),
                   detections=str(out_dir / "1_detections.png"),
                   route=str(out_dir / "2_route.png"), sitl_command=sitl_cmd,
                   ipa_contact_sheet=files.get("contact_sheet")),
        timings_s={k: round(v, 3) for k, v in T.items()},
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float))
    (out_dir / "report.md").write_text(report_markdown(report))
    emit("route", title, out_dir / "2_route.png")
    emit("report", "Mission ready", out_dir / "report.md", report_markdown(report))
    return report


def report_markdown(r: dict) -> str:
    m, b = r["metrics"]["optimised"], r["metrics"]["unoptimised_detection_order"]
    q0, q1 = r["image_quality"]["before"], r["image_quality"]["after"]
    lines = [f"# Mission report", "", f"**Command:** {r['command']}  ",
             f"**Parsed by:** {r['parser']}" + (f" ({r['llm_model']})" if r.get('llm_model') else "") + "  ", f"**Classes / mode:** {r['request']['modes']}  ",
             f"**Altitude:** {r['request']['altitude_m']:g} m, camera footprint "
             f"{r['planning']['camera_footprint_m']} m", "",
             "## Image quality (before -> after the IPA chain)", "",
             "| metric | original | enhanced |", "|---|---|---|"]
    for k in q0:
        lines.append(f"| {k} | {q0[k]} | {q1[k]} |")
    lines += ["", "noise_sigma is a wavelet estimate: it also counts fine texture, so it rises "
              "after sharpening (B7) even though NLM removed noise (see PSNR / SSIM).",
              "", f"Denoising PSNR {r['image_quality'].get('denoise_psnr_db')} dB, SSIM "
              f"{r['image_quality'].get('denoise_ssim')}; adaptive gamma "
              f"{r['image_quality'].get('gamma')}", "", "## Detections", ""]
    for c, d in r["detections"].items():
        lines.append(f"- **{c}** ({d['kind']}): {d['count']}  {d['notes'] or ''}")
    if r.get("vlm_mode") and r["vlm_mode"] != "off":
        lines += ["", f"VLM mode `{r['vlm_mode']}` (model {r.get('llm_model')}): {r.get('vlm')}  ",
                  "verified_kept / verified_rejected = IPA dots the VLM confirmed / removed; "
                  "vlm_added = objects the VLM pointed at that IPA had missed."]
    lines += ["", "## Path planning", ""]
    for c, d in r["planning"]["per_class"].items():
        lines.append(f"- **{c}**: {d}")
    lines += ["", "| | optimised | detection order |", "|---|---|---|",
              f"| distance | {m['distance_m']:.0f} m | {b['distance_m']:.0f} m |",
              f"| est. flight time | {m['flight_time_s'] / 60:.1f} min | {b['flight_time_s'] / 60:.1f} min |",
              f"| waypoints | {m['n_waypoints']} | {b['n_waypoints']} |",
              f"| turns > 15 deg | {m['n_turns']} | {b['n_turns']} |",
              f"| coverage % | {m['coverage_pct']} | |", "",
              f"Distance saving {r['metrics']['distance_saving_pct']} %, time saving "
              f"{r['metrics']['time_saving_pct']} %.", "",
              "## Files (in this folder)", "",
              f"- waypoints: `{Path(r['files']['waypoints']).name}`",
              "- dots: `1_detections.png`, route: `2_route.png`, every IPA stage: `stages/`, "
              "overview: `ipa_contact_sheet.png`",
              f"- start SITL with: `{r['files']['sitl_command']}`"]
    lines += ["", f"Timings: {r['timings_s']}"]
    return "\n".join(lines) + "\n"

"""THE FIXED FLIGHT SCRIPT: upload ANY .waypoints file to ArduCopter SITL, arm, take off,
fly it in AUTO, log the real track and compare it with the planned waypoints.
Only the waypoint file changes between runs; this script never changes.

1) Start the simulator yourself, at the mission's home (plan.py prints this line and
   writes it to sitl_command.txt next to the waypoints):
       sim_vehicle.py -v ArduCopter --console --map -l <home_lat>,<home_lon>,0,0
   (Windows: run it inside WSL2 Ubuntu; see docs/SITL_GUIDE.md)
2) Fly:
       python scripts/fly_sitl.py outputs/runs/<run>/<name>.waypoints
   default connection udp:127.0.0.1:14550 (MAVProxy output started by sim_vehicle.py);
   without MAVProxy use --connect tcp:127.0.0.1:5760

Outputs next to the waypoint file:
   <name>.track.csv          time, lat, lon, relative altitude, mode, current item
   <name>.flight_report.json waypoints reached, closest approach per waypoint,
                             cross-track error vs the planned path, flown vs planned km
   <name>.track.png          planned path (yellow) vs flown track (red), metres
"""
import _path  # noqa: F401
import argparse
import csv
import json
import math
import time
from pathlib import Path
import numpy as np
from pymavlink import mavutil
from uavmission.mission import read_waypoints
from uavmission.geo import haversine_m


def vehicle_position(m, timeout=10):
    msg = m.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=timeout)
    return (msg.lat / 1e7, msg.lon / 1e7) if msg else None


def planned_path(rows):
    """Home + every item with a position, in order (what the vehicle should fly)."""
    home = (rows[0]["lat"], rows[0]["lon"])
    pts = [home] + [(r["lat"], r["lon"]) for r in rows[1:]
                    if r["cmd"] in (16, 19, 21) and (r["lat"] or r["lon"])]
    if any(r["cmd"] == 20 for r in rows):                     # RTL returns home
        pts.append(home)
    return pts


def to_local(pts, ref):
    """lat/lon -> east/north metres around ref (equirectangular, fine for a few km)."""
    lat0 = math.radians(ref[0])
    return np.array([[(lo - ref[1]) * 111_320 * math.cos(lat0), (la - ref[0]) * 110_574]
                     for la, lo in pts])


def point_to_polyline(p, poly):
    best = 1e18
    for a, b in zip(poly[:-1], poly[1:]):
        ab = b - a
        t = 0.0 if not ab.any() else float(np.clip((p - a) @ ab / (ab @ ab), 0, 1))
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


def compare(rows, track, out_png):
    """Track vs plan: closest approach to each waypoint and cross-track error."""
    plan = planned_path(rows)
    ref = plan[0]
    P = to_local(plan, ref)
    flying = [t for t in track if t[3] > 2.0]                 # airborne samples only
    T = to_local([(t[1], t[2]) for t in flying], ref) if flying else np.zeros((0, 2))
    wps = [r for r in rows[1:] if r["cmd"] in (16, 19)]
    closest = []
    for r in wps:
        q = to_local([(r["lat"], r["lon"])], ref)[0]
        closest.append(round(float(np.min(np.linalg.norm(T - q, axis=1))), 2) if len(T) else None)
    xte = [point_to_polyline(p, P) for p in T[:: max(len(T) // 2000, 1)]] if len(T) else [0]
    flown = float(np.linalg.norm(np.diff(T, axis=0), axis=1).sum()) if len(T) > 1 else 0.0
    planned = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    rep = dict(waypoints=len(wps),
               waypoints_within_5m=int(sum(1 for c in closest if c is not None and c <= 5)),
               closest_approach_m=closest,
               cross_track_mean_m=round(float(np.mean(xte)), 2),
               cross_track_p95_m=round(float(np.percentile(xte, 95)), 2),
               cross_track_max_m=round(float(np.max(xte)), 2),
               planned_length_m=round(planned, 1), flown_length_m=round(flown, 1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.plot(P[:, 0], P[:, 1], "-o", color="gold", lw=2, label="planned")
        if len(T):
            ax.plot(T[:, 0], T[:, 1], "-", color="red", lw=1, label="flown (SITL)")
        for k, r in enumerate(wps, 1):
            q = to_local([(r["lat"], r["lon"])], ref)[0]
            ax.annotate(str(k), q, textcoords="offset points", xytext=(4, 4))
        ax.plot(0, 0, "m*", ms=15, label="home")
        ax.set_aspect("equal"); ax.grid(alpha=.3); ax.legend()
        ax.set_xlabel("east [m]"); ax.set_ylabel("north [m]")
        ax.set_title(f"cross-track mean {rep['cross_track_mean_m']} m, "
                     f"{rep['waypoints_within_5m']}/{rep['waypoints']} WPs within 5 m")
        fig.tight_layout(); fig.savefig(out_png, dpi=110); plt.close(fig)
    except Exception as e:
        print("plot skipped:", e)
    return rep


def wait_ready(m, timeout=180):
    """Wait for a 3D GPS fix and a home position (the EKF sets home once it is ready)."""
    t0, last_req = time.time(), 0
    fix = home = False
    while time.time() - t0 < timeout:
        if time.time() - last_req > 3:          # keep asking for HOME_POSITION
            m.mav.command_long_send(m.target_system, m.target_component,
                                    mavutil.mavlink.MAV_CMD_REQUEST_MESSAGE, 0,
                                    mavutil.mavlink.MAVLINK_MSG_ID_HOME_POSITION,
                                    0, 0, 0, 0, 0, 0)
            last_req = time.time()
        msg = m.recv_match(type=["GPS_RAW_INT", "HOME_POSITION", "STATUSTEXT"], blocking=True,
                           timeout=1)
        if msg is None:
            continue
        t = msg.get_type()
        if t == "GPS_RAW_INT" and msg.fix_type >= 3:
            fix = True
        elif t == "HOME_POSITION":
            home = True
        elif t == "STATUSTEXT":
            print("  [AP]", msg.text)
        if fix and home:
            print("GPS fix and home position OK")
            return True
    raise TimeoutError("vehicle not ready (no GPS fix / home)")


def upload_mission(m, rows):
    m.mav.mission_clear_all_send(m.target_system, m.target_component)
    m.recv_match(type="MISSION_ACK", blocking=True, timeout=5)
    m.mav.mission_count_send(m.target_system, m.target_component, len(rows))
    sent = set()
    while True:
        msg = m.recv_match(type=["MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"],
                           blocking=True, timeout=10)
        if msg is None:
            raise TimeoutError("mission upload timed out")
        if msg.get_type() == "MISSION_ACK":
            if msg.type != mavutil.mavlink.MAV_MISSION_ACCEPTED:
                raise RuntimeError(f"mission rejected, code {msg.type}")
            return len(sent)
        r = rows[msg.seq]
        m.mav.mission_item_int_send(
            m.target_system, m.target_component, msg.seq, r["frame"], r["cmd"],
            1 if msg.seq == 0 else 0, 1, *r["p"],
            int(r["lat"] * 1e7), int(r["lon"] * 1e7), r["alt"])
        sent.add(msg.seq)


def set_mode(m, mode, timeout=60):
    """Request a flight mode and wait until the heartbeat reports it (retries every 2 s,
    because GUIDED is refused until the EKF has a position estimate)."""
    t0, last = time.time(), 0
    while time.time() - t0 < timeout:
        if time.time() - last > 2:
            m.set_mode(m.mode_mapping()[mode])
            last = time.time()
        msg = m.recv_match(type=["HEARTBEAT", "STATUSTEXT"], blocking=True, timeout=1)
        if msg is None:
            continue
        if msg.get_type() == "STATUSTEXT":
            print("  [AP]", msg.text)
        elif msg.type != mavutil.mavlink.MAV_TYPE_GCS and mavutil.mode_string_v10(msg) == mode:
            print(f"Mode {mode}")
            return
    raise TimeoutError(f"could not enter {mode}")


def arm(m, timeout=90):
    """Arm, retrying while pre-arm checks are still failing (they are printed)."""
    t0, last = time.time(), 0
    while time.time() - t0 < timeout:
        if time.time() - last > 3:
            m.arducopter_arm()
            last = time.time()
        msg = m.recv_match(type=["HEARTBEAT", "STATUSTEXT"], blocking=True, timeout=1)
        if msg is None:
            continue
        if msg.get_type() == "STATUSTEXT":
            print("  [AP]", msg.text)
        elif (msg.type != mavutil.mavlink.MAV_TYPE_GCS
              and msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
            print("Armed")
            return
    raise TimeoutError("could not arm (see PreArm messages above)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("waypoints")
    ap.add_argument("--connect", default="udp:127.0.0.1:14550",
                    help="udp:127.0.0.1:14550 with MAVProxy (sim_vehicle.py), "
                         "tcp:127.0.0.1:5760 for the bare SITL binary")
    ap.add_argument("--max-home-offset", type=float, default=300.0,
                    help="abort if the simulated drone is further than this from the "
                         "mission home (SITL was started at the wrong place)")
    ap.add_argument("--speed", type=float, default=10.0, help="WPNAV_SPEED in m/s")
    ap.add_argument("--timeout", type=float, default=1800, help="max seconds (sim time x speedup)")
    ap.add_argument("--log", default=None, help="CSV track log (default: next to the file)")
    a = ap.parse_args()

    rows = read_waypoints(a.waypoints)
    targets = [r for r in rows[1:] if r["cmd"] in (16, 19)]
    print(f"Mission {a.waypoints}: {len(rows)} items, {len(targets)} target waypoints")

    m = mavutil.mavlink_connection(a.connect, source_system=255)
    hb = m.wait_heartbeat(timeout=30)
    while hb.type == mavutil.mavlink.MAV_TYPE_GCS or m.target_system == 0:   # skip GCS beats
        hb = m.wait_heartbeat(timeout=30)
    print(f"Connected to system {m.target_system}")
    m.mav.request_data_stream_send(m.target_system, m.target_component,
                                   mavutil.mavlink.MAV_DATA_STREAM_ALL, 5, 1)
    m.param_set_send("WPNAV_SPEED", a.speed * 100)       # cm/s
    m.param_set_send("RTL_ALT", rows[2]["alt"] * 100 if len(rows) > 2 else 3000)
    wait_ready(m)
    pos = vehicle_position(m)
    if pos:
        off = haversine_m(pos[0], pos[1], rows[0]["lat"], rows[0]["lon"])
        print(f"Vehicle at {pos[0]:.6f}, {pos[1]:.6f}; mission home is {off:.0f} m away")
        if off > a.max_home_offset:
            raise SystemExit(
                "SITL is not at the mission home. Restart it with:\n  sim_vehicle.py -v "
                f"ArduCopter --console --map -l {rows[0]['lat']:.8f},{rows[0]['lon']:.8f},0,0")
    n = upload_mission(m, rows)
    print(f"Uploaded {n} items")

    set_mode(m, "GUIDED")
    arm(m)
    set_mode(m, "AUTO")
    m.mav.command_long_send(m.target_system, m.target_component,
                            mavutil.mavlink.MAV_CMD_MISSION_START, 0, 0, 0, 0, 0, 0, 0, 0)
    t_start = time.time()
    reached, track, last_print = set(), [], 0
    mode, cur_seq = "AUTO", 0
    log = Path(a.log) if a.log else Path(a.waypoints).with_suffix(".track.csv")
    while time.time() - t_start < a.timeout:
        msg = m.recv_match(type=["MISSION_ITEM_REACHED", "GLOBAL_POSITION_INT", "HEARTBEAT",
                                 "STATUSTEXT", "MISSION_CURRENT"], blocking=True, timeout=5)
        if msg is None:
            continue
        t = msg.get_type()
        if t == "MISSION_ITEM_REACHED":
            if msg.seq not in reached:
                reached.add(msg.seq)
                print(f"  reached item {msg.seq}")
        elif t == "MISSION_CURRENT":
            cur_seq = msg.seq
        elif t == "GLOBAL_POSITION_INT":
            track.append((time.time() - t_start, msg.lat / 1e7, msg.lon / 1e7,
                          msg.relative_alt / 1000, mode, cur_seq))
            if time.time() - last_print > 10:
                last_print = time.time()
                print(f"  t={track[-1][0]:5.0f}s lat={track[-1][1]:.6f} lon={track[-1][2]:.6f} "
                      f"alt={track[-1][3]:.0f} m")
        elif t == "STATUSTEXT":
            print("  [AP]", msg.text)
        elif t == "HEARTBEAT" and msg.type != mavutil.mavlink.MAV_TYPE_GCS:
            mode = mavutil.mode_string_v10(msg)
            armed = msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
            if not armed and time.time() - t_start > 5:
                print("Disarmed after landing - mission finished")
                break

    with open(log, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "lat", "lon", "rel_alt_m", "mode", "mission_seq"])
        w.writerows(track)
    target_seqs = {r["seq"] for r in targets}
    got = len(target_seqs & reached)
    rep = compare(rows, track, log.with_suffix(".png"))
    rep.update(waypoint_file=str(a.waypoints), reached_items=sorted(reached),
               target_waypoints_reached=f"{got}/{len(target_seqs)}",
               wall_time_s=round(time.time() - t_start, 1))
    rep_file = Path(a.waypoints).with_suffix(".flight_report.json")
    rep_file.write_text(json.dumps(rep, indent=2))
    print(f"\nRESULT: target waypoints reached {got}/{len(target_seqs)} "
          f"(MISSION_ITEM_REACHED); within 5 m: {rep['waypoints_within_5m']}/{rep['waypoints']}")
    print(f"        cross-track error mean {rep['cross_track_mean_m']} m, "
          f"p95 {rep['cross_track_p95_m']} m, max {rep['cross_track_max_m']} m")
    print(f"        planned {rep['planned_length_m'] / 1000:.2f} km, flown "
          f"{rep['flown_length_m'] / 1000:.2f} km, wall time {rep['wall_time_s']:.0f} s")
    print(f"        track {log}, plot {log.with_suffix('.png')}, report {rep_file}")


if __name__ == "__main__":
    main()

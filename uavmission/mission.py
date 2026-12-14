"""Waypoint file writer: QGroundControl / Mission Planner 'QGC WPL 110' text format.

Each line: seq current frame command p1 p2 p3 p4 lat lon alt autocontinue (tab separated)
  frame 0 = absolute (MSL) - used for the home row
  frame 3 = relative to home altitude - used for all mission items
Commands used (MAVLink MAV_CMD_*):
  16 NAV_WAYPOINT  (p1 = hold time s)
  19 NAV_LOITER_TIME (p1 = seconds)
  20 NAV_RETURN_TO_LAUNCH
  21 NAV_LAND
  22 NAV_TAKEOFF
"""
from __future__ import annotations
from pathlib import Path

NAV_WAYPOINT, NAV_LOITER_TIME, NAV_RTL, NAV_LAND, NAV_TAKEOFF = 16, 19, 20, 21, 22


def build_items(home, waypoints, altitude_m=100.0, loiter_s=0.0,
                return_home=True, land=True, home_alt_msl=0.0):
    """Return a list of mission rows (dicts). Row 0 is the home position."""
    rows = [dict(cmd=NAV_WAYPOINT, frame=0, current=1, p=(0, 0, 0, 0),
                 lat=home[0], lon=home[1], alt=home_alt_msl)]
    rows.append(dict(cmd=NAV_TAKEOFF, frame=3, current=0, p=(0, 0, 0, 0),
                     lat=0.0, lon=0.0, alt=altitude_m))
    for lat, lon in waypoints:
        if loiter_s > 0:
            rows.append(dict(cmd=NAV_LOITER_TIME, frame=3, current=0, p=(loiter_s, 0, 0, 0),
                             lat=lat, lon=lon, alt=altitude_m))
        else:
            rows.append(dict(cmd=NAV_WAYPOINT, frame=3, current=0, p=(0, 0, 0, 0),
                             lat=lat, lon=lon, alt=altitude_m))
    if return_home:
        rows.append(dict(cmd=NAV_RTL, frame=3, current=0, p=(0, 0, 0, 0), lat=0, lon=0, alt=0))
    elif land:
        rows.append(dict(cmd=NAV_LAND, frame=3, current=0, p=(0, 0, 0, 0), lat=0, lon=0, alt=0))
    return rows


def write_waypoints(path, home, waypoints, altitude_m=100.0, loiter_s=0.0,
                    return_home=True, land=True, home_alt_msl=0.0) -> Path:
    rows = build_items(home, waypoints, altitude_m, loiter_s, return_home, land, home_alt_msl)
    lines = ["QGC WPL 110"]
    for seq, r in enumerate(rows):
        lines.append("\t".join([
            str(seq), str(r["current"]), str(r["frame"]), str(r["cmd"]),
            *[f"{v:.8f}" for v in r["p"]],
            f"{r['lat']:.8f}", f"{r['lon']:.8f}", f"{r['alt']:.6f}", "1"]))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def read_waypoints(path) -> list[dict]:
    """Parse a QGC WPL 110 file back into rows (useful for tests and for SITL upload)."""
    rows = []
    for line in Path(path).read_text().splitlines()[1:]:
        f = line.split("\t")
        if len(f) < 12:
            continue
        rows.append(dict(seq=int(f[0]), current=int(f[1]), frame=int(f[2]), cmd=int(f[3]),
                         p=tuple(float(v) for v in f[4:8]), lat=float(f[8]), lon=float(f[9]),
                         alt=float(f[10]), autocontinue=int(f[11])))
    return rows

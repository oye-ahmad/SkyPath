"""A tiny fake ArduCopter that speaks just enough MAVLink to test scripts/fly_sitl.py
without installing ArduPilot (mission upload, GUIDED/AUTO modes, arming, takeoff,
waypoints, RTL, landing). It is NOT a flight simulator: it moves in straight lines at a
constant speed. Use real SITL for the project results.

    python tests/fake_vehicle.py --home 43.29900306,-85.38324139 --speedup 20 &
    python scripts/fly_sitl.py outputs/runs/<run>/<name>.waypoints
"""
import argparse
import math
import time
from pymavlink import mavutil

M = mavutil.mavlink
MODES = {"STABILIZE": 0, "AUTO": 3, "GUIDED": 4, "LOITER": 5, "RTL": 6, "LAND": 9}


def step_towards(lat, lon, alt, tlat, tlon, talt, dist_m, climb_m):
    dn = (tlat - lat) * 110_574
    de = (tlon - lon) * 111_320 * math.cos(math.radians(lat))
    d = math.hypot(dn, de)
    if d > 1e-6:
        f = min(1.0, dist_m / d)
        lat += dn * f / 110_574
        lon += de * f / (111_320 * math.cos(math.radians(lat)))
    da = talt - alt
    alt += max(-climb_m, min(climb_m, da))
    return lat, lon, alt, math.hypot(d * (1 - min(1.0, dist_m / max(d, 1e-6))), talt - alt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True)
    ap.add_argument("--connect", default="udpout:127.0.0.1:14550")
    ap.add_argument("--speed", type=float, default=10.0)
    ap.add_argument("--speedup", type=float, default=20.0)
    ap.add_argument("--max-time", type=float, default=600)
    a = ap.parse_args()
    hlat, hlon = map(float, a.home.split(","))
    m = mavutil.mavlink_connection(a.connect, source_system=1, source_component=1)
    lat, lon, alt = hlat, hlon, 0.0
    mode, armed, running = MODES["STABILIZE"], False, False
    items, expected, cur = [], 0, 0
    last_hb = last_pos = 0.0
    t_end = time.time() + a.max_time
    dt = 0.05
    while time.time() < t_end:
        now = time.time()
        if now - last_hb > 0.5:
            base = M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | (M.MAV_MODE_FLAG_SAFETY_ARMED if armed else 0)
            m.mav.heartbeat_send(M.MAV_TYPE_QUADROTOR, M.MAV_AUTOPILOT_ARDUPILOTMEGA, base, mode,
                                 M.MAV_STATE_ACTIVE)
            m.mav.gps_raw_int_send(0, 3, int(lat * 1e7), int(lon * 1e7), int(alt * 1000),
                                   100, 100, 0, 0, 12)
            last_hb = now
        if now - last_pos > 0.1:
            m.mav.global_position_int_send(0, int(lat * 1e7), int(lon * 1e7), int(alt * 1000),
                                           int(alt * 1000), 0, 0, 0, 0)
            m.mav.mission_current_send(cur)
            last_pos = now
        msg = m.recv_match(blocking=False)
        while msg is not None:
            t = msg.get_type()
            if t == "COMMAND_LONG":
                if msg.command == M.MAV_CMD_REQUEST_MESSAGE:
                    m.mav.home_position_send(int(hlat * 1e7), int(hlon * 1e7), 0, 0, 0, 0,
                                             [1, 0, 0, 0], 0, 0, 0)
                elif msg.command == M.MAV_CMD_COMPONENT_ARM_DISARM:
                    armed = msg.param1 == 1
                elif msg.command == M.MAV_CMD_DO_SET_MODE:
                    mode = int(msg.param2)
                elif msg.command == M.MAV_CMD_MISSION_START:
                    running, cur = True, 1
                m.mav.command_ack_send(msg.command, M.MAV_RESULT_ACCEPTED)
            elif t == "SET_MODE":
                mode = msg.custom_mode
                if mode == MODES["AUTO"] and armed:
                    running, cur = True, max(cur, 1)
            elif t == "MISSION_CLEAR_ALL":
                items = []
                m.mav.mission_ack_send(msg.get_srcSystem(), msg.get_srcComponent(),
                                       M.MAV_MISSION_ACCEPTED)
            elif t == "MISSION_COUNT":
                expected, items = msg.count, []
                m.mav.mission_request_int_send(msg.get_srcSystem(), msg.get_srcComponent(), 0)
            elif t == "MISSION_ITEM_INT":
                items.append(msg)
                if len(items) < expected:
                    m.mav.mission_request_int_send(msg.get_srcSystem(), msg.get_srcComponent(),
                                                   len(items))
                else:
                    m.mav.mission_ack_send(msg.get_srcSystem(), msg.get_srcComponent(),
                                           M.MAV_MISSION_ACCEPTED)
            msg = m.recv_match(blocking=False)

        if running and armed and mode == MODES["AUTO"] and cur < len(items):
            it = items[cur]
            dist, climb = a.speed * a.speedup * dt, 3.0 * a.speedup * dt
            done = False
            if it.command == 22:                                   # takeoff
                alt = min(it.z, alt + climb); done = alt >= it.z - 0.1
                tgt_alt = it.z
            elif it.command in (16, 19):
                lat, lon, alt, rem = step_towards(lat, lon, alt, it.x / 1e7, it.y / 1e7, it.z,
                                                  dist, climb)
                done = rem < 1.0
            elif it.command in (20, 21):                           # RTL / LAND
                tlat, tlon = (hlat, hlon) if it.command == 20 else (lat, lon)
                lat, lon, _, rem = step_towards(lat, lon, alt, tlat, tlon, alt, dist, 0)
                if rem < 1.0:
                    alt = max(0.0, alt - climb)
                    if alt <= 0.0:
                        armed, running, done = False, False, True
            if done:
                m.mav.mission_item_reached_send(cur)
                cur += 1
                if cur >= len(items):
                    running = False
        time.sleep(dt)


if __name__ == "__main__":
    main()

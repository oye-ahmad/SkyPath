# Flying a generated mission in ArduPilot SITL

The planner writes `outputs/runs/<run>/<name>.waypoints`. The flight script
`scripts/fly_sitl.py` is fixed: for every new mission you only pass a different file.

## One-time setup

ArduPilot SITL runs on Linux. On Windows use **WSL2 with Ubuntu 22.04**.

```bash
# inside Ubuntu / WSL2
sudo apt update && sudo apt install -y git python3-pip
git clone --recurse-submodules https://github.com/ArduPilot/ardupilot.git
cd ardupilot
Tools/environment_install/install-prereqs-ubuntu.sh -y
. ~/.profile                       # puts sim_vehicle.py on the PATH
./waf configure --board sitl && ./waf copter      # first build takes ~10 min
```

Then, in the project folder (same Ubuntu shell, or Windows if you connect over UDP):

```bash
pip install -r requirements.txt    # includes pymavlink and MAVProxy
```

## Every run (3 terminals' worth of steps)

1. **Plan** (any OS):
   ```bash
   python scripts/plan.py --image 14 --command "fly over the buildings at 80 m"
   ```
   It prints the SITL start line and saves it as `sitl_command.txt` in the run folder.

2. **Start SITL at the mission home** (Ubuntu/WSL), for example:
   ```bash
   sim_vehicle.py -v ArduCopter --console --map -l 42.80212472,-85.67323194,0,0
   ```
   Wait until the console shows the vehicle has GPS lock / "EKF3 IMU0 is using GPS"
   (about 30 s). The `--map` window will show the mission once it is uploaded.
   The home must match: the drone starts where `-l` says, so a mission for another image
   needs SITL restarted with that image's line. The flight script refuses to fly if the
   drone is more than 300 m from the mission home and prints the correct command.

3. **Fly** (from another terminal):
   ```bash
   python scripts/fly_sitl.py outputs/runs/img14__fly_over_the_buildings_at_80_m/img14.waypoints
   ```
   Default connection is `udp:127.0.0.1:14550` (MAVProxy, started by `sim_vehicle.py`).
   Without MAVProxy, run the bare binary and use `--connect tcp:127.0.0.1:5760`.
   From Windows to SITL in WSL2, add `--out udp:<windows-ip>:14550` to `sim_vehicle.py`
   and keep the default connection in the script.

   Options: `--speed 10` (m/s, sets WPNAV_SPEED), `--timeout 1800`.

4. **Check the result** (written next to the waypoint file):
   * `<name>.track.png`: planned path (yellow) against the flown track (red)
   * `<name>.flight_report.json`: waypoints reached, closest approach per waypoint,
     cross-track error mean / p95 / max, planned vs flown km
   * `<name>.track.csv`: the raw log
   * `python scripts/plot_track.py --image 14 <name>.track.csv` draws the track on the
     satellite image.

To speed things up, start SITL with `--speedup 5` (time-based timeouts are wall-clock).

## Testing without ArduPilot

`tests/fake_vehicle.py` is a minimal MAVLink drone (straight-line motion, no physics) that
answers the same messages as ArduCopter. It is only for checking that the scripts work:

```bash
python tests/fake_vehicle.py --home 42.80212472,-85.67323194 --speedup 20 &
python scripts/fly_sitl.py outputs/runs/<run>/<name>.waypoints
```
Use real SITL for the results you report.

## Optional: MAVSDK

The project uses pymavlink because it ships with MAVProxy and needs no extra server. A MAVSDK
version would read the same `.waypoints` rows (`uavmission.mission.read_waypoints`) and send
them with `mission_raw.upload_mission(...)`. Note that MAVSDK's
`import_qgroundcontrol_mission` expects the JSON `.plan` format, not the WPL 110 text.

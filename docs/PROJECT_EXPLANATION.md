# UAV Mission Planner: complete project explanation

Course: Image Processing and Analysis (IPA).
Authors: Ahmad (23-CP-59), Mariyam Fatima (23-CP-09).

This document explains the whole project: the goal, how a run flows from image to drone
flight, every module and every technique (what it does and why it is there), how the
results are measured, how to run and test everything, and the known limitations.
`PIPELINE.md` has the same techniques as compact tables; `SITL_GUIDE.md` has the simulator
steps.

---

## 1. Goal

A drone operator has a satellite image of an area and says what to fly over:
*"fly over the buildings"*, *"visit the lakes"*, *"follow the roads"*, *"survey the trees"*.
The program must:

1. accept the image and the natural-language command;
2. correct and enhance the image with many image processing techniques (classic,
   intermediate and modern) and show every step;
3. find only the requested targets and mark them with dots;
4. plan the best flight path (short flight time, full coverage of the targets);
5. write a mission file (`.waypoints`) that ArduPilot understands;
6. fly that file in the ArduPilot simulator (SITL) with one fixed pymavlink script, where
   only the waypoint file changes from run to run, and check the drone followed it.

A free LLM/VLM (Google Gemini) understands the command and can double-check the dots, so the
project also satisfies the "VLM" requirement, but every step also works offline.

---

## 2. One run, step by step

```
           ┌──────────────┐    ┌───────────────────┐    ┌──────────────────┐
 image ───►│ 2. IPA chain │───►│ 3. class detector │───►│ dots on targets  │
           └──────────────┘    └───────────────────┘    └────────┬─────────┘
 command ─► 1. Gemini / keywords: classes, mode, altitude          │ (optional VLM check)
                                                                   ▼
 corner GPS ──────────────────► 5. pixel→GPS ◄── 4. path planner (TSP / roads / coverage)
                                      │
                                      ▼
                           <name>.waypoints  ──►  6. fly_sitl.py + ArduPilot SITL
                                                   track, plot, cross-track error
```

Example (`python scripts/plan.py --image 14 --command "fly over the buildings at 80 m"`):

1. Gemini returns `{"classes": ["building"], "mode": "auto", "altitude_m": 80, ...}`.
2. The IPA chain produces 31 images (analysis, 7 enhancement steps, feature maps).
3. The building detector finds 26 roofs and draws 26 red dots (`1_detections.png`).
4. Roofs closer than the camera footprint are merged into 18 waypoints; the tour is
   optimised from 4.5 km (detection order) to 3.1 km, about 35 % shorter.
5. Each waypoint pixel becomes latitude/longitude; the mission file has take-off to 80 m,
   18 waypoints, return to launch.
6. SITL is started at the mission home; `fly_sitl.py` uploads the file, flies it and
   reports how closely the drone followed the plan.

---

## 3. Inputs

| Input | Where it comes from |
|---|---|
| Image | any north-up satellite image; the 30 benchmark images are in `benchmark-UAV-VLPA-nano-30/images/` (512 × 512 px, about 1.5 m per pixel, Michigan, USA) |
| Corner GPS | `parsed_coordinates.csv` gives the north-west and south-east corners of every benchmark image (image 18 has a typo, fixed in `dataset.py`); for your own image you type them in the GUI or pass `--corners` |
| Command | free text, typed in the GUI or passed with `--command` |
| Gemini key | optional, in the local `.env` file |

---

## 4. Module by module

### 4.1 `uavmission/llm.py` and `uavmission/command_parser.py`: understanding the command

* **Keyword parser** (`command_parser.py`, always available). Regular expressions find:
  target classes from a synonym table (lake/pond/reservoir → water, house/warehouse/barn →
  building, street/highway → road, trees/forest/woods → vegetation, farmland/crops →
  field, traffic circle → roundabout); altitude ("at 80 m", "300 ft" converted to metres);
  return home or not; hover/loiter time; visiting order (north to south ...); "first 3";
  and the planning **mode**:
  * `points`: visit each object (default for buildings, water, roundabouts);
  * `lines`: fly along it (default for roads; words follow / along / patrol);
  * `area`: cover the whole region with a lawn-mower pattern (default for vegetation and
    fields; words survey / map / scan / cover / sweep).
* **Gemini parser** (`parse_command_llm`). The command is sent with a short instruction and
  Gemini answers in JSON with the same fields. Unusual wording ("please check every
  warehouse, 70 metres up, then come back") is understood better than by keywords. If the
  key is missing, the network fails, or the answer is unusable, the keyword result is used.
* **Model choice.** Free Gemini model names change over time, so `llm.py` tries a list
  (text: `gemini-flash-lite-latest`, `gemini-3.5-flash-lite`, `gemini-flash-latest`; images:
  `gemini-3.5-flash`, `gemini-flash-latest`, `gemini-flash-lite-latest`), retries on
  "busy" (HTTP 503/429) and remembers the first model that answers. Override with
  `GEMINI_MODEL` / `GEMINI_VLM_MODEL` in `.env`.
* **Key handling.** `load_dotenv()` reads `GEMINI_API_KEY` from `.env` in the project
  folder into the environment. The key is never written in code, reports or outputs.

### 4.2 `uavmission/ipa_chain.py`: the image processing chain

All 31 outputs are saved in `stages/` with a caption and collected in
`ipa_contact_sheet.png`. The chain has three parts.

**A. Analysis: measure what is wrong before changing anything**

* *Noise estimate* (wavelet method of Donoho, `estimate_sigma`): the median absolute value
  of the finest diagonal wavelet coefficients / 0.6745. It sets the denoising strength.
* *Histograms* (`A2_histograms.png`): distribution of each colour channel before and after.
* *Fourier spectrum* (`A1_fft_spectrum`): log magnitude of the 2-D FFT; shows dominant
  directions (roads, crop rows) and periodic patterns.
* *Quality metrics* in `report.md`: Shannon entropy of the grey histogram (information),
  RMS contrast (grey standard deviation), sharpness (variance of the Laplacian),
  colourfulness (Hasler and Süsstrunk), mean brightness, and PSNR / SSIM between the
  original and the denoised image (how much the denoiser changed).

**B. Enhancement: seven steps, each fixing one defect**

1. **Non-local means denoising** (`B1`). Every pixel is replaced by a weighted average of
   pixels whose surrounding 7 × 7 patches look similar, searched in a 21 × 21 window.
   Unlike a Gaussian blur it keeps edges, because a roof edge only averages with other roof
   edges. Strength h = 0.35 × estimated sigma, limited to 3–7.
2. **Grey-world white balance** (`B2`). Assumes the average colour of a scene is grey and
   scales each channel towards the common mean; applied at 50 % strength so green and tan
   stay natural. Removes colour casts from the camera or atmosphere.
3. **Homomorphic filtering** (`B3`). An image is illumination × reflectance. Taking the log
   turns the product into a sum; in the Fourier domain a Gaussian high-emphasis filter
   (gain 0.75 at low frequencies, 1.25 at high) reduces slowly varying illumination (haze,
   vignetting) and boosts detail; exp returns to intensities. Done on the CIELAB L channel
   only, so colours are untouched.
4. **Adaptive gamma correction** (`B4`). Chooses γ so the mean luminance maps to mid-grey
   (mean^γ = 0.5), limited to 0.7–1.4. Corrects images that are too dark or too bright.
5. **CLAHE** (`B5`). Contrast Limited Adaptive Histogram Equalisation on L in 8 × 8 tiles,
   clip limit 2: local contrast improves in every region of the image, and the clip limit
   stops noise from being amplified.
6. **Guided filter** (`B6`, He, Sun and Tang 2010, implemented here with box filters). In
   every small window the output is a linear function of the guide image, q = a·I + b. Where
   the window is flat (low variance) it smooths; where there is an edge it keeps it. A fast,
   modern edge-preserving smoother.
7. **Unsharp masking** (`B7`). output = image + 0.6 × (image − Gaussian blur): restores the
   edge sharpness lost in the previous steps. This is the **enhanced image** used by the
   detectors.
8. **Multi-scale Retinex** (`B8`, comparison only): average over three scales of
   log(image) − log(Gaussian-blurred image); an illumination-invariant view shown to compare
   with the homomorphic filter.

**C. Feature maps: turning pixels into evidence**

| Map | How it is computed | Used for |
|---|---|---|
| HSV, CIELAB channels (`C1`, `C2`) | colour-space conversions | brightness (V, L) and saturation (S) tests |
| Excess green ExG (`C3`) | 2g − r − b on normalised r, g, b | green vegetation |
| VARI | (G − R)/(G + R − B) | vegetation (stored for experiments) |
| Blue-water index (`C4`) | (B − R)/(B + R) | water |
| Local standard deviation (`T1`) | √(E[x²] − E[x]²) in 11 × 11 windows | texture: forest is rough, water / roofs / fields smooth |
| Local entropy (`T2`) | entropy of grey levels in a disc of radius 5 | texture, water rejection |
| Gabor energy (`T3`) | maximum response of 4 oriented Gabor filters | oriented texture |
| Local binary patterns (`T4`) | uniform LBP, 8 neighbours | micro-texture codes |
| Sobel, Scharr magnitude (`E1`, `E2`) | first derivatives | edges |
| Laplacian of Gaussian (`E3`) | second derivative after σ = 2 blur | blobs and edges |
| Canny (`E4`) | thresholds at 0.67 and 1.33 × median grey | thin edge map |
| White / black top-hat (`M1`, `M2`) | image − opening, closing − image (31 px disc) | small bright / dark objects |
| Sato ridge filter (`R1`) | eigenvalues of the Hessian at σ = 1.5, 2.5, 3.5 | bright line structures: roads |
| Otsu, adaptive threshold (`G1`, `G2`) | global between-class variance; local Gaussian mean | automatic thresholds |
| k-means clustering (`G3`) | 6 colour clusters in CIELAB | colour segmentation |
| Mean-shift filtering (`G4`) | spatial-colour mode seeking | region flattening |
| SLIC superpixels (`G5`) | k-means in (L, a, b, x, y), ~400 regions | boundary refinement for water |

### 4.3 `uavmission/targets.py`: one detector per class, ending in dots

Each detector returns a mask, a list of detections (centroid, area, contour) and its own
intermediate images (also saved in `stages/`).

**Buildings (points)**
1. Roof cue: white top-hat with a 61 px disc (bright *relative to the surroundings*, so
   bright fields do not count) ≥ max(25, 0.7 × Otsu), and L ≥ max(Otsu, 80th percentile),
   and saturation ≤ 50 (roofs are grey or white, fields are tan).
2. Morphology: opening 3 × 3 (specks), closing 5 × 5 (gaps in the roof), filling only small
   holes (a road loop must not be filled into a fake roof).
3. **Opening by reconstruction**: erode with a 6 px disc, then grow back inside the
   original mask. Thin bright structures (roads, paths) disappear completely; thick roofs
   come back with their exact shape.
4. Component test: aspect ratio ≤ 7 and mean width (area / skeleton length) ≥ 5 px rejects
   long thin leftovers.
5. **Distance transform + marker watershed**, only for non-convex blobs (solidity < 0.85):
   peaks of the distance map are the centres of touching roofs; the watershed splits them.
6. Shape descriptors per region: area 50–40 000 px, solidity ≥ 0.70, rectangularity
   (area / minimum-area rectangle) ≥ 0.55, aspect ≤ 5, shortest side ≥ 5 px.
7. Region tests: mostly *not* on a Hessian road ridge; median saturation ≤ 35; and
   **step-edge contrast** ≥ 60 (mean L inside the roof minus mean L in a 7 px ring around
   it). Bare soil fades into the field, roofs do not.
8. Centroid from image moments (cx = M10/M00, cy = M01/M00) → the dot.

**Water (points)**
1. The colour + texture detector from the first phase (`detectors/water.py`, evaluated
   with precision / recall): (blue-dominant and not bright, or very dark) and smooth.
2. Union with the blue-water index above its 97th percentile where texture is low.
3. Reject very high local entropy; **SLIC majority vote** (a superpixel is water if ≥ 50 %
   of it is) for clean shorelines; opening, closing, hole filling, area ≥ 300 px.
4. Reject near-perfect rectangles (dark flat roofs), then centroids.

**Roads (lines)**
1. Sato ridge response above its 88th percentile, and low saturation, and not dark;
   building roofs (dilated) masked out because roof edges also give ridges.
2. Closing, small-object removal, **skeletonisation** to one-pixel centre lines.
3. **Probabilistic Hough transform** finds straight segments; nearly collinear pieces
   (angle < 6°, offset < 6 px) are merged.
4. Each merged segment is validated by sampling profiles along it: ≥ 75 % on the ridge
   mask; differs from *both* flanks (7 px away) in brightness or saturation (a road is a
   strip, a field edge differs on one side only); not too patchy along its length; at least
   one smooth flank (rejects forest and car parks).
5. The segments are the targets; dots are drawn at their mid-points.

**Vegetation (area)** Regional texture energy (21 × 21 mean of local std ≥ 20) and darker
than the 40th percentile and coloured (not grey asphalt), or excess-green; closing /
opening / small-hole filling; regions ≥ 1500 px. (The images are early spring, many trees
have no leaves, so texture is the main cue.)

**Fields (area)** Low regional texture, not water, not a bright grey roof; large opening;
regions ≥ 6000 px. Building and water masks are subtracted.

**Roundabouts (points)** The evaluated Hough-circle detector from the first phase
(`detectors/roundabout.py`): circle candidates verified by an asphalt ring around a
contrasting island.

**Optional VLM step** (`mission_pipeline.apply_vlm`): `--vlm verify` sends the image with
numbered dots to Gemini and keeps only the numbers it confirms; `--vlm fuse` also asks Gemini
to point at every instance (it returns [y, x] in 0–1000) and adds points that are more than
15 px from any IPA dot (drawn with a white ring). Example on image 14 (buildings): IPA found
26, Gemini rejected 12 road/soil false alarms and added 6 houses inside the forest.

### 4.4 `uavmission/planner.py`: the optimised path

All planning is done in metres (pixels × metres-per-pixel from the corner GPS).

* **Camera footprint**: a nadir camera with 70° field of view sees a strip
  w = 2 · h · tan(35°) wide: 112 m at 80 m altitude, 140 m at 100 m.
* **Points (buildings, water, roundabouts)**
  1. *Footprint clustering*: complete-linkage hierarchical clustering with threshold
     0.7 · w. All targets in a cluster are within that distance of each other, so one
     photo from the cluster centre shows all of them. Fewer stops, same coverage.
  2. *Travelling salesman tour from home*: nearest neighbour (greedy start) → **2-opt**
     (reverse a segment whenever two crossing edges can be uncrossed) → **Or-opt** (move
     chains of 1–3 stops to a better place) → 2-opt again. If OR-tools is installed, its
     guided local search runs too and the shorter tour wins. The report lists the tour
     length after every method.
* **Lines (roads)**: each segment must be flown end to end in either direction. Greedy
  "nearest free end" construction, then 2-opt on the segment order with direction flips,
  minimising the empty transit between segments.
* **Areas (vegetation, fields, or any class with "survey")**: **boustrophedon (lawn-mower)
  coverage**. For each region the sweep angle (0–170° in 10° steps) that gives the smallest
  width across the sweeps, so the fewest passes and turns, is chosen. The region is rotated,
  cut by parallel lines spaced w · (1 − 20 % overlap) apart, the runs inside the region are
  kept and rotated back, and all runs are joined with the segment router, which produces the
  alternating back-and-forth pattern.
* **Metrics**
  * distance (closed tour back home);
  * estimated flight time = climb (alt / 2.5 m/s) + distance / 10 m/s + per-waypoint
    stop penalty (v/a = 4 s) + turn penalty (0.6 s per radian) + hover time + descent
    (alt / 1.5 m/s);
  * number of waypoints and of turns sharper than 15°;
  * **coverage %**: the camera swath along the path (or the footprint square at each
    waypoint) is drawn on the target mask; coverage = covered target pixels / all target
    pixels;
  * saving against an **unoptimised baseline**: every raw detection in detection order
    (points) or a one-direction raster (areas).

### 4.5 `uavmission/geo.py` and `uavmission/mission.py`: pixels to a mission file

* Pixel → GPS is a linear interpolation between the NW and SE corners (valid for a
  north-up image of under 1 km): lat = lat_NW + (y / H)(lat_SE − lat_NW), likewise lon.
* Home is 10 % in from the NW corner (as in the UAV-VLA reference paper).
* Distances use the haversine formula on a 6371 km sphere.
* The `.waypoints` file is the QGC WPL 110 text format read by ArduPilot, Mission Planner,
  MAVProxy and QGroundControl. One row per item, tab separated:
  `seq current frame command p1 p2 p3 p4 lat lon alt autocontinue`.
  Row 0 is home; then `22 NAV_TAKEOFF` to the altitude; `16 NAV_WAYPOINT` per waypoint (or
  `19 NAV_LOITER_TIME` with p1 = seconds when the command asks to hover); finally
  `20 NAV_RETURN_TO_LAUNCH` (or `21 NAV_LAND`). Frame 3 = altitude relative to home.

### 4.6 `uavmission/mission_pipeline.py`: putting it together

`run(image, bounds, command, out_dir, vlm=..., progress=callback)` calls all of the above
in order, saves every picture immediately, writes the waypoint file, `report.md`,
`report.json` and `sitl_command.txt`, and calls `progress(...)` after each result so the GUI
can show it live.

### 4.7 `gui.py`: the desktop interface

Built with Tkinter (part of Python on Windows) and Pillow.

* **Left panel**: choose an image file or pick a benchmark number (corner GPS fill in
  automatically; for other images type them); type the command or choose an example; see
  whether a Gemini key is found and set one (saved only to `.env`); choose IPA-only, VLM
  verify or VLM fuse; press **RUN**; progress bar and status.
* **Tabs on the right**:
  * *Input image*;
  * *Processing steps*: the list fills in while the pipeline runs (original, FFT,
    each enhancement step, every feature map, the detector's own masks, the dots, the
    planned path); click any entry to view it large;
  * *Detections (dots)*; *Planned path*;
  * *Report* (the same `report.md`); *Waypoints file* (the file content); *Log*.
* **Result buttons**: open the output folder, save the waypoint file elsewhere, copy the
  SITL start command, and **Fly in SITL**, which runs `fly_sitl.py` on the new file and
  then shows the planned-vs-flown plot.
* Every result shown is also saved in `outputs/runs/<image>__<command>_<time>/`.

### 4.8 `scripts/fly_sitl.py`: the fixed flight script

1. Connects with pymavlink (`udp:127.0.0.1:14550` by default, MAVProxy's output).
2. Waits for a GPS fix and a home position.
3. Checks the simulated drone is within 300 m of the mission's home row. If not, it stops
   and prints the exact `sim_vehicle.py -l ...` line to restart SITL at the right place.
4. Sets the cruise speed (`WPNAV_SPEED`) and RTL altitude, uploads the mission with the
   MAVLink mission protocol (MISSION_COUNT → MISSION_REQUEST_INT → MISSION_ITEM_INT →
   MISSION_ACK).
5. GUIDED → arm (retries while pre-arm checks run) → AUTO → MISSION_START.
6. Logs GLOBAL_POSITION_INT, flight mode and current item until the drone has landed and
   disarmed.
7. Compares the track with the plan: closest approach to each waypoint, waypoints within
   5 m, **cross-track error** (distance from each track point to the planned polyline:
   mean, 95th percentile, max), planned vs flown length. Writes `<name>.track.csv`,
   `<name>.track.png` and `<name>.flight_report.json`.

Only the `.waypoints` argument changes between runs.

---

## 5. Outputs of one run

```
outputs/runs/img14__fly_over_the_buildings_at_80_m/
├── stages/                 00_original … G5_slic_superpixels, A2_histograms,
│                           building_1 … building_5 (detector steps)
├── ipa_contact_sheet.png   all stages on one page (for the report / slides)
├── enhanced.png            the enhanced image
├── 1_detections.png        dots on the targets
├── 2_route.png             numbered route, home star, camera swath
├── img14.waypoints         the mission
├── report.md / .json       metrics
├── sitl_command.txt        how to start SITL for this mission
└── (after flying) img14.track.csv, img14.track.png, img14.flight_report.json
```

---

## 6. Testing

* `python -m pytest -q tests`: 16 tests: pixel/GPS round trip, haversine, the TSP
  heuristics against brute force, footprint clustering, lawn-mower coverage > 95 % on a
  rectangle, guided filter keeps a step edge, the IPA chain produces all stages, the
  command parser (classes and modes), and a full pipeline run on a synthetic scene that
  must produce a valid waypoint file inside the image.
* The pipeline was run on all 30 benchmark images for five commands without errors.
* `tests/fake_vehicle.py` is a minimal MAVLink drone (straight-line motion) that answers
  like ArduCopter; with it `fly_sitl.py` completed a mission with 18 of 18 waypoints
  reached. It only checks the protocol; the real results come from ArduPilot SITL.

---

## 7. Known limitations (state them in the report)

* Small houses under about 12 × 12 m and dark or coloured roofs are often missed; bare
  soil patches can pass as roofs. `--vlm verify` removes most false alarms, `--vlm fuse`
  adds missed houses.
* Roads: a bright strip beside a tree line can pass as a road; roads inside forest are
  usually rejected.
* Fields with strong crop-row texture are not found (the cue is smoothness).
* Vegetation: the imagery is early spring; car parks can leak into the mask.
* The flight-time model is kinematic (no wind or battery model).
* Pixel → GPS assumes a north-up image with known corners and no terrain relief.

---

## 8. Glossary

| Term | Meaning |
|---|---|
| SITL | Software In The Loop: ArduPilot's flight code running on a PC with a simulated drone |
| MAVLink | the message protocol between ground station and autopilot |
| pymavlink | Python library for MAVLink |
| QGC WPL 110 | text format of mission files |
| AUTO / GUIDED / RTL | ArduCopter flight modes: fly the mission / accept commands / return to launch |
| TSP | travelling salesman problem: shortest closed tour through all points |
| Boustrophedon | "as the ox ploughs": back-and-forth coverage pattern |
| Footprint / swath | ground width seen by the camera |
| Cross-track error | distance between the flown track and the planned path |
| VLM | vision-language model (here Gemini looking at the image) |

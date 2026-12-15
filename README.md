# SkyPath 🛰️ ➜ 🚁

**From satellite pixels to drone flight paths.**

SkyPath turns a satellite image and a plain-English command, such as *"fly over the buildings and ponds and fields"*, into an optimised, ready-to-fly ArduPilot drone mission. Classical image processing finds the targets, route optimisation plans the shortest path, and ArduPilot SITL checks that a simulated drone actually flies it. It runs offline on a laptop CPU.

> Image Processing and Analysis (IPA) course project
> **Ahmad** (23-CP-59) · **Mariyam Fatima** (23-CP-09)

<p align="center"><img src="docs/images/gui_img12_route.jpg" width="90%" alt="SkyPath GUI: optimised route over buildings, ponds and fields on benchmark image 12"></p>
<p align="center"><em>Real test, benchmark image 12, "fly over the buildings and ponds and fields": 21 targets, 23 waypoints, 5.26 km, about 12.4 min of flight, 52% shorter than visiting the targets in detection order. Fields are covered with lawn-mower sweeps.</em></p>

---

## ✨ Highlights

- **Plain-English missions.** Commands are parsed offline by a keyword parser, or by Gemini when a free key is set. Several classes can be mixed in one command.
- **Six target classes.** Buildings, water, roundabouts, roads, trees and farm fields, each with its own classical detector.
- **Building detector with a learned classifier.** Multi-scale white and black top-hats, the Morphological Building Index and MSER propose candidate regions; gradient-boosted trees on 101 hand-crafted features (shape, colour, texture, shadow, HOG) keep the real roofs. F1 0.60 on images it never saw in training.
- **Resolution-aware roundabouts.** Sizes are set in metres and converted with the image's ground resolution, so the same detector works on 1.5 m/px benchmark images and 0.1 m/px Google Earth screenshots.
- **GeoTIFF input.** Open a GeoTIFF and SkyPath reads its georeferencing (affine transform and coordinate system: WGS 84, UTM, Web Mercator, more with pyproj), so no corner coordinates are needed.
- **30-stage image processing chain.** Analysis, 7-step enhancement and about 20 feature maps, every intermediate image saved.
- **Route optimisation.** Camera-footprint clustering, nearest neighbour + 2-opt + Or-opt (and OR-Tools when installed), road-following routes and lawn-mower coverage for areas.
- **Real mission files, checked in simulation.** QGC WPL 110 `.waypoints` files for ArduPilot, Mission Planner and QGroundControl, flown in ArduPilot SITL by a fixed script that reports waypoints reached and cross-track error.
- **Desktop GUI.** Dark interface with summary cards, zoom and pan, example commands and every processing step on its own tab.

## 🧭 How it works

```mermaid
flowchart LR
    A[Satellite image + corner GPS<br/>or GeoTIFF] --> C
    B["Command<br/>fly over the buildings at 80 m"] --> P[Keyword / Gemini parser]
    P --> C[IPA chain<br/>analysis, enhancement, feature maps]
    C --> D[Class detectors<br/>building · water · roundabout · road · tree · field]
    D --> V{{Optional<br/>Gemini verify / fuse}}
    V --> R[Route planner<br/>clustering + TSP, road routing, lawn-mower]
    D --> R
    R --> W[.waypoints<br/>QGC WPL 110]
    W --> S[ArduPilot SITL<br/>flight + track check]
```

<p align="center"><img src="docs/images/contact_sheet.jpg" width="85%" alt="Contact sheet of every image processing stage"></p>
<p align="center"><em>Every intermediate image of the IPA chain, saved as one contact sheet per run: Fourier spectrum, the 7 enhancement steps, colour indices, texture, edges, morphology, ridges and segmentation.</em></p>

Every technique and the reason it is used is explained in [`docs/PIPELINE.md`](docs/PIPELINE.md) and [`docs/PROJECT_EXPLANATION.md`](docs/PROJECT_EXPLANATION.md).

## 🧪 Real tests

These are runs of the GUI by the project team on benchmark images, with the default image-processing-only setting (no Gemini help).

| Image 17: detections | Image 17: route |
|---|---|
| ![detections on image 17](docs/images/gui_img17_detections.jpg) | ![route on image 17](docs/images/gui_img17_route.jpg) |
| Buildings (red), ponds (blue outlines) and fields (orange), 20 targets | 31 waypoints, 5.14 km, about 12.8 min, 55% shorter than unoptimised |

| Image 12: detections | Image 14: buildings at 80 m |
|---|---|
| ![detections on image 12](docs/images/gui_img12_detections.jpg) | ![route on image 14](docs/images/route.jpg) |
| 21 targets: farm buildings, a lake, a lagoon and the field | 18 waypoints after camera-footprint clustering |

**A Google Earth screenshot.** The POF Hospital roundabout in Wah Cantt, at about 0.1 m per pixel: the roundabout's island is found and a hover waypoint is placed on it.

<p align="center"><img src="docs/images/roundabout_route.jpg" width="55%" alt="Waypoint placed on the island of a roundabout in a Google Earth screenshot"></p>

### More missions

| Water: *"visit all lakes and ponds and come back"* | Roads: *"follow the roads at 60 m"* | Fields: *"map the farm fields at 120 m"* |
|---|---|---|
| ![water route](docs/images/water_route.jpg) | ![road route](docs/images/roads_route.jpg) | ![field coverage](docs/images/fields_route.jpg) |

## 📊 Results on the UAV-VLA benchmark (30 images)

SkyPath is evaluated on the 30-image **UAV-VLPA-nano-30** benchmark from the UAV-VLA paper, against the paper's system and a human operator.

### Buildings

Ground truth is the human operator's 425 building points; a detection counts if it is within 30 m of an unused ground-truth point (one-to-one Hungarian matching). Because the classifier learns from these labels, it is scored with **5-fold cross-validation by image**: it is trained, and its NMS radius and score threshold are tuned, on 24 images, then tested on the 6 it has never seen, and the 5 held-out folds are pooled. `python scripts/train_building_detector.py --ablation` reproduces every row (`outputs/building_detector_study.txt`).

| Buildings (held-out images) | Precision | Recall | F1 | KNN error |
|---|---|---|---|---|
| **SkyPath** | **0.62** | **0.59** | **0.60** | **40.3 m** |
| UAV-VLA (VLM), from their paper | | | | 34.2 m |

What each region-proposal technique contributes (same classifier, same protocol):

| Region proposals | Precision | Recall | F1 | KNN error |
|---|---|---|---|---|
| Single white top-hat (61 px) | 0.40 | 0.17 | 0.24 | 91.7 m |
| Multi-scale white top-hat (15, 31, 61 px) | 0.54 | 0.21 | 0.30 | 85.3 m |
| + black top-hat (dark and red roofs) | 0.44 | 0.36 | 0.39 | 57.9 m |
| + Morphological Building Index | 0.55 | 0.52 | 0.53 | 43.6 m |
| MSER only | 0.59 | 0.57 | 0.58 | 40.5 m |
| **All of the above (used)** | **0.62** | **0.59** | **0.60** | **40.3 m** |
| All of the above, logistic regression instead of boosted trees | 0.46 | 0.58 | 0.52 | 40.4 m |

The black top-hat and MSER find the dark-roofed houses in the woods that a bright-roof rule cannot see, and the classifier rejects bright soil, cars and road pieces by their colour, texture, shadow and shape together. The features the trees use most are CIELAB a*/b* (roof colour), local texture, region size, MBI contrast and HOG.

### Water

| Water (match radius 30 m) | Precision | Recall | F1 | KNN error |
|---|---|---|---|---|
| SkyPath | 0.55 | 0.52 | 0.53 | 64.1 m |

### Routes

| Route (same building points, haversine distance) | Length |
|---|---|
| Human operator's order, open path | 59.05 km |
| **SkyPath (NN + 2-opt), open path** | **50.12 km** (15.1% shorter) |
| Human operator's order, closed tour | 76.35 km |
| **SkyPath (NN + 2-opt), closed tour** | **66.74 km** (12.6% shorter) |
| UAV-VLA's own points, their order, closed tour | 79.72 km |
| UAV-VLA's points re-ordered by SkyPath | **61.53 km** |

### Speed

| System | Time for all 30 images |
|---|---|
| **SkyPath (building detection, laptop CPU)** | **about 2 min (4 s per image)** |
| UAV-VLA (VLM) | 5 min 24 s |
| Human operator | about 35 min |

A full mission (enhancement, detection, routing and pictures) takes about 10 s per image.

<p align="center">
  <img src="docs/images/route_comparison.jpg" width="70%" alt="Route length comparison chart">
  &nbsp;
  <img src="docs/images/sitl_track.jpg" width="28%" alt="Planned versus flown SITL track">
</p>

## ⚖️ Comparison with UAV-VLA

UAV-VLA (Sautenkov et al.) builds missions with large models: GPT extracts the goal from the command and the Molmo-7B vision-language model points at the objects, which needs an NVIDIA GPU and an internet connection for the language model. SkyPath answers the same question with classical image processing and a small classifier that runs offline on a laptop CPU. On the paper's own 30-image benchmark, SkyPath's building points are slightly less accurate than the VLM's (KNN error 40.3 m against 34.2 m), but it plans all 30 missions in about 2 minutes instead of 5 min 24 s. Its route optimiser is clearly better: re-ordering UAV-VLA's own points with SkyPath's TSP shortens their closed tour from 79.72 km to 61.53 km, and on the human operator's points SkyPath's tour is 12.6% shorter than the human's own order. SkyPath also goes beyond what UAV-VLA covers. It handles six target classes with point, line-following and area-coverage missions, reads GeoTIFFs with their real coordinate system, adapts to the image's ground resolution, writes standard ArduPilot waypoint files and checks them in SITL. Gemini can be added optionally to verify or add points, which combines the strengths of both approaches.

## 🚀 Getting started

Python 3.10 or newer on Windows, macOS or Linux.

```bash
git clone https://github.com/oye-ahmad/SkyPath.git
cd SkyPath
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Gemini key (optional, free)

Copy `.env.example` to `.env` and add your key from https://aistudio.google.com/apikey:

```
GEMINI_API_KEY=your-key-here
```

Without a key everything still works: commands go to the keyword parser and detection is pure image processing. Never commit your `.env`.

## 🕹️ Usage

**Desktop GUI** (open an image or GeoTIFF, type or click a command, watch every step):

```bash
python gui.py
```

Summary cards show targets, waypoints, route length, flight time and the saving over an unoptimised route. Images zoom with the mouse wheel, pan by dragging and fit again on double-click. Ctrl+O opens an image, Ctrl+Enter plans the mission.

**Command line, fully offline:**

```bash
python scripts/plan.py --image 14 --command "fly over the buildings at 80 m"
python scripts/plan.py --image 3  --command "visit all lakes and ponds and come back"
python scripts/plan.py --image 17 --command "follow the roads at 60 m"
python scripts/plan.py --image 17 --command "survey the trees at 120 m"
python scripts/plan.py --image 22 --command "map the farm fields at 120 m"
```

**With Gemini help** (needs `GEMINI_API_KEY`):

```bash
python scripts/plan.py --image 14 --command "fly over the buildings" --vlm verify   # remove wrong dots
python scripts/plan.py --image 14 --command "fly over the buildings" --vlm fuse     # also add missed targets
```

**Your own image** (north-up, with its corner coordinates):

```bash
python scripts/plan.py --image-file my.jpg --corners NW_LAT,NW_LON,SE_LAT,SE_LON --command "fly over the roundabouts and hover 5 seconds over each"
```

Give the image's real corner coordinates: SkyPath works out the ground resolution (metres per pixel) from them, and the detectors use it to size what they look for.

**A GeoTIFF** (georeferencing read from the file, no corners needed):

```bash
python scripts/make_sample_geotiffs.py --image 14      # writes data/samples/14_wgs84.tif and 14_utm.tif
python scripts/plan.py --image-file data/samples/14_utm.tif --command "fly over the buildings at 80 m"
```

The raster's affine transform and coordinate system turn every pixel into an exact latitude and longitude, so projected (UTM, Web Mercator) and slightly rotated rasters work. The building classifier was trained at about 1.5 m per pixel, so the GeoTIFF is resampled to 1.5 m/px (`--gsd 0` keeps the native resolution) and capped at 2048 px, with the georeference rescaled to match. The black no-data border of a re-projected raster is ignored. SkyPath reads GeoTIFFs with the pure-Python `tifffile` and supports WGS 84 / NAD83 lat/lon, Web Mercator and WGS 84 UTM zones; install `rasterio` or `pyproj` for any other coordinate system, and `imagecodecs` for LZW/JPEG compressed files. Good free sources are QGIS with the Esri World Imagery layer, or Google Earth Pro; NASA Worldview's imagery (30 m per pixel and coarser) is too coarse to show buildings or roundabouts.

Each run writes `outputs/runs/<image>__<command>/`:

| File | Content |
|---|---|
| `stages/*.png`, `ipa_contact_sheet.png` | every intermediate image of the IPA chain and the detector |
| `1_detections.png` | the dots on the targets |
| `2_route.png` | optimised path, waypoint numbers, home, camera swath |
| `<name>.waypoints` | QGC WPL 110 mission for ArduPilot / Mission Planner / QGroundControl |
| `report.md`, `report.json` | image-quality numbers, detections, route metrics, timings |
| `sitl_command.txt` | the command that starts SITL at this mission's home |

### Fly it in ArduPilot SITL

```bash
sim_vehicle.py -v ArduCopter --console --map -l <home_lat>,<home_lon>,0,0   # printed by plan.py
python scripts/fly_sitl.py outputs/runs/<run>/<name>.waypoints
```

The flight script never changes; only the waypoint file does. It saves the flown track, a planned-versus-flown plot and a report. On Windows, run SITL inside WSL2: see [`docs/SITL_GUIDE.md`](docs/SITL_GUIDE.md).

### Tests and evaluation

```bash
python -m pytest -q tests                              # 26 unit and pipeline tests
python scripts/train_building_detector.py --ablation   # building detector: CV study + final model
python scripts/route_on_reference.py                   # route comparison vs UAV-VLA and the human
python scripts/evaluate.py --cls water                 # water detector
python scripts/run_all_missions.py                     # missions for all 30 images
```

## 📁 Project layout

```
SkyPath/
├── gui.py                      desktop GUI (Tkinter)
├── uavmission/                 the library
│   ├── ipa_chain.py            analysis, 7-step enhancement, ~20 feature maps
│   ├── targets.py              building / water / road / vegetation / field / roundabout extraction
│   ├── building_detector.py    building proposals (top-hats, MBI, MSER), 101 features, NMS
│   ├── boosting.py             gradient-boosted trees + logistic regression in NumPy
│   ├── models/                 trained building classifier (JSON)
│   ├── detectors/              water and resolution-aware roundabout detectors
│   ├── geotiff.py              GeoTIFF reading, affine + CRS georeference, UTM / Web Mercator
│   ├── planner.py              clustering, TSP, road routing, lawn-mower coverage, metrics
│   ├── llm.py                  Gemini command parsing, VLM verify / point
│   ├── mission_pipeline.py     runs everything, saves pictures and report
│   ├── command_parser.py       offline keyword parser
│   └── geo.py, mission.py      pixel <-> GPS, .waypoints writer / reader
├── scripts/                    plan.py (main entry), fly_sitl.py, train_building_detector.py, ...
├── tests/                      unit tests + fake MAVLink vehicle
├── data/reference/             UAV-VLA reference plans (MIT licence) and human labels
├── benchmark-UAV-VLPA-nano-30/ 30 test images + corner GPS
├── docs/                       full explanation, pipeline tables, SITL guide
└── outputs/                    example runs and evaluation results
```

## 🛣️ Future work

- Label more images (or a second annotator) so the building classifier has more than 425 examples to learn from.
- Apply the same proposals + classifier approach to water and roads.
- Collect real roundabout images to measure the roundabout detector properly; the benchmark has none.
- Use the sun direction of each image instead of testing four shadow directions.
- Read multispectral GeoTIFF bands (near-infrared) for vegetation and water indices such as NDVI and NDWI.

## 🙏 Credits

- The benchmark images, reference plans and human labels come from **UAV-VLA** by Oleg Sautenkov et al., used under the MIT licence (see [`data/reference/LICENSE_uav-vla.txt`](data/reference/LICENSE_uav-vla.txt)).
- Built with OpenCV, scikit-image, SciPy, NumPy, Matplotlib, tifffile, pymavlink and ArduPilot SITL.

# SkyPath 🛰️ ➜ 🚁

**From satellite pixels to drone flight paths.**

SkyPath turns a satellite image and a plain-English command, such as *"fly over the buildings at 80 m"*, into an optimised, ready-to-fly ArduPilot drone mission. It uses classical image processing to find the targets, TSP route optimisation to plan the shortest path, and ArduPilot SITL to check that a simulated drone actually flies it.

> Image Processing and Analysis (IPA) course project
> **Ahmad** (23-CP-59) · **Mariyam Fatima** (23-CP-09)

<p align="center">
  <img src="docs/images/detections.jpg" width="45%" alt="Detected buildings marked with dots">
  &nbsp;
  <img src="docs/images/route.jpg" width="45%" alt="Optimised flight route over the detected buildings">
</p>
<p align="center"><em>Image 14, "fly over the buildings at 80 m": buildings found by the new proposal + classifier detector (left) and the optimised 18-waypoint route (right), 66% shorter than visiting them in detection order. Image 14 is one of the training images; held-out scores are in the results table.</em></p>

---

## ✨ Highlights

- **Plain-English missions.** Commands are parsed by Gemini when a key is set, or by an offline keyword parser when it is not.
- **30-stage image processing chain.** Analysis, 7-step enhancement (denoising, adaptive gamma, CLAHE, sharpening and more) and about 20 feature maps, all with saved intermediate images.
- **Five target classes.** Buildings, water, roads, vegetation and farm fields, each with its own classical detector.
- **Better building detection.** Multi-scale white and black top-hats, the Morphological Building Index and MSER propose regions; a gradient-boosted tree classifier on 101 hand-crafted features (shape, colour, texture, shadow, HOG) keeps the buildings. Held-out F1 rose from 0.31 to 0.60.
- **GeoTIFF input.** Open a GeoTIFF and SkyPath reads its georeferencing (affine transform + coordinate system: WGS 84, UTM, Web Mercator, more with pyproj) instead of needing corner coordinates.
- **Route optimisation.** Clustering by camera footprint, nearest neighbour + 2-opt + Or-opt (and OR-Tools when installed), road-following routes and lawn-mower coverage for areas.
- **Real mission files.** Writes QGC WPL 110 `.waypoints` files for ArduPilot, Mission Planner and QGroundControl.
- **Flight check in SITL.** A fixed pymavlink script flies the mission and reports waypoints reached and cross-track error.
- **Offline, no GPU.** A full mission (enhancement, detection, routing) takes about 10 s per image on a laptop CPU, with no internet needed.
- **Optional VLM help.** `--vlm verify` lets Gemini remove wrong dots; `--vlm fuse` also adds targets the IPA chain missed.

## 🧭 How it works

```mermaid
flowchart LR
    A[Satellite image + corner GPS<br/>or GeoTIFF] --> C
    B["Command<br/>fly over the buildings at 80 m"] --> P[Gemini / keyword parser]
    P --> C[IPA chain<br/>30 stages]
    C --> D[Class detector<br/>building · water · road · tree · field]
    D --> V{{Optional<br/>Gemini verify / fuse}}
    V --> R[Route planner<br/>clustering + TSP 2-opt / Or-opt]
    D --> R
    R --> W[.waypoints<br/>QGC WPL 110]
    W --> S[ArduPilot SITL<br/>flight + track check]
```

<p align="center">
  <img src="docs/images/contact_sheet.jpg" width="85%" alt="Contact sheet of every image processing stage">
</p>
<p align="center"><em>Every intermediate image of the IPA chain and the building detector, saved as one contact sheet per run.</em></p>

### More missions

| Water: *"visit all lakes and ponds and come back"* | Roads: *"follow the roads at 60 m"* | Fields: *"map the farm fields at 120 m"* |
|---|---|---|
| ![water route](docs/images/water_route.jpg) | ![road route](docs/images/roads_route.jpg) | ![field coverage](docs/images/fields_route.jpg) |

## 📊 Results on the UAV-VLA benchmark (30 images)

We evaluated SkyPath on the 30-image **UAV-VLPA-nano-30** benchmark from the UAV-VLA paper, against the paper's VLM system and a human operator. All numbers come from `outputs/reference_route_comparison.txt` and `outputs/eval_*_tau30.txt`.

### Route planning: SkyPath is shorter

| Route (same building points, haversine distance) | Length |
|---|---|
| Human operator's order, open path | 59.05 km |
| **SkyPath (NN + 2-opt), open path** | **50.12 km** (15.1% shorter) |
| Human operator's order, closed tour | 76.35 km |
| **SkyPath (NN + 2-opt), closed tour** | **66.74 km** (12.6% shorter) |
| UAV-VLA's own points, their order, closed tour | 79.72 km |
| UAV-VLA's points re-ordered by SkyPath | **61.53 km** |

### Detection: buildings, before and after

Ground truth is the human operator's 425 building points on images 1-30; a detection counts if it lies within 30 m of an unused ground-truth point. The new detector learns from these labels, so it is scored with **5-fold cross-validation by image**: it is trained, and its NMS radius and score threshold are tuned, on 24 images, then tested on the 6 it has never seen; the 5 held-out folds are pooled. The rule-based detectors have nothing learned and are scored on the same 30 images. Run `python scripts/train_building_detector.py --ablation` to reproduce every row (`outputs/building_detector_study.txt`).

| Building detector (held-out where learned) | Precision | Recall | F1 | KNN error |
|---|---|---|---|---|
| v1: bright-mask rules (earlier README numbers) | 0.40 | 0.25 | 0.31 | 87.0 m |
| v1: single 61 px white top-hat rules (earlier GUI/CLI detector) | 0.22 | 0.19 | 0.20 | 103.8 m |
| **v2: all proposals + boosted trees (now the default)** | **0.62** | **0.59** | **0.60** | **40.3 m** |
| UAV-VLA (VLM), from their paper | | | | 34.2 m |

What each classical technique adds (same classifier, same CV protocol, only the region proposals change):

| Region proposals | Precision | Recall | F1 | KNN error |
|---|---|---|---|---|
| Single white top-hat (61 px) | 0.40 | 0.17 | 0.24 | 91.7 m |
| Multi-scale white top-hat (15, 31, 61 px) | 0.54 | 0.21 | 0.30 | 85.3 m |
| + black top-hat (dark and red roofs) | 0.44 | 0.36 | 0.39 | 57.9 m |
| + Morphological Building Index | 0.55 | 0.52 | 0.53 | 43.6 m |
| MSER only | 0.59 | 0.57 | 0.58 | 40.5 m |
| All of the above (adopted) | 0.62 | 0.59 | 0.60 | 40.3 m |
| All of the above, logistic regression instead of boosted trees | 0.46 | 0.58 | 0.52 | 40.4 m |

Recall more than doubled (0.25 to 0.59) because the black top-hat and MSER find the dark-roofed houses in the woods that a bright-roof rule cannot see, and precision rose (0.40 to 0.62) because the classifier rejects bright soil, cars and road pieces by their colour, texture, shadow and shape together. MSER alone is almost as good as all proposals combined; the difference between them is within fold-to-fold noise. The VLM is still slightly better on KNN error (34 m vs 40 m). The features the trees use most are CIELAB a*/b* (roof colour), local texture, region size, MBI contrast and HOG.

| Water (match radius 30 m) | Precision | Recall | F1 | KNN error |
|---|---|---|---|---|
| SkyPath, water (unchanged) | 0.55 | 0.52 | 0.53 | 64.1 m |

### Speed

| System | Time for all 30 images |
|---|---|
| SkyPath v1 (bright-mask rules) | < 1 s |
| **SkyPath v2 (proposals + classifier, incl. MBI and features)** | **about 2 min (4 s per image)** |
| UAV-VLA (VLM) | 5 min 24 s |
| Human operator | about 35 min |

**In short:** with multi-scale morphology, MSER and a small classifier, classical image processing now finds most of the buildings the human operator chose (F1 0.60 on unseen images, KNN error 40 m, close to the VLM's 34 m), and SkyPath's route optimiser beats both the human's and UAV-VLA's routes, still faster than the VLM and fully offline. The optional `--vlm fuse` mode can add what the IPA chain still misses.

<p align="center">
  <img src="docs/images/route_comparison.jpg" width="70%" alt="Route length comparison chart">
  &nbsp;
  <img src="docs/images/sitl_track.jpg" width="28%" alt="Planned versus flown SITL track">
</p>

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

<p align="center"><img src="docs/images/gui.jpg" width="85%" alt="SkyPath GUI with a GeoTIFF loaded and the planned route"></p>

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
python scripts/plan.py --image-file my.jpg --corners NW_LAT,NW_LON,SE_LAT,SE_LON --command "fly over the buildings"
```

**A GeoTIFF** (georeferencing read from the file, no corners needed):

```bash
python scripts/make_sample_geotiffs.py --image 14      # writes data/samples/14_wgs84.tif and 14_utm.tif
python scripts/plan.py --image-file data/samples/14_utm.tif --command "fly over the buildings at 80 m"
```

The raster's affine transform and coordinate system turn every pixel into an exact latitude and longitude, so projected (UTM, Web Mercator) and slightly rotated rasters work. Because the detector was trained at about 1.5 m per pixel, the GeoTIFF is resampled to 1.5 m/px (`--gsd 0` keeps the native resolution) and capped at 2048 px; the georeference is rescaled with it. The black no-data border of a re-projected raster is ignored. Without rasterio, SkyPath reads GeoTIFFs with the pure-Python `tifffile` and supports WGS 84 / NAD83 lat/lon, Web Mercator and WGS 84 UTM zones; install `rasterio` or `pyproj` for any other coordinate system and for LZW/JPEG compressed files (`imagecodecs`). The 14_wgs84.tif sample gives exactly the same waypoints as benchmark image 14.

**Ground resolution matters.** The detectors were built for the benchmark's 1.5 m per pixel. The roundabout detector converts its sizes from metres with the image's ground resolution (worked out from the corners or the GeoTIFF), and on sharp imagery (0.6 m/px or finer, such as a Google Earth screenshot at about 0.1 m/px) it adds an island pass: `HOUGH_GRADIENT_ALT` finds the circular kerb of the central island, and the candidate is kept only if the band just outside it looks like smooth grey road and the island differs from it in colour. The 30 benchmark images contain no roundabouts, so "fly over the roundabouts" correctly gives no waypoints there. For a screenshot, give its real corner coordinates: wrong corners give a wrong ground resolution.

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
python -m pytest -q tests                         # 26 unit and pipeline tests
python scripts/train_building_detector.py --ablation   # building detector: CV study + final model
python scripts/route_on_reference.py              # route comparison vs UAV-VLA and the human
python scripts/evaluate.py --cls building --method tophat   # earlier rule-based detectors (bright / tophat);
                                                            # --method ml is in-sample, use the training script
python scripts/evaluate.py --cls water
python scripts/run_all_missions.py                # missions for all 30 images
```

## 📁 Project layout

```
SkyPath/
├── gui.py                      desktop GUI (Tkinter)
├── uavmission/                 the library
│   ├── ipa_chain.py            analysis, 7-step enhancement, ~20 feature maps
│   ├── targets.py              building / water / road / vegetation / field detectors
│   ├── building_detector.py    building proposals (top-hats, MBI, MSER), 101 features, NMS
│   ├── boosting.py             gradient-boosted trees + logistic regression in NumPy
│   ├── models/                 trained building classifier (JSON)
│   ├── geotiff.py              GeoTIFF reading, affine + CRS georeference, UTM / Web Mercator
│   ├── planner.py              clustering, TSP, road routing, lawn-mower coverage, metrics
│   ├── llm.py                  Gemini command parsing, VLM verify / point
│   ├── mission_pipeline.py     runs everything, saves pictures and report
│   ├── command_parser.py       offline keyword parser
│   ├── geo.py, mission.py      pixel <-> GPS, .waypoints writer / reader
│   └── detectors/              earlier evaluated detectors
├── scripts/                    plan.py (main entry), fly_sitl.py, evaluate.py, ...
├── tests/                      unit tests + fake MAVLink vehicle
├── data/reference/             UAV-VLA reference plans (MIT licence) and human labels
├── benchmark-UAV-VLPA-nano-30/ 30 test images + corner GPS
├── docs/                       full explanation, pipeline tables, SITL guide
└── outputs/                    example runs and evaluation results
```

Further reading: [`docs/PROJECT_EXPLANATION.md`](docs/PROJECT_EXPLANATION.md) (every part explained), [`docs/PIPELINE.md`](docs/PIPELINE.md) (technique tables), [`docs/SITL_GUIDE.md`](docs/SITL_GUIDE.md) (simulator steps).

## 🛣️ Future work

- Label more images (or a second annotator) so the building classifier has more than 425 examples to learn from.
- Apply the same proposals + classifier approach to water and roads.
- Use the sun direction of each image (from the metadata, or estimated from shadows) instead of testing four shadow directions.
- Read multispectral GeoTIFF bands (near-infrared) for vegetation and water indices such as NDVI and NDWI.

## 🙏 Credits

- The benchmark images, reference plans and human labels come from **UAV-VLA** by Oleg Sautenkov et al., used under the MIT licence (see [`data/reference/LICENSE_uav-vla.txt`](data/reference/LICENSE_uav-vla.txt)).
- Built with OpenCV, scikit-image, SciPy, NumPy, Matplotlib, pymavlink and ArduPilot SITL.

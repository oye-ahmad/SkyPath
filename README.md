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
<p align="center"><em>Image 14, "fly over the buildings at 80 m": detected buildings (left) and the optimised 18-waypoint route (right), 35% shorter than visiting them in detection order.</em></p>

---

## ✨ Highlights

- **Plain-English missions.** Commands are parsed by Gemini when a key is set, or by an offline keyword parser when it is not.
- **30-stage image processing chain.** Analysis, 7-step enhancement (denoising, adaptive gamma, CLAHE, sharpening and more) and about 20 feature maps, all with saved intermediate images.
- **Five target classes.** Buildings, water, roads, vegetation and farm fields, each with its own classical detector.
- **Route optimisation.** Clustering by camera footprint, nearest neighbour + 2-opt + Or-opt (and OR-Tools when installed), road-following routes and lawn-mower coverage for areas.
- **Real mission files.** Writes QGC WPL 110 `.waypoints` files for ArduPilot, Mission Planner and QGroundControl.
- **Flight check in SITL.** A fixed pymavlink script flies the mission and reports waypoints reached and cross-track error.
- **Fast and offline.** All 30 benchmark images are processed in under 1 second, with no GPU and no internet needed.
- **Optional VLM help.** `--vlm verify` lets Gemini remove wrong dots; `--vlm fuse` also adds targets the IPA chain missed.

## 🧭 How it works

```mermaid
flowchart LR
    A[Satellite image<br/>+ corner GPS] --> C
    B[Command<br/>"fly over the buildings at 80 m"] --> P[Gemini / keyword parser]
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

### Detection: the VLM is better at finding buildings

| Class (match radius 30 m) | Precision | Recall | F1 | KNN error (mean) |
|---|---|---|---|---|
| SkyPath, buildings | 0.40 | 0.25 | 0.31 | 87.0 m |
| SkyPath, water | 0.55 | 0.52 | 0.53 | 64.1 m |
| UAV-VLA (VLM), buildings | | | | 34.2 m |

### Speed

| System | Time for all 30 images |
|---|---|
| **SkyPath (IPA detection)** | **< 1 s** |
| UAV-VLA (VLM) | 5 min 24 s |
| Human operator | about 35 min |

**In short:** classical image processing finds fewer buildings than a large vision-language model, but SkyPath's route optimiser beats both the human and UAV-VLA's routes, runs hundreds of times faster and works fully offline. The best result is SkyPath's planner on top of good detections, which is why the optional `--vlm fuse` mode exists.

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

**Desktop GUI** (pick an image, type a command, watch every step):

```bash
python gui.py
```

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
python -m pytest -q tests                         # 16 unit and pipeline tests
python scripts/route_on_reference.py              # route comparison vs UAV-VLA and the human
python scripts/evaluate.py --cls building         # precision, recall, KNN error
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

- Detect dark roofs with a black top-hat path, and use several top-hat sizes.
- Use building shadows as extra evidence to remove false detections.
- Tune detector thresholds automatically on the human labels.
- Add a small classical classifier (Random Forest or SVM) on hand-crafted candidate features.

## 🙏 Credits

- The benchmark images, reference plans and human labels come from **UAV-VLA** by Oleg Sautenkov et al., used under the MIT licence (see [`data/reference/LICENSE_uav-vla.txt`](data/reference/LICENSE_uav-vla.txt)).
- Built with OpenCV, scikit-image, SciPy, NumPy, Matplotlib, pymavlink and ArduPilot SITL.

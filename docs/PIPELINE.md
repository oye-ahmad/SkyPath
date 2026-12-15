# Image + command to drone flight: what each stage does

```
 satellite image + text command ("fly over the buildings at 80 m")
   │
   ├─ 1. COMMAND UNDERSTANDING   Gemini LLM (free tier)  ─or─  offline keyword parser
   │                             -> classes, mode (points / lines / area), altitude, return home
   ├─ 2. IPA CHAIN               analysis -> 7 enhancement steps -> ~20 feature maps
   ├─ 3. TARGET EXTRACTION       class-specific detector -> DOTS on the targets
   │      (+ optional VLM)       Gemini checks each dot (verify) or adds missed ones (fuse)
   ├─ 4. PATH PLANNING           footprint clustering + TSP | road routing | lawn-mower coverage
   ├─ 5. WAYPOINTS               pixel -> GPS (image corners) -> QGC WPL 110 .waypoints
   └─ 6. FLIGHT (separate step)  start ArduPilot SITL yourself, then scripts/fly_sitl.py
                                 (fixed script; only the .waypoints file changes)
```

Run: `python gui.py`, or `python scripts/plan.py --image 14 --command "fly over the buildings at 80 m"`.
Every intermediate picture is written to `outputs/runs/<run>/stages/` and all of them are
collected in `ipa_contact_sheet.png`, ready for the report and the presentation.

## 1. Command understanding (`uavmission/llm.py`, `uavmission/command_parser.py`)

| Piece | Technique |
|---|---|
| LLM parser | Gemini (`GEMINI_API_KEY` from `.env`; text model `gemini-flash-lite-latest`, image model `gemini-3.5-flash`, automatic fallback to other free models; override with `GEMINI_MODEL` / `GEMINI_VLM_MODEL`) returns JSON: classes, mode, altitude, return home, loiter, order |
| Fallback | regular-expression keyword parser (no internet needed) |
| Classes | building, water, road, vegetation, field, roundabout |
| Modes | points = visit every object; lines = fly along roads; area = cover the whole region (words: survey, map, scan, cover) |

## 2. The IPA chain (`uavmission/ipa_chain.py`)

**A. Analysis of the raw image** (numbers go into `report.md`)

| Technique | Why |
|---|---|
| Wavelet noise estimate (Donoho, `skimage.restoration.estimate_sigma`) | sets the denoising strength automatically |
| Histogram per channel, `stages/A2_histograms.png` | shows the contrast change before/after |
| 2-D Fourier log-magnitude spectrum, `A1_fft_spectrum` | frequency content, periodic patterns |
| Quality metrics: entropy, RMS contrast, sharpness (variance of Laplacian), colourfulness (Hasler–Süsstrunk), PSNR and SSIM of the denoiser | objective before/after comparison |

**B. Enhancement, in order** (each step fixes one problem)

| # | Technique | Category | Problem it fixes |
|---|---|---|---|
| B1 | Non-local means denoising | intermediate | sensor / JPEG noise, keeps edges (patch similarity) |
| B2 | Grey-world white balance (partial, alpha 0.5) | classic | colour cast |
| B3 | Homomorphic filtering in the Fourier domain (log, Gaussian high-emphasis, exp) | intermediate | uneven illumination / haze |
| B4 | Adaptive gamma correction (gamma = log 0.5 / log mean) | classic | global brightness |
| B5 | CLAHE on CIELAB L | classic/modern | local contrast without colour shifts |
| B6 | Guided filter (He et al. 2010), own implementation with box filters | modern | edge-preserving smoothing |
| B7 | Unsharp masking | classic | restores edge sharpness -> **enhanced image** |
| B8 | Multi-scale Retinex (comparison only) | modern | illumination-invariant view, shown for comparison |

**C. Feature maps on the enhanced image** (used by the detectors)

| Group | Techniques |
|---|---|
| Colour spaces | HSV, CIELAB |
| Colour indices | excess green ExG = 2g − r − b, VARI, blue-water index (B − R)/(B + R) |
| Texture | local standard deviation, local entropy, Gabor filter bank energy (4 orientations), local binary patterns |
| Edges / derivatives | Sobel, Scharr, Laplacian of Gaussian, Canny with median-based automatic thresholds |
| Morphology | white top-hat, black top-hat |
| Hessian analysis | Sato tubeness (ridge) filter, multi-scale, for roads |
| Segmentation | Otsu, adaptive Gaussian threshold, k-means colour clustering (CIELAB), mean-shift filtering, SLIC superpixels |

## 3. Target extraction: the dots (`uavmission/targets.py`)

| Class | Kind | Steps |
|---|---|---|
| Buildings | points | **v2 (default, `building_detector.py`)**: region proposals from multi-scale **white and black top-hats** (15/31/61 px discs, Otsu-based thresholds), the **Morphological Building Index** (differential profile of top-hats by reconstruction with linear SEs, 4 directions × 6 lengths) and **MSER** (both polarities, near-duplicates removed) → 101 features per region: shape descriptors, mean / std / ring contrast of L, S, a*, b*, ExG, water index, local std, entropy, Gabor, LBP variance, Sobel, Sato ridge, MBI and Canny density, boundary sharpness, **shadow evidence** (darkest of four bands outside the region), 4-cell **HOG** → **gradient-boosted decision trees** (NumPy, trained on the human labels) → greedy **non-maximum suppression** + score threshold → centroids. v1 (`method="tophat"`): white top-hat (61 px disc) ∧ bright (max(Otsu, 80th pct)) ∧ unsaturated → opening / closing / small-hole filling → **opening by reconstruction** (removes thin roads) → component shape test (aspect ratio, mean width = area / skeleton length) → **distance transform + marker watershed** for non-convex blobs (touching roofs) → shape descriptors (solidity, rectangularity, aspect) → region tests: Hessian-ridge fraction, median saturation, **step-edge contrast** against a 7 px ring → centroid from image moments |
| Water | points | colour + smoothness detector (the evaluated `detectors/water.py`) ∪ blue-water index → entropy rejection → **SLIC superpixel majority vote** → open / close / fill holes → extent filter → centroids |
| Roads | lines | Sato ridge ∧ low saturation ∧ not dark, building roofs masked out → closing → **skeletonisation** → **probabilistic Hough transform** → collinear segment merging → profile validation of every segment (ridge support, differs from both flanks in brightness or saturation, homogeneous along its length, at least one smooth flank) |
| Vegetation | area | regional texture energy ∧ darker than 40th pct ∧ coloured, ∪ excess-green → closing / opening / small-hole filling → area filter |
| Fields | area | low regional texture ∧ not water ∧ not bright grey roof → large opening → area filter |
| Roundabouts | points | the evaluated Hough-circle detector in `detectors/roundabout.py`, with its radii converted from metres using the image's ground resolution; on sharp imagery (≤ 0.6 m/px) also an **island pass**: `HOUGH_GRADIENT_ALT` circle of the island kerb → the annulus 1–7 m outside must be grey, smooth road (brightness relative to the image's own percentiles) → island differs from the road in CIELAB colour |

Optional VLM (Gemini): `--vlm verify` draws numbered dots on the image and asks which are
real; `--vlm fuse` also asks Gemini to point at every instance ([y, x] in 0–1000) and adds
the ones the IPA detector missed (ringed in white on the picture).

## 4. Path planning (`uavmission/planner.py`)

* **Camera footprint** w = 2·h·tan(FOV/2) (70° FOV, so 112 m at 80 m altitude).
* **Points**: targets closer than 0.7 footprints are merged by complete-linkage clustering
  (one photo covers them), then a TSP from home: nearest neighbour → 2-opt → Or-opt;
  OR-tools guided local search is also run when installed and the shortest tour wins.
* **Roads**: every segment flown end to end; greedy nearest-end construction + 2-opt over
  the segment order with direction flips (minimises dead-head transit).
* **Areas**: boustrophedon (lawn-mower) sweeps, spacing = footprint × (1 − 20 % overlap),
  sweep angle chosen per region (0–170°) to minimise the number of passes, runs joined by
  the same segment router (gives the alternating pattern).
* **Metrics** (`report.md`): distance, estimated flight time (climb + cruise + stop/turn
  penalties + loiter + descent), number of waypoints and turns, **coverage %** of the target
  pixels inside the camera swath, and the saving against the unoptimised baseline (raw
  detections in detection order, or a one-direction raster for areas).

## 5. Waypoints (`uavmission/mission.py`)

QGC WPL 110 text: row 0 home, NAV_TAKEOFF to the requested altitude, NAV_WAYPOINT (or
NAV_LOITER_TIME when the command asks to hover), NAV_RETURN_TO_LAUNCH. Pixel → GPS by linear
interpolation between the NW and SE corners in `parsed_coordinates.csv` (image 18 fixed).

## 6. Flight check (`scripts/fly_sitl.py`)

Connects to SITL, checks the simulated drone is at the mission home, uploads the file,
GUIDED → arm → AUTO → mission start, logs GLOBAL_POSITION_INT until it lands, then writes the
track (CSV), a plot of planned vs flown path, and a report: waypoints reached, closest
approach to each waypoint, cross-track error (mean, 95th percentile, max), planned vs
flown length.

## Known limitations (say these in the report)

* Small houses (< ~8×8 px, i.e. 12×12 m) and roofs that are dark or coloured are often missed;
  bare-soil patches can look like roofs. `--vlm verify / fuse` helps.
* Roads: field boundaries next to tree lines can pass as roads; roads inside forest are
  usually rejected (both flanks textured).
* Fields with strong crop-row texture are not found (the cue is smoothness).
* Vegetation: the imagery is early spring, many trees have no leaves, so texture is the main
  cue and car parks can leak in.

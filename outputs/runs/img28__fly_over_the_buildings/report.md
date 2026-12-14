# Mission report

**Command:** fly over the buildings  
**Parsed by:** gemini (gemini-flash-lite-latest)  
**Classes / mode:** {'building': 'points'}  
**Altitude:** 100 m, camera footprint 140.0 m

## Image quality (before -> after the IPA chain)

| metric | original | enhanced |
|---|---|---|
| entropy_bits | 7.402 | 7.852 |
| rms_contrast | 41.64 | 59.91 |
| sharpness_lap_var | 1242.2 | 8238.2 |
| colourfulness | 16.55 | 13.09 |
| mean_brightness | 120.5 | 127.0 |
| noise_sigma | 11.861 | 22.98 |

noise_sigma is a wavelet estimate: it also counts fine texture, so it rises after sharpening (B7) even though NLM removed noise (see PSNR / SSIM).

Denoising PSNR 36.03 dB, SSIM 0.9509; adaptive gamma 0.97

## Detections

- **building** (points): 41  {'L_threshold': 189.0, 'tophat_threshold': 83.3, 'regions_after_watershed': 123}

## Path planning

- **building**: {'mode': 'points', 'targets': 41, 'waypoints_after_clustering': 17, 'tour_length_by_method_m': {'detection_order': 4541.5, 'nearest_neighbour': 2655.6, '2opt': 2584.0, '2opt_oropt': 2584.0, 'ortools_gls': 2584.0}}

| | optimised | detection order |
|---|---|---|
| distance | 2584 m | 5584 m |
| est. flight time | 7.4 min | 14.5 min |
| waypoints | 17 | 41 |
| turns > 15 deg | 13 | 32 |
| coverage % | {'building': 100.0} | |

Distance saving 53.7 %, time saving 49.2 %.

## Files (in this folder)

- waypoints: `img28.waypoints`
- dots: `1_detections.png`, route: `2_route.png`, every IPA stage: `stages/`, overview: `ipa_contact_sheet.png`
- start SITL with: `sim_vehicle.py -v ArduCopter --console --map -l 43.18049861,-85.57814016,0,0`

Timings: {'parse_s': 1.138, 'ipa_s': 2.986, 'detect_s': 0.164, 'plan_s': 2.053, 'total_s': 7.095}

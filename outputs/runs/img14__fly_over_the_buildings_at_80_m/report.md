# Mission report

**Command:** fly over the buildings at 80 m  
**Parsed by:** gemini (gemini-flash-lite-latest)  
**Classes / mode:** {'building': 'points'}  
**Altitude:** 80 m, camera footprint 112.0 m

## Image quality (before -> after the IPA chain)

| metric | original | enhanced |
|---|---|---|
| entropy_bits | 7.515 | 7.851 |
| rms_contrast | 46.46 | 64.8 |
| sharpness_lap_var | 3462.8 | 14612.7 |
| colourfulness | 22.01 | 16.03 |
| mean_brightness | 139.6 | 122.7 |
| noise_sigma | 20.756 | 28.169 |

noise_sigma is a wavelet estimate: it also counts fine texture, so it rises after sharpening (B7) even though NLM removed noise (see PSNR / SSIM).

Denoising PSNR 30.43 dB, SSIM 0.8962; adaptive gamma 1.209

## Detections

- **building** (points): 26  {'L_threshold': 192.0, 'tophat_threshold': 90.3, 'regions_after_watershed': 50}

## Path planning

- **building**: {'mode': 'points', 'targets': 26, 'waypoints_after_clustering': 18, 'tour_length_by_method_m': {'detection_order': 4520.3, 'nearest_neighbour': 4223.0, '2opt': 3312.0, '2opt_oropt': 3208.8, 'ortools_gls': 3123.6}}

| | optimised | detection order |
|---|---|---|
| distance | 3124 m | 4825 m |
| est. flight time | 8.1 min | 11.6 min |
| waypoints | 18 | 26 |
| turns > 15 deg | 17 | 21 |
| coverage % | {'building': 100.0} | |

Distance saving 35.3 %, time saving 30.6 %.

## Files (in this folder)

- waypoints: `img14.waypoints`
- dots: `1_detections.png`, route: `2_route.png`, every IPA stage: `stages/`, overview: `ipa_contact_sheet.png`
- start SITL with: `sim_vehicle.py -v ArduCopter --console --map -l 42.80212472,-85.67323194,0,0`

Timings: {'parse_s': 1.082, 'ipa_s': 2.973, 'detect_s': 0.133, 'plan_s': 2.056, 'total_s': 6.99}

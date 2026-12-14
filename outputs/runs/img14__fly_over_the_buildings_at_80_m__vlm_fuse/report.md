# Mission report

**Command:** fly over the buildings at 80 m  
**Parsed by:** gemini (gemini-3.5-flash)  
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

- **building** (points): 18  {'L_threshold': 192.0, 'tophat_threshold': 90.3, 'regions_after_watershed': 50}

VLM mode `fuse` (model gemini-3.5-flash): {'building': {'verified_kept': 14, 'verified_rejected': 12, 'vlm_points': 11, 'vlm_added': 4}}  
verified_kept / verified_rejected = IPA dots the VLM confirmed / removed; vlm_added = objects the VLM pointed at that IPA had missed.

## Path planning

- **building**: {'mode': 'points', 'targets': 18, 'waypoints_after_clustering': 13, 'tour_length_by_method_m': {'detection_order': 4534.0, 'nearest_neighbour': 3306.9, '2opt': 2943.4, '2opt_oropt': 2905.3, 'ortools_gls': 2905.3}}

| | optimised | detection order |
|---|---|---|
| distance | 2905 m | 5472 m |
| est. flight time | 7.3 min | 12.1 min |
| waypoints | 13 | 18 |
| turns > 15 deg | 11 | 17 |
| coverage % | {'building': 100.0} | |

Distance saving 46.9 %, time saving 39.7 %.

## Files (in this folder)

- waypoints: `img14.waypoints`
- dots: `1_detections.png`, route: `2_route.png`, every IPA stage: `stages/`, overview: `ipa_contact_sheet.png`
- start SITL with: `sim_vehicle.py -v ArduCopter --console --map -l 42.80212472,-85.67323194,0,0`

Timings: {'parse_s': 4.193, 'ipa_s': 2.967, 'detect_s': 24.819, 'plan_s': 2.052, 'total_s': 34.81}

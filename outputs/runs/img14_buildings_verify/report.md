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
| sharpness_lap_var | 3462.8 | 14613.2 |
| colourfulness | 22.01 | 16.03 |
| mean_brightness | 139.6 | 122.7 |
| noise_sigma | 20.756 | 28.169 |

noise_sigma is a wavelet estimate: it also counts fine texture, so it rises after sharpening (B7) even though NLM removed noise (see PSNR / SSIM).

Denoising PSNR 30.43 dB, SSIM 0.8962; adaptive gamma 1.209

## Detections

- **building** (points): 14  {'L_threshold': 192.0, 'tophat_threshold': 90.3, 'regions_after_watershed': 50}

VLM mode `verify` (model gemini-3.5-flash): {'building': {'verified_kept': 14, 'verified_rejected': 12}}  
verified_kept / verified_rejected = IPA dots the VLM confirmed / removed; vlm_added = objects the VLM pointed at that IPA had missed.

## Path planning

- **building**: {'mode': 'points', 'targets': 14, 'waypoints_after_clustering': 10, 'tour_length_by_method_m': {'detection_order': 3813.4, 'nearest_neighbour': 3492.2, '2opt': 2883.8, '2opt_oropt': 2883.8}}

| | optimised | detection order |
|---|---|---|
| distance | 2884 m | 3590 m |
| est. flight time | 7.0 min | 8.6 min |
| waypoints | 10 | 14 |
| turns > 15 deg | 9 | 13 |
| coverage % | {'building': 100.0} | |

Distance saving 19.7 %, time saving 18.2 %.

## Files (in this folder)

- waypoints: `img14.waypoints`
- dots: `1_detections.png`, route: `2_route.png`, every IPA stage: `stages/`, overview: `ipa_contact_sheet.png`
- start SITL with: `sim_vehicle.py -v ArduCopter --console --map -l 42.80212472,-85.67323194,0,0`

Timings: {'parse_s': 1.065, 'ipa_s': 4.515, 'detect_s': 18.364, 'plan_s': 0.003, 'total_s': 25.157}

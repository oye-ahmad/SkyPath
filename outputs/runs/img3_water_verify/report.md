# Mission report

**Command:** visit all lakes and ponds and come back  
**Parsed by:** gemini (gemini-3.5-flash)  
**Classes / mode:** {'water': 'points'}  
**Altitude:** 100 m, camera footprint 140.0 m

## Image quality (before -> after the IPA chain)

| metric | original | enhanced |
|---|---|---|
| entropy_bits | 6.705 | 7.379 |
| rms_contrast | 33.48 | 47.36 |
| sharpness_lap_var | 1183.3 | 7518.9 |
| colourfulness | 24.64 | 16.91 |
| mean_brightness | 167.6 | 136.8 |
| noise_sigma | 6.672 | 3.706 |

noise_sigma is a wavelet estimate: it also counts fine texture, so it rises after sharpening (B7) even though NLM removed noise (see PSNR / SSIM).

Denoising PSNR 36.02 dB, SSIM 0.8934; adaptive gamma 1.4

## Detections

- **water** (points): 3  

VLM mode `verify` (model gemini-3.5-flash): {'water': {'verified_kept': 3, 'verified_rejected': 0}}  
verified_kept / verified_rejected = IPA dots the VLM confirmed / removed; vlm_added = objects the VLM pointed at that IPA had missed.

## Path planning

- **water**: {'mode': 'points', 'targets': 3, 'waypoints_after_clustering': 3, 'tour_length_by_method_m': {'detection_order': 1574.5, 'nearest_neighbour': 1405.3, '2opt': 1405.3, '2opt_oropt': 1405.3}}

| | optimised | detection order |
|---|---|---|
| distance | 1405 m | 1405 m |
| est. flight time | 4.4 min | 4.4 min |
| waypoints | 3 | 3 |
| turns > 15 deg | 3 | 3 |
| coverage % | {'water': 100.0} | |

Distance saving 0.0 %, time saving 0.0 %.

## Files (in this folder)

- waypoints: `img3.waypoints`
- dots: `1_detections.png`, route: `2_route.png`, every IPA stage: `stages/`, overview: `ipa_contact_sheet.png`
- start SITL with: `sim_vehicle.py -v ArduCopter --console --map -l 43.29900306,-85.38324139,0,0`

Timings: {'parse_s': 1.542, 'ipa_s': 3.209, 'detect_s': 4.893, 'plan_s': 0.002, 'total_s': 10.655}

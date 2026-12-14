# Mission report

**Command:** follow the roads at 60 m  
**Parsed by:** gemini (gemini-flash-lite-latest)  
**Classes / mode:** {'road': 'lines'}  
**Altitude:** 60 m, camera footprint 84.0 m

## Image quality (before -> after the IPA chain)

| metric | original | enhanced |
|---|---|---|
| entropy_bits | 6.532 | 7.273 |
| rms_contrast | 29.45 | 46.78 |
| sharpness_lap_var | 870.3 | 5946.0 |
| colourfulness | 25.0 | 17.48 |
| mean_brightness | 168.1 | 139.9 |
| noise_sigma | 5.93 | 2.965 |

noise_sigma is a wavelet estimate: it also counts fine texture, so it rises after sharpening (B7) even though NLM removed noise (see PSNR / SSIM).

Denoising PSNR 36.26 dB, SSIM 0.8961; adaptive gamma 1.4

## Detections

- **road** (lines): 3  {'hough_raw': 82, 'merged': 21, 'validated': 3}

## Path planning

- **road**: {'mode': 'lines', 'segments': 3, 'road_length_m': 837.6}

| | optimised | detection order |
|---|---|---|
| distance | 1826 m | 2312 m |
| est. flight time | 4.6 min | 5.5 min |
| waypoints | 6 | 6 |
| turns > 15 deg | 6 | 6 |
| coverage % | {'road': 100.0} | |

Distance saving 21.1 %, time saving 15.7 %.

## Files (in this folder)

- waypoints: `img17.waypoints`
- dots: `1_detections.png`, route: `2_route.png`, every IPA stage: `stages/`, overview: `ipa_contact_sheet.png`
- start SITL with: `sim_vehicle.py -v ArduCopter --console --map -l 42.87398056,-85.34827889,0,0`

Timings: {'parse_s': 0.814, 'ipa_s': 2.496, 'detect_s': 0.201, 'plan_s': 0.0, 'total_s': 4.235}

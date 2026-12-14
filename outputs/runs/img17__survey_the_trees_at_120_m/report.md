# Mission report

**Command:** survey the trees at 120 m  
**Parsed by:** gemini (gemini-flash-lite-latest)  
**Classes / mode:** {'vegetation': 'area'}  
**Altitude:** 120 m, camera footprint 168.0 m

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

- **vegetation** (area): 2  {'cover_pct': 25.5}

## Path planning

- **vegetation**: {'mode': 'area', 'sweep_spacing_m': 134.4, 'sweeps': 6, 'sweep_angles_deg': [90.0, 10.0], 'target_area_m2': 147708.0}

| | optimised | detection order |
|---|---|---|
| distance | 2986 m | 3746 m |
| est. flight time | 8.0 min | 9.4 min |
| waypoints | 12 | 12 |
| turns > 15 deg | 9 | 10 |
| coverage % | {'vegetation': 92.4} | |

Distance saving 20.3 %, time saving 14.6 %.

## Files (in this folder)

- waypoints: `img17.waypoints`
- dots: `1_detections.png`, route: `2_route.png`, every IPA stage: `stages/`, overview: `ipa_contact_sheet.png`
- start SITL with: `sim_vehicle.py -v ArduCopter --console --map -l 42.87398056,-85.34827889,0,0`

Timings: {'parse_s': 0.996, 'ipa_s': 2.363, 'detect_s': 0.035, 'plan_s': 0.007, 'total_s': 4.059}

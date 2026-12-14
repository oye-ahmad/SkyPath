# Mission report

**Command:** map the farm fields at 120 m  
**Parsed by:** gemini (gemini-flash-lite-latest)  
**Classes / mode:** {'field': 'area'}  
**Altitude:** 120 m, camera footprint 168.0 m

## Image quality (before -> after the IPA chain)

| metric | original | enhanced |
|---|---|---|
| entropy_bits | 6.84 | 7.315 |
| rms_contrast | 33.56 | 44.29 |
| sharpness_lap_var | 578.7 | 3089.6 |
| colourfulness | 27.19 | 21.12 |
| mean_brightness | 153.9 | 131.0 |
| noise_sigma | 5.189 | 2.965 |

noise_sigma is a wavelet estimate: it also counts fine texture, so it rises after sharpening (B7) even though NLM removed noise (see PSNR / SSIM).

Denoising PSNR 36.35 dB, SSIM 0.8957; adaptive gamma 1.4

## Detections

- **field** (area): 4  

## Path planning

- **field**: {'mode': 'area', 'sweep_spacing_m': 134.4, 'sweeps': 6, 'sweep_angles_deg': [90.0, 90.0, 90.0, 90.0], 'target_area_m2': 280876.0}

| | optimised | detection order |
|---|---|---|
| distance | 4486 m | 6429 m |
| est. flight time | 10.6 min | 13.9 min |
| waypoints | 12 | 12 |
| turns > 15 deg | 10 | 12 |
| coverage % | {'field': 95.3} | |

Distance saving 30.2 %, time saving 24.1 %.

## Files (in this folder)

- waypoints: `img22.waypoints`
- dots: `1_detections.png`, route: `2_route.png`, every IPA stage: `stages/`, overview: `ipa_contact_sheet.png`
- start SITL with: `sim_vehicle.py -v ArduCopter --console --map -l 43.21458551,-85.59757088,0,0`

Timings: {'parse_s': 1.094, 'ipa_s': 2.394, 'detect_s': 0.142, 'plan_s': 0.01, 'total_s': 4.331}

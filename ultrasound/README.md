# Ultrasound pictures through the eye: human-eye pixel budget (simulation)

Can goggles focus ultrasound through the closed eyelid, cornea and lens onto the retina
and draw pictures there, as has been shown in blind rats? This folder simulates it in a
human-sized eye and asks how many picture spots per frame are possible before tissue heats
by more than 1 °C.

## Method
- `eye.py`: 24 mm human eye (cornea, aqueous, 4 mm lens, vitreous, retina, choroid, sclera),
  1 mm eyelid, gel coupling, orbit. Two tissue property sets: `review2023` (mean human ocular
  values, PMC10334839 Table 5) and `hifu2015` (PMC4521448 Table 3: lossier vitreous 0.43 dB/cm/MHz).
- `acoustic.py`: 3D split-step angular-spectrum propagation (continuous wave). A 16 mm matrix
  array (pitch one wavelength) 5 mm in front of the lid is focused by time reversal from the
  target, which corrects lens aberration. Reflections and nonlinearity are ignored.
- `thermal.py`: steady-state Pennes bioheat on a 0.3 mm grid, absorption = attenuation.
- `study.py`: 3, 4.5, 6, 9, 12 MHz; foci 0, 2, 4, 6 mm from the fovea.
- `summary.py`: pixel budget. Each pixel is one 10 ms focused pulse at the stimulation threshold.
  Limits: lens/cornea/lid rise <= 1 °C with the beam held still; retina rise <= 1 °C with the
  focus scanned over a 6 mm disc. Threshold scenarios at 4.5 MHz, scaled as 1/f:
  255 W/cm² (rat in vivo, 2.83 MPa, Lu et al. 2024), 25 W/cm², 1 W/cm² (isolated salamander
  retina, Menz et al. 2019).
- `render.py`: draws scanned spot pictures with the simulated focal spot.

Run: `python3 -m ultrasound.study review2023 && python3 -m ultrasound.summary review2023 && python3 -m ultrasound.render`

## Results (review2023; hifu2015 in brackets)
| f (MHz) | Spot FWHM | Spots in 6 mm field | Elements | Gain (W/cm² per W) | Pixels per 5 Hz frame: rat threshold / 10x lower / isolated-retina threshold |
|---|---|---|---|---|---|
| 3 | 1.06 mm (3.7°) | 25 | 772 | 22 | 0.1 / 0.8 / 20 (14) |
| 4.5 | 0.71 mm (2.4°) | 56 | 1,737 | 31 | 0.1 / 1.3 / 33 (20) |
| 6 | 0.53 mm (1.8°) | 100 | 3,088 | 33 | 0.2 / 1.7 / 42 (22) |
| 9 | 0.37 mm (1.3°) | 208 | 6,941 | 29 | 0.2 / 2.0 / 50 (19) |
| 12 | 0.28 mm (1.0°) | 356 | 12,344 | 22 | 0.2 / 1.9 / 47 (13) |

- Focusing works: aberration-corrected spots are 0.28-1.06 mm with off-target lobes under 2%,
  matching an earlier human-eye simulation (0.6 mm at 5 MHz, Yu et al. 2019).
- Heating is the limit, not sharpness. The front of the eye (cornea, lid, lens: no blood flow)
  warms 13-25 °C per watt of average power and sets the budget in almost every case.
- At the threshold measured in rats, the human eye allows **under one spot per second**. Only
  if human retina responds near 1 W/cm² (250x lower) do pictures of **20-50 spots at 5 Hz** fit.
  With one focus at a time and 10 ms pulses, timing alone caps it at 20 spots per frame.
- At the rat threshold the in-situ MI is 0.5-2.0, above the FDA ophthalmic diagnostic limit of 0.23.

## Levers (largest first)
1. Measure the human-relevant threshold; it spans 250x across published preparations.
2. Shorter pulses (1 ms) if the threshold intensity holds: 10x more pixels.
3. Sensitise retinal cells to ultrasound (sonogenetics, e.g. MscL channels): gene therapy, not an implant.
4. Cool the coupling water: the front of the eye is the binding limit.
5. Sparse codes: outlines and changes only (20 spots already carry simple shapes).

Limitations: linear acoustics (nonlinear harmonics would add heating), no reflections, steady-state
heating (short sessions heat less), threshold scaling 1/f assumed, perfusion values uncertain.

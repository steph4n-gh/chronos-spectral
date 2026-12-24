# External baselines

Measured results of standard external trackers on the project's own benchmark inputs, scored with the project's own metric code, next to `web/chronos_spectral.wasm` (`v3.5.0`, sha256 `8621e912...`) run on the same frames. Commands, code and raw results are in [scripts/baselines/](../scripts/baselines/README.md).

## Summary

- **Dense synthetic scenes (Gate Q).** An Otsu threshold with connected components, a Kalman filter and Hungarian assignment (OpenCV plus SciPy) scores HOTA `99.4%` to `100.0%` on all four scenes, within `0.5` points of CHRONOS-SPECTRAL on `Q1`, `Q2` and the `N = 1,536` sweep, and above it on `Q3` (`99.9%` against `98.6%`). These scenes separate the trackers by speed and sub-pixel error, not by whether they can track `1,000+` targets.
- **COCO-pretrained YOLO26 finds almost nothing in the dense scenes** (recall `0.0%` to `0.1%`) or in the starling clip (about one track per frame at most), at default and lowered confidence.
- **Real clips.** No tracker wins everywhere. CHRONOS-SPECTRAL has the best HOTA on `juggling_ballistic` and `harmonic_metronome_phase` at both resolutions. YOLO26 with ByteTrack has the best HOTA on `galileo_pendulum_peg` and `carom_billiards_impulses` at both resolutions and on `roundabout_occlusion` at HD, and ties at SD (`35.2%` against `35.0%`).
- **Speed.** CHRONOS-SPECTRAL takes `0.31` to `0.43 ms` per HD frame on the real clips and `1.6` to `1.9 ms` on the dense scenes. Otsu + SORT in Python takes `4.6` to `9.1 ms` on the four synthetic scenes, 2.7 to 5.8 times longer and still over 100 frames per second at `N = 1,536`. Lucas-Kanade is close to the kernel on some HD clips (`0.34` against `0.33 ms` on the pendulum) and faster on the starling clip, where it follows about a third as many points. YOLO26n needs 18 to 21 ms on one CPU thread and 6 to 10 ms on the Apple GPU; YOLO26x needs 154 to 166 ms and 33 to 35 ms.
- **The real-clip accuracy numbers published up to `v3.5.0` did not reproduce.** The README's SD/HD recall and RMSE table did not match what `calibrate_mp4.mjs` prints for the committed binary. Both published tables now carry the measured values. See [Differences from the published numbers](#differences-from-the-published-numbers).
- **The real-clip ground truth is weak.** It is undocumented, machine-generated and incomplete, and a grid of fixed points that ignores the video scores `98.3%` to `100.0%` recall against it. Read the real-clip rows with the next section in mind.

## Ground truth

| Scenes | Source | What it means for this comparison |
| :--- | :--- | :--- |
| `Q1`, `Q2`, `Q3`, `N = 1,536` sweep | Exact positions from the generators in `benchmark_1000.mjs`, which also render the frames | Exact and tracker-independent. The scenes are clean: bright dots of about 4 px on a constant dark background, with no noise, blur, compression or occlusion, and at most 2.4 px of motion per frame, against a spacing of 7 px or more. That is the easy case for a threshold. |
| Five real clips | `scripts/gt_mp4_reference.json` | Undocumented, see below. |
| `Q4` starling clip | None. The harness computes a precision proxy against moving dark features in 6 frames | Precision only, no recall or identity. The proxy was written for this project and rewards dark-blob detectors. |

**Provenance of `gt_mp4_reference.json`.** Nothing in the repository says how it was made. The current clips' entries were added in commit `8ccec7e` (2026-11-10) without a script or a note. The content shows an automatic segmentation, not hand labels:

- Positions are blob centroids to a hundredth of a pixel with integer bounding boxes that change size every frame.
- Boxes follow segmentation accidents. `vehicle_2` starts as a `488 x 169` px box spanning the gantry and several cars, centred on empty road.
- In 11 of the 152 scored frames of `carom_billiards_impulses` the `white_cue_ball` label sits on a white marker on the table rail while the ball is elsewhere (frames 27, 29, 30, 67, 76, 101, 102, 128, 141, 160, 161).
- A median-background difference with a threshold and a 3x3 opening, written for this check, lands within 1 px of 40 of 41 sampled `galileo_pendulum_peg` labels. The same recipe explains only a minority of the labels on the other clips we tried (at most `39%`), so their exact procedure is unknown.

There is no sign that it was derived from CHRONOS-SPECTRAL: the kernel's own tracks are 3 to 22 px RMSE away from it at HD. If anything, its notion of a target's centre favours segmentation-based trackers such as background subtraction.

It is also incomplete. `juggling_ballistic` has labels in 50 of 114 scored frames although balls are visible in many of the others, and clearly visible vehicles in `roundabout_occlusion` are often unlabelled. Correct tracks on unlabelled objects count as false positives for every tracker. Precision, MOTA and HOTA on these clips are therefore too low in absolute terms and only useful for comparing trackers.

**Home advantage.** The kernel was developed against these same clips and scenes, which are its release gates. The baselines were not tuned on their scores.

## Rules applied to every tracker

1. **Same pixels.** `export_scenes.mjs` writes raw RGBA through the harnesses' own FFmpeg command and scene generators. Every tracker, the kernel included, reads those files.
2. **Same metric code.** `calibrate_mp4.mjs` (match radius 36 to 48 px at HD, half that at SD) and `benchmark_1000.mjs` (match radius `4.5 px`) are imported, not reimplemented. RMSE is over matched points only, so a tracker that matches few points can have a low RMSE.
3. **Same frames.** The harness scores real clips on frames `14` to `N - 9`, because the kernel reports 8 frames late and is not scored while it starts up. The baselines are scored on the same frames. Dense scenes are scored from frame 3.
4. **One false-positive rule.** Every track a tracker emits in a scored frame is a prediction, and every prediction not matched to a label is a false positive, whatever it is on. A second table removes, for every tracker alike, tracks whose lifetime extent stays under the harness's own static-pin limit (`9 px` at HD), so that detections of parked objects or background corners do not decide the comparison.
5. **Same output set as the published kernel row.** On real clips the kernel is scored with coasted tracks included, so the SORT baselines also emit coasted tracks there. On dense scenes only currently observed tracks count, for both.
6. **One configuration per scene family**, never per clip. Two settings were changed after a first run, before it was scored and both to the baseline's benefit: trackpy's search range (8 px made it raise `SubnetOversizeException`) and score fusion in the low-confidence YOLO variants (see the table below). The kernel's harness does set a lab mode per clip (Mode B for the metronome, Mode C for billiards); the "lab mode 0" row removes that.
7. **Latency is not hidden.** All baselines are causal. The kernel's real-clip rows use 8 future frames (`267` to `333 ms` at these frame rates). Its dense rows are causal.

The evaluator was checked in both directions (`verify_evaluator.mjs`): ground truth fed back as tracks scores `100%` with zero error on all 14 labelled scenes, and the kernel's exported tracks score exactly what the two harnesses print, on all 15 scenes.

## Trackers

| Tracker | Implementation and parameters |
| :--- | :--- |
| OpenCV MOG2 + SORT | `cv2.createBackgroundSubtractorMOG2()` defaults (history 500, `varThreshold` 16, shadows on and discarded), connected components. Real clips: 3x3 elliptical opening, minimum area 25 px at HD (scaled at SD). Dense: no opening, minimum area 2 px. |
| OpenCV Otsu + SORT | `cv2.threshold` with `THRESH_OTSU`, the minority side is foreground, connected components, minimum area 2 px. Dense and starling scenes only: a global threshold is not a detector for the real clips. |
| SORT stage of both | Constant-velocity Kalman filter on centroids with the noise constants of the reference SORT code, SciPy `linear_sum_assignment`, `min_hits` 3. Real: gate 50 px at HD, `max_age` 10. Dense: gate 8 px, `max_age` 3. |
| OpenCV Shi-Tomasi + LK | OpenCV's `samples/python/lk_track.py`: `goodFeaturesToTrack` (quality 0.3, distance 7, block 7) every 5 frames, `calcOpticalFlowPyrLK` (15x15, 2 levels), forward-backward check under 1 px. `maxCorners` 500 as in the sample; 4,000 on dense scenes, where 500 would cap recall. It tracks corners, not objects, and has no Kalman stage because every live point is measured in every frame. |
| trackpy 0.7 | Crocker-Grier particle tracking, a standard tool for dot fields. `locate(diameter=5)`, `link_iter(search_range=5, memory=3, adaptive_stop=1.0, adaptive_step=0.95)`. Dense and starling scenes only. |
| YOLO26n, YOLO26x + ByteTrack | Ultralytics 8.4.254 `model.track(tracker="bytetrack.yaml")`, COCO weights, all 80 classes, 640 px input, all defaults. |
| "low conf" variants | `conf=0.01`, `max_det=3000`, ByteTrack thresholds 0.05 / 0.01 / 0.05 (defaults 0.25 / 0.1 / 0.25) and `fuse_score=False`. With score fusion on, a first-stage match needs IoU x score above 0.2, so lowering the thresholds alone changes almost nothing. |
| Control: static grid | 91 fixed points, 48 px apart at HD. Not a tracker. It shows what a recall figure is worth without precision. |

SAM was not run. Ultralytics is AGPL-3.0 and is only called as an external tool; no Ultralytics code or weights are in this repository.

## Real clips

GT points scored: 58, 300, 179, 173 and 299. YOLO rows were computed on the Apple GPU; YOLO26n on the CPU gives identical scores on all ten inputs (YOLO26x accuracy was not repeated on the CPU).

#### HD: recall / RMSE px / IDSW

| Tracker | `juggling` | `roundabout` | `galileo` | `metronome` | `carom` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CHRONOS-SPECTRAL | 70.7% / 13.71 / 1 | 92.3% / 21.83 / 8 | 100.0% / 3.32 / 0 | 82.1% / 17.85 / 2 | 93.3% / 19.75 / 1 |
| CHRONOS-SPECTRAL, lab mode 0 | 70.7% / 13.71 / 1 | 92.3% / 21.83 / 8 | 100.0% / 3.32 / 0 | 80.3% / 19.07 / 9 | 89.6% / 20.13 / 1 |
| OpenCV MOG2 + SORT | 53.4% / 15.13 / 6 | 87.0% / 16.82 / 16 | 100.0% / 13.64 / 2 | 93.6% / 31.35 / 45 | 97.7% / 8.69 / 11 |
| OpenCV Shi-Tomasi + LK | 27.6% / 27.65 / 7 | 100.0% / 16.76 / 17 | 100.0% / 19.60 / 1 | 76.3% / 25.89 / 72 | 95.0% / 10.75 / 16 |
| YOLO26n + ByteTrack | 5.2% / 5.60 / 0 | 67.3% / 15.62 / 5 | 100.0% / 1.30 / 0 | 17.9% / 29.82 / 0 | 92.0% / 7.10 / 3 |
| YOLO26n + ByteTrack, low conf | 37.9% / 10.88 / 3 | 99.0% / 14.59 / 14 | 100.0% / 1.30 / 0 | 17.9% / 29.81 / 0 | 93.3% / 7.14 / 1 |
| YOLO26x + ByteTrack | 13.8% / 14.19 / 2 | 94.0% / 13.42 / 4 | 96.1% / 1.21 / 1 | 18.5% / 30.34 / 0 | 93.3% / 7.21 / 1 |
| YOLO26x + ByteTrack, low conf | 31.0% / 10.67 / 2 | 94.3% / 13.37 / 5 | 100.0% / 1.26 / 0 | 18.5% / 30.32 / 0 | 93.3% / 7.21 / 1 |
| Control: static grid | 100.0% / 22.77 / 24 | 100.0% / 24.41 / 20 | 100.0% / 22.44 / 20 | 100.0% / 25.36 / 43 | 98.3% / 21.91 / 40 |

#### HD: tracks per frame / precision / HOTA

| Tracker | `juggling` | `roundabout` | `galileo` | `metronome` | `carom` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CHRONOS-SPECTRAL | 1.4 / 26.1% / 33.6% | 6.8 / 29.9% / 30.1% | 1.4 / 69.9% / 81.8% | 3.4 / 24.4% / 26.9% | 2.9 / 62.6% / 53.9% |
| CHRONOS-SPECTRAL, lab mode 0 | 1.4 / 26.1% / 33.6% | 6.8 / 29.9% / 30.1% | 1.4 / 69.9% / 81.8% | 6.1 / 13.1% / 15.4% | 3.6 / 48.9% / 47.7% |
| OpenCV MOG2 + SORT | 2.7 / 9.9% / 12.1% | 12.9 / 14.8% / 21.7% | 3.9 / 25.6% / 25.9% | 32.1 / 2.9% / 2.7% | 15.5 / 12.4% / 24.9% |
| OpenCV Shi-Tomasi + LK | 103.1 / 0.1% / 1.2% | 130.2 / 1.7% / 7.3% | 22.3 / 4.5% / 15.6% | 98.9 / 0.8% / 1.2% | 34.9 / 5.4% / 19.1% |
| YOLO26n + ByteTrack | 0.1 / 30.0% / 10.6% | 3.4 / 43.0% / 37.4% | 1.0 / 100.0% / 100.0% | 1.0 / 17.9% / 12.3% | 3.9 / 46.9% / 50.5% |
| YOLO26n + ByteTrack, low conf | 2.5 / 7.8% / 13.5% | 12.6 / 17.1% / 24.5% | 1.0 / 100.0% / 100.0% | 1.3 / 14.0% / 11.4% | 4.1 / 44.6% / 56.6% |
| YOLO26x + ByteTrack | 0.4 / 19.5% / 12.4% | 5.0 / 41.5% / 39.2% | 1.0 / 100.0% / 69.6% | 1.2 / 16.1% / 12.6% | 3.2 / 58.0% / 64.2% |
| YOLO26x + ByteTrack, low conf | 1.3 / 12.6% / 15.4% | 6.3 / 32.9% / 34.5% | 1.0 / 100.0% / 100.0% | 1.5 / 12.6% / 11.9% | 3.9 / 47.2% / 58.2% |
| Control: static grid | 91.0 / 0.6% / 0.9% | 91.0 / 2.4% / 4.8% | 91.0 / 1.1% / 2.0% | 91.0 / 1.1% / 2.7% | 91.0 / 2.1% / 3.1% |

#### SD: recall / RMSE px / IDSW

| Tracker | `juggling` | `roundabout` | `galileo` | `metronome` | `carom` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CHRONOS-SPECTRAL | 70.7% / 7.14 / 1 | 93.7% / 10.38 / 4 | 100.0% / 10.79 / 0 | 87.3% / 13.36 / 3 | 85.3% / 9.76 / 2 |
| CHRONOS-SPECTRAL, lab mode 0 | 70.7% / 7.14 / 1 | 93.7% / 10.38 / 4 | 100.0% / 10.79 / 0 | 90.8% / 12.84 / 4 | 79.6% / 9.01 / 4 |
| OpenCV MOG2 + SORT | 56.9% / 6.17 / 4 | 85.0% / 9.17 / 14 | 100.0% / 6.09 / 3 | 87.9% / 14.73 / 32 | 96.7% / 3.94 / 9 |
| OpenCV Shi-Tomasi + LK | 39.7% / 11.70 / 4 | 100.0% / 8.03 / 15 | 100.0% / 13.11 / 0 | 82.1% / 12.94 / 45 | 100.0% / 4.39 / 17 |
| YOLO26n + ByteTrack | 6.9% / 3.39 / 0 | 41.7% / 3.84 / 2 | 100.0% / 0.66 / 0 | 16.2% / 14.47 / 0 | 91.6% / 3.30 / 3 |
| YOLO26n + ByteTrack, low conf | 37.9% / 5.44 / 2 | 90.7% / 7.21 / 9 | 100.0% / 0.66 / 0 | 16.8% / 14.56 / 2 | 93.3% / 3.31 / 1 |
| YOLO26x + ByteTrack | 12.1% / 6.93 / 2 | 66.3% / 6.71 / 4 | 100.0% / 0.61 / 0 | 18.5% / 14.93 / 0 | 92.6% / 3.37 / 3 |
| YOLO26x + ByteTrack, low conf | 29.3% / 6.74 / 2 | 90.7% / 6.74 / 6 | 100.0% / 0.61 / 0 | 18.5% / 14.93 / 0 | 93.3% / 3.38 / 1 |
| Control: static grid | 100.0% / 11.39 / 24 | 100.0% / 12.21 / 20 | 100.0% / 11.22 / 20 | 100.0% / 12.68 / 43 | 98.3% / 10.96 / 40 |

#### SD: tracks per frame / precision / HOTA

| Tracker | `juggling` | `roundabout` | `galileo` | `metronome` | `carom` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CHRONOS-SPECTRAL | 1.3 / 28.3% / 35.0% | 5.6 / 36.5% / 35.0% | 1.0 / 96.2% / 68.8% | 3.1 / 27.9% / 29.5% | 2.5 / 65.9% / 47.6% |
| CHRONOS-SPECTRAL, lab mode 0 | 1.3 / 28.3% / 35.0% | 5.6 / 36.5% / 35.0% | 1.0 / 96.2% / 68.8% | 4.7 / 19.5% / 21.5% | 3.7 / 42.3% / 39.6% |
| OpenCV MOG2 + SORT | 2.5 / 11.7% / 15.2% | 8.2 / 22.6% / 27.8% | 2.4 / 40.9% / 34.2% | 13.4 / 6.5% / 4.1% | 13.1 / 14.5% / 29.5% |
| OpenCV Shi-Tomasi + LK | 55.5 / 0.4% / 3.1% | 71.3 / 3.1% / 11.0% | 10.5 / 9.5% / 20.4% | 46.5 / 1.8% / 2.2% | 27.9 / 7.0% / 21.1% |
| YOLO26n + ByteTrack | 0.1 / 33.3% / 13.8% | 1.6 / 56.3% / 33.7% | 1.0 / 100.0% / 100.0% | 1.0 / 15.7% / 12.1% | 3.8 / 46.8% / 50.8% |
| YOLO26n + ByteTrack, low conf | 1.4 / 13.3% / 16.9% | 9.2 / 21.6% / 27.8% | 1.0 / 100.0% / 100.0% | 1.4 / 12.2% / 11.3% | 4.0 / 45.4% / 57.6% |
| YOLO26x + ByteTrack | 0.5 / 12.5% / 11.1% | 3.1 / 46.2% / 35.2% | 1.0 / 100.0% / 100.0% | 1.3 / 14.5% / 12.2% | 3.8 / 47.6% / 51.2% |
| YOLO26x + ByteTrack, low conf | 1.3 / 11.3% / 14.6% | 6.2 / 31.8% / 32.6% | 1.0 / 100.0% / 100.0% | 1.3 / 13.9% / 11.9% | 4.1 / 44.4% / 56.7% |
| Control: static grid | 91.0 / 0.6% / 0.9% | 91.0 / 2.4% / 4.8% | 91.0 / 1.1% / 2.0% | 91.0 / 1.1% / 2.7% | 91.0 / 2.1% / 3.1% |

#### HD, tracks that never move removed: recall / precision / HOTA

| Tracker | `juggling` | `roundabout` | `galileo` | `metronome` | `carom` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CHRONOS-SPECTRAL | 70.7% / 26.1% / 33.6% | 92.3% / 30.3% / 30.3% | 100.0% / 69.9% / 81.8% | 82.1% / 24.9% / 27.1% | 93.3% / 66.1% / 55.2% |
| CHRONOS-SPECTRAL, lab mode 0 | 70.7% / 26.1% / 33.6% | 92.3% / 30.3% / 30.3% | 100.0% / 69.9% / 81.8% | 80.3% / 13.6% / 15.7% | 89.6% / 50.0% / 48.2% |
| OpenCV MOG2 + SORT | 53.4% / 9.9% / 12.1% | 87.0% / 14.9% / 21.8% | 100.0% / 25.6% / 25.9% | 93.6% / 2.9% / 2.7% | 97.7% / 12.5% / 25.0% |
| OpenCV Shi-Tomasi + LK | 8.6% / 16.1% / 11.1% | 100.0% / 5.6% / 13.7% | 100.0% / 23.2% / 31.7% | 59.0% / 5.8% / 3.6% | 91.6% / 25.6% / 41.9% |
| YOLO26n + ByteTrack | 5.2% / 37.5% / 10.8% | 66.3% / 43.4% / 37.6% | 100.0% / 100.0% / 100.0% | 17.9% / 17.9% / 12.3% | 92.0% / 62.5% / 57.8% |
| YOLO26n + ByteTrack, low conf | 34.5% / 12.1% / 16.5% | 98.7% / 22.7% / 28.2% | 100.0% / 100.0% / 100.0% | 17.9% / 14.2% / 11.4% | 93.3% / 60.7% / 65.5% |
| YOLO26x + ByteTrack | 10.3% / 17.1% / 11.7% | 94.0% / 42.0% / 39.4% | 96.1% / 100.0% / 69.6% | 18.5% / 19.0% / 13.3% | 93.3% / 84.8% / 76.7% |
| YOLO26x + ByteTrack, low conf | 31.0% / 12.8% / 15.4% | 94.3% / 40.7% / 38.3% | 100.0% / 100.0% / 100.0% | 18.5% / 12.9% / 12.0% | 93.3% / 63.6% / 67.0% |
| Control: static grid | 0.0% / - / 0.0% | 0.0% / - / 0.0% | 0.0% / - / 0.0% | 0.0% / - / 0.0% | 0.0% / - / 0.0% |

How to read these:

- **Recall alone is not evidence.** The control reaches `98.3%` to `100.0%` on every clip because the match radius is large. Shi-Tomasi + LK's `100.0%` on `roundabout_occlusion` comes with 130 tracks per frame and is the same effect.
- **The SORT baseline is sensitive to settings on fast motion.** On `juggling_ballistic`, where labels move up to 81 px between frames, doubling the gate lifts MOG2 + SORT from `53.4%` to `77.6%` recall at HD and from `56.9%` to `82.8%` at SD, above CHRONOS-SPECTRAL's `70.7%`, at about half its precision (`13.0%` and `15.0%` against `26.1%` and `28.3%`). Its HOTA stays below the kernel's in every variant. All variants are in `results/sensitivity.json`.
- `max_age = 1` (SORT's original value, no coasting) raises MOG2 + SORT's HOTA on every real clip, to at most `41.4%`, by dropping coasted false positives. The table keeps coasting because the kernel's row has it.

## Dense synthetic scenes

#### `Q1: vortex_swarm_1200`

| Tracker | Recall | RMSE px | IDSW | Tracks/frame | Precision | MOTA | HOTA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CHRONOS-SPECTRAL | 100.0% | 0.06 | 1 | 1,202.4 | 99.8% | 99.8% | 99.9% |
| OpenCV MOG2 + SORT | 92.9% | 0.47 | 163 | 1,116.1 | 99.8% | 92.6% | 90.3% |
| OpenCV Otsu + SORT | 99.8% | 0.22 | 9 | 1,197.8 | 100.0% | 99.8% | 99.4% |
| OpenCV Shi-Tomasi + LK | 99.0% | 0.94 | 352 | 1,205.8 | 98.6% | 97.3% | 89.2% |
| trackpy | 95.1% | 0.16 | 417 | 1,140.8 | 100.0% | 94.7% | 94.4% |
| YOLO26n + ByteTrack | 0.0% | - | 0 | 0.0 | - | 0.0% | 0.0% |
| YOLO26n + ByteTrack, low conf | 0.0% | - | 0 | 0.0 | - | 0.0% | 0.0% |
| YOLO26x + ByteTrack | 0.0% | - | 0 | 0.0 | - | 0.0% | 0.0% |
| YOLO26x + ByteTrack, low conf | 0.0% | - | 0 | 0.0 | - | 0.0% | 0.0% |

#### `Q2: murmuration_1200`

| Tracker | Recall | RMSE px | IDSW | Tracks/frame | Precision | MOTA | HOTA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CHRONOS-SPECTRAL | 100.0% | 0.04 | 0 | 1,211.9 | 99.7% | 99.7% | 99.8% |
| OpenCV MOG2 + SORT | 94.2% | 0.48 | 665 | 1,140.9 | 99.7% | 93.2% | 87.8% |
| OpenCV Otsu + SORT | 99.9% | 0.19 | 13 | 1,207.4 | 100.0% | 99.9% | 99.7% |
| OpenCV Shi-Tomasi + LK | 98.0% | 1.42 | 379 | 1,274.7 | 92.9% | 90.1% | 83.6% |
| trackpy | 95.9% | 0.06 | 257 | 1,158.9 | 100.0% | 95.7% | 95.1% |
| YOLO26n + ByteTrack | 0.0% | - | 0 | 0.0 | - | 0.0% | 0.0% |
| YOLO26n + ByteTrack, low conf | 0.0% | 2.98 | 1 | 1.2 | 33.7% | -0.0% | 0.4% |
| YOLO26x + ByteTrack | 0.0% | - | 0 | 0.0 | - | 0.0% | 0.0% |
| YOLO26x + ByteTrack, low conf | 0.0% | - | 0 | 0.0 | - | 0.0% | 0.0% |

#### `Q3: modal_beam_1152`

| Tracker | Recall | RMSE px | IDSW | Tracks/frame | Precision | MOTA | HOTA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CHRONOS-SPECTRAL | 98.9% | 0.27 | 65 | 1,141.3 | 99.9% | 98.7% | 98.6% |
| OpenCV MOG2 + SORT | 0.0% | - | 0 | 0.0 | - | 0.0% | 0.0% |
| OpenCV Otsu + SORT | 100.0% | 0.22 | 0 | 1,152.0 | 100.0% | 100.0% | 99.9% |
| OpenCV Shi-Tomasi + LK | 55.3% | 0.58 | 15,962 | 639.1 | 99.7% | 43.2% | 52.7% |
| trackpy | 100.0% | 0.04 | 0 | 1,152.0 | 100.0% | 100.0% | 100.0% |
| YOLO26n + ByteTrack | 0.0% | - | 0 | 0.0 | - | 0.0% | 0.0% |
| YOLO26n + ByteTrack, low conf | 0.1% | 3.82 | 0 | 1.0 | 100.0% | 0.1% | 1.7% |
| YOLO26x + ByteTrack | 0.0% | - | 0 | 0.0 | - | 0.0% | 0.0% |
| YOLO26x + ByteTrack, low conf | 0.0% | - | 0 | 0.0 | - | 0.0% | 0.0% |

#### `SWEEP: N = 1,536`

| Tracker | Recall | RMSE px | IDSW | Tracks/frame | Precision | MOTA | HOTA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CHRONOS-SPECTRAL | 100.0% | 0.06 | 0 | 1,511.3 | 100.0% | 100.0% | 100.0% |
| OpenCV MOG2 + SORT | 85.4% | 0.53 | 107 | 1,300.3 | 99.2% | 84.5% | 81.9% |
| OpenCV Otsu + SORT | 100.0% | 0.10 | 0 | 1,511.3 | 100.0% | 100.0% | 100.0% |
| OpenCV Shi-Tomasi + LK | 91.8% | 0.60 | 1,177 | 1,403.0 | 98.9% | 87.9% | 81.3% |
| trackpy | 100.0% | 0.04 | 0 | 1,511.3 | 100.0% | 100.0% | 100.0% |
| YOLO26n + ByteTrack | 0.0% | - | 0 | 0.0 | - | 0.0% | 0.0% |
| YOLO26n + ByteTrack, low conf | 0.1% | 2.63 | 1 | 1.4 | 71.1% | 0.0% | 1.5% |
| YOLO26x + ByteTrack | 0.0% | - | 0 | 0.0 | - | 0.0% | 0.0% |
| YOLO26x + ByteTrack, low conf | 0.0% | - | 0 | 0.0 | - | 0.0% | 0.0% |

- CHRONOS-SPECTRAL has the lowest RMSE on `Q1` and `Q2`. trackpy has the lowest on `Q3` and on the sweep.
- MOG2 fails on `Q3` because the beam repeats every 10 frames with `1.25 px` amplitude and the background model absorbs it. Its default shadow label also costs it real targets on the other dense scenes: with `detectShadows=False` the sweep goes from HOTA `81.9%` to `98.8%` and `Q2` from `87.8%` to `95.5%`.
- trackpy's lower recall on `Q1` and `Q2` comes from its default minimum feature separation (6 px), which drops one of two close dots.
- None of the Otsu + SORT results depends on tuning: over six one-at-a-time changes (gate halved and doubled, `max_age` 1 and 9, `min_hits` 1, higher process noise) HOTA stays between `98.3%` and `100.0%`.

## Starling clip (proxy only)

| Tracker | Proxy precision | Matched features per sampled frame | Tracks/frame | Peak | Track IDs used |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CHRONOS-SPECTRAL | 67.0% | 812 | 1,185 | 1,452 | 14,206 |
| OpenCV MOG2 + SORT | 47.6% | 188 | 509 | 1,409 | 14,260 |
| OpenCV Otsu + SORT | 73.8% | 246 | 373 | 1,060 | 8,086 |
| OpenCV Shi-Tomasi + LK | 66.4% | 263 | 436 | 1,474 | 6,232 |
| trackpy | 74.0% | 669 | 967 | 1,398 | 58,772 |
| YOLO26n + ByteTrack | 0.0% | 0 | 0 | 0 | 0 |
| YOLO26n + ByteTrack, low conf | 33.3% | 1 | 1 | 15 | 136 |
| YOLO26x + ByteTrack | 0.0% | 0 | 0 | 0 | 0 |
| YOLO26x + ByteTrack, low conf | 0.0% | 0 | 0 | 6 | 32 |

There is no bird ground truth, so this says nothing about recall or identity. trackpy and Otsu + SORT have a higher proxy precision than CHRONOS-SPECTRAL (`74.0%` and `73.8%` against `67.0%`). CHRONOS-SPECTRAL has the most tracks matched to a feature per sampled frame (812, against trackpy's 669). trackpy's link IDs differ slightly between runs on this clip; its positions do not.

## Runtime

Apple M4 Pro, macOS 27.3, one CPU thread (`torch.set_num_threads(1)`, `cv2.setNumThreads(1)`), median of three interleaved repeats. The timed region is one frame in memory to that frame's tracks: it includes the copy into Wasm memory for the kernel, and preprocessing, inference and tracking for YOLO; it excludes decode, model load and a 10-frame warm-up (the harness's own warm-up for the kernel). MPS rows use the GPU for the network and the CPU for the rest. The machine was shared: the one-minute load average was `6.9` to `8.1` on 12 cores at the start and end of each repeat. Medians moved between repeats by up to 25% for the kernel on dense scenes and by up to 54% for YOLO26x on the CPU; every repeat is in `results/timing.json`. On a quiet machine the project publishes `1.40` to `1.89 ms` for the kernel on these dense scenes.

#### Latency p50 / p95 ms, HD clips

| Tracker | juggling | roundabout | galileo | metronome | carom |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CHRONOS-SPECTRAL (CPU) | 0.31 / 0.37 | 0.42 / 0.56 | 0.33 / 0.44 | 0.43 / 0.53 | 0.36 / 0.44 |
| OpenCV MOG2 + SORT (CPU) | 1.92 / 2.09 | 5.37 / 5.93 | 2.00 / 2.25 | 3.23 / 3.62 | 2.26 / 2.57 |
| OpenCV Shi-Tomasi + LK (CPU) | 0.53 / 1.51 | 0.63 / 1.68 | 0.34 / 1.26 | 0.65 / 1.65 | 0.38 / 1.33 |
| YOLO26n + ByteTrack (CPU) | 19.34 / 24.75 | 18.98 / 24.43 | 18.58 / 20.91 | 17.88 / 20.17 | 19.11 / 27.48 |
| YOLO26n + ByteTrack (MPS) | 7.62 / 11.52 | 9.71 / 14.60 | 9.29 / 11.72 | 9.42 / 10.79 | 8.68 / 11.36 |
| YOLO26x + ByteTrack (CPU) | 153.86 / 163.97 | 158.15 / 188.53 | 160.90 / 267.89 | 158.30 / 264.62 | 165.30 / 290.83 |
| YOLO26x + ByteTrack (MPS) | 33.89 / 37.98 | 34.07 / 35.51 | 34.34 / 38.36 | 34.16 / 38.03 | 35.08 / 40.16 |

#### Latency p50 / p95 ms, SD clips

| Tracker | juggling | roundabout | galileo | metronome | carom |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CHRONOS-SPECTRAL (CPU) | 0.15 / 0.25 | 0.16 / 0.25 | 0.10 / 0.14 | 0.20 / 0.27 | 0.14 / 0.21 |
| OpenCV MOG2 + SORT (CPU) | 0.53 / 0.58 | 1.27 / 1.44 | 0.55 / 0.66 | 0.83 / 0.99 | 0.61 / 0.73 |
| OpenCV Shi-Tomasi + LK (CPU) | 0.23 / 0.51 | 0.30 / 0.64 | 0.13 / 0.37 | 0.29 / 0.56 | 0.18 / 0.44 |

#### Latency p50 / p95 ms, dense

| Tracker | Q1 | Q2 | Q3 | SWEEP | Q4 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CHRONOS-SPECTRAL (CPU) | 1.66 / 1.96 | 1.94 / 2.23 | 1.68 / 1.90 | 1.56 / 2.05 | 1.94 / 2.56 |
| OpenCV MOG2 + SORT (CPU) | 9.01 / 10.48 | 9.30 / 11.00 | 1.83 / 3.49 | 12.89 / 15.16 | 6.89 / 21.89 |
| OpenCV Otsu + SORT (CPU) | 5.18 / 6.33 | 5.23 / 6.27 | 4.63 / 4.86 | 9.06 / 15.72 | 2.46 / 6.43 |
| OpenCV Shi-Tomasi + LK (CPU) | 5.36 / 7.20 | 5.88 / 7.72 | 2.45 / 5.24 | 7.08 / 8.24 | 1.68 / 5.05 |
| trackpy (CPU) | 12.13 / 35.60 | 12.18 / 38.26 | 11.33 / 37.52 | 13.78 / 44.71 | 15.66 / 52.64 |
| YOLO26n + ByteTrack (CPU) | 20.72 / 27.41 | - | - | 19.98 / 22.98 | - |
| YOLO26n + ByteTrack (MPS) | 5.84 / 6.97 | - | - | 7.40 / 9.06 | - |
| YOLO26x + ByteTrack (CPU) | 164.14 / 309.51 | - | - | 165.77 / 198.42 | - |
| YOLO26x + ByteTrack (MPS) | 32.94 / 37.01 | - | - | 33.72 / 46.33 | - |

#### Peak RSS MiB

| Tracker | Peak RSS |
| :--- | ---: |
| CHRONOS-SPECTRAL (CPU) | 360 |
| OpenCV MOG2 + SORT (CPU) | 1,107 |
| OpenCV Otsu + SORT (CPU) | 547 |
| OpenCV Shi-Tomasi + LK (CPU) | 138 |
| trackpy (CPU) | 344 |
| YOLO26n + ByteTrack (CPU) | 379 |
| YOLO26n + ByteTrack (MPS) | 539 |
| YOLO26x + ByteTrack (CPU) | 1,040 |
| YOLO26x + ByteTrack (MPS) | 1,090 |

- The classical baselines and trackpy run through Python; the kernel is compiled SIMD code. Part of the gap is the language, not the algorithm.
- YOLO input is letterboxed to 640 px whatever the source, so its cost does not depend on SD or HD. It was not timed on `Q2`, `Q3`, `Q4` or SD.
- Weights: `yolo26n.pt` is 5,544,453 B (`5.3 MiB`), `yolo26x.pt` is 118,667,365 B (`113.2 MiB`). The kernel is 2,927,068 B with a fixed `28 MiB` memory. None of them needs CUDA.
- Peak RSS is for the whole process, including Python with PyTorch or Node.js, so it is an upper bound on what the tracker itself needs. MOG2 + SORT and Otsu + SORT reach their peaks on or after the starling clip, which gives them the largest cost matrices.

## Where the baselines win, tie and lose

| Scene | Best baseline against CHRONOS-SPECTRAL |
| :--- | :--- |
| `juggling_ballistic` | Loses. Best baseline HOTA is `15.4%` (HD) and `16.9%` (SD) against `33.6%` and `35.0%`. YOLO finds the blurred balls in few frames. |
| `roundabout_occlusion` | YOLO26x wins at HD: HOTA `39.2%` against `30.1%`, recall `94.0%` against `92.3%`, RMSE `13.42` against `21.83 px`, 4 ID switches against 8. At SD HOTA ties, with much lower recall for YOLO26x (`66.3%` against `93.7%`). |
| `galileo_pendulum_peg` | YOLO26n wins at both resolutions: HOTA `100.0%`, no false positives, RMSE `1.30 px` against `3.32` (HD) and `0.66` against `10.79` (SD). |
| `harmonic_metronome_phase` | Loses. Best baseline HOTA is `12.6%` (HD) and `12.2%` (SD) against `26.9%` and `29.5%`. MOG2 + SORT has higher recall (`93.6%` against `82.1%` at HD) with 45 ID switches and 32 tracks per frame. |
| `carom_billiards_impulses` | YOLO26x wins at HD: HOTA `64.2%` against `53.9%`, same recall and ID switches, RMSE `7.21` against `19.75 px`. At SD YOLO26n at low confidence has `57.6%` against `47.6%`. MOG2 + SORT has higher recall and lower RMSE at both resolutions, but more ID switches and lower HOTA. |
| `Q1`, `Q2` | Otsu + SORT is within `0.5` and `0.1` points of HOTA. CHRONOS-SPECTRAL has fewer ID switches (1 and 0 against 9 and 13) and an RMSE 3.9 and 4.8 times lower. |
| `Q3` | Otsu + SORT and trackpy win: `100.0%` recall and 0 ID switches against `98.9%` and 65. |
| `N = 1,536` sweep | Tie at HOTA `100.0%` with Otsu + SORT and trackpy. |
| Latency | CHRONOS-SPECTRAL has the lowest median everywhere except the starling clip, where Shi-Tomasi + LK takes `1.68` against `1.94 ms` while following 436 points against 1,185. On the pendulum and billiards HD clips the two are within `0.02 ms`. |

## Differences from the published numbers

`calibrate_mp4.mjs` on the committed `v3.5.0` binary prints different recall, RMSE and ID switches from the tables that the README and [Verification and Benchmarks](./VERIFICATION_AND_BENCHMARKS.md) carried at the `v3.5.0` release. Both were corrected to the measured column on 2026-12-23:

| Clip | Published SD | Measured SD | Published HD | Measured HD |
| :--- | ---: | ---: | ---: | ---: |
| `juggling_ballistic` | 75.9% / 9.30 / 3 | 70.7% / 7.14 / 1 | 77.6% / 15.18 / 0 | 70.7% / 13.71 / 1 |
| `roundabout_occlusion` | 94.0% / 9.99 / 3 | 93.7% / 10.38 / 4 | 93.0% / 18.22 / 4 | 92.3% / 21.83 / 8 |
| `galileo_pendulum_peg` | 100.0% / 7.81 / 0 | 100.0% / 10.79 / 0 | 100.0% / 3.20 / 0 | 100.0% / 3.32 / 0 |
| `harmonic_metronome_phase` | 89.0% / 14.05 / 0 | 87.3% / 13.36 / 3 | 96.0% / 24.64 / 0 | 82.1% / 17.85 / 2 |
| `carom_billiards_impulses` | 92.6% / 9.54 / 2 | 85.3% / 9.76 / 2 | 93.3% / 19.80 / 2 | 93.3% / 19.75 / 1 |

(Recall / RMSE px / ID switches.) The old values first appear in the README of commit `f8aebf7` (2026-11-15) and were not updated until this comparison. They are not reproduced by the binary and script of that commit, by those of nine later commits, or by the current ones. FFmpeg is not the cause: versions 7.1 and 9.0.2 give the same results. The Gate Q accuracy numbers do reproduce exactly.

## Limits

- YOLO26 is trained on COCO, which has no class for synthetic dots or a metronome. It has a bird class, but the starlings are a few pixels each. The zeros on these scenes show what an off-the-shelf detector does there. They do not show what a detector fine-tuned on such targets would do, and we did not test that. Tiled or higher-resolution inference was not tested either.
- Five short clips (136 to 201 frames) with weak labels cannot rank trackers in general. Differences of a few points on them are not meaningful.
- No scene tests identical targets crossing behind an opaque occluder against exact ground truth, exposure steps, or camera motion. The README's claims on those are not measured here for any tracker.
- The dense scenes contain no noise or occlusion. A noisier generator would be a better test of the kernel's association stage.
- The baselines output points only. The kernel also computes the physics and continuum outputs described elsewhere, inside the time reported here.

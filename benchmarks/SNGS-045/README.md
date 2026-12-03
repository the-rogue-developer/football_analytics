# SNGS-045 baseline

Pipeline commit `fc5445dcb67ff19ce0d9550360e218e81b2b8b32`. SoccerNet GSR 2024 validation sequence `SNGS-045`
is match `3`. The source came from the [pinned validation archive](https://huggingface.co/datasets/SoccerNet/SN-GSR-2024/resolve/7116298/valid.zip).
The source MP4 stays outside Git. The local path is in [the config](config.json) and its
SHA-256 is `ee51600bf3d9e88b8cf0c18bf149594d367f5eda67b279374c028cb5424a8bc8`.

## Frame and label alignment

The run uses 400 original source frames, 0–399 inclusive, at 1920 × 1080 and 25 FPS.
The first source frame matches `000001.jpg`. The last sampled frame starts at 15.96 s.
The full 750-image source sequence was encoded at its original resolution and frame rate.

The four first-frame calibration points are the two halfway-line touchline intersections,
the far-side right corner, and the inner far-side corner of the right penalty area.
Image coordinates come from fitted intersections of the supplied pitch polylines.
A candidate intersection had to be inside the image and within 6 px of each visible
polyline. The evaluator excludes the four physical calibration points throughout the clip.
The 26 held-out landmarks and 145 player observations cover nine frames. Player feet
use the bottom centre of source outfield-player boxes, with original IDs and team sides.

## Detector and kit assignments

The run used the same CPU YOLO11s weights, 1280 input size, 0.20 confidence and ByteTrack
YAML as SNGS-021. The SHA-256 hashes for the weights and tracker settings matched the
first run.

Six kit clusters were fitted from 257 crops across 14 sampled frames.
The contact sheet and labels within 25 image pixels on non-evaluation frames were
used to assign each cluster. Assignment frames were 30, 61, 92, 122, 153, 184, 214, 245, 276, 306, 337, 368.

| Cluster | Contact sheet | Non-evaluation label matches | Assigned label |
|---|---|---|---|
| 0 | Green and white kits in bright light | 27 left, 6 other, 1 right | left |
| 1 | Yellow kits in shade | 69 right | right |
| 2 | Black-clad officials and touchline crops | 6 other | other |
| 3 | Yellow kits in bright light | 18 right | right |
| 4 | Mixed kits, officials, and goalkeepers | 8 left, 3 other, 4 right | other |
| 5 | Green and white kits in shade | 53 left, 8 other, 3 right | left |

## Rerun

From the repository root using the pinned pipeline and the original local source files:

```powershell
$inputs = 'C:\Users\Ritikesh\Documents\ChatGPT\football project\benchmark-inputs\SNGS-045'
$output = 'C:\Users\Ritikesh\Documents\ChatGPT\football project\benchmark-runs\SNGS-045'
$env:YOLO_CONFIG_DIR = 'C:\Users\Ritikesh\Documents\ChatGPT\football project\benchmark-runtime\ultralytics-config'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
& '.venv\Scripts\python.exe' -B analyze.py (Join-Path $inputs 'config.json') $output
& '.venv\Scripts\python.exe' -B benchmark.py $output (Join-Path $inputs 'annotations.json') --max-match-px 25 --out (Join-Path $output 'report.json')
```

## Results

| Metric | Result | Sample count |
|---|---:|---|
| Median held-out pitch error | 2.65 m | 26 projected landmarks |
| 95th-percentile held-out pitch error | 7.87 m | 26 projected landmarks |
| Mapping coverage | 100.0% | 400 of 400 scheduled frames |
| Landmark projection coverage | 100.0% | 26 of 26 landmark labels |
| Player match coverage | 96.6% | 140 of 145 observations |
| ID switches | 22 | 120 matched-observation comparisons |
| Team accuracy | 100.0% | 140 of 140 matched observations |

Mapping coverage measures transform availability. The held-out errors measure its accuracy.
The results were reproduced from the saved checkpoints and exports. The minimap was
verified at 400 frames and 25 FPS. See [report.json](report.json) for the full report.

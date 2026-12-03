# SNGS-021 baseline

Pipeline commit `fc5445dcb67ff19ce0d9550360e218e81b2b8b32`. SoccerNet GSR 2024 validation
sequence `SNGS-021` from `valid.zip` at revision `7116298`, as recorded in the supplied source note.
The source MP4 stays outside Git. Its path is in [the config](config.json) and its SHA-256 is
`e64cb29b1afa55a36ecbf56e58e1dcb90d87bcab23b65176913eba27b62b801d`.
When running elsewhere, update `video_path` to point to the same source bytes.

## Frame and label alignment

The run uses original source frames 350–749 inclusive, with `start=350`, `n_frames=400`, and
`stride=1`. Playback is 25 FPS. Source frame 350 is `000351.jpg` in the original SoccerNet
labels and starts at 14.00 s in the MP4. The last sampled frame starts at 29.96 s.

[Annotations](annotations.json) are the supplied version-1 benchmark JSON, copied byte for byte
with its zero-based keys. The nine annotated frames, all 125 labelled players' IDs, teams, and
bottom-centre image coordinates were checked against `Labels-GameState.json`. The four
calibration pairs were copied from `calibration-seed.json`. All 36 evaluation landmark labels
use pitch points held out of calibration.

## Detector and kit assignments

CPU baseline uses YOLO11s at input size 1280 and confidence 0.20, with
`bytetrack_football.yaml`. YOLO weights SHA-256 is
`85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`.
The tracker YAML SHA-256 is
`0862d1c462372bde00bc4d2aca7fde48842bf409a8c714ebe22f34179c05ceed`.

Six kit clusters were fitted from 250 crops on 14 sampled frames. Cluster assignment used the
contact sheet and image-foot matches within 25 px to original labels on 12 frames outside the
evaluation set. Those frames were 380, 411, 442, 472, 503, 534, 564, 595, 626, 656, 687, and 718.

| Cluster | Contact sheet | Non-evaluation label matches | Assigned label |
|---|---|---|---|
| 0 | White kits | 62 right, 1 left | `right` |
| 1 | Blue kits | 93 left | `left` |
| 2 | Officials | 12 other | `other` |
| 3 | Goalkeeper | 12 other | `other` |
| 4 | Staff and touchline crops | 0 | `other` |
| 5 | Mixed crops | 4 left | `other` |

## Rerun

From the repository root with the pinned pipeline revision and the same source clip:

```powershell
$env:YOLO_CONFIG_DIR = Join-Path (Resolve-Path -LiteralPath '.venv').Path 'ultralytics-config'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
& '.venv\Scripts\python.exe' analyze.py benchmarks/SNGS-021/config.json runs/benchmark/SNGS-021
& '.venv\Scripts\python.exe' benchmark.py runs/benchmark/SNGS-021 benchmarks/SNGS-021/annotations.json --max-match-px 25 --out benchmarks/SNGS-021/report.json
```

The recorded run used local weights after the initial download. The analyzer uses saved
detection chunks in the run directory when their identity matches. It writes the tracks,
player stats, run manifest, and synchronized minimap under `runs/benchmark/SNGS-021`.

## Results

| Metric | Result | Sample count |
|---|---:|---|
| Median held-out pitch error | 3.80 m | 36 projected landmarks |
| 95th-percentile held-out pitch error | 5.25 m | 36 projected landmarks |
| Mapping coverage | 100% | 400 usable of 400 scheduled frames |
| Landmark projection coverage | 100% | 36 of 36 landmark labels |
| Player match coverage | 96.8% | 121 of 125 annotated observations |
| ID switches | 10 | 104 consecutive matched-observation comparisons |
| Team accuracy | 96.7% | 117 of 121 matched observations |

The nine annotated frames contained 154 exported track candidates. Four labelled observations
were unmatched, and 33 candidates were unassigned. Mapping coverage measures transform
availability. Landmark error measures the quality of those transforms. The full values and
counts are in [report.json](report.json).

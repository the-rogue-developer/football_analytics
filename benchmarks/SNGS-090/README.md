# SNGS-090 baseline

Pipeline commit `fc5445dcb67ff19ce0d9550360e218e81b2b8b32`. SoccerNet GSR 2024 validation
sequence `SNGS-090` is match `5`. The source came from the
[pinned validation archive](https://huggingface.co/datasets/SoccerNet/SN-GSR-2024/resolve/7116298/valid.zip).
The ZIP directory and byte range `2171533619-2397573669` supplied this sequence without a
full archive download. Original JPEGs, `Labels-GameState.json`, and the reconstructed MP4
are local to the input folder in [config.json](config.json).

| Source file | SHA-256 |
|---|---|
| `SNGS-090.mp4` | `6b8c57163ba03221ffc406694cd99fa5b06a7ce16dfffcf082f1cc469cf856a2` |
| `Labels-GameState.json` | `a141987e27794bfa7945ce1710629d43776aeaac25399d3f1e57de7d6959b4e5` |

## Frame and label alignment

All 750 JPEGs were encoded in filename order using OpenCV 5.1.0.95 with the `mp4v` codec
at 1920 x 1080 and 25 FPS. The run uses `start=300`, `n_frames=400`, and `stride=1`.
Source frame 300 is `000301.jpg` at 12.00 s, and source frame 699 is `000700.jpg` at 27.96 s.

The initial calibration uses both centre-circle intersections with the halfway line, the far
right pitch corner, and the inner far-side corner of the right goal area, all on frame 300.
The intersections use straight-line fits to the supplied polylines and, for the centre circle,
the crossings of its annotated segments. Each intersection had to be inside the image and
within 6 px of both visible polylines. Pitch coordinates use the 105 x 68 m template shared with
SNGS-045 and the regulation 9.15 m centre-circle radius.

Evaluation uses source frames 300, 350, 400, 450, 500, 550, 600, 650, and 699.
All four physical calibration points were excluded throughout the clip. The 42 held-out
landmarks use straight pitch-line intersections, and the 107 player observations use the
bottom centre of source outfield-player boxes with original track IDs and team sides.
The evaluation frames and annotations were selected from source labels before inference.

## Detector and kit assignments

The CPU run used YOLO11s at input size 1280 and confidence 0.20 with `bytetrack_football.yaml`.
The saved run's detector settings, weights SHA-256, and tracker YAML SHA-256 match SNGS-045.

Six kit clusters were fitted from 202 crops on 14 source frames. The kit assignments used
the contact sheet and 25 px image-foot matches on 12 non-evaluation frames.
The assignment frames were 330, 361, 392, 422, 453, 484, 514, 545, 576, 606, 637, and 668.

| Cluster | Contact sheet | Non-evaluation label matches | Assigned label |
|---|---|---|---|
| 0 | Mixed kits and touchline personnel | 3 left, 4 right, 1 other | `other` |
| 1 | Blue outfield kits | 29 left | `left` |
| 2 | White and green outfield kits | 72 right | `right` |
| 3 | Yellow officials | 1 right, 11 other | `other` |
| 4 | Dark goalkeeper and staff kits | 6 other | `other` |
| 5 | Blue outfield kits | 19 left, 2 other | `left` |

## Rerun

Use the pinned pipeline and the local source MP4 with the checksum above. The local
`prepare-source.py` in the input folder can reconstruct it from the extracted JPEGs or
retrieve the sequence by byte range with `python prepare-source.py <inputs>`. It also accepts
`--local-zip <path>` for a local copy of the pinned archive.

Run these commands from the repository root. If the source or model files move, update
their paths in the config while preserving their contents. Use the archived config and
annotations to restore the copies in the input folder if needed.

```powershell
$studyRoot = 'C:\Users\Ritikesh\Documents\ChatGPT\football project'
$inputs = Join-Path $studyRoot 'benchmark-inputs\SNGS-090'
$output = Join-Path $studyRoot 'benchmark-runs\SNGS-090'
$env:YOLO_CONFIG_DIR = Join-Path $studyRoot 'benchmark-runtime\ultralytics-config'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
& '.venv\Scripts\python.exe' -B -u analyze.py (Join-Path $inputs 'config.json') $output
& '.venv\Scripts\python.exe' -B benchmark.py $output (Join-Path $inputs 'annotations.json') --max-match-px 25 --out (Join-Path $output 'report.json')
& '.venv\Scripts\python.exe' -B benchmark.py $output (Join-Path $inputs 'annotations.json') --max-match-px 25 --out (Join-Path $output 'report-reproduced.json')
Get-FileHash (Join-Path $output 'report.json'),(Join-Path $output 'report-reproduced.json')
```

The run used byte-identical local copies of the recorded config and annotations.
The analyzer reuses the detection cache in the output directory. The evaluator uses
`tracks.csv`, `run.json`, and the saved tracking checkpoint referenced by the manifest.

## Results

| Metric | Result | Sample count |
|---|---:|---|
| Median held-out pitch error | 2.05 m | 42 projected landmarks |
| 95th-percentile held-out pitch error | 6.81 m | 42 projected landmarks |
| Mapping coverage | 100.0% | 400 of 400 scheduled frames |
| Landmark projection coverage | 100.0% | 42 of 42 landmark labels |
| Player match coverage | 99.1% | 106 of 107 observations |
| ID switches | 19 | 86 matched-observation comparisons |
| Team accuracy | 91.5% | 97 of 106 matched observations |

The nine annotated frames contained 132 track candidates. One labelled observation was
unmatched and 26 candidates were unassigned. The evaluator produced byte-identical results
on two passes. The minimap decoded to 400 frames at 25 FPS, and its first and last source
panels aligned with frames 300 and 699. Every exported track row had timestamp `source_frame / 25`.
See [report.json](report.json) for the full counts and unrounded metrics.

The 2.05 m median is lower than SNGS-021's 3.80 m and SNGS-045's 2.65 m. The 6.81 m p95
falls between their 5.25 m and 7.87 m results. SNGS-090 had 19 switches in 86 comparisons
(22.1%), versus 10 in 104 (9.6%) for SNGS-021 and 22 in 120 (18.3%) for SNGS-045.
The three runs use the same sampling rate, detector, tracker, and match threshold.
Their calibration anchors and held-out landmark locations differ. SNGS-090's late evaluation
frames concentrate around one goal, which matters when comparing pitch-error percentiles.

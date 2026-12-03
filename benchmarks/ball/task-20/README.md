# Task 20 YOLO11s ball baseline

The baseline starts from pipeline commit `6b159d39044b4f211a8f6a6aa9937368ed6c4bd4`.
Both videos were decoded at 1920×1080 and 25 FPS. The frame numbers and coordinates
refer to the original videos. Source footage, original labels, and review images
remain outside Git.

## Frozen labels

| Clip | Selected frames | Label file |
|---|---|---|
| SNGS-045 | 10, 31, 32, 33, 34, 50, 59, 60, 63, 65, 66, 90, 130, 170, 210, 250, 290, 330, 370 | [Annotations](SNGS-045-annotations.json) |
| SNGS-090 | 310, 350, 377, 379, 382, 385, 390, 430, 454, 455, 470, 480, 510, 550, 590, 610, 630, 670 | [Annotations](SNGS-090-annotations.json) |

The review combined every 40th frame starting at frame 10 or 310, respectively,
with extra frames selected around occlusions, a ball leaving the top of the view,
and scenes with ball-like distractors. SoccerNet frame names are one-based
and were aligned by subtracting one. Imported centres were reviewed on the saved
video, using nearby frames where the ball was blurred or partially obscured.
Three centres were corrected on the source pixels (SNGS-045 frames 330 and 370,
and SNGS-090 frame 310). The imported SNGS-090 box on frame 454 was replaced by
`not_visible` after following the ball out of the top of the picture. The label
files retain the source annotation IDs and the review decisions.

Frame selection, visibility decisions, centres, and the inclusive 10 px tolerance
were fixed before running the detector. The report records the two annotation
SHA-256 hashes using canonical JSON so checkout line endings preserve label identity.

## Detector and results

YOLO11s weights `yolo11s.pt`, SHA-256
`85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`.
Inference used CPU, class 32 (`sports ball`), image size 1280, confidence 0.20,
and NMS IoU 0.70. The image size and confidence match the shared SoccerNet analyzer
configs. Rectangular padding was enabled. The report records the other
inference options and the runtime versions. Only the highest-confidence
post-NMS box on each frame was scored.

| Clip | Scored / labelled | Visible | Confirmed not visible | Uncertain excluded | TP | FP | Misses | Precision | Recall | Median matched centre error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SNGS-045 | 15/19 | 12 | 3 | 4 | 6 | 4 | 6 | 6/10 (60.0%) | 6/12 (50.0%) | 4.77 px |
| SNGS-090 | 15/18 | 6 | 9 | 3 | 2 | 7 | 4 | 2/9 (22.2%) | 2/6 (33.3%) | 2.71 px |
| Pooled | 30/37 | 18 | 12 | 7 | 8 | 11 | 10 | 8/19 (42.1%) | 8/18 (44.4%) | 4.12 px |

Three predictions on visible-ball frames missed the centre tolerance and each
counts in both the false-positive and miss totals. Eight false positives occurred
on confirmed not-visible frames. The median uses the eight matched predictions.
The [scoring rules](../../../docs/BALL_BENCHMARK.md) define each denominator, and the
[JSON report](report.json) records every prediction and outcome. A second CPU run
with the same weights and labels reproduced the report byte for byte.

## Rerun

Run from the repository root using the original saved videos and local weights file.

```powershell
$root = 'C:\Users\Ritikesh\Documents\ChatGPT\football project'
$inputs = Join-Path $root 'benchmark-inputs'
$report = Join-Path $root 'benchmark-runs\ball-task-20\report.json'
$record = 'benchmarks/ball/task-20'
$env:YOLO_CONFIG_DIR = Join-Path $root 'benchmark-runtime\ultralytics-config'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
& '.venv\Scripts\python.exe' -B -u ball_benchmark.py --weights yolo11s.pt --imgsz 1280 --conf 0.20 --iou 0.70 --device cpu --tolerance-px 10 --clip (Join-Path $inputs 'SNGS-045\SNGS-045.mp4') "$record/SNGS-045-annotations.json" --clip (Join-Path $inputs 'SNGS-090\SNGS-090.mp4') "$record/SNGS-090-annotations.json" --out $report
```

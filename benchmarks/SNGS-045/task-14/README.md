# SNGS-045 manual-keyframe comparison

This run uses the same source video, resolution, 400-frame schedule, YOLO detections,
ByteTrack settings, kit assignments, initial calibration, and camera-motion quality
policy as the [Task 13 run](../../../docs/BENCHMARK.md#task-13-camera-quality-comparison).
Only the manual anchors and the evaluation holdout changed. The source and run artifacts
stay outside Git.

## Anchor selection

| Source frame | Time | Landmark points |
|---:|---:|---|
| 0 | 0.00 s | Both halfway-line touchline intersections, far right corner, far right penalty-area inner corner |
| 100 | 4.00 s | Same four physical landmarks, measured on frame 100 |
| 200 | 8.00 s | Far halfway-line touchline intersection, near halfway-line centre-circle crossing, far left corner, far left goal-area inner corner |
| 290 | 11.60 s | Both halfway-line touchline intersections, far left corner, far left penalty-area inner corner |

The anchor coordinates in [config.json](config.json) came from the original SoccerNet
pitch labels. Straight-line intersections were fitted to the labelled polylines.
The centre-circle crossing used its annotated segments and the fitted halfway line.
Intersections had to be within the image and within 6 px of the visible polylines.
Frame 290 offered two visible landmarks off the halfway line. The anchor choices used
source labels and preceded scoring.

## Shared evaluation

Three physical anchor points appeared in the original evaluation. The far left corner
`(0, 0)` occurred twice, the far left penalty-area inner corner `(16.5, 13.84)` occurred
three times, and the far left goal-area inner corner `(5.5, 24.84)` occurred twice.
Removing those seven observations across the clip left 19 landmarks on seven frames.
Both runs used [the filtered annotation file](annotations.json) and kept all 145
player observations across nine frames.

| Metric | Task 13, initial anchor | Task 14, four anchors |
|---|---:|---:|
| Usable-frame coverage | 400/400 (100%) | 400/400 (100%) |
| Landmark projection coverage | 19/19 (100%) | 19/19 (100%) |
| Median pitch error | 1.95 m | 0.53 m |
| 95th-percentile pitch error | 7.45 m | 12.25 m |

The median improved by 1.42 m and the p95 increased by 4.80 m. The three largest errors
after re-anchoring were on right goal-line landmarks at frames 350 and 399. Both reports
reproduced byte for byte, and the Task 14 minimap decoded to 400 frames at 25 FPS.
See the [rescored Task 13 report](task-13-report.json) and [Task 14 report](report.json).

## Rerun

Run from the repository root. If paths move, update the config using the same footage,
weights, and tracker YAML. Copy Task 13's detection cache into the Task 14 output to reuse
inference, and keep the Task 13 exports and tracking checkpoint for rescoring.

```powershell
$root = 'C:\Users\Ritikesh\Documents\ChatGPT\football project'
$task13 = Join-Path $root 'benchmark-runs\SNGS-045-task-13'
$output = Join-Path $root 'benchmark-runs\SNGS-045-task-14'
$record = 'benchmarks/SNGS-045/task-14'
$env:YOLO_CONFIG_DIR = Join-Path $root 'benchmark-runtime\ultralytics-config'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
$cache = Join-Path $output '.work\detections'
if (-not (Test-Path $cache)) {
    New-Item -ItemType Directory -Path $cache -Force | Out-Null
    Get-ChildItem -Directory (Join-Path $task13 '.work\detections') |
        ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $cache -Recurse }
}

& '.venv\Scripts\python.exe' -B benchmark.py $task13 (Join-Path $record 'annotations.json') --max-match-px 25 --out (Join-Path $output 'task-13-held-out-report.json')
& '.venv\Scripts\python.exe' -B -u analyze.py (Join-Path $record 'config.json') $output
& '.venv\Scripts\python.exe' -B benchmark.py $output (Join-Path $record 'annotations.json') --max-match-px 25 --out (Join-Path $output 'report.json')
```

# Task 21 continuous ball tracking

The [SNGS-045 config](SNGS-045-config.json) covers source frames 0–399. The
[SNGS-090 config](SNGS-090-config.json) covers 300–699. Both sample every frame
at 25 FPS and retain the Task 17 player and calibration settings. The ball detector
uses the same YOLO11s weights, class 32, image size 1280, confidence 0.20, and
NMS IoU 0.70 as the [Task 20 detector baseline](../task-20/README.md).
The top raw detection on each evaluated frame reproduced the Task 20 predictions
exactly when the detector ran continuously.

The [frozen labels](../task-20/README.md#frozen-labels) are reused at the inclusive
10 px tolerance. The tracker score uses accepted observations from `ball.csv`.
Interpolated, missing, and uncertain tracker rows count as empty predictions.
The seven uncertain reference annotations stay excluded. No height reviews were
supplied for these runs, so every exported ball position remained in image space.

## Results

The same 30 reference frames were scored in both methods. They include 18 visible
balls and 12 confirmed not-visible frames.

| Clip and method | TP / FP / misses | Precision | Visible-ball recall | Median matched centre error |
|---|---:|---:|---:|---:|
| SNGS-045 detector | 6 / 4 / 6 | 60.0% (6/10) | 50.0% (6/12) | 4.77 px |
| SNGS-045 tracker | 6 / 2 / 6 | 75.0% (6/8) | 50.0% (6/12) | 4.77 px |
| SNGS-090 detector | 2 / 7 / 4 | 22.2% (2/9) | 33.3% (2/6) | 2.71 px |
| SNGS-090 tracker | 2 / 0 / 4 | 100% (2/2) | 33.3% (2/6) | 2.71 px |
| Pooled detector | 8 / 11 / 10 | 42.1% (8/19) | 44.4% (8/18) | 4.12 px |
| Pooled tracker | 8 / 2 / 10 | 80.0% (8/10) | 44.4% (8/18) | 4.26 px |

The tracker suppressed all eight false positives on confirmed not-visible frames.
Two misplaced observations on visible-ball frames still count as both false
positives and misses. Recall stayed the same and the pooled centre error rose
slightly. In SNGS-045 the tracker recovered frame 290 and marked the detector's
match on frame 170 uncertain. SNGS-090's precision is based on two accepted
observations.

| Continuous window | Observed | Interpolated | Missing | Uncertain |
|---|---:|---:|---:|---:|
| SNGS-045 (400 frames) | 241 | 5 | 37 | 117 |
| SNGS-090 (400 frames) | 81 | 4 | 159 | 156 |

Both ball CSVs matched their original source schedules. Player stats were identical
to Task 17. The player tracks matched apart from floating-point round-off in
SNGS-045 pitch coordinates. Both minimaps decoded to 400 frames at 25 FPS. The
[saved report](report.json) reproduced byte for byte from the analyzer exports.

## Rerun

Run from the repository root with the same saved source videos and local YOLO11s
weights. Copying the validated Task 17 person caches reuses player inference.
The analyzer builds or resumes the class-32 caches in the Task 21 output directories.

```powershell
$root = 'C:\Users\Ritikesh\Documents\ChatGPT\football project'
$runs = Join-Path $root 'benchmark-runs'
$env:YOLO_CONFIG_DIR = Join-Path $root 'benchmark-runtime\ultralytics-config'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
foreach ($seq in 'SNGS-045', 'SNGS-090') {
    $out = Join-Path $runs "$seq-task-21"
    $previous = Join-Path $runs "$seq-task-17"
    $cache = Join-Path $out '.work\detections'
    if (-not (Test-Path $cache)) {
        New-Item -ItemType Directory -Path $cache -Force | Out-Null
        Get-ChildItem -Directory (Join-Path $previous '.work\detections') |
            ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $cache -Recurse }
    }
    & '.venv\Scripts\python.exe' -B -u analyze.py "benchmarks/ball/task-21/$seq-config.json" $out
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$old = 'benchmarks/ball/task-20'
$reportDir = Join-Path $runs 'ball-task-21'
$out045 = Join-Path $runs 'SNGS-045-task-21'
$out090 = Join-Path $runs 'SNGS-090-task-21'
& '.venv\Scripts\python.exe' -B ball_benchmark.py --tracked-run $out045 "$old/SNGS-045-annotations.json" --tracked-run $out090 "$old/SNGS-090-annotations.json" --tolerance-px 10 --out (Join-Path $reportDir 'report.json')
```

Source footage, detection chunks, and continuous analyzer outputs remain outside Git.

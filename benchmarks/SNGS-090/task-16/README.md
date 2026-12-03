# SNGS-090 track stitching

The comparison starts from Task 15 commit `3336bb6b0d8c051c9707738d50b4881d21cdd020`.
This rerun uses its [clip config](../task-15/config.json), [held-out annotations](../task-15/annotations.json),
and saved detections for source frames 300–699 at 25 FPS, stride 1. The source video,
detector weights and settings, tracker YAML, calibration, fitted kit clusters, and raw
observations matched the Task 15 run. No manual overrides were used. The detection
cache key was `9249f8de96f2fa3ec50923b309033209a925b972506df1ebeb63a2b597bf05b7`.

| Metric | Task 15 | Task 16 |
|---|---:|---:|
| ID switches / matched-identity comparisons | 21 / 95 | 20 / 95 |
| Image-space match coverage | 119 / 125 (95.2%) | 119 / 125 (95.2%) |
| Usable pitch mappings | 400 / 400 | 400 / 400 |
| Held-out landmark projection coverage | 42 / 42 | 42 / 42 |
| Median / p95 pitch error | 1.798 / 6.232 m | 1.798 / 6.232 m |
| Team accuracy | 101 / 110 (91.8%) | 101 / 110 (91.8%) |
| Role accuracy | 117 / 119 (98.3%) | 117 / 119 (98.3%) |

The two reports reproduced byte for byte from the saved outputs. The minimap decoded
to 400 frames at 25 FPS. Both runs exported 5,372 observations across 57 raw IDs. Task 16
assigned them to 55 final IDs with no repeated final ID on any source frame.

## Source footage review

The [merge review](merge-review.json) records the two accepted links, two preliminary
links rejected by the image-edge check, original frames inspected, and the accepted
links' endpoint evidence. Crops were centred on the exported image-space
foot positions at the two endpoints. Intermediate frames were inspected around the
same region. Source footage and rendered outputs stay outside Git.

| Raw ID link | Endpoint frames | Footage review |
|---|---|---|
| 14 → 26 | 306 → 325 | Kept separate. A right-team player exits beyond the image edge and a similarly dressed player returns. The identity is unresolved. |
| 28 → 101 | 419 → 428 | Kept separate. The yellow boots and stance support a reconnection on video. The new track starts with only three unclipped observations before the box reaches the left edge. |
| 15 → 144 | 415 → 435 | Accepted. The same right-team player can be followed beside a teammate through the blurred pan until tracking resumes. |
| 38 → 150 | 437 → 445 | Accepted. Blue No. 19 is visible running along the pitch marking through the gap. |

The image-edge rule avoids using cut-off boxes as motion evidence. The footage review
shows that this can also leave a genuine break unresolved, as for IDs 28 and 101.

## Rerun

Run from the repository root using the source video and weights in the
[original clip record](../README.md). Keep the Task 15 cache and the new output local.

```powershell
$root = 'C:\Users\Ritikesh\Documents\ChatGPT\football project'
$base = Join-Path $root 'benchmark-runs\SNGS-090-task-15'
$out = Join-Path $root 'benchmark-runs\SNGS-090-task-16'
$cache = Join-Path $out '.work\detections'
$env:YOLO_CONFIG_DIR = Join-Path $root 'benchmark-runtime\ultralytics-config'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
if (-not (Test-Path $cache)) {
    New-Item -Path $cache -ItemType Directory -Force | Out-Null
    Get-ChildItem -Directory (Join-Path $base '.work\detections') |
        ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $cache -Recurse }
}

& '.venv\Scripts\python.exe' -B -u analyze.py benchmarks/SNGS-090/task-15/config.json $out
& '.venv\Scripts\python.exe' -B benchmark.py $out benchmarks/SNGS-090/task-15/annotations.json --max-match-px 25 --out (Join-Path $out 'report.json')
& '.venv\Scripts\python.exe' -B benchmark.py $out benchmarks/SNGS-090/task-15/annotations.json --max-match-px 25 --out (Join-Path $out 'report-recheck.json')
& '.venv\Scripts\python.exe' -B benchmark.py $base benchmarks/SNGS-090/task-15/annotations.json --max-match-px 25 --out (Join-Path $out 'task-15-report-recheck.json')
```

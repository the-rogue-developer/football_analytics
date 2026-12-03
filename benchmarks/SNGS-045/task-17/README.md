# SNGS-045 automatic pitch re-anchoring

This run uses the original frame-0 calibration and the same source footage, 400 source
frames, detections, and tracker as the Task 13 and Task 14 runs. The [automatic config](config.json)
attempts an anchor every 25 sampled frames. Registration uses video pixels, a metre-based
pitch template, and the initial calibration. The [Task 14 held-out labels](../task-14/annotations.json)
are read only by the evaluator. All three reports use the same 19 landmarks across seven
frames and the same 25 px player matching gate.

| Metric | Task 13 single anchor | Task 14 manual keyframes | Task 17 automatic |
|---|---:|---:|---:|
| Usable mapping frames | 400/400 | 400/400 | 400/400 |
| Held-out landmarks projected | 19/19 | 19/19 | 19/19 |
| Median pitch error | 1.946 m | 0.528 m | 2.018 m |
| 95th-percentile pitch error | 7.454 m | 12.250 m | 7.276 m |
| Additional anchors, by source frame | None | 100, 200, 290 | 25, 50 |

Automatic registration accepted 2 of 15 attempts. The median increased by 0.072 m and
the p95 fell by 0.178 m relative to a single anchor. Manual keyframes had a lower median
by 1.490 m and a higher p95 by 4.974 m relative to automatic registration.

During the late rightward pan, the independent video-only seed lost its trusted link at
attempts 325, 350, and 375. The pipeline retained the standard flow mapping through
those frames. The five held-out landmark errors at frames 350 and 399 ranged from
1.90 to 2.85 m in the automatic run, 1.86 to 2.96 m with a single anchor, and 9.15 to
12.49 m with manual keyframes. The [attempt log](anchor-attempts.json) includes the
reason and evidence for every attempt and per-frame held-out errors.

The [automatic report](report.json), [single-anchor report](../task-14/task-13-report.json),
and [manual report](../task-14/report.json) each reproduced byte for byte from their saved
outputs. The automatic minimap decoded to 400 frames at 25 FPS.

## Rerun

Run from the repository root. Supply the original footage and weights as described in the
[clip record](../README.md). The source and run artifacts stay outside Git.

```powershell
$root = 'C:\Users\Ritikesh\Documents\ChatGPT\football project'
$seq = 'SNGS-045'
$labelTask = 14
$runs = Join-Path $root 'benchmark-runs'
$base = Join-Path $runs "$seq-task-$labelTask"
$out = Join-Path $runs "$seq-task-17"
$labels = "benchmarks/$seq/task-$labelTask/annotations.json"
$cache = Join-Path $out '.work\detections'
$env:YOLO_CONFIG_DIR = Join-Path $root 'benchmark-runtime\ultralytics-config'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
if (-not (Test-Path $cache)) {
    New-Item -ItemType Directory -Path $cache -Force | Out-Null
    Get-ChildItem -Directory (Join-Path $base '.work\detections') |
        ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $cache -Recurse }
}

& '.venv\Scripts\python.exe' -B -u analyze.py "benchmarks/$seq/task-17/config.json" $out
& '.venv\Scripts\python.exe' -B benchmark.py $out $labels --max-match-px 25 --out (Join-Path $out 'report.json')
& '.venv\Scripts\python.exe' -B benchmark.py $out $labels --max-match-px 25 --out (Join-Path $out 'report-recheck.json')
```

To reproduce the two SNGS-045 reference reports with the same labels, also run the
following commands using the saved Task 13 and Task 14 exports.

```powershell
foreach ($ref in 13,14) {
    & '.venv\Scripts\python.exe' -B benchmark.py (Join-Path $runs "$seq-task-$ref") $labels --max-match-px 25 --out (Join-Path $out "task-$ref-recheck.json")
}
```

# Task 22 possession benchmark

SNGS-045 was reviewed on source frames 217–278 inclusive at 25 FPS. The review
followed the contested ball, the left team's green-and-white No. 15 dribble,
and his eventual release. Control decisions were made from footage and
adjacent frames before running the estimator. SoccerNet track 25 identifies
No. 15. Its bottom-centre player coordinates were checked against the footage
and retained as the controller foot reference. The [control labels](control-labels.json)
record each frame independently of the exported track IDs.

| Source frames | Reviewed control | Frames |
|---|---|---:|
| 217–223 | Uncertain during the aerial challenge | 7 |
| 224–235 | No control as the loose ball moves ahead | 12 |
| 236–245 | Uncertain while No. 15 closes on the ball | 10 |
| 246–270 | Left team, No. 15 controlling the dribble | 25 |
| 271–278 | No control after the release | 8 |

The separate [height review](ground-review.json) records ground evidence
at 245–270 and nine reviewed airborne samples. It supplies no team or controller
labels to the estimator. The [analyzer config](SNGS-045-config.json) retains the
Task 21 source, 400-frame schedule, YOLO settings, and calibration, and adds
this height evidence to `ball.csv`.

## Results

| Reviewed metric | Result |
|---|---:|
| Team accuracy on claims | 23/23 (100%) |
| Track accuracy on claims | 23/23 (100%) |
| Team accuracy on all reference-controlled frames, counting abstentions | 23/25 (92.0%) |
| Unknown outputs across all reviewed frames | 39/62 (62.9%) |
| Unknown outputs on reference-controlled frames | 2/25 (8.0%) |
| False claims on reviewed no-control frames | 0/20 |

Seventeen uncertain references were excluded from accuracy. The image-space
controller reference matched an exported player on all 25 controlled frames
using the 25 px gate. The estimator confirmed exported track 72 from frames
248–270. It abstained on the first two reference-controlled frames while the
0.12 s confirmation window accumulated.

| Full scheduled window | Seconds | Share of 16.00 s |
|---|---:|---:|
| Left team | 0.88 | 5.5% |
| Right team | 0.00 | 0.0% |
| Unknown | 15.12 | 94.5% |

Usable time coverage was 0.88/16.00 s (5.5%). Ground contact was reviewed only
near the dribble. The remainder of the clip still contributes to the full-window
denominator. Both export files reproduced byte for byte from the saved run.
See the [per-frame review results](report.json) and the
[metric definitions](../../../docs/POSSESSION.md).

## Rerun

Run from the repository root with the original local source video and weights.
The following commands reuse the Task 21 person and ball detection caches.
The estimator itself reads only the saved exports and the optional control labels.

```powershell
$root = 'C:\Users\Ritikesh\Documents\ChatGPT\football project'
$runs = Join-Path $root 'benchmark-runs'
$prior = Join-Path $runs 'SNGS-045-task-21'
$run = Join-Path $runs 'SNGS-045-task-22'
$record = 'benchmarks/possession/task-22'
$env:YOLO_CONFIG_DIR = Join-Path $root 'benchmark-runtime\ultralytics-config'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
foreach ($stage in 'detections', 'ball-detections') {
    $cache = Join-Path $run ".work\$stage"
    if (-not (Test-Path $cache)) {
        New-Item -ItemType Directory -Path $cache -Force | Out-Null
        Get-ChildItem -Directory (Join-Path $prior ".work\$stage") |
            ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $cache -Recurse }
    }
}
& '.venv\Scripts\python.exe' -B -u analyze.py "$record/SNGS-045-config.json" $run
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& '.venv\Scripts\python.exe' -B possession.py $run (Join-Path $run 'possession-review') --labels "$record/control-labels.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& '.venv\Scripts\python.exe' -B possession.py $run (Join-Path $run 'possession-recheck') --labels "$record/control-labels.json"
```

Source footage, original annotations, review images, and analyzer output remain local.

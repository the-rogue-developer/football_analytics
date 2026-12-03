# SNGS-090 reviewed kit roles

The rerun used the original `SNGS-090` video and calibration, the same 400 source frames
(300?699), and a copy of the original detection cache. Detector weights, inference
settings, tracker YAML, and the 25 px image-foot matching gate were verified. The source
footage, source label archive, and rendered outputs stay outside Git.

## Non-evaluation review

The existing six clusters were fitted on 202 unlabeled crops. Assignments were reviewed
from 164 crops on 12 non-evaluation frames. Source box matching used a 25 px gate.
[Kit review counts](kit-review.json) show the matched source labels for each cluster.

| Cluster | Reviewed crops | Main source matches | Assigned team | Assigned role |
|---|---|---|---|---|
| 0 | Mixed kits and touchline personnel | 3 left players, 4 right players, 1 referee | unknown | unknown |
| 1 | Blue outfield kit | 29 left players | left | player |
| 2 | White and green outfield kit | 72 right players | right | player |
| 3 | Yellow officials | 11 referees, 1 right player | other | referee |
| 4 | Dark goalkeeper kit | 6 right goalkeepers | right | goalkeeper |
| 5 | Blue outfield kit | 19 left players, 2 right goalkeepers | left | player |

## Holdout results

The nine evaluation frames retain the 107 reviewed outfield player observations from
the original benchmark. They also include 6 goalkeeper and 12 referee observations
converted from the original SoccerNet boxes at their bottom centres. Role was taken
from the original game-state annotations. Referee team labels are null. The original
42 held-out pitch landmarks remain in the annotation file.

| Metric | Result | Denominator |
|---|---:|---|
| Team accuracy | 91.8% (101 correct) | 110 image matches with a team label, out of 113 team-labelled observations |
| Team unknown rate | 1.8% (2 unknown) | The same 110 team-labelled matches |
| Role accuracy | 98.3% (117 correct) | 119 image matches with a role label, out of 125 role-labelled observations |
| Role unknown rate | 1.7% (2 unknown) | The same 119 role-labelled matches |

Among the labelled matches, outfield role was correct for 104/106, referee for 9/9,
and goalkeeper for 4/4. All four matched goalkeepers were correctly assigned to the
right team. Accuracy counts unknown predictions as incorrect. Six held-out observations
were unmatched. The [report](report.json) records matching coverage separately.
The evaluator reproduced the report byte for byte and the minimap decoded to 400 frames
at 25 FPS.

## Rerun

Run from the repository root with the source and weights from the
[original clip record](../README.md). Use a separate output directory and copy the
original detection cache into its `.work` folder to reuse detections.

```powershell
$root = 'C:\Users\Ritikesh\Documents\ChatGPT\football project'
$baseline = Join-Path $root 'benchmark-runs\SNGS-090'
$output = Join-Path $root 'benchmark-runs\SNGS-090-task-15'
$record = 'benchmarks/SNGS-090/task-15'
$env:YOLO_CONFIG_DIR = Join-Path $root 'benchmark-runtime\ultralytics-config'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
$cache = Join-Path $output '.work\detections'
if (-not (Test-Path $cache)) {
    New-Item -ItemType Directory -Path $cache -Force | Out-Null
    Get-ChildItem -Directory (Join-Path $baseline '.work\detections') |
        ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $cache -Recurse }
}

& '.venv\Scripts\python.exe' -B -u analyze.py (Join-Path $record 'config.json') $output
& '.venv\Scripts\python.exe' -B benchmark.py $output (Join-Path $record 'annotations.json') --max-match-px 25 --out (Join-Path $output 'report.json')
```

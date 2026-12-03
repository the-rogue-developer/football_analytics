# Task 23 pass benchmark

SNGS-090, SoccerNet game 5, was reviewed on original source frames 100–409
inclusive at 25 FPS, covering 4.00 s up to 16.40 s exclusive (12.40 s).
Review used consecutive source images around the touches and compared the wider
play before and after each candidate. The player feet were checked against the
original SoccerNet boxes. The video and original labels are identified by SHA-256
in the [event labels](SNGS-090-labels.json).

| Label | Release | Reception | Players |
| --- | ---: | ---: | --- |
| Right-team pass | 122 (4.88 s) | 146 (5.84 s) | White/green No. 14 volleys to No. 50 by the touchline |
| Turnover | 192 (7.68 s) | 200 (8.00 s) | Blue No. 19 wins the ball from white/green No. 50 |
| Left-team pass | 363 (14.52 s) | 385 (15.40 s) | Blue No. 15 plays the ball back to No. 13, whose control is clear as the ball reappears |

The throw-in was treated as a restart. The review sets aside the ambiguous
aerial sequence (release frames 227–349) and the final kick whose reception is
out of view (399–409). Both intervals remain in coverage. Release and reception
each use a ±0.24 s match tolerance (six source frames). Reference feet use a 25 px
match gate at the labelled source frames. These choices and labels were set
before scoring. Grounding evidence is a separate input, reviewed independently
of the detector and limited to the grounded sequences near frames 147–192 and
385–399. It supplies no possession or pass labels. [Ground review](ground-review.json)

The analyzer uses the Task 22 upstream pipeline (`64e30dcfa38b969bc6a092066cad227eb359f6cf`),
YOLO11s weights SHA-256 `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`,
1280 px inference, 0.20 confidence, 0.70 IoU, the repository's `bytetrack_football.yaml`,
and a separate CPU ball cache for class 32. The initial anchor uses visible goal-area
and penalty-area intersections on frame 100. The existing frame-300 SNGS-090
anchor is a manual keyframe after the camera moves. Team and role clusters were
reviewed using a contact sheet and source player-box matches. [Config](SNGS-090-config.json) · [Kit evidence](kit-assignment-evidence.json)

## Results

| Metric | Result |
| --- | ---: |
| True positives / false positives / missed passes | 0 / 0 / 2 |
| Precision | Undefined (0 scored predictions) |
| Recall | 0/2 (0%) |
| Labelled turnover | 1 |
| Passes with both reference players matched | 2/2 |
| Credible ball-image coverage | 178/310 (57.4%) |
| Credible ball-image coverage with trusted mapping | 178/310 (57.4%) |
| Trusted ground-ball coverage | 12/310 (3.9%) |
| Confirmed possession frame coverage | 1/310 (0.3%) |
| Confirmed possession time coverage | 0.00/12.40 s (0%) |

The only candidate starts with left-team track 55 at frame 397 and has no
confirmed reception. It remains unresolved, so the directed network has zero
edges. The limited grounded-ball coverage and single confirmed possession frame
prevent an end-to-end pass measurement with a non-empty precision denominator.
Both CSVs and the JSON report reproduced byte for byte from the saved inputs.
[Scored report](report.json) · [Metric and schema definitions](../../../docs/PASS_NETWORK.md)

## Rerun

Run from the repository root. The config points to the local source reconstructed
for the SNGS-090 reference run. Adjust its video, weights, and tracker paths if
the files are elsewhere. The analyzer reuses its two stage caches under the local
run directory when available. [Source preparation](../../SNGS-090/README.md)

```powershell
$root = Join-Path $env:USERPROFILE 'Documents/ChatGPT/football project'
$run = Join-Path $root 'benchmark-runs/SNGS-090-task-23'
$record = 'benchmarks/passes/task-23'
$env:YOLO_CONFIG_DIR = Join-Path $root 'benchmark-runtime/ultralytics-config'
& '.venv/Scripts/python.exe' analyze.py "$record/SNGS-090-config.json" "$run"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& '.venv/Scripts/python.exe' possession.py "$run" "$run/possession"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& '.venv/Scripts/python.exe' pass_network.py "$run" "$run/possession" "$run/passes" --labels "$record/SNGS-090-labels.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& '.venv/Scripts/python.exe' pass_network.py "$run" "$run/possession" "$run/passes-recheck" --labels "$record/SNGS-090-labels.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
foreach ($name in 'passes.csv', 'pass_network.csv', 'passes.json') {
    if ((Get-FileHash "$run/passes/$name").Hash -ne (Get-FileHash "$run/passes-recheck/$name").Hash) {
        throw "$name differs on repeat export"
    }
}
```

The source footage, original labels, contact sheets, and generated run artifacts
are local. The record contains the reviewed inputs and scored summary.

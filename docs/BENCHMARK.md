# Repeatable clip benchmark

The evaluator reads the pipeline's `tracks.csv`, `run.json`, and the saved tracking checkpoints
named in `run.json`. It uses the checkpoints' image-to-pitch homographies for landmark error
and matches player feet using only image pixels. It can run on CPU without a detector or model
weights once the artifacts exist.

## Baseline revision and run log

The reference pipeline is commit `fc5445dcb67ff19ce0d9550360e218e81b2b8b32`
(`Pin clip analyzer and evaluator for benchmark baseline`). All 45 tests passed before
the snapshot on Windows with Python 3.14.7. The tested environment used Ultralytics 8.4.225,
PyTorch 2.15.0, torchvision 0.29.2, OpenCV 5.1.0.95, NumPy 2.5.5, SciPy 1.18.1,
scikit-learn 1.9.1, pandas 3.1.2, and lap 0.5.14.

The real-footage baseline is complete with **4 of 4 verified runs**. The run records contain
configs, labels, exact commands, and reports for the three short broadcast clips
([SNGS-021](../benchmarks/SNGS-021/README.md), [SNGS-045](../benchmarks/SNGS-045/README.md),
and [SNGS-090](../benchmarks/SNGS-090/README.md)) and the two-minute fixed-camera clip
([ISSIA-CNR Sequence 1, camera 3](../benchmarks/ISSIA-CNR-S1-C3/README.md)).

For each real run, keep the approved source footage outside Git. Record its location and
SHA-256, and save the clip ID, source-frame start and count, stride, calibration config,
converted annotation JSON, exact analyzer and evaluator commands, and benchmark report.
Keep `run.json` with the run outputs so the saved homographies and detector weights can be
identified. Use the pinned pipeline revision to reproduce the reference runs and the same
measurement procedure to evaluate pipeline changes.

### Verification and comparison

The three short runs cover 400 frames each at 25 FPS. The fixed camera covers all 2,999
sequentially decoded frames at 25 FPS. The four reports were reproduced from their saved
checkpoints and exports, and the minimap frame counts and frame rates were verified.

The [four-clip comparison](../benchmarks/ISSIA-CNR-S1-C3/README.md#results) includes metric
denominators. The ISSIA-CNR clip adds a longer fixed-camera test with a narrower view and
a different annotation protocol. The benchmark reuses the same detector, tracker, and
25 px matching threshold across runs.

### Task 13 camera-quality comparison

SNGS-045 was rerun in a separate output directory using the same source, frame schedule,
calibration, kit assignments, YOLO weights, detector settings, ByteTrack YAML, and 25 px
matching threshold. The analyzer replayed a copy of the reference detection cache.

| Metric | SNGS-045 at `fc5445d` | Task 13 |
|---|---:|---:|
| Usable-frame coverage | 400/400 (100%) | 400/400 (100%) |
| Held-out landmarks projected | 26/26 | 26/26 |
| Median pitch error | 2.65 m | 3.04 m |
| 95th-percentile pitch error | 7.87 m | 7.98 m |

The new run recorded one calibrated frame and 399 accepted motion estimates. The error
increase is measured on the same landmark sample. This clip exercised the acceptance
path. The CPU camera fixture exercised featureless and discontinuous frames and recovery.
See the [Task 13 report](../benchmarks/SNGS-045/task-13-report.json) and the
[camera acceptance criteria](../README.md#camera-motion-quality).

Run the comparison from the repository root with the local source and model files from
the [SNGS-045 record](../benchmarks/SNGS-045/README.md).

```powershell
$root = 'C:\Users\Ritikesh\Documents\ChatGPT\football project'
$output = Join-Path $root 'benchmark-runs\SNGS-045-task-13'
$env:YOLO_CONFIG_DIR = Join-Path $root 'benchmark-runtime\ultralytics-config'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
& '.venv\Scripts\python.exe' -B -u analyze.py benchmarks/SNGS-045/config.json $output
& '.venv\Scripts\python.exe' -B benchmark.py $output benchmarks/SNGS-045/annotations.json --max-match-px 25 --out (Join-Path $output 'report.json')
```

Copy the reference `.work/detections` directory into the new output's `.work` directory
to reuse detections. The analyzer checks cache identity and completeness before replay.

### Task 14 manual-keyframe comparison

SNGS-045 retained its initial anchor at frame 0 and added anchors at frames 100, 200, and
290. Seven landmark observations matched physical points used by those anchors and were
removed from the evaluation across the clip. Both runs were scored on the remaining
19 landmarks across seven frames, with the same player annotations and 25 px match gate.

| Metric | Task 13 rescored | Task 14 |
|---|---:|---:|
| Usable-frame coverage | 400/400 (100%) | 400/400 (100%) |
| Held-out landmarks projected | 19/19 | 19/19 |
| Median pitch error | 1.95 m | 0.53 m |
| 95th-percentile pitch error | 7.45 m | 12.25 m |

Re-anchoring lowered the median and raised the p95. The largest errors after re-anchoring
were on right goal-line landmarks at frames 350 and 399, after the view panned back right.
The [Task 14 run record](../benchmarks/SNGS-045/task-14/README.md) includes the shared
annotations, separate reports, and exact rerun commands.

### Task 15 team and role evaluation

The [SNGS-090 Task 15 record](../benchmarks/SNGS-090/task-15/README.md) includes the
reviewed cluster assignments, held-out roles, and separate report. Team accuracy was
101/110 (91.8%) with 2/110 (1.8%) unknown. Role accuracy was 117/119 (98.3%) with
2/119 (1.7%) unknown. Referees without a team annotation contribute to role evaluation.

### Task 16 track stitching evaluation

The [SNGS-090 Task 16 record](../benchmarks/SNGS-090/task-16/README.md) reuses the
Task 15 config, detections, nine held-out frames, and 25 px matching threshold. ID switches
fell from 21 to 20 over the same 95 matched-identity comparisons. Match coverage stayed
at 119/125 (95.2%). Source footage supports both accepted links. Image-edge checks
also ruled out two preliminary links, one visually supported and one unconfirmed.

### Task 17 automatic re-anchoring

The [SNGS-045 Task 17 run](../benchmarks/SNGS-045/task-17/README.md) uses the same
19 held-out landmarks as the Task 14 comparison. All three runs mapped 400/400 frames
and projected 19/19 landmarks. Automatic registration accepted frames 25 and 50.
Its median and p95 errors were 2.02 m and 7.28 m. The corresponding results were
1.95 m and 7.45 m for a single anchor, and 0.53 m and 12.25 m for manual keyframes.
The registration seed lost its trusted link during the late rightward pan.
The standard flow preserved mapping through that interval.

On [SNGS-090](../benchmarks/SNGS-090/task-17/README.md), all 15 attempts lacked
identifying markings. Standard mapping preserved 400/400 usable frames, 42/42 landmark
projections, and the Task 16 median and p95 of 1.80 m and 6.23 m.

### Task 20 ball detection baseline

YOLO11s matched 8 of 18 visible balls and returned 11 false positives across 30 scored
frames. Seven uncertain frames were excluded. With a 10 px tolerance, pooled precision
was 42.1%, recall was 44.4%, and median centre error was 4.12 px across the eight
matches. [Ball benchmark protocol](BALL_BENCHMARK.md) · [Task 20 run record](../benchmarks/ball/task-20/README.md)

### Task 21 continuous ball tracking

On the same 30 scored frames, temporal association reduced false positives
from 11 to 2. Precision improved from 42.1% to 80.0%, recall stayed at 8/18
(44.4%), and median matched centre error rose from 4.12 to 4.26 px.
[Task 21 run record](../benchmarks/ball/task-21/README.md)

### Task 22 possession with explicit unknown time

On a reviewed SNGS-045 dribble, all 23 claims matched the reference team and
player. The estimator identified the team on 23/25 controlled frames and returned
unknown on 39/62 reviewed samples. It credited 0.88 s of the 16 s analysis window.
[Task 22 run record](../benchmarks/possession/task-22/README.md)

## Prepare the baseline

Use three short continuous tactical-camera clips from distinct matches and a fourth clip of
roughly two minutes. Include different kits, panning or zooming, and partial pitch views.
Keep source footage outside Git and retain references to the exact file and clip config.
Use the same annotation and matching rules when comparing pipeline changes.

For each clip, create its JSON config as described in [Prepare a clip config](../README.md#prepare-a-clip-config).
Run the analyzer once and keep the saved checkpoints under `.work/tracking` along with the exports.
Select frames across the clip's source-frame schedule, including early and late frames, camera
motion, and partial views. Label from the original video before looking at the tracks or
minimap. Use consistent pixel resolution and use the same image-space matching threshold for
comparable clips. Record any threshold changes in the resulting reports.

## Annotation JSON version 1

Use one file per clip. Copy the source SHA-256 from `run.json` and replace the example points
below with independently measured values. Frame keys are zero-based original source frame
indices from the configured sampling schedule.

```json
{
  "schema_version": 1,
  "clip_id": "short-match-a",
  "source_video_sha256": "<copy run.json source_video.sha256>",
  "frames": {
    "0": {
      "landmarks": [
        {"image_xy": [860, 517], "pitch_xy_m": [52.5, 34.0]}
      ],
      "players": [
        {"player_id": "player-07", "team": "North FC", "image_xy": [630, 420]}
      ]
    }
  }
}
```

- Landmark `image_xy` is in original image pixels from the top-left. Use known pitch
  intersections or markings with `pitch_xy_m` in metres from the same pitch origin as the config.
  Hold out every physical pitch point used by any calibration anchor across the full clip.
  The evaluator rejects an annotation whose field position matches one of those points within
  0.000001 m. When comparing runs with different anchors, apply the union of their anchor
  points to the holdout and score both runs with the same filtered annotation file.
- Player `image_xy` is the visible ground contact point in original image pixels. Reuse each
  `player_id` for the same person across selected frames, including after an occlusion. Use exact
  configured team names. Add `role` where supported by the source. An observation needs at
  least one of `team` or `role`. Omit a field or use JSON `null` when ground truth for that
  field is unavailable. Record which players you selected and omit unlabelled observations.
- Omit `players` on frames without player review. An empty `players` list marks a reviewed frame
  with zero labelled players. Omit `landmarks` when no independent pitch point can be measured.
  Provide at least one held-out landmark and one player observation for each clip.

## Metrics and denominators

| Report field | Calculation |
|---|---|
| `mapping.coverage` | Scheduled frames with a finite, nonsingular saved homography and usable frame quality divided by all scheduled frames. Rejected, excluded, and missing frames remain in the denominator. Version 1 reports use transform availability alone. |
| `mapping.quality_counts` | Version 2 reports count each frame-level status across the processed frames, including frames with zero tracks. |
| `pitch.projection_coverage` | Successfully projected held-out landmark labels divided by all held-out landmark labels. |
| `pitch.median_error_m`, `pitch.p95_error_m` | Euclidean distance in pitch metres between each successfully projected image landmark and its labelled field position. The 95th percentile uses linear interpolation. The denominator is the reported `projected` count. |
| `tracking.match_coverage` | One-to-one matches divided by labelled player observations. The assignment first maximizes matches within the pixel threshold and then minimizes image-foot distance. It uses neither team nor identity nor pitch coordinates. |
| `tracking.id_switches` | Changes in exported track ID between consecutive *matched* observations of the same labelled player. Misses keep the previous match for the next comparison. `identity_comparisons` counts all such comparisons and only the selected observations are evaluated. |
| `team.accuracy`, `role.accuracy` | Correct predictions divided by image-matched observations with ground truth for that field, including image matches on unmapped frames. |
| `team.unknown_rate`, `role.unknown_rate` | Predictions labelled `unknown` divided by the same field-specific matched count. Unknown predictions are also counted as incorrect. Unmatched observations are counted in tracking coverage. Role and unknown metrics are available in version 3 reports. |

The report includes annotated frame, landmark, player, candidate track, matched and unmatched
counts. Unassigned tracks can include unlabelled players and should not be counted as false
positives when only a subset was annotated. Fractions and errors are JSON `null` when their
denominator is zero.

## Rerun

From the repository root in PowerShell, run the two commands for each of the four clips.

```powershell
& '.venv\Scripts\python.exe' analyze.py configs/short-match-a.json runs/short-match-a
& '.venv\Scripts\python.exe' benchmark.py runs/short-match-a annotations/short-match-a.json --max-match-px 25 --out benchmarks/short-match-a.json
```

Repeat with unique clip IDs and output paths. Keep the reports together for comparison.
Use `--run-dir` to point to the associated checkpoints if a saved run has been moved. Use
checkpoints from your own analyzer runs. The evaluator checks source identity, the tracks CSV
checksum, and frame timing before scoring.

Rerun the evaluator's synthetic regression with `python -m unittest -v tests.test_benchmark`.

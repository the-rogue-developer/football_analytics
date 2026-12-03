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
identified. Use the pinned pipeline revision and the same measurement procedure for the
remaining clips.

### Verification and comparison

The three short runs cover 400 frames each at 25 FPS. The fixed camera covers all 2,999
sequentially decoded frames at 25 FPS. The four reports were reproduced from their saved
checkpoints and exports, and the minimap frame counts and frame rates were verified.

The [four-clip comparison](../benchmarks/ISSIA-CNR-S1-C3/README.md#results) includes metric
denominators. The ISSIA-CNR clip adds a longer fixed-camera test with a narrower view and
a different annotation protocol. The benchmark reuses the same detector, tracker, and
25 px matching threshold across runs.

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
  Hold out physical pitch points from calibration across the clip. The evaluator rejects any
  annotation whose field position matches a calibration point within 0.000001 m.
- Player `image_xy` is the visible ground contact point in original image pixels. Reuse each
  `player_id` for the same person across selected frames, including after an occlusion. Use exact
  configured team names. Record which players you selected and omit unlabelled observations.
- Omit `players` on frames without player review. An empty `players` list marks a reviewed frame
  with zero labelled players. Omit `landmarks` when no independent pitch point can be measured.
  Provide at least one held-out landmark and one player observation for each clip.

## Metrics and denominators

| Report field | Calculation |
|---|---|
| `mapping.coverage` | Scheduled frames with a finite, nonsingular saved homography divided by all scheduled frames. Missing or unprocessed frames remain in the denominator. This measures transform availability. |
| `pitch.projection_coverage` | Successfully projected held-out landmark labels divided by all held-out landmark labels. |
| `pitch.median_error_m`, `pitch.p95_error_m` | Euclidean distance in pitch metres between each successfully projected image landmark and its labelled field position. The 95th percentile uses linear interpolation. The denominator is the reported `projected` count. |
| `tracking.match_coverage` | One-to-one matches divided by labelled player observations. The assignment first maximizes matches within the pixel threshold and then minimizes image-foot distance. It uses neither team nor identity nor pitch coordinates. |
| `tracking.id_switches` | Changes in exported track ID between consecutive *matched* observations of the same labelled player. Misses keep the previous match for the next comparison. `identity_comparisons` counts all such comparisons and only the selected observations are evaluated. |
| `team.accuracy` | Exact team-label matches divided by matched player observations, including image matches on unmapped frames. |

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

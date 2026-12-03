# Pass evidence diagnostic

This follow-up to Task 23 traces both missed SNGS-090 passes and one independently
reviewed SNGS-021 pass. Both controls use the existing YOLO11s weights
(`85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`), 1280 px
inference, 0.20 confidence and 0.70 IoU for ball class 32. The diagnostic was
run against analyzer commit `a56c53a42eca89a8a7df68a2c571e7d4eb6a5511`.

## Review and comparison

The original Task 23 events and baseline heights stay frozen. The new SNGS-021
review covers source frames 175–299 at 25 FPS. White No. 8, SoccerNet track 2,
controls the ball then passes along the ground at frame 204. White track 20
receives near frame 243 and follows the ball. This label was set from source
footage before inspecting predictions. The opening kickoff and late kick
outside the pass review have explicitly unscored release ranges. Source-frame
keys are original SoccerNet image numbers minus one. Player references are the
bottom centres of the source boxes. [Task 23 labels](../task-23/SNGS-090-labels.json) · [SNGS-021 labels](SNGS-021-labels.json)

For both sequences, the ball centres and height were reviewed on consecutive
source images around each pass, without detector or tracker overlays. SoccerNet
ball centres were checked and adjusted where they visibly lagged the ball.
Occlusions and uncertain views are explicit and are excluded from the visible
denominator. Only visible frames with positive height evidence supply a
grounded or airborne label. [SNGS-090 ball review](SNGS-090-ball-review.json) · [SNGS-021 ball review](SNGS-021-ball-review.json)

The diagnostic verifies that the raw cache and original height inputs reproduce
the saved `ball.csv` exactly. The manual run overlays reviewed heights on the
baseline inputs, preserving the detections, observed and interpolated image
positions, confidence, player tracks and homographies. The existing exporter
applies the height only to observed ball positions within 10 px, then reruns
possession and pass scoring. This is a diagnostic intervention at the height
stage. It does not measure deployable ground classification.

For the trace, a raw hit is **any** cached box centre within 10 original image
pixels of a visible reference. An association hit is an observed ball export
within that same radius. Interpolated positions cannot count. The first image
break is the first independently visible miss or verified occlusion within the
labelled release-to-reception span. Endpoint windows are ±0.24 s and use the
25 px reference player matching gate. The endpoint ladder checks whether any
reviewed visible, raw-matched, observed, grounded and mapped, or correctly
confirmed-control frame survives. A pass still needs continuous image evidence
between its confirmed endpoints. The CSVs include ±0.48 s of context around
each pass. Rows in context without reviewed evidence are marked `unreviewed`.

## Results

| Labelled pass | First image evidence lost | Visible in labelled span | Raw hits | Association hits | Trusted ground hits, baseline → manual |
| --- | --- | ---: | ---: | ---: | ---: |
| SNGS-090 122 → 146 | Association at 123. A 0.63-confidence box was 2.67 px away, while the tracker returned `uncertain`. | 25 | 24 | 17 | 0 → 0 |
| SNGS-090 363 → 385 | Detection at 363. No cached box at the touch. The tracker supplied an interpolation. | 15 | 13 | 13 | 0 → 1 |
| SNGS-021 204 → 243 | Detection at 205. The ball is visible leaving the foot and there is no cached box. Frame 204 is uncertain. | 39 | 36 | 35 | 0 → 35 |

- **SNGS-090 122 → 146.** The release was an airborne volley with no grounded
  opportunity in its endpoint window. Near reception, detection missed six
  consecutive visible frames (146–151). The correctly placed box at 152 was
  `uncertain` after association. Neither endpoint confirmed possession, and
  there was no pass candidate in either run.
- **SNGS-090 363 → 385.** The manual input supplied one usable ground observation
  at 364. Possession was awaiting the 0.12 s confirmation and never confirmed
  the passer in the endpoint window. The ball was occluded on 378–384. After it
  reappeared, there were **0 hits on 6 visible reception-window frames**. Neither
  endpoint confirmed possession. There was no corresponding pass candidate.
- **SNGS-021 204 → 243.** With no reviewed height input, the baseline failed the
  ground-contact gate at both ends. Manual heights confirmed the expected
  receiver (track 56) on frames 241, 242, and 247–249. Near release, the last
  confirmed control was frame 192, twelve frames before the label. The ball had
  five missing-detection frames at 200–205 where it was visibly reviewed, plus
  one uncertain frame at 204. With the original scoring and evidence rules,
  candidate **192 → 241** stayed unresolved with `ball_observation_gap`
  (**39/50** observed samples). The release also fell outside the ±6-frame gate.

| Scheduled window | Ball-image frames, both runs | Grounded pitch frames, baseline → manual | Confirmed possession frames, baseline → manual | Accepted reference passes, baseline → manual |
| --- | ---: | ---: | ---: | ---: |
| SNGS-090 | 178/310 | 12 → 13 | 1 → 1 | 0/2 → 0/2 |
| SNGS-021 | 105/125 | 0 → 56 | 0 → 7 | 0/1 → 0/1 |

Manual help recovered intermediate evidence and no accepted events. Both runs
had zero false positives, so precision is undefined and recall is 0/3. All
three labels matched both reference player identities in image space.
[SNGS-090 timeline](SNGS-090-timeline.csv) · [SNGS-090 counts and decisions](SNGS-090-report.json) · [SNGS-021 timeline](SNGS-021-timeline.csv) · [SNGS-021 counts and decisions](SNGS-021-report.json)

**Recommended next change.** Try one ball-only retry on a cropped region around
the predicted ball when the normal detector misses a previously established
track. Keep the 0.20 confidence and motion-consistency checks. The visible
contact misses at SNGS-090 146–151 and SNGS-021 200–205 are concrete targets for
the retry. Measure added 10 px hits and false associations on the same labelled
frames before adopting it. Recovery from a real occlusion remains outside this
change.

## Rerun

Run from the repository root. Rebuild the SNGS-090 saved analyzer run if needed
using the original Task 23 config. The SNGS-021 window uses the same tracker
YAML and a separate saved analyzer run. Its frame-175 calibration uses the far
touchline at halfway and four points from the fitted centre circle, using the
labelled halfway line to recover the circle axes in perspective. The fitted
circle's median and p95 radial residuals on its 55 source points were 0.03 m and
0.06 m. Those are calibration fit residuals. Kit labels use a local contact
sheet and 25 px matches on seven frames outside the reviewed pass interval.
[SNGS-021 config](SNGS-021-config.json) · [Kit evidence](SNGS-021-kit-evidence.json)

```powershell
$root = Join-Path $env:USERPROFILE 'Documents/ChatGPT/football project'
$runs = Join-Path $root 'benchmark-runs'
$target = Join-Path $runs 'pass-diagnostic'
$task23 = 'benchmarks/passes/task-23'
$record = 'benchmarks/passes/diagnostic'
$python = '.venv/Scripts/python.exe'
$env:YOLO_CONFIG_DIR = Join-Path $root 'benchmark-runtime/ultralytics-config'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
& $python analyze.py "$task23/SNGS-090-config.json" "$runs/SNGS-090-task-23"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python analyze.py "$record/SNGS-021-config.json" "$runs/SNGS-021-pass-diagnostic"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
foreach ($suffix in '', '-recheck') {
    & $python "$record/trace_passes.py" "$runs/SNGS-090-task-23" "$task23/SNGS-090-labels.json" "$record/SNGS-090-ball-review.json" "$target/SNGS-090$suffix" --baseline-heights "$task23/ground-review.json"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $python "$record/trace_passes.py" "$runs/SNGS-021-pass-diagnostic" "$record/SNGS-021-labels.json" "$record/SNGS-021-ball-review.json" "$target/SNGS-021$suffix"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
foreach ($clip in 'SNGS-090', 'SNGS-021') {
    foreach ($file in 'report.json', 'timeline.csv') {
        if ((Get-FileHash "$target/$clip/$file").Hash -ne (Get-FileHash "$target/$clip-recheck/$file").Hash) {
            throw "$clip $file differs on repeat"
        }
    }
}
```

Both timelines and reports reproduced byte for byte on repeat. The regenerated
SNGS-090 baseline coverage and score match the Task 23 record. The footage,
model, raw caches, and generated videos stay local.

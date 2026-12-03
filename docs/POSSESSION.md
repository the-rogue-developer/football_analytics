# Possession from a saved run

```bash
python possession.py exports/match reports/possession
```

The command reads `run.json`, `tracks.csv`, and `ball.csv` from the analyzer run.
It checks the exported CSV hashes and source timings. The original video,
checkpoints, and model weights are unnecessary. An empty ball CSV produces
unknown control throughout the window. A run with ball tracking disabled also
produces unknown control.

## Evidence and confirmation

The ball must be an accepted, observed detection with confidence at least **0.20**,
reviewed ground-contact evidence, finite in-bounds pitch coordinates, and
`calibrated` or `accepted` frame mapping. Player pitch positions require those same
mapping statuses and finite in-bounds coordinates. Eligible tracks include
players, goalkeepers, and tracks with an unspecified role. Referees and tracks
labelled `other` are excluded. An eligible track with unknown team can dispute
a candidate, and control requires a configured team.

The closest eligible player must be within **1.75 m** of the ball and at least
**0.50 m** closer than the next eligible player. The same track and team must
qualify at consecutive scheduled samples spanning at least **0.12 s** to
establish or change control. Gaps greater than **0.20 s**, calibration resets,
missing or untrusted observations, and competing players reset confirmation.
Until the threshold is met, the result remains unknown. Confirmation starts
at the current sample and does not backfill earlier samples.

## CSV and time coverage

`possession.csv` has one row per scheduled source frame. `source_frame` and
`timestamp_s` use the original video clock. `track_id` is blank when control
is unknown, and `team` and `control_status` then read `unknown`. The `reason`
field distinguishes missing data, disputed candidates, and pending confirmation.
`nearest_distance_m` is blank when credible ball and player positions are unavailable.

The interval fields describe elapsed time from `timestamp_s` to `interval_end_s`.
An interval belongs to a team only when both endpoints confirm the same
track and team, in the same trusted calibration segment and no more than
0.20 s apart. Transitions, gaps, and the final tail to the configured clip end
count as unknown. A confirmed sample can have an unknown following interval.

`possession.json` reports each team's seconds and fraction of the full scheduled
window. The denominator is the half-open clip window from `start / source_fps`
to `(start + n_frames) / source_fps`. Usable time coverage is total credited
team time divided by that duration. Unknown time uses the same denominator.
Rejected and unprocessed frames stay in the window.

## Independent review

Pass `--labels control-labels.json` to score reviewed frames. In the version 1
JSON, supply `clip_id`, `source_video_sha256`, and a `frames` object keyed by
original sampled frame. Each frame is `controlled`, `no_control`, or `uncertain`.
A controlled reference also provides `team` and `controller_foot_px` as an
original pixel pair. The nearest eligible exported track foot within **25 px**
is the reference track for identity scoring on that frame.

| Review metric | Denominator |
|---|---|
| Unknown fraction | All reviewed frames, including uncertain references. |
| Team and track accuracy on claims | Reviewed controlled frames where the estimator made a claim. A claimed track without an image-space reference match receives no credit. |
| Team accuracy on all controlled frames | All reviewed controlled frames, with unknown outputs receiving no credit. |
| False claims on no-control frames | Reported as a count alongside the number of reviewed no-control frames. |

Uncertain references are excluded from accuracy. A zero denominator produces
JSON `null`. The review keeps unknown outputs separate from confirmed no-control
labels. [SNGS-045 benchmark and exact commands](../benchmarks/possession/task-22/README.md)

# Pass candidates and directed network

From the repository root, generate the possession export and then the pass report.

```bash
python possession.py exports/match reports/possession
python pass_network.py exports/match reports/possession reports/passes
```

`pass_network.export_pass_network(run_dir, possession_dir, output_dir, *, labels_path=None)`
is the Python entry point. It uses `run.json`, `tracks.csv`, and optional `ball.csv`
from the analyzer, plus `possession.csv` and `possession.json` from the same run.
It checks that the manifest and possession timeline agree and verifies confirmed
control against the saved observations and the possession policy. It requires no
video decoding or model inference. A saved run with ball tracking disabled yields
two empty tables and zero evidence coverage.

## Event evidence

- Release is the last confirmed observation of the passer before control changes
  or becomes unknown. Reception is the first confirmed observation of the next
  player. Both observations require the grounded, in-bounds ball and the uniquely
  nearest mapped player under the possession policy. The reported times are
  evidence bounds on the source clock. A touch can precede the receiver's first
  confirmation by the possession dwell period. [Possession rules](POSSESSION.md)
- The estimated travel interval must span 0.12–2.0 seconds and contain at least
  one intermediate sample. Each scheduled sample must contain an observed,
  in-bounds ball image location at confidence ≥0.20 and a trusted mapping. Adjacent
  samples may be at most 0.20 s apart. Interpolated, missing or uncertain ball
  observations and an intervening calibration reset leave the candidate unresolved.
  Airborne or height-unknown image observations can support travel between grounded endpoints.
- The image travel bound on each step is the source image diagonal times
  `1.10 × elapsed_seconds + 0.006`. The ball's grounded endpoints must be at least
  2.0 m apart with mean endpoint-to-endpoint speed at most 40 m/s. At reception,
  the passer must still have a trusted pitch position at least 2.25 m from the ball.
- A return to the same track is rejected. A transition with sufficient image
  evidence to an opponent is rejected as opposing-team control. A different
  confirmed teammate and all travel and separation evidence are required to accept
  a pass. Consecutive confirmations of the same receiver count as one event.

### Optional single travel gap

Add `--allow-single-travel-gap` to the command or set
`allow_single_travel_gap=True` in the Python call. This permits exactly one
interior scheduled sample explicitly marked `missing` in `ball.csv`. The adjacent
observations must meet the same image and mapping requirements and span at most
0.08 s. The existing motion check tests the direct displacement across that
interval. Both players need confirmed possession, and the remaining pass
checks still apply. The rule cannot excuse an interpolated or uncertain sample,
a missing endpoint, or more than one missing sample.

The enabled export adds `travel_gap_frame` and `travel_gap_span_s` to `passes.csv`
when a candidate passes the gap and image-motion checks. `passes.json` records
the gap limit and `accepted_with_single_travel_gap`. The missing sample stays
missing in `ball.csv`, and `observed_ball_frames` counts genuine observations.
[Rule evaluation and false-pass review](../benchmarks/passes/single-travel-gap/README.md)

## Output files

| File | Contents |
| --- | --- |
| `passes.csv` | One row per candidate with `release_frame` and `reception_frame` as zero-based source frames, paired `*_timestamp_s`, final `passer_track_id` and `receiver_track_id`, `team`, `receiver_team`, `status`, and `reason`. |
| `pass_network.csv` | `team`, `passer_track_id`, `receiver_track_id`, `pass_count`. Counts are directed and include accepted candidates only. |
| `passes.json` | Schema and source identity, hashes of input CSVs, frame sampling, thresholds, coverage, candidate counts and reasons, and optional scored review. |

`passes.csv` uses `accepted`, `rejected`, and `unresolved` statuses. Confidence
evidence includes span in seconds (`duration_s`), `sampled_frames`,
`observed_ball_frames`, minimum detector confidence from 0 to 1,
`max_image_speed_px_s`, `ground_displacement_m`, `passer_separation_m`, and the
ball-to-player distances `release_distance_m` and `reception_distance_m`. Blanks
mean evidence or a confirmed endpoint was unavailable or the candidate was
decided before that check. Detector confidence is the underlying model score.

## Review protocol and denominators

`--labels` adds scoring. Schema 1 labels name `clip_id`, `source_video_sha256`,
the full `window` (`start`, `stop_exclusive`, `stride`), and
`event_match_tolerance_s` (0.24). Each event supplies `type` (`pass` or `turnover`),
release and reception source frames, `team`, `receiver_team`, `passer_foot_px`, and
`receiver_foot_px`. Feet use original-image bottom centres. Review the footage
before running the scorer. Optional `uncertain_release_ranges` contain half-open
source-frame ranges where ambiguous play could conceal a pass.

A prediction matches at most one reference pass. Both endpoints must be within
±0.24 s independently and agree on team and both exported player identities.
Each reference identity is resolved at its exact labelled frame using the
uniquely closest saved player foot within 25 px. Assignment maximizes event matches
then minimizes combined timing error. Reference passes with unmatched feet remain
in the recall denominator. The report counts both-player matches separately.
Turnovers are reviewed negative events. Unmatched accepted predictions whose
release is in a declared uncertain range are reported separately and excluded
from scoring. Precision is true positives over scored accepted predictions.
Recall is true positives over reviewed passes. An empty denominator is JSON `null`.

Frame coverage divides by **all scheduled sampled frames**. Credible ball-image
coverage counts observed, in-bounds ball positions at confidence ≥0.20. A second
count also requires trusted mapping. Ground-ball coverage additionally requires a
grounded position in pitch bounds. Possession frame coverage counts timestamp-confirmed control.
Possession time coverage credits intervals with the same confirmed track at both
ends using the Task 22 policy, divided by the full scheduled window in seconds.
Uncertain review intervals remain in all coverage denominators.

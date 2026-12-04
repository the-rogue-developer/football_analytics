# Optional ball tracking

Set `"ball_tracking": true` in the clip JSON and launch the shared analyzer.

```bash
python analyze.py configs/match.json exports/match
```

An object enables the same stage and can set the inference `device`, such as
`"cpu"`, or a path to `height_annotations` relative to the clip config.
Omitting the field or setting it to `false` uses the player-only workflow and
its existing export schema. The player and ball stages share the original
frame schedule and YOLO weights, confidence threshold, and inference size.
Ball tracking needs weights with COCO class 32, `sports ball`.

Raw ball boxes and confidences are saved with each source frame and timestamp
in resumable chunks under `.work/ball-detections`. The person cache under
`.work/detections` can be reused. The manifest records the ball CSV hash and
row count, ball cache key, detector settings, weights hash, and association policy.

## Association

The tracker uses up to the eight highest-confidence ball candidates per frame.
It establishes a track from three consecutive sampled frames with consistent
motion. Continuation uses constant-velocity prediction from the last two accepted
observations, a speed gate, and a residual gate. Distances are scaled by the
source image diagonal. Candidate speed can be at most 1.10 diagonals per second
with 0.006 diagonals of positional slack. Prediction error can be at most
0.006 diagonals plus 0.16 diagonals per elapsed second. A new stationary track
requires confidence of at least 0.60 in all three supporting frames. A moving
start requires displacement of at least 0.003 diagonals across the three frames.
Candidate cost is the residual divided by its allowed radius plus 0.20 times
one minus confidence. When candidate costs differ by less than 0.10, the
association remains uncertain.

The maximum time between linked observations is **0.20 seconds**, inclusive.
The limit uses the original video timestamps, including when stride skips source
frames. A short gap is filled linearly only when accepted observations bracket it
and every intervening sampled frame had zero detections. No position is carried
forward unconditionally. After the limit, a fresh track needs its own three-frame
confirmation.

## Cropped detection retry

Set `"ball_tracking": {"crop_retry": true}` to enable a single extra ball-only
detection when an established track has no accepted full-frame observation.
The retry uses the predicted image position and the existing 0.20 s gap limit.
The crop half-side is 4.5% of the source diagonal rounded up, bounded between
32 and 192 original image pixels. The crop is clipped to the frame. Retry
inference uses the same weights, confidence and IoU settings as the ball
detector, with an inference size capped at 320. Boxes are converted to original
image pixels before the same speed, residual, and ambiguity checks. A retry
cannot start a new track, and it cannot run on an excluded shot.

Opted-in `ball.csv` files add `detection_source` (`full_frame`, `crop_retry`, or
blank) and `retry_attempted` (`0` or `1`). `run.json` records the crop policy,
settings, extra detector calls and accepted retry observations under
`provenance.ball_tracking.crop_retry`. A rejected crop candidate leaves the
frame uncertain when crop detections passed the class and confidence filters.
Full-frame caches can be reused for both variants. Omitting `crop_retry` or
setting it to `false` uses the original CSV and manifest format.
[Frozen pass-label comparison](../benchmarks/passes/crop-retry/README.md)

## Ball CSV

The export contains one row per scheduled frame.

| Fields | Meaning |
|---|---|
| `source_frame`, `timestamp_s` | Zero-based original frame index and original time in seconds. |
| `image_x_px`, `image_y_px` | Detected box centre or interpolated image position, in original pixels. |
| `detection_confidence` | YOLO confidence for an accepted observation. Blank for other states. |
| `observation_status` | `observed` for an accepted detection, `interpolated` for a short bracketed gap, `missing` for a frame with zero detections and no accepted interpolation, or `uncertain` for unaccepted candidates. Missing and uncertain rows have blank positions. |
| `height_status` | `unknown` by default. Reviewed evidence can establish `grounded` or `airborne` on an accepted observation. |
| `pitch_x_m`, `pitch_y_m` | Projected bottom-centre of a grounded detection in pitch metres, when the frame mapping is trusted and the result is in bounds. Blank otherwise. |

A 2D ball box alone supplies no height evidence. To provide reviewed evidence,
set `ball_tracking.height_annotations` to a JSON file with `schema_version: 1`,
`source_video_sha256`, and a `frames` object keyed by sampled source frame.
Each entry contains `height_status` (`grounded` or `airborne`) and a reviewed
`center_px` pair in original image pixels. The review applies only when an accepted
detection is within 10 px of that centre. Projection requires frame quality
`calibrated` or `accepted`. Airborne, unknown-height, and interpolated positions
stay in image space.

The [Task 21 comparison](../benchmarks/ball/task-21/README.md) scores accepted
observations against the frozen Task 20 labels. Interpolations remain separate
from measured detections in that comparison.

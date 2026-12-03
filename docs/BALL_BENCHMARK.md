# Ball detection benchmark

The benchmark scores the highest-confidence post-NMS YOLO11s detection of the
COCO `sports ball` class on each selected source frame. It uses the centre of the
predicted bounding box in original image pixels. The Task 20 baseline fixed an
inclusive **10 px Euclidean centre tolerance** before inference. This is roughly
one ball diameter in the reviewed tactical footage and allows a small amount of
centre placement error. Keep this tolerance for comparisons on the same labels.

## Labels

Store one version 1 JSON file per clip. Include `clip_id`, the source video's
`source_video_sha256`, `image_size_px` as `[width, height]`, and `source_fps`.
Key the `frames` object by zero-based frame number in the original video.

| Status | Annotation |
|---|---|
| `visible` | A distinct match ball with a centre `center_px` as `[x, y]` in original image pixels. |
| `not_visible` | A reviewed frame where the match ball is occluded or outside the image. |
| `uncertain` | Visibility or the position of the centre could not be established from the source frame and its neighbours. |

Select frames and verify all labels before inspecting detector output. The Task 20
sample combines fixed 40-frame sampling offsets within two saved SoccerNet clips
with frames around occlusions and at the goal with bright footwear, netting, flags,
and advertising. The review inspected original frames and adjacent frames in
difficult cases. SoccerNet ball box centres were retained only where they agreed
with the footage. A label's missing ball entry prompted review rather than
automatically becoming a negative. Each Task 20 label records the review decision
and the original SoccerNet annotation ID when available.

## Scoring

| Frame and prediction | Counts |
|---|---|
| Visible ball and a predicted centre within tolerance | One true positive |
| Visible ball and an empty prediction | One miss |
| Visible ball and a prediction outside tolerance | One false positive and one miss |
| No visible ball and a prediction | One false positive |
| No visible ball and an empty prediction | One true negative |
| Uncertain | Excluded regardless of prediction |

Precision is true positives divided by true positives plus false positives.
Recall is true positives divided by all visible-ball frames. Median centre error
uses only the matched detections. A zero denominator or an empty set of matched
errors yields JSON `null`. Overall metrics pool counts and matched errors across
clips. The sample includes targeted scenarios and is intended as a repeatable
comparison set.

Run `python ball_benchmark.py --help` for the CLI. The [Task 20 run record](../benchmarks/ball/task-20/README.md)
contains the frozen labels, detector settings, exact command, and per-frame results.

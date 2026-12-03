# SNGS-090 automatic pitch re-anchoring

The [automatic config](config.json) keeps the [Task 15 inputs](../task-15/config.json),
including the initial calibration and kit assignments. It adds the same 25-sample
automatic interval as SNGS-045. The run reuses saved detections for source frames
300–699 at 25 FPS. The evaluator uses the [Task 15 held-out labels](../task-15/annotations.json)
and 25 px matching gate.

All 15 attempts were rejected for ambiguous markings. The early view shows only
part of the centre pattern, then the camera follows play into one end of the pitch.
The [attempt log](anchor-attempts.json) records which parts of the template each
frame supported. The standard mapping preserved every homography from Task 16.

| Metric | Task 16 single anchor | Task 17 automatic |
|---|---:|---:|
| Usable mapping frames | 400/400 | 400/400 |
| Held-out landmarks projected | 42/42 | 42/42 |
| Median pitch error | 1.798 m | 1.798 m |
| 95th-percentile pitch error | 6.232 m | 6.232 m |
| Additional anchors | None | None |

The [report](report.json) matched the [Task 16 report](../task-16/report.json) byte for
byte. It also reproduced from the saved Task 17 exports. The minimap decoded to
400 frames at 25 FPS.

Use the [Task 17 rerun commands](../../SNGS-045/task-17/README.md#rerun) with
`$seq = 'SNGS-090'` and `$labelTask = 15`. Those settings reuse the Task 15 cache
and labels. Keep the footage, detection cache, and rendered outputs outside Git.

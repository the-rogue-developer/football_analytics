# SNGS-090 tactical report

This example uses the [Task 17 analyzer run](../task-17/README.md), covering source
frames 300–699 at 25 FPS. The [report image](tactical_report.png) shows the heatmaps,
average positions, observed extents, and outfield counts. The
[coverage summary](coverage.json), [frame-by-frame shape](team_shape.csv), and
[average track positions](average_positions.csv) contain the values behind the plots.

The mapping was usable on 400/400 frames and for 15.96/15.96 seconds between the
first and last samples. Every frame with a measurable team extent was partial.

| Team | Outfield slot coverage | Partial shape frames | Time used for shape | Mean observed width | Mean observed depth |
|---|---:|---:|---:|---:|---:|
| left | 68.48 / 159.60 player-seconds (42.9%) | 393/400 | 14.40 s | 22.66 m | 20.68 m |
| right | 100.64 / 159.60 player-seconds (63.1%) | 392/400 | 13.84 s | 26.00 m | 15.71 m |

Seven left-team samples and eight right-team samples had fewer than two mapped
outfield tracks. Both full-team shape summaries have insufficient observations.
All four report files reproduced byte for byte from a copy containing only the
saved manifest and tracks CSV.
The [metric definitions](../../../docs/TACTICAL_REPORT.md) explain each denominator.

## Rerun

Run from the repository root using the saved Task 17 `run.json` and `tracks.csv`.

```powershell
$runs = 'C:\Users\Ritikesh\Documents\ChatGPT\football project\benchmark-runs'
& '.venv\Scripts\python.exe' -B tactical_report.py (Join-Path $runs 'SNGS-090-task-17') (Join-Path $runs 'SNGS-090-task-18-report')
```

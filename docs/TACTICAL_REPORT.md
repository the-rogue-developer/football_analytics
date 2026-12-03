# Tactical reports

Run this command from the repository root after analyzing a clip.

```bash
python tactical_report.py exports/match reports/match
```

The generator reads only the saved analyzer's `run.json` and `tracks.csv`, and verifies
the tracks file against the manifest. It supports export schemas 3 and 4 with saved
pitch dimensions, team names, mapping quality, and track roles. The callable entry
point is `tactical_report.generate_report(run_dir, output_dir, expected_outfield=10)`.
Use `--expected-outfield N` to set a different expected count for both teams.

## Observations and time

The report selects tracks assigned to either configured team with role `player`.
Visible counts include these tracked outfield detections in image space even when
mapping fails. Mapped counts require `calibrated` or `accepted` frame quality and finite
pitch coordinates within the configured pitch, including the boundaries. Goalkeepers,
referees, and unknown roles are excluded. Team-labelled unknown roles are counted
separately in the coverage file.

Observed time follows the movement-stat rules. An interval contributes the elapsed
source time between two adjacent scheduled samples with valid observations at both
ends. Scheduled stride counts as intentional sampling. A missed observation, invalid
mapping, or calibration reset breaks the interval. Movement interpolation contributes
zero observed time to these metrics. A single usable sample has zero observed duration.

## Metrics and coverage

| Metric | Definition |
|---|---|
| Scheduled time | Last scheduled timestamp minus first scheduled timestamp. With one sample this is zero. Unprocessed frames remain in the denominator. |
| Usable mapping time | Sum of adjacent scheduled intervals where both ends have trusted frame mappings in the same calibration segment. The coverage fraction divides usable mapping time by scheduled time. Frame counts are reported separately. |
| Outfield slot coverage | Across usable intervals, the numerator counts the same valid track IDs at both endpoints, capped at the expected outfield count and weighted by interval duration. The denominator is expected outfield count × scheduled time, per team. |
| Heatmap | Observed player-seconds in each 5 m pitch cell, with shorter edge cells when needed. Half of each player's observed interval is credited to each endpoint's cell. An empty cell records zero observed time. |
| Average position | Duration-weighted mean of the two endpoint positions of every observed interval for a track. It requires at least one contributing interval. |
| Observed team width and depth | Per sampled frame, width is `max(y) - min(y)` across the pitch and depth is `max(x) - min(x)` along its length, in metres. Both require at least two mapped outfield tracks. |

The shape status compares the number of mapped outfield tracks with the expected count.
An available extent with fewer tracks is `partial_team`. An equal count is `full_team`
by count, and a higher count is `excess_tracks`. A partial-team extent describes the
visible subset. Fewer than two mapped tracks yields `insufficient_observations` if the
frame mapping is trusted, and the `partial_team` column still flags a lone mapped player.

The time-weighted shape summary keeps full-team, partial-team, and excess-count
measurements separate. It averages the two endpoints' extents for each contributing
interval and weights by elapsed time. Both endpoints must contain the same mapped
track IDs, so a change in the observed players excludes the transition from the
duration-weighted summary. Each category reports the count of frames with that
shape status and the duration used for its means.

## Report files

| File | Contents |
|---|---|
| `tactical_report.png` | Team heatmaps with average track positions, observed widths and depths with separate markers by shape status, and visible, mapped, and expected counts over source time. |
| `team_shape.csv` | One row per team and scheduled frame. Includes original frame and timestamp, mapping quality, counts, partial-team flag, status, and observed extents. Counts are blank for unprocessed frames. |
| `average_positions.csv` | One row per visible outfield track. Includes visible and valid sample counts, observed seconds, average pitch coordinates, and status. |
| `coverage.json` | Input hashes, sampling, pitch dimensions, coverage numerators and denominators, shape summaries, and heatmap grids. Grid rows index pitch-width cells and columns index pitch-length cells. |

Unavailable metrics are blank in CSV and `null` in JSON. Coverage fractions with a
zero denominator are `null`. Status fields distinguish limited observations from
unavailable mapping and unprocessed samples.

See the [SNGS-090 example report](../benchmarks/SNGS-090/task-18/README.md) for a
clip with complete mapping coverage and partial team observations.

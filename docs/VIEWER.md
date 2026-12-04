# Local match viewer

Run the viewer from the repository root with the saved analyzer directory and its
matching Task 18 report directory.

```bash
python viewer.py exports/match reports/match --open
```

The viewer serves `http://127.0.0.1:8000/` by default. Omit `--open` to copy the printed
URL into a browser yourself. Use `--port` to change the local port and Ctrl+C to stop
the server.

The analyzer directory supplies `run.json` and `tracks.csv`. The report directory
supplies `coverage.json` and `tactical_report.png`. The viewer verifies that both
exports describe the same saved run. It also checks the original footage against
the saved SHA-256. If the source path moved, use `--video` with an identical copy.
Opening a run uses no model inference, checkpoints, or detection cache.

## Playback and filtering

- The video clock drives the pitch view on play, pause, and seek. The viewer translates
  the media time to original source time and shows the latest scheduled source sample
  at or before that time. Between samples it holds that sample, including any missing
  mapping. Brief gaps within the same visible track can show a faded, interpolated marker.
- Playback controls cover the configured source interval. The pitch header shows the
  original source frame of the displayed sample. The scrubber uses source seconds.
- Team and track ID filters affect the pitch and the visible and mapped track counts.
  The outfield counts by team describe the entire frame. Coverage totals and the
  saved tactical plot describe the entire clip.
- Only trusted, in-bounds pitch coordinates appear as markers. An unavailable mapping
  clears the pitch and shows the saved reason while preserving counts of any visible
  image-space tracks. Players, goalkeepers, and tracks with an unknown role or team
  can appear in the viewer. The tactical report applies its own outfield-only rules.
- A faded marker requires observations of the same track on both sides within 0.24 s
  and 3 m of each other. Interpolation stops at shot boundaries, calibration resets,
  and unavailable mappings or out-of-pitch observations. Counts and report values
  use the original observations.

The viewer plays supported MP4 and WebM streams directly. For other codecs, the first
launch prepares a silent WebM preview in the system temporary directory under
`football-viewer/`. It keeps every original video frame in the clip interval at the
recorded source FPS. Its maximum long edge is 1,280 pixels. The viewer restores the
original timestamp offset to that preview during playback. Later launches reuse the
verified preview. The source video, preview, and match outputs stay on the local machine.

## SNGS-090 example

Use the saved [SNGS-090 Task 17 run](../benchmarks/SNGS-090/task-17/README.md) and the
[Task 18 report](../benchmarks/SNGS-090/task-18/README.md). For the local benchmark
directory used by those examples, launch with these PowerShell commands.

```powershell
$runs = 'C:\Users\Ritikesh\Documents\ChatGPT\football project\benchmark-runs'
& '.venv\Scripts\python.exe' -B viewer.py (Join-Path $runs 'SNGS-090-task-17') (Join-Path $runs 'SNGS-090-task-18-report') --open
```

The clip opens on source frame 300 at 12.00 s. Source frame 600 is at 24.00 s,
and the report lists 400 usable mappings and 15.96 s of usable mapping time.

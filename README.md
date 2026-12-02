# Football Analytics: Player Tracking and Pitch Mapping

A computer-vision prototype that turns a continuous tactical-camera football clip into tracked,
team-labelled player data, maps every player onto a top-down pitch, and computes simple
analytics (distance, speed, heatmaps and average positions).

**Pipeline:** detection → tracking → team classification → camera-motion compensation →
pitch mapping (homography) → live minimap → analytics

![Demo: tracked footage next to the live top-down minimap](assets/demo.gif)

*Left: tracked players with persistent IDs (blue = Barcelona, white = Real Madrid, red = goalkeeper,
referees and staff). Right: the same players mapped onto a top-down pitch.*

## What it does

- **Detects** players with YOLO11
- **Tracks** each player with ByteTrack and gives them a persistent ID
- **Classifies teams** by shirt colour (clustering in LAB colour space, then a majority vote
  over each player's tracked frames). Goalkeepers, referees and staff fall into an "other" group
- **Compensates for camera movement** by tracking grass and line features between frames
- **Maps players to pitch coordinates (metres)** with a homography calibrated on pitch-line landmarks
- **Draws a live top-down minimap** next to the video
- **Merges broken IDs.** When a player leaves the frame and comes back with a new ID, the two are
  joined using team, timing and pitch position
- **Computes** distance covered and top speed per player, plus team heatmaps and average positions
- **Saves** player statistics to CSV and plots pitch-mapped player data
- **Estimates possession** by crediting the ball to the closest player in each frame

## Tech stack

Python · YOLO11 (Ultralytics) · ByteTrack · OpenCV · NumPy · pandas · scikit-learn · SciPy ·
Matplotlib · Google Colab

## Setup and workflows

Supply your own MP4 of a continuous, elevated tactical-camera shot with no cuts or replays.
Start with a short clip. The example footage and YOLO weights are excluded from the repository.
The default weights download on first use.

### Local CLI · Screen pixels

The local setup was smoke-tested on Windows with Python 3.14.7. From PowerShell, clone the repo
and install the dependencies in a fresh virtual environment:

```powershell
git clone https://github.com/the-rogue-developer/football_analytics.git
cd football_analytics
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, create the environment with `python3.14 -m venv .venv` and use
`.venv/bin/python` in place of `.\.venv\Scripts\python.exe` below and in the install command.

Put `clip.mp4` in the repository root or pass its path to both commands. Run from the repository
root so the tracker can find `bytetrack_football.yaml`.

```powershell
.\.venv\Scripts\python.exe track.py --video clip.mp4
.\.venv\Scripts\python.exe analytics.py --video clip.mp4 --team "Real Madrid"
```

- `track.py` writes `output.mp4` (annotated video), `positions.csv` (player foot positions), and
  `ball.csv` (ball centres) to the current directory. The CSV coordinates are screen pixels.
- `analytics.py` reads the same clip and both CSVs. With usable ball and player detections, it
  writes `possession.png` (nearest-player estimate) and `heatmap.png` (the selected team's
  screen positions over the first video frame). The CLI's shirt-colour rules are tuned to
  Real Madrid and Barcelona.

### Colab notebook · Pitch metres and minimap

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/the-rogue-developer/football_analytics/blob/main/notebooks/football_analytics.ipynb)

Open `notebooks/football_analytics.ipynb` in a Colab Python 3 runtime and select a GPU under
**Runtime → Change runtime type**. Run the first cell (`!pip install ultralytics supervision`).
The notebook uses Colab's scientific Python packages and FFmpeg for video and GIF export.

Upload your clip as `/content/testclip.mp4`, or update both `video_path` assignments and the
path check to use your file. The demo processes the first 300 frames of a 30 FPS clip.
For new footage, review the shirt-colour cluster assignments, update the manual track overrides,
and skip or update the diagnostic cell that compares specific demo track IDs.
Match the first processed frame's pitch landmarks (`img_pts`) to their pitch coordinates in
metres (`pitch_pts`), then inspect the notebook's landmark overlay before continuing.

On a fresh runtime, add a code cell before the player statistics cell and run:

```python
from scipy.ndimage import uniform_filter1d

fps = int(round(fps))
```

The statistics cell needs that import and uses FPS as an integer slice index.
The notebook writes `/content/player_stats.csv` (visible time in seconds, distance in metres,
and top speed in km/h), `/content/heatmaps.png`, `/content/avg_positions.png`, and
`/content/minimap.jpg`. It also produces `/content/tracked.mp4` (video with player IDs) and
`/content/demo.mp4` and `/content/demo.gif` (side-by-side views).

### Resumable Python module

[`pipeline.py`](pipeline.py) is the current resumable module for player tracking and pitch
mapping. Use it from Python with the dependencies above. The CLI and notebooks currently run
their own processing code.

Use `make_config()` with the source clip and a local video path. Create the first-frame homography
with `calibrate()` and supply a fitted K-means shirt-colour model and a cluster-to-team map.
To fit the colour model for a clip, call `ensure_local_clip(cfg)` before
`collect_color_samples(cfg)`. Use the sample crops to label each cluster `barca`, `madrid`, or
`other`.
Call `run(cfg, run_dir, H0, kmeans, team_map)` with a persistent run directory, such as one on
mounted Google Drive in Colab. It writes player observations and camera transforms to
`run_dir/checkpoints/ckpt_*.pkl`. Call `run()` again with the same inputs to continue from the
last saved chunk, and use `load_run(run_dir)` to read the saved data. The module provides
post-processing functions for player statistics.

## Results

Tested on a 10-second clip with 20 outfield players visible (10 per team).

| Metric (visible region, 10 s) | Range across players |
|---|---|
| Distance covered | about 12 to 31 m |
| Top speed (1-second window) | about 6 to 17 km/h |

| Possession estimate | Team heatmaps (pitch coordinates) |
|---|---|
| ![Possession](assets/ball_possession.png) | ![Heatmaps](results/heatmaps.png) |

![Average positions](results/avg_positions.png)

These are **visible-region stats from a short clip**, a proof that the pipeline works, not match
totals. Ten seconds is too short for meaningful heatmaps, so they show trails, not zones.

## Challenges and fixes

- **Moving camera.** On a panning, zooming camera a standing player looks like they are moving.
  I estimate the camera motion between frames from grass and line features (ignoring players) and
  chain it onto a pitch homography, so every frame gets its own mapping. Staff standing still on the
  touchline stayed within about 2 m across the clip, which showed the tracking held up.
- **Staff counted as players.** Detections whose feet aren't on grass are dropped, but staff standing
  on the grass strip beside the pitch pass that test. They are separated by shirt colour instead,
  where they don't match either team's kit. The per-ID vote then outvotes single-frame mistakes.
  Two staff IDs that still voted as a team were set to "other" by hand.
- **ID switches.** A player who leaves the frame returns with a new ID. IDs are merged when they are
  the same team, start within a few frames of the old one ending, and are within 6 m of where it
  ended. Team counts dropped from 13 and 11 to exactly 10 and 10.
- **Impossible speeds.** The first version reported a 45 km/h top speed. It came from gaps in a
  player's path, where a few missed frames made one step look like a sprint. Gaps are now
  interpolated, paths smoothed, and top speed measured over a one-second window. The same player
  then read 13 km/h.
- **Tiny, noisy ball.** The ball is only a few pixels wide, so it is detected at a lower confidence
  and sudden jumps are rejected.

## Limitations

- **Short clip.** Stats cover about 10 seconds and only the part of the pitch the camera shows.
- **Landmarks placed by hand.** Positions are accurate to roughly 1 to 2 m, so distance and speed
  are estimates.
- **Drift over time.** The camera motion is chained frame to frame, so small errors add up. Fine for
  10 seconds, but a longer clip needs re-anchoring to the pitch lines every few seconds.
- **Colour rules are tuned for one match** (Real Madrid in white, Barcelona in dark red and blue,
  yellow referee). Another match needs re-clustering and re-labelling of the clusters.
- **Camera cuts reset tracking.** Use one continuous shot, ideally the tactical camera.
- **Possession is a simple estimate.** "Closest player to the ball" is not the same as touching it,
  and the ball is missed in many frames.

## Roadmap

- [x] Pitch mapping (homography) for a top-down view
- [x] Speed and distance per player
- [ ] Re-anchor the pitch mapping automatically for longer clips
- [ ] Heatmaps and average positions on 2 to 3 minute clips
- [ ] Pass detection and a pass network
- [ ] Fine-tune YOLO on a football dataset for better ball detection
- [ ] Streamlit dashboard

## Footage

No video is included, since match footage is copyrighted. Use your own clips.
The demo uses a short clip from a publicly available tactical-camera upload
(Real Madrid vs Barcelona), used for personal learning only. Credit to the original uploader.

## Credits

Built with [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) and ByteTrack.
This is an independent implementation of a common sports-analytics pipeline.

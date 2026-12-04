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

### Local installation

The local setup was smoke-tested on Windows with Python 3.14.7. In PowerShell, install the
dependencies in a fresh environment.

```powershell
git clone https://github.com/the-rogue-developer/football_analytics.git
cd football_analytics
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `python3.14 -m venv .venv` and `.venv/bin/python`.

### Analyze a clip

From the repository root, run this command with a prepared clip config and an output directory.

```powershell
.\.venv\Scripts\python.exe analyze.py configs/match.json runs/match
```

The analyzer writes `tracks.csv`, `player_stats.csv`, `run.json`, and `minimap.mp4` directly
under `runs/match`. It caches YOLO person detections, replays ByteTrack, classifies teams from
shirt colours, and maps foot positions to the pitch. Invalid inputs and incomplete processing
exit with an error. Rerun with the same config and output directory to reuse the saved detection
chunks in `.work/detections` inside that directory.

### Prepare a clip config

Copy [`configs/example.json`](configs/example.json) to a new JSON file and set the video and
tracker paths relative to that file. Set `start` to the first source frame, `n_frames` to the
source-frame range length, and `stride` to the sampling step.

| JSON fields | Values |
|---|---|
| `video_path`, optional `local_clip` | Source video and an optional local copy path for Colab. |
| `start`, `n_frames`, `stride`, optional `chunk` | Zero-based source start, source-frame count, sampling step, and detection checkpoint size in sampled frames. `chunk` defaults to 300. |
| `pitch.length_m`, `pitch.width_m` | Positive pitch dimensions in metres. Use a pitch corner as the origin, with x along the length and y along the width. |
| `calibration.source_frame`, `calibration.image_points`, `calibration.pitch_points` | The source frame must equal `start`. Supply at least four usable image and pitch points in matching order. |
| `calibration_keyframes` (optional) | A list of additional anchors with `source_frame`, `image_points`, and `pitch_points`. Use a unique sampled source frame after `start` and four or more usable landmark pairs per anchor. |
| `shots` (optional) | Ordered original-frame boundaries with `wide`, `close_up`, or `replay` views. Put calibration inside each wide shot. [Edited clip setup and cut review](docs/SHOTS.md) |
| `automatic_reanchor` (optional) | An object with a positive `interval_samples` (default 25). Uses the initial calibration and video to attempt pitch-template registration. Use it with a single initial calibration. |
| `teams`, `team_map` | Two distinct team names and a map from contiguous cluster IDs starting at `"0"`. Each entry is a team string or a reviewed object with separate `team` and `role` fields. |
| `detector.weights`, `detector.conf`, `detector.imgsz` | Ultralytics weights name or a path relative to the JSON file, confidence in `(0, 1]`, and positive integer inference size. |
| `ball_tracking` (optional) | Set to `true` to add `ball.csv`, or supply an object with optional `device`, `height_annotations`, and `crop_retry` fields. Defaults to off. [Ball tracking and retries](docs/BALL_TRACKING.md) |
| `tracker` | A ByteTrack YAML path relative to the JSON file or `"bytetrack.yaml"`. |

1. View the original source frame at `start`, using the notebook's landmark preview if helpful.
   Pick at least four pitch-line intersections spread across the image. Record the pixel
   coordinates from the top-left and the corresponding pitch coordinates in metres.
2. Set both team names and choose a provisional `team_map` with one entry per cluster. Generate
   a contact sheet using the same config and output directory you will analyze.

   ```python
   import cv2
   import pipeline

   sheet = pipeline.preview_team_clusters("configs/match.json", "runs/match")
   cv2.imwrite("team_clusters.jpg", sheet)
   ```

3. Inspect the contact sheet on non-evaluation frames and assign each cluster a team and,
   where identifiable, a role. Keep the number of clusters fixed when relabelling. Recheck the sheet if the video,
   frame sampling, detector settings, or number of clusters changes.

For a clip with `"teams": ["North", "South"]`, a reviewed assignment can look like this.

```json
{
  "team_map": {
    "0": "North",
    "1": {"team": "South", "role": "goalkeeper"},
    "2": {"team": "other", "role": "referee"},
    "3": {"team": "unknown", "role": "unknown"}
  }
}
```

Team accepts a configured name, `other` for a known non-team participant, or `unknown`
for an ambiguous assignment. Role accepts `player`, `goalkeeper`, `referee`, `other`,
or `unknown`. A team string retains the team label and supplies an unknown role.
An omitted field in a reviewed object also defaults to unknown.

With reviewed assignments, centres within 15% of the closest LAB distance are considered
together. Team and role are evaluated independently, and disagreements produce `unknown`
for that field. Unusable crops have unknown team and role. Track voting picks the most frequent
value for each field independently, including unknown votes. A tie yields `unknown`.
Kit assignments and the classification policy are part of the saved tracking identity.
Changing kit labels can reuse raw detections.

For manual re-anchoring, choose each keyframe from the original footage and record new
landmark pairs in the same pitch coordinate system. For example, if source frame 240 belongs
to your sampling schedule, the additional JSON field could look like this.

```json
{
  "calibration_keyframes": [
    {
      "source_frame": 240,
      "image_points": [[180, 240], [1180, 200], [1040, 660], [260, 740]],
      "pitch_points": [[0, 0], [52.5, 0], [52.5, 68], [0, 68]]
    }
  ]
}
```

The analyzer derives each anchor's timestamp as its original frame index divided by source
FPS. Omit both re-anchoring options to use only the initial calibration. Changes to either
option require a new tracking run and can reuse the existing detection cache.

### Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/the-rogue-developer/football_analytics/blob/main/notebooks/football_analytics.ipynb)

Run the notebook setup cell, set `config_path` and `output_dir`, and run the shared analysis
cell. The notebook calls `pipeline.analyze_clip(config_path, output_dir)` and produces the same
four files as the CLI. Use the optional landmark preview and kit contact sheet to prepare a
new clip. Keep the output directory on mounted Google Drive to resume after a runtime reset.

### Screen-pixel utilities

Run these commands from the repository root for the original pixel-based workflow.

```powershell
.\.venv\Scripts\python.exe track.py --video clip.mp4
.\.venv\Scripts\python.exe analytics.py --video clip.mp4 --team "Real Madrid"
```

- `track.py` writes `output.mp4`, player foot positions in `positions.csv`, and ball centres in
  `ball.csv`. Coordinates are screen pixels. The kit rules are tuned to Real Madrid and Barcelona.
- `analytics.py` reads the clip and both CSVs and writes `possession.png` and `heatmap.png` when
  there are usable ball and player detections. The heatmap overlays the first video frame.

### Raw person detection cache

Call the detection stage separately to save YOLO person boxes before pitch filtering or tracking.

```python
status, cache_dir = pipeline.run_detection(cfg, "runs/detections")
if status == "complete":
    for frame in pipeline.iter_cached_detections(cache_dir):
        print(frame["source_frame"], frame["timestamp_s"], frame["detections"])
```

Each frame record has an original source index, a timestamp in seconds, and a list of detections.
Each detection has `xyxy` coordinates in pixels, a person `class_id` of 0, and a `confidence`.
Frames with zero detections have an empty list. The reader validates coverage before yielding
records in source order and can read the cache directory without loading a detector.

Call `run_detection()` again with the same config and cache root to resume from the first unsaved
frame. Changes to the video, frame schedule, weights, confidence, or inference size select a new
cache directory. Calibration, team labels, and tracker settings can share the same detections.
Malformed or noncontiguous chunks raise `pipeline.DetectionCacheError` with the affected path.

### ByteTrack replay

Replay a complete detection cache using the tracker YAML from the clip config.

```python
tracked_frames = pipeline.replay_tracks(cache_dir, cfg["tracker"])
```

Each result carries the original `source_frame`, `timestamp_s`, and a `tracks` list with
`raw_track_id`, pixel `xyxy`, `confidence`, and `class_id`. ByteTrack advances once per
scheduled frame, including any frame with zero detections. Tracker buffer sizes are measured in
sampled frames. Each replay starts with a fresh tracker. Pass another ByteTrack YAML to compare
settings using the same cache. Replay reads the cached boxes and tracker YAML on CPU.
For fast camera pans, set `gmc_method: sparseOptFlow` in the ByteTrack YAML to
compensate for image motion during association. The analyzer supplies the original
video. Standalone replay uses `replay_tracks(cache_dir, tracker, video_path=source)`
and verifies that the video matches the detection cache.

### Camera-motion quality

`camera_step()` returns a homography from the current image to the trusted reference image
and the evidence for that fit. A rejected estimate returns `None` for the transform.
Optical flow starts from features on the reference pitch mask, with player boxes removed.
A frame with fewer than 12 usable corners in either image is `featureless`. A size change
or fewer than 12 tracks after the flow checks is a `discontinuity`. Those checks require a
forward patch error of at most 22 grayscale levels and a round-trip error of at most 1.5 px.

RANSAC uses a 3 px threshold. A fit needs at least 12 inliers and at least half the surviving
tracks as inliers. Their convex hull must cover at least 2% of the full image in both views,
and their root-mean-square reprojection residual in reference pixels must be at most 2 px.
Failures are reported as `too_few_inliers`, `poor_spread`, or `high_residual`. An
`invalid_transform` includes a failed, non-finite, or singular fit, a horizon through the
image, a projected image area outside 50–200% of the original area, or a corner moving more
than 35% of the image diagonal.

The first frame and each manual keyframe are `calibrated`. A manual keyframe resets the
homography from its landmarks, even after rejected frames. Each `accepted` frame becomes the reference for the next
estimate. After a rejection, subsequent frames must pass the same checks directly against
the last trusted frame or reach a manual keyframe before pitch mapping resumes. A rejected frame can still have
ByteTrack observations in image pixels, even if its pitch mask is empty.

#### Automatic pitch re-anchoring

Add `"automatic_reanchor": {"interval_samples": 25}` to a clip config to try a
registration at every 25th sampled offset after the initial anchor. The experimental
mode uses video-only optical flow to project a metre-based template, then matches
bright paint ridges along the projected marking normals. It uses the configured pitch
length and width with regulation box dimensions and a 9.15 m centre-circle radius.
The existing camera checks must link the current frame to a trusted view before
registration. This gives the fit an orientation and prevents a symmetric view
from independently resetting which end is which.

The halfway line, centre-circle evidence on both sides of that line, and a
longitudinal marking must all be visible. Repeated goal-area and penalty-area
patterns alone are ambiguous. The fit needs at least 24 paint samples whose hull covers
at least 2.5% of the image. The RMS normal residual must be at most 1.5 px in the
working image, scaled down to at most 960 px wide. The fit also has to be
well-conditioned, pass the existing projective warp checks, and move the matched
template points no more than 26 working pixels from the flow prediction.

The accepted anchor becomes the next trusted reference. A separate video-only flow
supplies registration seeds. A rejected attempt leaves the pipeline's standard
camera mapping in place if it passed the camera checks. In `run.json`,
`mapping_quality[<source_frame>].automatic_reanchor` logs the original frame, timestamp,
seed status, decision and reason. When measured, it includes per-marking hit and visible
sample counts, inlier spread, residual and correction size. Residual and correction size
are recorded in original image pixels.

### Movement statistics

Use the pitch-metre trajectories returned by `finalize()` and the full `frame_info` schedule
from `load_run()`. Both use the same sampled-frame keys.

```python
invalid = {offset for offset, quality in data["mapping_quality"].items()
           if quality["status"] not in pipeline.USABLE_MAPPING_QUALITY}
resets = {offset for offset, quality in data["mapping_quality"].items()
          if offset > 0 and quality["status"] == "calibrated"}
stats = pipeline.compute_stats(final_team, final_traj, frame_info=data["frame_info"],
                               invalid_frames=invalid, segment_starts=resets)
```

Distance follows the smoothed path. Top speed is the largest displacement over a one-second
window inside a valid segment, reported in km/h. A centred half-second moving average narrows
at each segment's edges. If no segment spans a full second, top speed is reported as zero.

The default interpolation limit is **1.0 second** between the valid observations bracketing
a missed scheduled frame. Adjacent scheduled frames can be farther apart when using stride.
Longer gaps and invalid pitch mappings split the path. Pass invalid sampled-frame keys as
`invalid_frames` to split paths even when the player has no observation on those frames.
Pass accepted manual or automatic anchor offsets as `segment_starts`. A valid observation at the anchor starts
the new segment. The displacement and elapsed interval across the reset are excluded.

`seconds_visible` sums the elapsed time between adjacent scheduled frames that both have a
valid player position. It excludes interpolated intervals and is the basis for the two-second
minimum by default. The CPU fixture checks 2 m/s at stride 1 and 2 against 7.2 km/h with a
tolerance of **0.1 km/h**.

### Track stitching

The exporter can link two ByteTrack fragments with the same known team and the same
player or goalkeeper role. It checks the raw visibility spans before pitch filtering.
The spans must be disjoint, and the endpoints must lie on the same trusted pitch-mapping
segment. Rejected camera estimates and manual calibration resets break a segment.

- Each endpoint needs at least four consecutive, on-pitch samples spanning at least
  0.12 s within a 0.28 s window. Boxes that touch or extend beyond the image border
  cannot support this fit. A linear fit must have at most 0.6 m RMS error and an
  estimated speed of at most 11.5 m/s.
- The gap can be at most 0.8 s. Straight-line displacement can be at most
  `11.5 × gap_s + 0.5` metres. Motion predicted from each endpoint must come within
  `0.6 + 1.6 × gap_s` metres of the opposite endpoint.
- With at least two usable torso colours at each end, the Euclidean distance between
  the median OpenCV LAB colours must be at most 22. If either endpoint lacks enough
  appearance samples, the gap must be at most 0.4 s and both prediction errors at
  most 0.75 m.
- Each endpoint must have exactly one eligible partner in its direction. Competing
  links stay separate. Historical checkpoints without raw visibility keep their saved IDs.

The earliest fragment ID represents the entire stitched track. To correct team or
role after reviewing a track, add an optional top-level `track_overrides` object to
the clip config. Its keys are raw IDs, and each entry can set either or both fields.
An override on any fragment applies to its entire final track. Conflicting overrides
keep the fragments separate. Use configured team names, `other`, or `unknown` for
team, and one of the kit roles for role. An override must name a raw track with
exported observations in a complete run.

```json
{
  "track_overrides": {
    "38": {"team": "home", "role": "goalkeeper"}
  }
}
```

### Saved run exports

Export a saved tracking run to a directory you choose. Use the config from that run so the
exporter can verify the source video and sampling schedule.

```python
files = pipeline.export_run(cfg, "runs/match", "exports/match")
```

The function returns paths keyed by `tracks`, `player_stats`, and `run`. Both CSVs use UTF-8
and have headers even when there are no rows.

#### Export schema version 4

| `tracks.csv` columns | Meaning |
|---|---|
| `source_frame`, `timestamp_s` | Zero-based frame index and timestamp in seconds in the original video. Frames with no track observations produce no rows. |
| `track_id`, `team`, `role` | Final track ID, team, and role after stitching and any manual overrides. A goalkeeper can have a team. Unknown values are literal `unknown`. |
| `raw_track_id` | Original tracker ID before stitching. The resumable tracking module includes its session offset in this ID. |
| `image_x_px`, `image_y_px` | Foot position in image pixels, measured at the bottom centre of the bounding box from the top-left of the image. |
| `pitch_x_m`, `pitch_y_m` | Foot position in metres along the pitch length and width. Both fields are blank when the mapping is unavailable. |
| `mapping_status` | `mapped` when both pitch coordinates are usable, or `unmapped` when the transform or projected point is unavailable or invalid. Image coordinates are present in either case. |
| `mapping_quality` | Frame-level status from the camera-motion checks. `excluded` marks a user-supplied invalid frame. `legacy_unverified` indicates a finite transform loaded from a checkpoint without quality evidence. |
| `camera_reference_frame` | Original source-frame index of the trusted reference used for the estimate. Blank for calibration anchors and legacy data. |
| `camera_inlier_count`, `camera_inlier_coverage`, `camera_residual_px` | RANSAC inlier count, the smaller of the two inlier hulls as a fraction of image area, and the fit's RMS reprojection error in pixels. Unavailable evidence is blank. |

Pass `invalid_frames` as sampled-frame keys to mark an additional frame as unmapped.
`player_stats.csv` has `player_id`, `team`, `role`, `seconds_visible` (seconds),
`distance_m` (metres), and `top_speed_kmh` (km/h). Join `player_id` to `tracks.csv`'s
`track_id`. Player and goalkeeper tracks can qualify, along with team-labelled tracks
from team-only configs. Referees and other roles remain in `tracks.csv`. Movement splits
at invalid mappings and all accepted re-anchors.

`run.json` records the schema version, source video path and SHA-256, source frame range and
stride, source FPS, and expected and processed sampled-frame counts. Its `mapping_quality`
object records the same frame evidence by source index, including frames with zero tracks.
Unavailable evidence is JSON `null`. Its status is `complete`
when every scheduled frame was saved, including frames with no tracks. Provenance includes the
pipeline version, checkpoint directory and identity, and movement stats settings.
`provenance.calibration_anchors` lists every configured anchor from the saved run with its
original source frame, derived timestamp, landmarks, and homography.
`provenance.stitching` records the acceptance policy, accepted raw ID pairs with their
source frames and motion and appearance evidence, and the overrides applied to final IDs.
The shared analyzer also records the detection cache key and
minimap SHA-256. Checkpoint
identity fields are null for an older run without a versioned identity. The exporter writes
`run.json` last with each CSV's SHA-256 and row count.

Enable [ball tracking](docs/BALL_TRACKING.md) in the clip config to add a frame-aligned
`ball.csv` and separate resumable sports-ball detection cache.

Run `python possession.py exports/match reports/possession` to estimate possession from
the saved player and ball observations. [Control rules and coverage denominators](docs/POSSESSION.md)

Run `python pass_network.py exports/match reports/possession reports/passes` to export
pass candidates and directed passer-to-receiver counts from the same saved run.
[Pass rules and export schema](docs/PASS_NETWORK.md) · [SNGS-090 benchmark](benchmarks/passes/task-23/README.md)

### Tactical report from a saved run

```bash
python tactical_report.py exports/match reports/match
```

The report uses `run.json` and `tracks.csv` from the saved analyzer output. It writes
pitch heatmaps, time-weighted average track positions, observed team width and depth,
and coverage for both teams. [Metric definitions and output files](docs/TACTICAL_REPORT.md)
are illustrated by the [SNGS-090 example](benchmarks/SNGS-090/task-18/README.md).

### Local match viewer

```bash
python viewer.py exports/match reports/match --open
```

Play or seek the original footage, inspect the corresponding pitch positions, and filter
tracks by team or ID. The viewer also shows per-frame mapping and visibility alongside
the saved tactical plots. [Viewer inputs, playback rules, and SNGS-090 launch command](docs/VIEWER.md)

### Synchronized minimap video

Render the source footage and top-down pitch side by side from a clip config and its exported
`tracks.csv`. Set the destination to an `.mp4` or `.avi` file.

```python
video = pipeline.render_minimap(cfg, files["tracks"], "exports/match/minimap.mp4")
```

The function returns the destination path. It uses the configured pitch dimensions, matches
markers to the original `source_frame`, and writes all scheduled frames at source FPS divided
by stride. The footage shows image-space foot positions. Players without usable pitch
coordinates stay off the minimap. A frame with no observations still shows the footage and pitch.

## Results

See [the clip benchmark](docs/BENCHMARK.md) for annotation, evaluation, and baseline instructions.
See the [ball detection benchmark](docs/BALL_BENCHMARK.md) for the reviewed visibility
labels, scoring rules, and YOLO11s baseline.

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

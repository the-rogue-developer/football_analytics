# Edited clips and shot boundaries

Use `shots` in the clip config when the footage changes camera or contains a
close-up or replay. The shared analyzer and Colab workflow use the config's
explicit boundaries. For continuous footage, use the original top-level
`calibration` and optional `calibration_keyframes`.

Each shot's `source_frame` is the zero-based first original-video frame of
the shot. The first boundary equals `start`, and each later boundary must
increase and fall inside the clip. A shot ends before the next boundary or at
`start + n_frames` for the final shot. Boundaries can fall between samples.

Add a `calibration` to each `wide` shot. Its `source_frame` is the first
**sampled** source frame within that shot. Use at least four valid image and
pitch landmark pairs. Additional `calibration_keyframes` and `track_overrides`
can be set within that shot. Overrides use the shot's original ByteTrack IDs.
The pitch dimensions, team kit assignments, detector settings and tracker YAML
remain clip-wide. Set `kind` to `close_up` or `replay` for excluded shots.

For example, use this fragment with the other required clip fields. With a stride
of 2, the first sampled frame of the wide shot that begins at frame 151 is 152.

```json
{
  "start": 100,
  "n_frames": 100,
  "stride": 2,
  "shots": [
    {
      "source_frame": 100,
      "kind": "wide",
      "calibration": {
        "source_frame": 100,
        "image_points": [[280, 220], [1600, 260], [1800, 900], [100, 880]],
        "pitch_points": [[0, 0], [105, 0], [105, 68], [0, 68]]
      }
    },
    {"source_frame": 125, "kind": "close_up"},
    {"source_frame": 139, "kind": "replay"},
    {
      "source_frame": 151,
      "kind": "wide",
      "calibration": {
        "source_frame": 152,
        "image_points": [[190, 270], [1500, 290], [1700, 920], [80, 850]],
        "pitch_points": [[0, 0], [105, 0], [105, 68], [0, 68]]
      }
    }
  ]
}
```

```bash
python analyze.py configs/edited.json exports/edited
python tactical_report.py exports/edited reports/edited
python possession.py exports/edited reports/edited-possession
python pass_network.py exports/edited reports/edited-possession reports/edited-passes
```

The legacy resumable `pipeline.run()` accepts continuous clips. Use
`pipeline.analyze_clip()` or `analyze.py` for explicit shots.

## Identity, coverage, and playback

- Each wide shot starts fresh ByteTrack, pitch mapping, and ball association.
  `track_id` is unique across the edited run. `raw_track_id` retains ByteTrack's
  numeric ID, which may repeat in another shot. `shot_id` is the shot's first
  original source frame. Movement, stitching, and possession confirmation are
  reset at cuts. A pending pass cannot use a receiver from a later shot.
- Schema 5 `run.json` records the shot intervals, coverage, calibration
  anchors, and versioned checkpoint identity. Schema 4 remains the continuous
  clip format. Edited `tracks.csv` and `ball.csv` add `shot_id` and `shot_kind`.
  `player_stats.csv` adds `shot_id`. The possession, pass candidate, and team
  shape CSVs carry shot metadata for edited runs.
- The viewer and minimap retain all scheduled video frames. Excluded frames have
  no player rows, ball status `excluded`, or possession reason `excluded_shot`.
  An excluded interval contributes no tactical or possession time. An unsampled
  cut still clears the viewer's pitch overlay as soon as the video reaches it.
- Eligible time is the original-source duration of all `wide` intervals,
  including the first and last fractional sample intervals at shot boundaries.
  Mapping frame coverage divides trusted frames by eligible scheduled frames.
  Mapping time requires adjacent trusted samples within the same shot and
  calibration segment. It divides their elapsed time by eligible time. The tail
  after a shot's last sample contributes to eligible time. This tail has no
  second observation for time-weighted mapping or possession.
- Possession and pass frame coverage use eligible frames. The edited possession
  export also records the wide-view fraction of each row's interval in seconds
  as `eligible_interval_seconds`. Coverage fractions with no eligible samples
  or time are JSON `null`. The tactical report tracks source, eligible, and
  usable mapping time separately.

## Optional hard-cut suggestions

```bash
python shot_cuts.py local-edited.mp4 cuts.json
python shot_cuts.py local-edited.mp4 cut-review.json --labels annotations.json
```

The detector compares adjacent decoded frames at 160 × 90 pixels. It reports a
hard-cut candidate when the mean distance across six hue/saturation tile
histograms is at least 0.45 and the global hue/saturation distance is at least
0.30 or the global value distance is at least 0.28. All distances are
Bhattacharyya distances. The candidate frame is the first frame after the
change. Review suggestions and enter the boundaries and shot kinds in the config.
[Labelled hard-cut benchmark](../benchmarks/shots/task-24/README.md)

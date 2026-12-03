# Football analytics roadmap

The first release should take one continuous tactical-camera clip and produce timestamped player tracks, movement stats, and a synchronized minimap. Start with the existing YOLO11 and ByteTrack baseline. Use the milestone checks to decide when the outputs are ready for team-shape analysis and ball events.

The current [CLI](track.py) and [analytics script](analytics.py) work in screen pixels. The [pitch-mapping notebook](notebooks/football_analytics.ipynb) demonstrates results in metres, and [`pipeline.py`](pipeline.py) adds resumable processing. Use the module as the shared implementation for the CLI and notebook. See the [project log](docs/PROJECT_LOG.md) for the original clip and calibration decisions.

## How to use this roadmap

Give Codex one numbered item per change, plus the paths and acceptance check in that item. Start at the first unchecked task whose dependencies are complete. Each item should fit in a reviewable commit. Use synthetic inputs for timing, geometry, and resume checks. For real-footage evaluation, use clips you can share or reference them outside the repo and keep only the annotations and results needed to reproduce the benchmark.

After each task, run its acceptance checks, the unittest suite, and `git diff --check`.
Once they pass, mark the task complete and commit that task's changes and its roadmap
checkbox. Keep unrelated edits out of the commit.

Push each completed task's commit directly to GitHub `origin/main` with a normal
fast-forward push. Verify that GitHub `main` contains the commit and report its SHA and
GitHub link. If the push is rejected, inspect the local and remote branch state and report
what needs to be resolved. Use fast-forward pushes only.

## Milestone 1 · Reproducible inputs and resume

- [x] **01. Repair the current setup instructions.** Fix the clone and Colab URLs in [`README.md`](README.md). Describe which commands export pixels and which notebook produces pitch-metre outputs. Record a Python and dependency setup that has been exercised in a clean environment. Done when a reader can identify the matching command, inputs, and outputs for each current workflow.
- [x] **02. Add a small synthetic fixture.** Generate a short, fixed-rate clip with known frame indices and synthetic track rows for constant speed, a long gap, and an empty result. Keep the fixture independent of model weights. Done when later tasks can run their checks against the same inputs on CPU.
- [x] **03. Fix source-frame selection and timestamps.** Update [`pipeline.py`](pipeline.py) to validate video metadata, clip bounds, and stride. Use one frame schedule for sampling, progress, and processing, and keep the original frame index and timestamp. Done when a five-frame range sampled at stride two processes frames 0, 2, and 4, and unreadable or truncated input reports a clear status.
- [x] **04. Add a per-clip config.** Record the input and frame range, configurable pitch dimensions, landmark correspondences and their source frame, team labels, and detector and tracker settings. Move match-specific values out of the shared processing code. Done when two clips can be configured independently and invalid landmark arrays fail before inference.
- [x] **05. Validate checkpoint identity before resuming.** Give checkpoints a schema version and verify the video identity and processing settings that affect their contents. Validate the local video cache against the source video. Done when compatible runs resume at the expected frame and a changed clip, start frame, calibration, or model setting cannot silently reuse incompatible results. Existing checkpoints remain readable for inspection if their format is supported.
- [x] **06. Save raw person detections in resumable chunks.** Store source frame, timestamp, bounding box, class, and confidence before tracking. Use atomic writes and verify chunk coverage. Key this cache by video, sampling, and detector settings so changing team or calibration settings can reuse detections. Done when a stop after a saved chunk reproduces the uninterrupted frame and detection counts.
- [x] **07. Replay ByteTrack from cached detections.** Start a fresh tracker for every clip and replay detections in frame order, including frames with zero detections. Keep the raw track ID available for debugging. Done when replaying the same fixture twice, including after a simulated disconnect during detection, produces identical track assignments.

**Milestone check.** A changed clip cannot inherit old work, and finishing an interrupted detection run produces the same tracks as a continuous run on the fixture.

## Milestone 2 · Deliver the clip analyzer

- [x] **08. Compute movement stats from timestamps.** Use elapsed time for speed windows and cap interpolation to short gaps. Split paths at longer gaps or invalid mappings. Export observed duration alongside distance and top speed, and return a schema-valid empty result. Done when a constant-speed track at stride one and two produces the same speed within a documented tolerance, a long occlusion adds no distance across the gap, and empty input succeeds.
- [x] **09. Write a versioned output schema.** Export `tracks.csv`, `player_stats.csv`, and `run.json` to a caller-selected directory. Include source frame, timestamp, track ID, team, image-space foot position, nullable pitch-metre coordinates, mapping status, and run provenance. Done when exports share the same frame references and IDs and have headers even for an empty run.
- [x] **10. Render the synchronized minimap.** Reuse the notebook's rendering logic in a callable module. Join generated overlays to video frames by source frame or timestamp and account for stride in playback timing. Done when the first and last rendered frames line up with the exported data and an unmapped player stays off the minimap for that frame.
- [x] **11. Add the canonical CLI and migrate the Colab entry point.** Wire the shared config, processing, stats, and renderer into one documented CLI command. Update the primary notebook to call the same functions. Done when both entry points write the same artifact types from the same config and the CLI handles invalid inputs with a clear error.

**Milestone check.** One documented command produces `tracks.csv`, `player_stats.csv`, `run.json`, and the synchronized minimap in a new run directory.

## Milestone 3 · Measure and improve accuracy across clips

- [x] **12. Establish a benchmark before changing calibration or tracking.** Use three short clips from distinct matches and one roughly two-minute clip as the initial target. Include different kits, panning or zooming, and partial views. Label independent pitch landmarks and a sample of player identities and teams. Done when a repeatable evaluation reports median and 95th-percentile pitch error, usable-frame coverage, ID switches, and team accuracy by clip. [SoccerNet Game State Reconstruction](https://www.soccer-net.org/tasks/game-state-reconstruction) is an external benchmark for later comparison.
- [x] **13. Flag weak camera-motion estimates.** Make `camera_step()` report evidence such as the count and spread of inliers and the fit residual. Carry mapping quality through to the track export and skip invalid positions in movement stats. Done when a featureless or discontinuous frame produces an explicit quality flag and a clean synthetic pan still maps static points correctly.
- [x] **14. Support manual calibration keyframes.** Accept timestamped pitch landmarks, use each valid anchor to reset the homography, and use optical flow between anchors. Done when the benchmark compares first-frame-only calibration with periodic anchors on held-out landmarks and reports error alongside coverage.
- [x] **15. Make team and role classification portable.** Use reviewed kit samples or cluster assignments per clip. Model team and role independently so goalkeepers can belong to a team, and preserve an `unknown` outcome for ambiguous cases. Done when a second fixture or match with different kits runs without source-code edits and reports accuracy and the unknown rate.
- [x] **16. Make track stitching conservative.** Compare track endpoints using elapsed time, pitch position, motion, and available appearance evidence. Leave ambiguous matches unresolved and prevent conflicting observations from collapsing into one player. Apply manual overrides consistently to the final track. Done when the overlap case from the review keeps both players and the benchmark reports the effect on ID switches.
- [x] **17. Prototype automatic pitch re-anchoring.** Try pitch-line or keypoint matching against the pitch template, with the manual anchors from task 14 as the baseline. Reject a proposed anchor when its geometry or residual is poor. Done when the same benchmark shows the change in held-out error and coverage on clips with pan or zoom.

**Milestone check.** The benchmark shows where calibration, team classification, and tracking work, and the exported data identifies periods with insufficient evidence.

## Milestone 4 · Build tactical reports and ball analytics

- [x] **18. Add coverage-aware tactical metrics.** Calculate pitch-coordinate heatmaps, average positions, and observed team width and depth. Report visible-player counts and usable mapping time with the metrics. Done when a fixture with missing players shows reduced coverage and the report visibly distinguishes partial-team measurements.
- [x] **19. Build a report viewer from saved runs.** Load the exported run and provide synchronized video and minimap playback, track filters, and coverage alongside the tactical plots. Done when seeking to a point in the video shows the matching pitch positions without rerunning detection.
- [x] **20. Benchmark ball detections.** On held-out clips, label ball visibility and center position on a sample of frames, including occlusions and false-positive distractors. Measure precision, recall on visible-ball frames, and center error using a documented match tolerance. Done when the current detector has a measured baseline that can be compared with higher-resolution inference or a football-specific model. [SoccerNet Tracking](https://www.soccer-net.org/tasks/tracking) includes ball annotations.
- [x] **21. Integrate ball tracks into the shared pipeline.** Save timestamped detections and confidence, and apply temporal association with a bounded gap. Mark uncertain frames, including airborne cases where a pitch-plane position would be misleading. Done when the shared run can export ball observations, missing periods stay explicit, and the benchmark measures any improvement over task 20.
- [x] **22. Estimate possession with an unknown state.** Use player proximity only where ball position is credible, and require consistent evidence before changing the possessor. Keep unavailable and disputed frames in the coverage denominator. Done when one isolated detection cannot create a possession segment, an empty ball export returns unknown coverage, and a labelled clip can be scored.
- [x] **23. Detect pass candidates and build a pass network.** Use a release, plausible ball travel, and a receiving player to identify candidates. Export timestamps, participants, and confidence so events can be reviewed against the footage. Done when pass precision and recall are reported on held-out labels and only accepted passes feed the network. [SNGS-090 benchmark](benchmarks/passes/task-23/README.md)

**Milestone check.** A saved run can produce a visible-region tactical report. Possession and pass summaries include their evaluated confidence or coverage.

## Later · Broadcast footage

- [ ] **24. Introduce shot boundaries before processing edited footage.** Start with explicit cut positions, then evaluate automatic cut detection on labelled transitions. Start a new tracker and calibration per shot, and mark close-ups or replays as excluded from tactical summaries. Done when a cut fixture cannot carry player trajectories or movement stats across unrelated shots.

"""Compare cropped ball retries on the frozen pass-diagnostic labels."""

import argparse
from collections import Counter
import math
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.passes.diagnostic import trace_passes
import pass_network
import pipeline
import possession
import tactical_report


BENCHMARKS = Path(__file__).resolve().parents[1]
DIAGNOSTIC = BENCHMARKS / "diagnostic"
TASK_23 = BENCHMARKS / "task-23"
CASES = (
    ("SNGS-090", "SNGS-090-task-23", TASK_23),
    ("SNGS-021", "SNGS-021-pass-diagnostic", DIAGNOSTIC),
)


def _replay(runs, destination, clip, saved, record, heights):
    if not heights.is_file():
        raise ValueError(f"Generate the frozen height inputs using the pass diagnostic first: {heights}")
    config = pipeline.load_json(record / f"{clip}-config.json")
    config["ball_tracking"].update(height_annotations=str(heights.resolve()))
    for mode in ("off", "on"):
        output = destination / mode
        for stage in ("detections", "ball-detections"):
            cache = output / ".work" / stage
            if not cache.exists():
                shutil.copytree(runs / saved / ".work" / stage, cache)
        config["ball_tracking"]["crop_retry"] = mode == "on"
        config_path = destination / f"{mode}.json"
        pipeline.save_json(config, str(config_path))
        pipeline.analyze_clip(config_path, output)


def _score_frame(ball, label):
    visibility = label.get("status")
    if visibility not in {"visible", "occluded"}:
        return "unscored"
    if ball["observation_status"] != "observed":
        return "unobserved"
    point = pipeline._finite_position((ball["image_x_px"], ball["image_y_px"]))
    if visibility == "visible" and point is not None and math.dist(point, label["center_px"]) <= trace_passes.MATCH_PX:
        return "match"
    return "false_association"


def _endpoint_data(frame, ball, control, refs, event, side):
    observed = ball[frame]
    control = control[frame]
    window = event[side]
    return dict(source_frame=frame, reference_visibility=refs[frame]["status"],
                ball_status=observed["observation_status"], ball_score=_score_frame(observed, refs[frame]),
                detection_source=observed.get("detection_source") or
                ("full_frame" if observed["observation_status"] == "observed" else None),
                retry_attempted=observed.get("retry_attempted") == "1",
                height_status=observed["height_status"], possession_reason=control["reason"],
                control_track_id=int(control["track_id"]) if control["track_id"] else None,
                window_associated_matches=window["associated_matches"],
                window_trusted_ground_matches=window["trusted_ground_matches"],
                window_confirmed_frames=window["confirmed_frames"])


def _export_and_trace(directory, review_dir, refs, raw, labels, mode, pitch, schedule, manifest):
    control_paths = possession.export_possession(directory, review_dir / "possession")
    pass_paths = pass_network.export_pass_network(directory, review_dir / "possession", review_dir / "passes",
                                                  labels_path=labels)
    balls = trace_passes._rows(directory / "ball.csv")
    controls = trace_passes._rows(control_paths["possession"])
    report = pipeline.load_json(pass_paths["summary"])
    _, events = trace_passes._trace(mode, schedule, refs, raw, (manifest, balls, controls), report,
                                   trace_passes._rows(pass_paths["passes"]), pitch)
    ball = {int(row["source_frame"]): row for row in balls}
    control = {int(row["source_frame"]): row for row in controls}
    findings = [dict(release=_endpoint_data(event["release_frame"], ball, control, refs, event, "release"),
                     reception=_endpoint_data(event["reception_frame"], ball, control, refs, event, "reception"),
                     related_candidates=event["related_candidates"], matched_pass=event["matched_pass"])
                for event in events]
    metrics = {key: report["review"][key] for key in ("reference_passes", "true_positives", "false_positives",
                                                       "missed_passes", "precision", "recall")}
    return ball, dict(events=findings, passes=metrics, coverage=report["coverage"])


def _compare(runs, destination, clip, record):
    manifests = {mode: tactical_report._load_run(destination / mode) for mode in ("off", "on")}
    off, schedule, pitch, _ = manifests["off"]
    on, _, _, _ = manifests["on"]
    provenance = off["provenance"]["ball_tracking"]
    changed = dict(on["provenance"]["ball_tracking"])
    retry = changed.pop("crop_retry")
    if ("crop_retry" in provenance or changed != provenance or off["sampling"] != on["sampling"]
            or off["source_video"] != on["source_video"] or off["mapping_quality"] != on["mapping_quality"]
            or off["files"]["tracks.csv"] != on["files"]["tracks.csv"]
            or off["provenance"]["checkpoint_identity"] != on["provenance"]["checkpoint_identity"]):
        raise ValueError(f"The retry comparison changed baseline inputs for {clip}")
    prior = pipeline.load_json(runs / "pass-diagnostic" / clip / "manual-ground" / "run.json")
    if off["files"]["ball.csv"] != prior["files"]["ball.csv"]:
        raise ValueError(f"Retry disabled failed to reproduce the previous diagnostic for {clip}")
    source_sha = off["source_video"]["sha256"]
    refs, _, digest = trace_passes._review(DIAGNOSTIC / f"{clip}-ball-review.json", source_sha, schedule,
                                         provenance["image_size_px"])
    cache = destination / "off" / ".work" / "ball-detections" / provenance["detection_cache_key"]
    raw = {row["source_frame"]: row["detections"] for row in pipeline.iter_cached_detections(cache)}
    balls, findings = {}, {}
    for mode in ("off", "on"):
        folder = destination / mode
        balls[mode], findings[mode] = _export_and_trace(folder, destination / mode / "scoring", refs, raw,
                                                       record / f"{clip}-labels.json", mode, pitch, schedule,
                                                       manifests[mode][0])
    on_rows = balls["on"]
    accepted = [frame for frame, row in on_rows.items() if row["detection_source"] == "crop_retry"]
    attempts = sum(row["retry_attempted"] == "1" for row in on_rows.values())
    if retry["extra_detector_calls"] != attempts or retry["accepted_observations"] != len(accepted):
        raise ValueError(f"Retry counters disagree with ball.csv for {clip}")
    scores = {mode: {frame: _score_frame(ball[frame], label) for frame, label in refs.items()}
              for mode, ball in balls.items()}
    before, after = scores["off"], scores["on"]
    recovered = [frame for frame in refs if after[frame] == "match" and before[frame] != "match"]
    lost = [frame for frame in refs if before[frame] == "match" and after[frame] != "match"]
    false = [frame for frame in refs if after[frame] == "false_association" and before[frame] != "false_association"]
    reviewed = {frame for frame in refs if after[frame] != "unscored"}
    return dict(clip_id=clip, source_video_sha256=source_sha, sampling=off["sampling"],
                detector_cache_key=provenance["detection_cache_key"], height_sha256=provenance["height_annotations_sha256"],
                labels_sha256=digest, retry_disabled_reproduced_ball_csv=True,
                reviewed_visibility=dict(Counter(label["status"] for label in refs.values())),
                crop_retry=retry, accepted_crop_frames=accepted,
                accepted_crop_without_scored_label_frames=sorted(set(accepted) - reviewed),
                reviewed_scores={mode: dict(Counter(scored.values())) for mode, scored in scores.items()},
                recovered_frames=recovered, recovered_directly_by_crop=sorted(set(recovered).intersection(accepted)),
                lost_frames=lost, new_false_association_frames=false, **findings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Local benchmark-runs root from the pass diagnostic")
    parser.add_argument("report", type=Path, help="Path to write the comparison JSON")
    parser.add_argument("--replay", action="store_true", help="Regenerate the paired analyzer runs before scoring")
    args = parser.parse_args()
    clips = []
    try:
        for clip, saved, record in CASES:
            dest = args.runs / "ball-crop-retry" / clip
            heights = args.runs / "pass-diagnostic" / clip / "manual-ground" / "height-input.json"
            if args.replay:
                _replay(args.runs, dest, clip, saved, record, heights)
            clips.append(_compare(args.runs, dest, clip, record))
        report = dict(schema_version=1, match_tolerance_px=trace_passes.MATCH_PX,
                      event_match_tolerance_s=pass_network.MATCH_TOLERANCE_S, clips=clips)
        pipeline.save_json(report, str(args.report.resolve()))
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(args.report)


if __name__ == "__main__":
    main()

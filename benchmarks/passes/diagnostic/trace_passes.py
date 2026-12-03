"""Trace reviewed passes and replay ground-contact evidence with other inputs fixed."""

import argparse
from collections import Counter
from copy import deepcopy
import csv
import math
from pathlib import Path
import shutil
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import ball_tracking
import pass_network
import pipeline
import possession
import tactical_report


MATCH_PX = ball_tracking.POLICY["height_match_px"]
CONTEXT_S = 2 * pass_network.MATCH_TOLERANCE_S
IMAGE_COLUMNS = ("source_frame", "timestamp_s", "image_x_px", "image_y_px", "detection_confidence", "observation_status")
COLUMNS = (
    "pass_release", "pass_reception", "mode", "source_frame", "timestamp_s", "reference_visibility",
    "reference_x_px", "reference_y_px", "reference_height", "raw_candidates", "raw_nearest_error_px",
    "raw_match", "raw_match_confidence", "ball_status", "associated_x_px", "associated_y_px",
    "associated_error_px", "associated_match", "height_status", "pitch_x_m", "pitch_y_m", "mapping_quality",
    "grounded_pitch_match", "control_track_id", "control_team", "control_reason", "control_distance_m", "image_loss",
)


def _rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _review(path, source, schedule, image_size):
    review = pipeline.load_json(path)
    if review.get("schema_version") != 1 or review.get("source_video_sha256") != source:
        raise ValueError("Ball review must use schema 1 and match the saved source SHA-256")
    frames, heights = {}, {}
    for key, label in review["frames"].items():
        frame = int(key)
        status, height = label["status"], label.get("height_status", "unknown")
        if (str(frame) != key or frame not in schedule or status not in {"visible", "occluded", "uncertain"}
                or height not in {"grounded", "airborne", "unknown"}):
            raise ValueError(f"Invalid review label at source frame {key}")
        if status == "visible":
            (center,) = pipeline._landmark_array([label["center_px"]], f"Ball center {key}")
            if not all(0 <= p < limit for p, limit in zip(center, image_size, strict=True)):
                raise ValueError(f"Reviewed ball centre outside the image at {key}")
            if height != "unknown":
                heights[frame] = height, center
        elif "center_px" in label or height != "unknown":
            raise ValueError(f"Only visible balls can have a reviewed centre or height at {key}")
        frames[frame] = label
    return frames, heights, pipeline._identity_key(review)


def _evidence(frame, label, candidates, ball, control, quality, pitch):
    expected = label.get("center_px")
    observed = pipeline._finite_position((ball["image_x_px"], ball["image_y_px"]))
    nearest = []
    if expected is not None:
        for detection in candidates:
            x1, y1, x2, y2 = detection["xyxy"]
            nearest.append((math.dist(expected, ((x1 + x2) / 2, (y1 + y2) / 2)), -detection["confidence"]))
    dx, neg_conf = min(nearest) if nearest else (None, None)
    raw_matches = dx <= MATCH_PX if dx is not None else False
    error = math.dist(expected, observed) if expected is not None and observed is not None else None
    associated = error is not None and error <= MATCH_PX and ball["observation_status"] == "observed"
    grounded, _ = possession._credible_ball(ball, pitch)
    trusted_ground = (associated and grounded is not None and label.get("height_status") == "grounded"
                      and quality in tactical_report.TRUSTED)
    visibility = label.get("status", "unreviewed")
    if visibility == "occluded":
        loss = "occlusion"
    elif visibility == "visible" and not raw_matches:
        loss = "detection"
    elif visibility == "visible" and not associated:
        loss = "association"
    else:
        loss = None
    return dict(source_frame=frame, timestamp_s=float(ball["timestamp_s"]), reference_visibility=visibility,
                reference_x_px=expected[0] if expected else None, reference_y_px=expected[1] if expected else None,
                reference_height=label.get("height_status"), raw_candidates=len(candidates), raw_nearest_error_px=dx,
                raw_match=int(raw_matches) if expected is not None else None,
                raw_match_confidence=-neg_conf if raw_matches else None, ball_status=ball["observation_status"],
                associated_x_px=ball["image_x_px"], associated_y_px=ball["image_y_px"], associated_error_px=error,
                associated_match=int(associated) if expected is not None else None, height_status=ball["height_status"],
                pitch_x_m=ball["pitch_x_m"], pitch_y_m=ball["pitch_y_m"], mapping_quality=quality,
                grounded_pitch_match=int(trusted_ground) if expected is not None else None,
                control_track_id=int(control["track_id"]) if control["track_id"] else None,
                control_team=control["team"], control_reason=control["reason"], control_distance_m=control["nearest_distance_m"],
                image_loss=loss)


def _counts(rows):
    return dict(scheduled=len(rows), reviewed_visible=sum(r["reference_visibility"] == "visible" for r in rows),
                reviewed_occluded=sum(r["reference_visibility"] == "occluded" for r in rows),
                reviewed_grounded=sum(r["reference_height"] == "grounded" for r in rows),
                uncertain_or_unreviewed=sum(r["reference_visibility"] in {"uncertain", "unreviewed"} for r in rows),
                raw_matches=sum(r["raw_match"] == 1 for r in rows),
                associated_matches=sum(r["associated_match"] == 1 for r in rows),
                trusted_ground_matches=sum(r["grounded_pitch_match"] == 1 for r in rows),
                control_reasons=dict(sorted(Counter(r["control_reason"] for r in rows).items())))


def _endpoint(rows, frame, fps, team, track):
    window = [r for r in rows if abs(r["source_frame"] - frame) / fps <= pass_network.MATCH_TOLERANCE_S + 1e-9]
    counts = _counts(window)
    confirmed = [r["source_frame"] for r in window if track is not None and r["control_track_id"] == track
                 and r["control_team"] == team and r["grounded_pitch_match"] == 1]
    failed = next((stage for stage, count in [
        ("visibility", counts["reviewed_visible"]), ("detection", counts["raw_matches"]),
        ("association", counts["associated_matches"]), ("ground_contact", counts["trusted_ground_matches"]),
        ("possession", len(confirmed)),
    ] if not count), None)
    return dict(**counts, reference_track=track, confirmed_frames=confirmed, first_empty_gate=failed)


def _related_candidates(event, candidates, padding):
    start, stop = event["release_frame"], event["reception_frame"]
    related = []
    for row in candidates:
        release = int(row["release_frame"])
        reception = int(row["reception_frame"]) if row["reception_frame"] else None
        passer = int(row["passer_track_id"])
        receiver = int(row["receiver_track_id"]) if row["receiver_track_id"] else None
        in_release_window = abs(release - start) <= padding
        is_pair = passer == event["passer_track_id"] and receiver == event["receiver_track_id"]
        overlaps = reception is not None and release <= stop + padding and reception >= start - padding
        if in_release_window or (is_pair and overlaps):
            related.append(dict(release_frame=release, reception_frame=reception, passer_track_id=passer,
                                receiver_track_id=receiver, status=row["status"], reason=row["reason"],
                                release_within_tolerance=in_release_window, sampled_frames=int(row["sampled_frames"]),
                                observed_ball_frames=int(row["observed_ball_frames"])))
    return related


def _trace(mode, schedule, refs, raw, bundle, pass_report, candidate_rows, pitch):
    manifest, balls, controls = bundle
    ball_by_frame = {int(row["source_frame"]): row for row in balls}
    control_by_frame = {int(row["source_frame"]): row for row in controls}
    quality = manifest["mapping_quality"]
    fps = manifest["sampling"]["source_fps"]
    timeline, events = [], []
    for event in pass_report["review"]["events"]:
        if event["type"] != "pass":
            continue
        start, stop = event["release_frame"], event["reception_frame"]
        padding = math.floor(fps * pass_network.MATCH_TOLERANCE_S + 1e-9)
        context = math.floor(fps * CONTEXT_S + 1e-9)
        rows = []
        for frame in schedule:
            if start - context <= frame <= stop + context:
                entry = _evidence(frame, refs.get(frame, {}), raw[frame], ball_by_frame[frame],
                                  control_by_frame[frame], quality[str(frame)]["status"], pitch)
                rows.append(dict(entry, pass_release=start, pass_reception=stop, mode=mode))
        timeline.extend(rows)
        core = [row for row in rows if start <= row["source_frame"] <= stop]
        first_break = next((dict(frame=row["source_frame"], stage=row["image_loss"])
                            for row in core if row["image_loss"] is not None), None)
        events.append(dict(release_frame=start, reception_frame=stop, first_image_break=first_break,
                           release=_endpoint(rows, start, fps, event["team"], event["passer_track_id"]),
                           reception=_endpoint(rows, stop, fps, event["team"], event["receiver_track_id"]),
                           core=_counts(core), related_candidates=_related_candidates(event, candidate_rows, padding),
                           matched_pass=event["matched_prediction"]))
    return timeline, events


def _replay_ground(run, destination, manifest, schedule, pitch, associated, heights, height_sha):
    destination.mkdir(parents=True, exist_ok=True)
    copied = deepcopy(manifest)
    checkpoint_dir = Path(manifest["provenance"]["run_dir"])
    checkpoint, last = pipeline._load_run_chunks(pipeline._checkpoints(checkpoint_dir), cfg=None)
    if last is None or last.get("run_identity") != manifest["provenance"]["checkpoint_identity"]:
        raise ValueError("Saved homographies do not match the run identity")
    if len(pipeline._export_timing(checkpoint, schedule)) != len(schedule):
        raise ValueError("Saved homographies require a complete schedule")
    shutil.copyfile(run / "tracks.csv", destination / "tracks.csv")
    ball_path = destination / "ball.csv"
    pipeline._write_ball_csv(ball_path, associated, heights, checkpoint["Hs"], manifest["mapping_quality"], pitch)
    copied["files"] = {"tracks.csv": manifest["files"]["tracks.csv"], "ball.csv": {
        "sha256": pipeline._fingerprint(ball_path, "diagnostic ball export")[0], "rows": len(schedule),
    }}
    copied["provenance"]["ball_tracking"]["height_annotations_sha256"] = height_sha
    pipeline.save_json(copied, str(destination / "run.json"))
    return copied


def diagnose(run, event_labels, ball_review, output, *, baseline_heights=None):
    run, output = Path(run).resolve(), Path(output).resolve()
    manual_dir = output / "manual-ground"
    if run in {output, manual_dir}:
        raise ValueError("Use a separate diagnostic output directory")
    manifest, schedule, pitch, _ = tactical_report._load_run(run)
    if manifest["status"] != "complete" or manifest.get("shots"):
        raise ValueError("Pass diagnostic needs a complete continuous saved run")
    provenance = manifest["provenance"]["ball_tracking"]
    if provenance["association"] != ball_tracking.POLICY:
        raise ValueError("Run the diagnostic with the saved ball association policy")
    size = provenance["image_size_px"]
    source = manifest["source_video"]["sha256"]
    refs, manual, review_sha = _review(ball_review, source, schedule, size)
    requested = provenance["height_annotations_sha256"]
    heights, supplied = {}, None
    if baseline_heights is not None:
        heights, supplied = pipeline._read_ball_heights(baseline_heights, source, schedule, size, {})
    if supplied != requested:
        raise ValueError("Provide the exact baseline --baseline-heights file recorded in run.json")
    cache = run / ".work" / "ball-detections" / provenance["detection_cache_key"]
    _, identity, cached_schedule = pipeline._detection_catalog(cache)
    if (cached_schedule != schedule or identity["source_video_sha256"] != source
            or identity["sampling"]["fps"] != manifest["sampling"]["source_fps"]
            or identity["detector"] != provenance["detector"] or identity["weights_sha256"] != provenance["weights_sha256"]):
        raise ValueError("Raw ball cache does not match run provenance")
    records = list(pipeline.iter_cached_detections(cache))
    raw = {row["source_frame"]: row["detections"] for row in records}
    associated = ball_tracking.associate(records, size)
    balls = _rows(run / "ball.csv")
    # First verify the saved baseline reproduces exactly from its cache and unchanged height inputs.
    baseline_rebuilt = _replay_ground(run, output / "baseline-rebuilt", manifest, schedule, pitch, associated, heights, supplied)
    if baseline_rebuilt["files"]["ball.csv"] != manifest["files"]["ball.csv"]:
        raise ValueError("Replaying the original ball inputs did not reproduce the saved baseline")
    # Both runs use the same observed ball rows. Only the reviewed height evidence changes.
    combined = {**heights, **manual}
    height_file = manual_dir / "height-input.json"
    pipeline.save_json(dict(schema_version=1, source_video_sha256=source,
                            frames={str(frame): dict(height_status=label, center_px=point.tolist())
                                    for frame, (label, point) in sorted(combined.items())}), str(height_file))
    height_sha = pipeline._fingerprint(height_file, "combined diagnostic heights")[0]
    changed = _replay_ground(run, manual_dir, manifest, schedule, pitch, associated, combined, height_sha)
    manual_balls = _rows(manual_dir / "ball.csv")
    if any(tuple(base[key] for key in IMAGE_COLUMNS) != tuple(test[key] for key in IMAGE_COLUMNS)
           for base, test in zip(balls, manual_balls, strict=True)):
        raise ValueError("Ground review changed the saved image-space ball association")
    findings, timeline = {}, []
    for mode, directory, metadata, ball_rows in [("baseline", run, manifest, balls),
                                                 ("manual_ground", manual_dir, changed, manual_balls)]:
        stage = output / mode
        controls = possession.export_possession(directory, stage / "possession")
        passes = pass_network.export_pass_network(directory, stage / "possession", stage / "passes", labels_path=event_labels)
        report = pipeline.load_json(passes["summary"])
        rows, events = _trace(mode, schedule, refs, raw, (metadata, ball_rows, _rows(controls["possession"])),
                              report, _rows(passes["passes"]), pitch)
        timeline.extend(rows)
        findings[mode] = dict(review=report["review"], coverage=report["coverage"], events=events)
    report = dict(schema_version=1, clip_id=findings["baseline"]["review"]["clip_id"], source_video_sha256=source,
                  sampling=manifest["sampling"], ball_match_px=MATCH_PX, timeline_context_s=CONTEXT_S,
                  saved_ball_reproduced=True,
                  fixed_image_association=True, baseline_height_frames=len(heights), manual_height_frames=len(manual),
                  diagnostic_ball_review_sha256=review_sha, combined_height_file_sha256=height_sha,
                  cache_key=cache.name, **findings)
    tactical_report._write_csv(output / "timeline.csv", COLUMNS, timeline)
    pipeline.save_json(report, str(output / "report.json"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "event_labels", "ball_review", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--baseline-heights", type=Path)
    args = parser.parse_args(argv)
    try:
        diagnose(args.run, args.event_labels, args.ball_review, args.output, baseline_heights=args.baseline_heights)
    except (ValueError, OSError, KeyError, TypeError, csv.Error) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(args.output / "report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

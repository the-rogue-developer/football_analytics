"""Evaluate exported tracks and saved pitch transforms for one annotated clip."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import pipeline
import shot_timeline


ANNOTATION_SCHEMA_VERSION = 1
REPORT_SCHEMA_VERSION = 3


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _point(value, name):
    if not isinstance(value, list) or len(value) != 2 or not all(map(pipeline._is_finite_number, value)):
        raise ValueError(f"{name} must contain two finite coordinates")
    return np.asarray(value, dtype=float)


def _run_inputs(export_dir, run_dir):
    export_dir = Path(export_dir)
    manifest = pipeline.load_json(export_dir / "run.json")
    schema = manifest["schema_version"]
    if schema not in (1, 2, 3, pipeline.TRACK_EXPORT_SCHEMA_VERSION, pipeline.SHOT_EXPORT_SCHEMA_VERSION):
        raise ValueError("Unsupported export schema version")
    source_hash = manifest["source_video"]["sha256"]
    sampling = manifest["sampling"]
    schedule = pipeline._source_frame_schedule({
        **sampling, "total_frames": sampling["start"] + sampling["n_frames"],
    })
    if len(schedule) != sampling["expected_sampled_frames"]:
        raise ValueError("Export manifest has inconsistent sampled-frame counts")

    provenance = manifest["provenance"]
    run_dir = Path(run_dir if run_dir is not None else provenance["run_dir"])
    data, checkpoint = pipeline._load_run_chunks(pipeline._checkpoints(run_dir), cfg=None)
    if checkpoint is None:
        raise ValueError(f"No saved homography checkpoints in {run_dir}")
    identity = pipeline._saved_identity(checkpoint, run_dir)
    pipeline._verify_identity(identity, {
        "source video": source_hash,
        "frame range": {"start": sampling["start"], "n_frames": sampling["n_frames"],
                        "fps": sampling["source_fps"]},
        "stride": sampling["stride"],
    }, run_dir)
    if identity != provenance["checkpoint_identity"]:
        raise ValueError("Checkpoint identity does not match the track export")
    offsets = pipeline._export_timing(data, schedule)
    if len(offsets) != sampling["processed_sampled_frames"]:
        raise ValueError("Saved frame count does not match the export manifest")
    anchors = pipeline._calibration_anchors(identity)
    if not anchors:
        raise ValueError("The benchmark requires calibration landmarks in the saved run identity")
    anchor_points = np.asarray([point for anchor in anchors for point in anchor["pitch_points"]], dtype=float)
    quality_counts = None
    reported = None
    if schema != 1:
        reported = pipeline._config_object(manifest.get("mapping_quality"), "Export mapping quality")
        if set(reported) != {str(schedule[offset]) for offset in offsets}:
            raise ValueError("Export mapping quality must cover every processed source frame")
        quality_counts = Counter()
    usable = {}
    for offset in offsets:
        frame = schedule[offset]
        matrix = data["Hs"].get(offset)
        if reported is not None:
            entry = pipeline._config_object(reported[str(frame)], f"Mapping quality at frame {frame}")
            quality = pipeline._frame_mapping_quality(matrix, data["mapping_quality"].get(offset),
                                                      entry.get("status") == "excluded")
            if entry != quality:
                raise ValueError(f"Export mapping quality disagrees with the checkpoint at frame {frame}")
            quality_counts[quality["status"]] += 1
            valid = quality["status"] in pipeline.USABLE_MAPPING_QUALITY
        else:
            valid = pipeline._has_pitch_transform(matrix)
        if valid:
            usable[frame] = np.asarray(matrix, dtype=float)
    timing = {schedule[offset]: data["frame_info"][offset]["timestamp_s"] for offset in offsets}
    return manifest, schedule, anchor_points, usable, timing, quality_counts


def _read_tracks(path, expected_hash, timing, schema):
    actual_hash, _ = pipeline._fingerprint(path, "tracks.csv")
    if actual_hash != expected_hash:
        raise ValueError(f"tracks.csv does not match the SHA-256 recorded in run.json: {path}")
    tracks = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = set(pipeline.TRACK_EXPORT_BASE_COLUMNS)
        if schema >= 3:
            required.add("role")
        if schema >= 4:
            required.add("raw_track_id")
        if required - set(reader.fieldnames or ()):
            raise ValueError("tracks.csv is missing required export columns")
        for row in reader:
            frame = int(row["source_frame"])
            if frame not in timing or float(row["timestamp_s"]) != timing[frame]:
                raise ValueError(f"Track frame or timestamp disagrees with saved timing at row {reader.line_num}")
            track_id = int(row["track_id"])
            if track_id in tracks[frame]:
                raise ValueError(f"Duplicate exported track ID {track_id} at source frame {frame}")
            foot = pipeline._finite_position((row["image_x_px"], row["image_y_px"]))
            if foot is None:
                raise ValueError(f"Invalid exported image foot position at row {reader.line_num}")
            role = row.get("role", pipeline.UNKNOWN_KIT_LABEL)
            if role not in pipeline.KIT_ROLES:
                raise ValueError(f"Invalid exported role at row {reader.line_num}")
            tracks[frame][track_id] = (row["team"], foot, role)
    return tracks


def _read_annotations(path, source_hash, schedule, anchor_points):
    spec = pipeline._config_object(pipeline.load_json(path), "Annotations")
    if spec.get("schema_version") != ANNOTATION_SCHEMA_VERSION:
        raise ValueError("Unsupported annotation schema version")
    clip_id = pipeline._config_text(spec.get("clip_id"), "clip_id")
    if spec.get("source_video_sha256") != source_hash:
        raise ValueError("Annotation source video SHA-256 does not match run.json")
    frames = pipeline._config_object(spec.get("frames"), "Annotation frames")
    parsed = {}
    for key, frame in frames.items():
        if not key.isascii() or not key.isdecimal() or str(int(key)) != key or int(key) not in schedule:
            raise ValueError(f"Annotation source frame {key!r} is outside the sampling schedule")
        label = pipeline._config_object(frame, f"Source frame {key}")
        landmarks, players = [], {}
        for kind in ("landmarks", "players"):
            if kind in label and not isinstance(label[kind], list):
                raise ValueError(f"{kind} must be a list at source frame {key}")
        for value in label.get("landmarks", []):
            item = pipeline._config_object(value, f"Landmark at source frame {key}")
            image = _point(item.get("image_xy"), f"Landmark image_xy at source frame {key}")
            pitch = _point(item.get("pitch_xy_m"), f"Landmark pitch_xy_m at source frame {key}")
            if np.any(np.all(np.isclose(anchor_points, pitch, rtol=0, atol=1e-6), axis=1)):
                raise ValueError(f"Landmark at source frame {key} reuses a calibration pitch point")
            landmarks.append((image, pitch))
        for value in label.get("players", []):
            item = pipeline._config_object(value, f"Player at source frame {key}")
            player_id = pipeline._config_text(item.get("player_id"), "player_id")
            if player_id in players:
                raise ValueError(f"Duplicate player ID {player_id!r} at source frame {key}")
            team = item.get("team")
            role = item.get("role")
            if team is not None:
                team = pipeline._config_text(team, "team")
            if role is not None:
                role = pipeline._config_text(role, "role")
                if role not in pipeline.KIT_ROLES - {pipeline.UNKNOWN_KIT_LABEL}:
                    raise ValueError(f"Invalid ground-truth role {role!r} at source frame {key}")
            if team is None and role is None:
                raise ValueError(f"Player {player_id!r} must have a team or role label at source frame {key}")
            foot = _point(item.get("image_xy"), f"Player image_xy at source frame {key}")
            players[player_id] = (team, foot, role)
        parsed[int(key)] = (landmarks, players if "players" in label else None)
    if not any(landmarks for landmarks, _ in parsed.values()) or not any(players for _, players in parsed.values()):
        raise ValueError("Annotate at least one held-out landmark and one player")
    return clip_id, parsed


def _project(matrix, image):
    # Normalize the homography so the horizon check is invariant to its scale.
    projected = (matrix / np.abs(matrix).max()) @ [*image, 1.0]
    if not np.isfinite(projected).all() or abs(projected[2]) <= 1e-12:
        return None
    point = projected[:2] / projected[2]
    return point if np.isfinite(point).all() else None


def _match_players(players, tracks, max_px):
    if not players or not tracks:
        return []
    player_ids, track_ids = sorted(players), sorted(tracks)
    truth = np.asarray([players[player][1] for player in player_ids])
    found = np.asarray([tracks[track][1] for track in track_ids])
    distances = np.linalg.norm(truth[:, None] - found[None, :], axis=2)
    allowed = distances <= max_px
    # An invalid edge costs more than the sum of all valid edges in an assignment.
    cost = np.where(allowed, distances / max_px, min(distances.shape) + 1)
    rows, columns = linear_sum_assignment(cost)
    return [(player_ids[row], track_ids[col]) for row, col in zip(rows, columns) if allowed[row, col]]


def _classification_metrics(counts, include_unknown):
    metrics = {"correct": counts["correct"], "matched": counts["matched"],
               "accuracy": _ratio(counts["correct"], counts["matched"])}
    if include_unknown:
        metrics.update(annotated=counts["annotated"], unknown=counts["unknown"],
                       unknown_rate=_ratio(counts["unknown"], counts["matched"]))
    return metrics


def evaluate_clip(export_dir, annotations_path, *, run_dir=None, max_match_px=25.0):
    """Return per-clip metrics using image-space matching and held-out landmarks."""
    max_match_px = pipeline._config_number(max_match_px, "max_match_px")
    if max_match_px <= 0:
        raise ValueError("max_match_px must be positive")
    manifest, schedule, anchors, usable, timing, quality_counts = _run_inputs(export_dir, run_dir)
    shots = shot_timeline.from_manifest(manifest, schedule)
    by_frame = shot_timeline.by_frame(shots, schedule)
    source_hash = manifest["source_video"]["sha256"]
    clip_id, annotations = _read_annotations(annotations_path, source_hash, schedule, anchors)
    schema = manifest["schema_version"]
    tracks = _read_tracks(Path(export_dir) / "tracks.csv", manifest["files"]["tracks.csv"]["sha256"], timing, schema)

    errors, last_track = [], {}
    landmark_frames = landmark_count = player_frames = players_count = candidates = 0
    matched = comparisons = switches = 0
    classification = {"team": Counter(), "role": Counter()}
    for frame, (landmarks, players) in sorted(annotations.items()):
        shot = by_frame.get(frame)
        if shot is not None and shot["kind"] != shot_timeline.WIDE:
            continue
        landmark_frames += bool(landmarks)
        landmark_count += len(landmarks)
        if frame in usable:
            for image, pitch in landmarks:
                projected = _project(usable[frame], image)
                if projected is not None:
                    error = float(np.linalg.norm(projected - pitch))
                    if np.isfinite(error):
                        errors.append(error)
        if players is None:
            continue
        player_frames += 1
        players_count += len(players)
        frame_tracks = tracks.get(frame, {})
        candidates += len(frame_tracks)
        matches = _match_players(players, frame_tracks, max_match_px)
        matched += len(matches)
        for name, column in (("team", 0), ("role", 2)):
            counts = classification[name]
            counts["annotated"] += sum(truth[column] is not None for truth in players.values())
            for player_id, track_id in matches:
                expected = players[player_id][column]
                if expected is not None:
                    found = frame_tracks[track_id][column]
                    counts["matched"] += 1
                    counts["correct"] += found == expected
                    counts["unknown"] += found == pipeline.UNKNOWN_KIT_LABEL
        for player_id, track_id in matches:
            key = (shot["start_source_frame"], player_id) if shot is not None else player_id
            if key in last_track:
                comparisons += 1
                switches += last_track[key] != track_id
            last_track[key] = track_id

    mapping = {"scheduled_frames": len(schedule), "processed_frames": len(timing),
               "usable_frames": len(usable), "coverage": _ratio(len(usable), len(schedule))}
    if quality_counts is not None:
        mapping["quality_counts"] = dict(sorted(quality_counts.items()))
    if shots:
        coverage = manifest["shot_coverage"]
        mapping.update(coverage, coverage=coverage["usable_frame_fraction"],
                       excluded_annotation_frames=sum(by_frame[frame]["kind"] != shot_timeline.WIDE
                                                      for frame in annotations))
    report = {
        "schema_version": schema if schema < 3 else REPORT_SCHEMA_VERSION,
        "clip_id": clip_id,
        "source_video_sha256": source_hash,
        "sampling": manifest["sampling"],
        "max_match_px": max_match_px,
        "mapping": mapping,
        "pitch": {"annotated_frames": landmark_frames, "annotations": landmark_count,
                  "projected": len(errors), "projection_coverage": _ratio(len(errors), landmark_count),
                  "median_error_m": float(np.median(errors)) if errors else None,
                  "p95_error_m": float(np.percentile(errors, 95, method="linear")) if errors else None},
        "tracking": {"annotated_frames": player_frames, "annotated_observations": players_count,
                     "candidate_tracks": candidates, "matched_observations": matched,
                     "unmatched_observations": players_count - matched,
                     "unassigned_tracks": candidates - matched,
                     "match_coverage": _ratio(matched, players_count),
                     "identity_comparisons": comparisons, "id_switches": switches},
        "team": _classification_metrics(classification["team"], include_unknown=schema >= 3),
    }
    if schema >= 3:
        report["role"] = _classification_metrics(classification["role"], include_unknown=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate one annotated saved football clip.")
    parser.add_argument("export_dir", type=Path, help="Directory containing run.json and tracks.csv")
    parser.add_argument("annotations", type=Path, help="Clip annotation JSON")
    parser.add_argument("--run-dir", type=Path, help="Override the saved checkpoint directory in run.json")
    parser.add_argument("--max-match-px", type=float, default=25.0, help="Maximum image-foot distance (default: 25)")
    parser.add_argument("--out", type=Path, help="Write the report to this JSON file instead of stdout")
    args = parser.parse_args(argv)
    try:
        report = evaluate_clip(args.export_dir, args.annotations, run_dir=args.run_dir, max_match_px=args.max_match_px)
        if args.out is None:
            print(json.dumps(report, indent=2, allow_nan=False))
        else:
            pipeline.save_json(report, str(args.out.resolve()))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

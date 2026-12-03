"""Estimate possession from saved ball and player observations."""

import argparse
from collections import Counter, defaultdict
import csv
import io
import math
from pathlib import Path

import numpy as np

import ball_tracking
import pipeline
import tactical_report


UNKNOWN = "unknown"
POLICY = {
    "max_distance_m": 1.75,
    "min_separation_m": 0.50,
    "confirmation_s": 0.12,
    "max_sample_gap_s": 0.20,
    "min_ball_confidence": 0.20,
}
REVIEW_FOOT_TOLERANCE_PX = 25
COLUMNS = (
    "source_frame", "timestamp_s", "track_id", "team", "control_status", "reason",
    "nearest_distance_m", "interval_end_s", "interval_team", "interval_seconds",
)


def _read_ball(run, metadata, frame_info, quality):
    path = run / "ball.csv"
    if metadata is None and not path.exists():
        return {}
    if metadata is None or pipeline._fingerprint(path, "ball export")[0] != metadata["sha256"]:
        raise ValueError("ball.csv does not match the saved run manifest")
    records = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if set(ball_tracking.COLUMNS) - set(reader.fieldnames or ()):
            raise ValueError("ball.csv is missing required columns")
        previous = -1
        for row in reader:
            frame, timestamp = int(row["source_frame"]), float(row["timestamp_s"])
            if (frame <= previous or frame not in quality
                    or not math.isclose(timestamp, frame_info[frame]["timestamp_s"], rel_tol=0, abs_tol=1e-9)
                    or row["observation_status"] not in {"observed", "interpolated", "missing", "uncertain"}
                    or row["height_status"] not in {"grounded", "airborne", UNKNOWN}):
                raise ValueError(f"Inconsistent ball observation at ball.csv row {reader.line_num}")
            records[frame] = row
            previous = frame
    if len(records) != metadata["rows"]:
        raise ValueError("ball.csv row count does not match the saved run")
    return records


def _credible_ball(row, pitch):
    if row is None or row["observation_status"] == "missing":
        return None, "ball_missing"
    if row["observation_status"] != "observed":
        return None, f"ball_{row['observation_status']}"
    if row["height_status"] != "grounded":
        return None, f"height_{row['height_status']}"
    try:
        confidence = float(row["detection_confidence"])
    except (TypeError, ValueError):
        confidence = math.nan
    if not POLICY["min_ball_confidence"] <= confidence <= 1:
        return None, "ball_confidence"
    point = pipeline._finite_position((row["pitch_x_m"], row["pitch_y_m"]))
    if point is None or np.any(point < 0) or np.any(point > pitch):
        return None, "ball_pitch_unavailable"
    return point, None


def _candidate(ball, players, pitch, teams, trusted):
    if not trusted:
        return None, "mapping_unavailable", None
    point, reason = _credible_ball(ball, pitch)
    if point is None:
        return None, reason, None
    ranked = sorted((math.dist(point, position), track, team) for track, team, position in players)
    if not ranked:
        return None, "no_trusted_player", None
    distance, track, team = ranked[0]
    if distance > POLICY["max_distance_m"]:
        return None, "no_player_in_range", distance
    if len(ranked) > 1 and ranked[1][0] - distance < POLICY["min_separation_m"]:
        return None, "competing_players", distance
    if team not in teams:
        return None, "unknown_team", distance
    return (track, team), None, distance


def _estimate(frame_info, quality, ball, players, pitch, teams, end):
    invalid = {frame for frame in frame_info if quality.get(frame) not in tactical_report.TRUSTED}
    resets = {frame for frame, status in quality.items() if status == "calibrated"}
    offsets, times, groups = pipeline._stats_timing((), None, frame_info, invalid, resets)
    gaps = np.diff(times)
    adjacent = ((groups[:-1] >= 0) & (groups[:-1] == groups[1:])
                & (gaps <= POLICY["max_sample_gap_s"] + pipeline._TIME_EPSILON_S))
    rows = []
    pending, since = None, None
    for index, frame in enumerate(offsets):
        now = float(times[index])
        if index and not adjacent[index - 1]:
            pending = None
        candidate, reason, distance = _candidate(ball.get(frame), players.get(frame, ()), pitch, teams, groups[index] >= 0)
        track, team = None, UNKNOWN
        if candidate != pending:
            pending, since = candidate, now
        if candidate is not None:
            if now - since + pipeline._TIME_EPSILON_S >= POLICY["confirmation_s"]:
                track, team = candidate
                reason = "confirmed"
            else:
                reason = "awaiting_confirmation"
        rows.append(dict(source_frame=frame, timestamp_s=now, track_id=track, team=team,
                         control_status="confirmed" if track is not None else UNKNOWN,
                         reason=reason, nearest_distance_m=distance))

    totals = defaultdict(list)
    for index, row in enumerate(rows):
        next_row = rows[index + 1] if index + 1 < len(rows) else None
        stop = next_row["timestamp_s"] if next_row else end
        team = UNKNOWN
        # Credit an interval only when both ends confirm the same player.
        if (next_row and adjacent[index] and row["track_id"] is not None
                and (row["track_id"], row["team"]) == (next_row["track_id"], next_row["team"])):
            team = row["team"]
        elapsed = stop - row["timestamp_s"]
        row.update(interval_end_s=stop, interval_team=team, interval_seconds=elapsed)
        totals[team].append(elapsed)
    return rows, {team: math.fsum(totals[team]) for team in (*teams, UNKNOWN)}


def _fraction(count, total):
    return count / total if total else None


def _score_review(path, source_hash, rows, feet, teams):
    labels = pipeline._config_object(pipeline.load_json(path), "Possession review")
    if labels.get("schema_version") != 1 or labels.get("source_video_sha256") != source_hash:
        raise ValueError("Possession review must use schema 1 and match the source video SHA-256")
    clip_id = pipeline._config_text(labels.get("clip_id"), "clip_id")
    frames = pipeline._config_object(labels.get("frames"), "Possession review frames")
    by_frame = {str(row["source_frame"]): row for row in rows}
    if not frames or frames.keys() - by_frame.keys():
        raise ValueError("Possession review needs at least one label and may only use scheduled source frames")
    counts = Counter()
    decisions = []
    for key in sorted(frames, key=int):
        label = pipeline._config_object(frames[key], f"Possession review frame {key}")
        status = label.get("status")
        row = by_frame[key]
        predicted = row["track_id"]
        expected_track, expected_team = None, None
        counts["unknown"] += predicted is None
        if status == "controlled":
            expected_team = pipeline._config_text(label.get("team"), f"Reviewed team at frame {key}")
            if expected_team not in teams:
                raise ValueError(f"Reviewed team at frame {key} must be a configured team")
            (foot,) = pipeline._landmark_array([label.get("controller_foot_px")], f"Reviewed foot at frame {key}")
            nearest = min(((math.dist(foot, xy), track) for track, xy in feet.get(int(key), {}).items()), default=None)
            if nearest is not None and nearest[0] <= REVIEW_FOOT_TOLERANCE_PX:
                expected_track = nearest[1]
            counts["controlled"] += 1
            counts["controlled_claimed"] += predicted is not None
            counts["correct_team"] += row["team"] == expected_team
            counts["matched_controller"] += expected_track is not None
            counts["correct_track"] += predicted is not None and predicted == expected_track
        elif status == "no_control":
            counts["no_control"] += 1
            counts["false_claim_on_no_control"] += predicted is not None
        elif status == "uncertain":
            counts["uncertain"] += 1
        else:
            raise ValueError(f"Invalid possession review status at frame {key}")
        decisions.append(dict(source_frame=int(key), reference_status=status, reference_team=expected_team,
                              reference_matched_track_id=expected_track, track_id=predicted,
                              team=row["team"], reason=row["reason"]))

    controlled, claimed = counts["controlled"], counts["controlled_claimed"]
    return dict(clip_id=clip_id, labels_sha256=pipeline._identity_key(labels), reviewed_frames=len(frames),
                reference_controlled_frames=controlled, reference_no_control_frames=counts["no_control"],
                uncertain_reference_frames=counts["uncertain"], unknown_frames=counts["unknown"],
                unknown_fraction=_fraction(counts["unknown"], len(frames)),
                unknown_on_controlled_frames=controlled - claimed, claimed_on_controlled_frames=claimed,
                correct_team_frames=counts["correct_team"], correct_track_frames=counts["correct_track"],
                image_matched_controller_frames=counts["matched_controller"],
                team_accuracy_on_claims=_fraction(counts["correct_team"], claimed),
                track_accuracy_on_claims=_fraction(counts["correct_track"], claimed),
                team_accuracy_on_all_controlled=_fraction(counts["correct_team"], controlled),
                false_claims_on_no_control_frames=counts["false_claim_on_no_control"],
                controller_foot_tolerance_px=REVIEW_FOOT_TOLERANCE_PX, frames=decisions)


def export_possession(run_dir, output_dir, *, labels_path=None):
    """Write per-frame control and coverage from saved CSVs, without video or inference."""
    run, output = Path(run_dir), Path(output_dir)
    manifest, schedule, pitch, teams = tactical_report._load_run(run)
    sampling = manifest["sampling"]
    fps = sampling["source_fps"]
    frame_info = {frame: pipeline._frame_info(frame, fps) for frame in schedule}
    quality = {int(frame): value["status"] for frame, value in manifest["mapping_quality"].items()}
    files = manifest["files"]
    ball = _read_ball(run, files.get("ball.csv"), frame_info, quality)
    players, feet = defaultdict(list), defaultdict(dict)
    for frame, track, row in tactical_report._read_track_rows(run / "tracks.csv", files["tracks.csv"], frame_info, quality):
        if row["role"] not in {"player", "goalkeeper", UNKNOWN} or row["team"] == "other":
            continue
        point = tactical_report._mapped_position(row, pitch)
        if point is not None:
            players[frame].append((track, row["team"], point))
        if labels_path is not None:
            foot = pipeline._finite_position((row.get("image_x_px"), row.get("image_y_px")))
            if foot is not None:
                feet[frame][track] = foot

    start = schedule.start / fps
    end = schedule.stop / fps
    duration = end - start
    rows, totals = _estimate(frame_info, quality, ball, players, pitch, teams, end)
    known = math.fsum(totals[team] for team in teams)
    source_hash = manifest["source_video"]["sha256"]
    summary = {
        "schema_version": 1, "source_video_sha256": source_hash, "sampling": sampling, "policy": POLICY,
        "input_files": {name: files[name] for name in ("tracks.csv", "ball.csv") if name in files},
        "window": dict(start_s=start, end_exclusive_s=end, duration_s=duration, sampled_frames=len(schedule)),
        "teams": {team: dict(seconds=totals[team], fraction_of_window=totals[team] / duration) for team in teams},
        "known_seconds": known, "unknown_seconds": totals[UNKNOWN],
        "time_coverage": known / duration, "unknown_time_fraction": totals[UNKNOWN] / duration,
        "confirmed_frames": sum(row["track_id"] is not None for row in rows),
        "frame_reasons": dict(sorted(Counter(row["reason"] for row in rows).items())),
    }
    if labels_path is not None:
        summary["review"] = _score_review(labels_path, source_hash, rows, feet, teams)

    table, report = output / "possession.csv", output / "possession.json"
    if labels_path is not None and Path(labels_path).resolve() in {table.resolve(), report.resolve()}:
        raise ValueError("Choose a different path for the independent possession labels")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    with pipeline._chunk_write_lock(output):
        pipeline._atomic_write(str(table), lambda handle: handle.write(buffer.getvalue().encode("utf-8")))
        pipeline.save_json(summary, str(report))
    return {"possession": table, "summary": report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Saved analyzer directory containing run.json, tracks.csv and ball.csv")
    parser.add_argument("output_dir", help="Directory for possession.csv and possession.json")
    parser.add_argument("--labels", type=Path, help="Independent possession review JSON for optional scoring")
    args = parser.parse_args(argv)
    try:
        files = export_possession(args.run_dir, args.output_dir, labels_path=args.labels)
    except (ValueError, OSError, KeyError, TypeError, csv.Error) as exc:
        parser.exit(1, f"error: {exc}\n")
    for name, path in files.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

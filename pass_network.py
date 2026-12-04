"""Export evidence-backed pass candidates and directed edges from a saved run."""

import argparse
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import ball_tracking
import pipeline
import possession
import shot_timeline
import tactical_report


POLICY = {
    "min_travel_s": 0.12,
    "max_travel_s": 2.0,
    "max_sample_gap_s": possession.POLICY["max_sample_gap_s"],
    "min_confidence": possession.POLICY["min_ball_confidence"],
    "min_displacement_m": 2.0,
    "max_mean_travel_m_s": 40.0,
    "min_release_separation_m": 2.25,
}
MATCH_TOLERANCE_S = 0.24
FOOT_TOLERANCE_PX = possession.REVIEW_FOOT_TOLERANCE_PX
MAX_SINGLE_TRAVEL_GAP_S = 0.08
GAP_COLUMNS = ("travel_gap_frame", "travel_gap_span_s")
COLUMNS = (
    "release_frame", "release_timestamp_s", "reception_frame", "reception_timestamp_s",
    "passer_track_id", "receiver_track_id", "team", "receiver_team", "status", "reason",
    "duration_s", "sampled_frames", "observed_ball_frames", "min_ball_confidence",
    "max_image_speed_px_s", "ground_displacement_m", "passer_separation_m",
    "release_distance_m", "reception_distance_m",
)
EDGE_COLUMNS = ("team", "passer_track_id", "receiver_track_id", "pass_count")


def _confirmed(row):
    if row["control_status"] == "confirmed":
        return row["track_id"], row["team"]
    return None


def _read_control(directory, manifest, frame_info):
    report = pipeline.load_json(directory / "possession.json")
    expected = {name: manifest["files"][name] for name in ("tracks.csv", "ball.csv") if name in manifest["files"]}
    if (report.get("schema_version") != 1 or report.get("sampling") != manifest["sampling"]
            or report.get("source_video_sha256") != manifest["source_video"]["sha256"]
            or report.get("shots") != manifest.get("shots")
            or report.get("input_files") != expected):
        raise ValueError("Possession export is for a different saved run. Regenerate it with possession.py")
    rows = []
    with (directory / "possession.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if set(possession.COLUMNS) - set(reader.fieldnames or ()):
            raise ValueError("possession.csv is missing required columns")
        for row in reader:
            frame, timestamp = int(row["source_frame"]), float(row["timestamp_s"])
            if frame not in frame_info or not math.isclose(frame_info[frame]["timestamp_s"], timestamp,
                                                            rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"Invalid source frame or timestamp at possession.csv row {reader.line_num}")
            status, track = row["control_status"], row["track_id"]
            if not ((status == "confirmed" and track) or (status == possession.UNKNOWN and not track
                                                          and row["team"] == possession.UNKNOWN)):
                raise ValueError(f"Invalid control state at possession.csv row {reader.line_num}")
            rows.append(dict(source_frame=frame, timestamp_s=timestamp, track_id=int(track) if track else None,
                             team=row["team"], control_status=status))
    if [row["source_frame"] for row in rows] != list(frame_info):
        raise ValueError("possession.csv must contain every scheduled frame exactly once in order")
    return rows


def _ball_image(row, size):
    if row is None or row["observation_status"] != "observed":
        return None
    try:
        confidence = float(row["detection_confidence"])
    except (TypeError, ValueError):
        return None
    point = pipeline._finite_position((row["image_x_px"], row["image_y_px"]))
    if (POLICY["min_confidence"] <= confidence <= 1 and size is not None
            and point is not None and (point >= 0).all() and (point < size).all()):
        return point, confidence
    return None


def _transitions(control):
    release = None
    for index, row in enumerate(control):
        if _confirmed(row) is None:
            continue
        if release is not None and (index != release + 1 or _confirmed(control[release]) != _confirmed(row)):
            yield release, index
        release = index
    if release is not None and release < len(control) - 1:
        yield release, None


def _assess(control, start, stop, quality, images, ground, players, distances, size, *, missing_frames=()):
    first = control[start]
    last = control[stop] if stop is not None else None
    span = control[start:stop + 1] if stop is not None else control[start:]
    frames = [row["source_frame"] for row in span]
    start_frame, end_frame = frames[0], frames[-1]
    times = [row["timestamp_s"] for row in span]
    observed = [(times[index], *images[frame]) for index, frame in enumerate(frames) if frame in images]
    duration = times[-1] - times[0] if last else None
    event = dict(release_frame=start_frame, release_timestamp_s=times[0],
                 reception_frame=end_frame if last else None, reception_timestamp_s=times[-1] if last else None,
                 passer_track_id=first["track_id"], receiver_track_id=last["track_id"] if last else None,
                 team=first["team"], receiver_team=last["team"] if last else None,
                 duration_s=duration, sampled_frames=len(span), observed_ball_frames=len(observed),
                 min_ball_confidence=min((sample[2] for sample in observed), default=None),
                 release_distance_m=distances[start_frame], reception_distance_m=distances[end_frame] if last else None)

    def decision(status, reason):
        return dict(event, status=status, reason=reason)

    if last is None:
        return decision("unresolved", "no_confirmed_reception")
    if first["track_id"] == last["track_id"]:
        return decision("rejected", "same_player")
    if duration > POLICY["max_travel_s"] + pipeline._TIME_EPSILON_S:
        return decision("unresolved", "reception_too_late")
    if (any(quality.get(frame) not in tactical_report.TRUSTED for frame in frames)
            or any(quality[frame] == "calibrated" for frame in frames[1:])):
        return decision("unresolved", "mapping_boundary")
    gaps = np.diff(times)
    if max(gaps) > POLICY["max_sample_gap_s"] + pipeline._TIME_EPSILON_S:
        return decision("unresolved", "ball_observation_gap")
    travel_gap = None
    if len(observed) != len(span):
        if len(observed) != len(span) - 1:
            return decision("unresolved", "ball_observation_gap")
        index = next(i for i, frame in enumerate(frames) if frame not in images)
        if index in (0, len(frames) - 1) or frames[index] not in missing_frames:
            return decision("unresolved", "ball_observation_gap")
        bridge = times[index + 1] - times[index - 1]
        if bridge > MAX_SINGLE_TRAVEL_GAP_S + pipeline._TIME_EPSILON_S:
            return decision("unresolved", "ball_observation_gap")
        travel_gap = frames[index], bridge
    if len(span) < 3 or duration + pipeline._TIME_EPSILON_S < POLICY["min_travel_s"]:
        return decision("unresolved", "insufficient_travel_samples")
    segments = [(left[1], right[1], right[0] - left[0]) for left, right in zip(observed, observed[1:])]
    event["max_image_speed_px_s"] = max(math.dist(left, right) / dt for left, right, dt in segments)
    if any(not ball_tracking._plausible(left, right, dt, math.hypot(*size)) for left, right, dt in segments):
        return decision("unresolved", "implausible_image_travel")
    if travel_gap is not None:
        event.update(zip(GAP_COLUMNS, travel_gap))
    if first["team"] != last["team"]:
        return decision("rejected", "opposing_team")
    displacement = math.dist(ground[start_frame], ground[end_frame])
    event["ground_displacement_m"] = displacement
    if displacement < POLICY["min_displacement_m"] or displacement / duration > POLICY["max_mean_travel_m_s"]:
        return decision("unresolved", "implausible_pitch_displacement")
    passer = players.get(end_frame, {}).get(first["track_id"])
    if passer is None:
        return decision("unresolved", "passer_not_visible_at_reception")
    separation = math.dist(passer[1], ground[end_frame])
    event["passer_separation_m"] = separation
    if separation < POLICY["min_release_separation_m"]:
        return decision("unresolved", "passer_still_near_ball")
    return decision("accepted", "confirmed_release_travel_reception")


def _match_foot(label, key, frame, feet):
    (foot,) = pipeline._landmark_array([label.get(key)], f"{key} at source frame {frame}")
    ranked = sorted((math.dist(foot, point), track) for track, point in feet.get(frame, {}).items())
    if ranked and ranked[0][0] <= FOOT_TOLERANCE_PX and (len(ranked) == 1 or ranked[0][0] < ranked[1][0]):
        return ranked[0][1]
    return None


def _score(labels, source, schedule, fps, events, feet, teams, shot_by_frame):
    labels = pipeline._config_object(labels, "Pass review")
    if (labels.get("schema_version") != 1 or labels.get("source_video_sha256") != source
            or labels.get("window") != dict(start=schedule.start, stop_exclusive=schedule.stop, stride=schedule.step)
            or labels.get("event_match_tolerance_s") != MATCH_TOLERANCE_S):
        raise ValueError("Pass labels must use schema 1 and match the source, full schedule and event tolerance")
    clip = pipeline._config_text(labels.get("clip_id"), "Pass review clip_id")
    references = labels.get("events")
    if not isinstance(references, list) or not references:
        raise ValueError("Pass review requires a non-empty events list")
    excluded = []
    for item in labels.get("uncertain_release_ranges", []):
        item = pipeline._config_object(item, "Uncertain release range")
        begin = pipeline._config_integer(item.get("start"), "Uncertain release start", schedule.start)
        end = pipeline._config_integer(item.get("stop_exclusive"), "Uncertain release end", begin + 1)
        if end > schedule.stop:
            raise ValueError("Uncertain release range extends outside the review window")
        excluded.append(range(begin, end))
    reviews, passes, seen = [], [], set()
    for label in references:
        label = pipeline._config_object(label, "Pass review event")
        kind = label.get("type")
        release = pipeline._config_integer(label.get("release_frame"), "Review release frame", 0)
        reception = pipeline._config_integer(label.get("reception_frame"), "Review reception frame", 0)
        team, receiver_team = label.get("team"), label.get("receiver_team")
        if (kind not in {"pass", "turnover"} or release not in schedule or reception not in schedule
                or release >= reception or team not in teams or receiver_team not in teams
                or (team == receiver_team) != (kind == "pass") or (kind, release, reception) in seen
                or any(release in span for span in excluded)):
            raise ValueError(f"Invalid or duplicate reviewed event at source frames {release}–{reception}")
        if shot_by_frame and (shot_by_frame[release] is not shot_by_frame[reception]
                              or shot_by_frame[release]["kind"] != shot_timeline.WIDE):
            raise ValueError("A reviewed pass or turnover must stay within a wide shot")
        seen.add((kind, release, reception))
        review = dict(type=kind, release_frame=release, reception_frame=reception, team=team,
                      passer_track_id=_match_foot(label, "passer_foot_px", release, feet),
                      receiver_track_id=_match_foot(label, "receiver_foot_px", reception, feet),
                      matched_prediction=None)
        reviews.append(review)
        if kind == "pass":
            passes.append(review)
    invalid = 1 + min(len(passes), len(events)) * (2 * MATCH_TOLERANCE_S + 1)
    costs = np.full((len(passes), len(events)), float(invalid))
    for i, reference in enumerate(passes):
        for j, predicted in enumerate(events):
            keys = ("team", "passer_track_id", "receiver_track_id")
            errors = [abs(predicted[key] - reference[key]) / fps for key in ("release_frame", "reception_frame")]
            if all(reference[key] == predicted[key] for key in keys) and max(errors) <= MATCH_TOLERANCE_S + 1e-9:
                costs[i, j] = sum(errors)
    matched_predictions = set()
    for i, j in zip(*linear_sum_assignment(costs)):
        if costs[i, j] < invalid:
            passes[i]["matched_prediction"] = {key: events[j][key] for key in ("release_frame", "reception_frame")}
            matched_predictions.add(j)
    excluded_predictions = [event["release_frame"] for index, event in enumerate(events)
                            if index not in matched_predictions and any(event["release_frame"] in span for span in excluded)]
    matches = len(matched_predictions)
    scored = len(events) - len(excluded_predictions)
    return dict(clip_id=clip, labels_sha256=pipeline._identity_key(labels), event_match_tolerance_s=MATCH_TOLERANCE_S,
                player_foot_match_tolerance_px=FOOT_TOLERANCE_PX, reference_passes=len(passes),
                reference_turnovers=len(reviews) - len(passes), accepted_predictions=len(events),
                scored_accepted_predictions=scored, excluded_prediction_release_frames=excluded_predictions,
                both_players_matched=sum(row["passer_track_id"] is not None and row["receiver_track_id"] is not None
                                         for row in passes), true_positives=matches,
                false_positives=scored - matches, missed_passes=len(passes) - matches,
                precision=possession._fraction(matches, scored), recall=possession._fraction(matches, len(passes)),
                events=reviews)


def export_pass_network(run_dir, possession_dir, output_dir, *, labels_path=None, allow_single_travel_gap=False):
    """Read verified exports and write passes.csv, pass_network.csv and passes.json."""
    run, output = Path(run_dir), Path(output_dir)
    manifest, schedule, pitch, teams = tactical_report._load_run(run)
    shots = manifest.get("shots", ())
    shot_by_frame = shot_timeline.by_frame(shots, schedule)
    fps = manifest["sampling"]["source_fps"]
    frame_info = {frame: pipeline._frame_info(frame, fps) for frame in schedule}
    quality = {int(frame): value["status"] for frame, value in manifest["mapping_quality"].items()}
    control = _read_control(Path(possession_dir), manifest, frame_info)
    files = manifest["files"]
    ball = possession._read_ball(run, files.get("ball.csv"), frame_info, quality, shot_by_frame=shot_by_frame)
    missing_frames = ({frame for frame, row in ball.items() if row["observation_status"] == "missing"}
                      if allow_single_travel_gap else ())
    size = pipeline._finite_position((manifest["provenance"].get("ball_tracking") or {}).get("image_size_px"))
    if ball and (size is None or min(size) <= 0):
        raise ValueError("Saved ball provenance requires positive image_size_px")
    images, ground = {}, {}
    for frame, row in ball.items():
        image = _ball_image(row, size)
        if image is None:
            continue
        images[frame] = image
        if quality.get(frame) in tactical_report.TRUSTED:
            point, _ = possession._credible_ball(row, pitch)
            if point is not None:
                ground[frame] = point
    players, feet = defaultdict(dict), defaultdict(dict)
    for frame, track, row in tactical_report._read_track_rows(run / "tracks.csv", files["tracks.csv"], frame_info, quality):
        if frame in shot_by_frame and shot_by_frame[frame]["kind"] != shot_timeline.WIDE:
            continue
        if row["role"] not in {"player", "goalkeeper", possession.UNKNOWN} or row["team"] == "other":
            continue
        point = tactical_report._mapped_position(row, pitch)
        if point is not None:
            players[frame][track] = row["team"], point
        foot = pipeline._finite_position((row.get("image_x_px"), row.get("image_y_px")))
        if foot is not None:
            feet[frame][track] = foot
    eligible = {frame: [(track, team, point) for track, (team, point) in observations.items()]
                for frame, observations in players.items()}
    expected_control, control_time = possession._estimate(frame_info, quality, ball, eligible, pitch, teams,
                                                          schedule.stop / fps, shots=shots, fps=fps)
    distances = {}
    for saved, expected in zip(control, expected_control, strict=True):
        frame = saved["source_frame"]
        if _confirmed(saved) != _confirmed(expected):
            raise ValueError(f"Control contradicts saved observations at source frame {frame}. Rerun possession.py")
        if _confirmed(saved) is not None:
            distances[frame] = expected["nearest_distance_m"]

    events = []
    for shot, group in shot_timeline.split_frames(control, shots):
        if shot is not None and shot["kind"] != shot_timeline.WIDE:
            continue
        rows = list(group)
        for start, stop in _transitions(rows):
            event = _assess(rows, start, stop, quality, images, ground, players, distances, size,
                            missing_frames=missing_frames)
            if shot is not None:
                event.update(shot_timeline.csv_fields(shot))
            events.append(event)
    accepted = [event for event in events if event["status"] == "accepted"]
    counts = Counter((event["team"], event["passer_track_id"], event["receiver_track_id"]) for event in accepted)
    edges = [dict(zip(EDGE_COLUMNS, (*edge, count))) for edge, count in sorted(counts.items())]
    coverage = dict(sampled_frames=len(schedule))
    eligible_count = len(schedule)
    if shots:
        eligible_count = sum(shot["kind"] == shot_timeline.WIDE for shot in shot_by_frame.values())
        coverage.update(eligible_sampled_frames=eligible_count, excluded_sampled_frames=len(schedule) - eligible_count)
    usable_ball_frames = sum(quality[frame] in tactical_report.TRUSTED for frame in images)
    for name, count in (("credible_ball_image", len(images)), ("credible_ball_image_with_mapping", usable_ball_frames),
                        ("trusted_ground_ball", len(ground)),
                        ("confirmed_possession", len(distances))):
        fraction = possession._fraction(count, eligible_count)
        coverage[name] = dict(frames=count, **{"fraction_of_eligible_schedule" if shots else "fraction_of_schedule": fraction})
    duration = (schedule.stop - schedule.start) / fps
    eligible_duration = shot_timeline.eligible_seconds(shots, schedule.start, schedule.stop, fps) if shots else duration
    known_time = math.fsum(control_time[team] for team in teams)
    coverage["possession_time"] = dict(known_seconds=known_time, unknown_seconds=control_time[possession.UNKNOWN],
                                       window_seconds=duration, fraction_of_window=possession._fraction(known_time, eligible_duration))
    if shots:
        coverage["possession_time"].update(eligible_seconds=eligible_duration, excluded_seconds=duration - eligible_duration)
    summary = dict(schema_version=1, source_video_sha256=manifest["source_video"]["sha256"],
                   input_sha256={"tracks.csv": files["tracks.csv"]["sha256"],
                                 "ball.csv": files.get("ball.csv", {}).get("sha256"),
                                 "possession.csv": pipeline._fingerprint(Path(possession_dir) / "possession.csv", "possession CSV")[0]},
                   sampling=manifest["sampling"], policy=POLICY, coverage=coverage,
                   candidate_counts={status: sum(row["status"] == status for row in events)
                                     for status in ("accepted", "rejected", "unresolved")},
                   candidate_reasons=dict(sorted(Counter(row["reason"] for row in events).items())), directed_edges=len(edges))
    if shots:
        summary["shots"] = shots
    if allow_single_travel_gap:
        summary["policy"] = dict(POLICY, max_single_travel_gap_s=MAX_SINGLE_TRAVEL_GAP_S)
        summary["accepted_with_single_travel_gap"] = sum("travel_gap_frame" in event for event in accepted)
    if labels_path is not None:
        summary["review"] = _score(pipeline.load_json(labels_path), summary["source_video_sha256"],
                                   schedule, fps, accepted, feet, teams, shot_by_frame)
    artifacts = {"passes": output / "passes.csv", "network": output / "pass_network.csv", "summary": output / "passes.json"}
    if labels_path is not None and Path(labels_path).resolve() in {path.resolve() for path in artifacts.values()}:
        raise ValueError("Choose a separate file for the independent pass labels")
    with pipeline._chunk_write_lock(output):
        columns = (*COLUMNS, *shot_timeline.CSV_COLUMNS) if shots else COLUMNS
        if allow_single_travel_gap:
            columns = (*columns, *GAP_COLUMNS)
        tactical_report._write_csv(artifacts["passes"], columns, events)
        tactical_report._write_csv(artifacts["network"], EDGE_COLUMNS, edges)
        pipeline.save_json(summary, str(artifacts["summary"]))
    return artifacts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Saved analyzer directory")
    parser.add_argument("possession_dir", help="Directory containing possession.csv and possession.json")
    parser.add_argument("output_dir", help="Directory for passes.csv, pass_network.csv and passes.json")
    parser.add_argument("--labels", type=Path, help="Independent pass-review JSON for optional scoring")
    parser.add_argument("--allow-single-travel-gap", action="store_true",
                        help="Allow one explicitly missing travel sample bracketed within 0.08 s")
    args = parser.parse_args(argv)
    try:
        artifacts = export_pass_network(args.run_dir, args.possession_dir, args.output_dir, labels_path=args.labels,
                                        allow_single_travel_gap=args.allow_single_travel_gap)
    except (ValueError, OSError, KeyError, TypeError, csv.Error) as exc:
        parser.exit(1, f"error: {exc}\n")
    for name, path in artifacts.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

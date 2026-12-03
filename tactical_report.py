"""Generate a coverage-aware tactical report from saved run.json and tracks.csv."""

import argparse
from collections import Counter, defaultdict
import csv
import io
import math
from pathlib import Path

import numpy as np

import pipeline
import shot_timeline


TRUSTED = pipeline.USABLE_MAPPING_QUALITY - {"legacy_unverified"}
SHAPE_COLUMNS = ("team", "source_frame", "timestamp_s", "mapping_quality",
                 "visible_outfield_count", "mapped_outfield_count", "expected_outfield_count",
                 "partial_team", "shape_status", "width_m", "depth_m")
POSITION_COLUMNS = ("team", "track_id", "visible_samples", "valid_samples", "observed_seconds",
                    "position_status", "average_x_m", "average_y_m")
SHAPE_SCOPES = ("full_team", "partial_team", "excess_tracks")
BIN_METRES = 5


def _load_run(run_dir):
    manifest = pipeline.load_json(run_dir / "run.json")
    if manifest.get("schema_version") not in (3, pipeline.TRACK_EXPORT_SCHEMA_VERSION, pipeline.SHOT_EXPORT_SCHEMA_VERSION):
        raise ValueError("Tactical reports need a saved export with mapping quality and roles")
    sampling = manifest["sampling"]
    schedule = pipeline._source_frame_schedule({
        **sampling, "total_frames": sampling["start"] + sampling["n_frames"],
    })
    processed = pipeline._config_integer(sampling["processed_sampled_frames"], "processed_sampled_frames", 0)
    fps = pipeline._config_number(sampling["source_fps"], "source_fps")
    quality = manifest["mapping_quality"]
    if (fps <= 0 or processed > len(schedule) or len(schedule) != sampling["expected_sampled_frames"]
            or set(quality) != {str(frame) for frame in schedule[:processed]}):
        raise ValueError("Saved run mapping quality does not match its source-frame schedule")
    shots = shot_timeline.from_manifest(manifest, schedule)
    if bool(shots) != (manifest["schema_version"] == pipeline.SHOT_EXPORT_SCHEMA_VERSION):
        raise ValueError("Saved run shot timeline does not match the export schema")
    for frame, shot in shot_timeline.by_frame(shots, schedule[:processed]).items():
        if shot["kind"] != shot_timeline.WIDE and quality[str(frame)]["status"] != "excluded":
            raise ValueError(f"Excluded shot has unexpected mapping at source frame {frame}")
    identity = manifest["provenance"].get("checkpoint_identity") or {}
    pitch = pipeline._pitch_dimensions(identity.get("calibration", {}).get("pitch"))
    teams = identity.get("team labels", {}).get("teams")
    if (not isinstance(teams, list) or len(teams) != 2
            or any(not isinstance(team, str) or not team.strip() for team in teams) or teams[0] == teams[1]):
        raise ValueError("Saved run must identify two configured teams")
    return manifest, schedule, pitch, teams


def _read_track_rows(path, metadata, frame_info, quality):
    digest, _ = pipeline._fingerprint(path, "tracks CSV")
    if digest != metadata["sha256"]:
        raise ValueError("tracks.csv does not match the saved run SHA-256")
    seen = set()
    expected_columns = {
        "source_frame", "timestamp_s", "track_id", "team", "role",
        "mapping_status", "mapping_quality", "pitch_x_m", "pitch_y_m",
    }
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if expected_columns - set(reader.fieldnames or ()):
            raise ValueError("tracks.csv is missing required tactical report columns")
        for row in reader:
            try:
                frame, player = int(row["source_frame"]), int(row["track_id"])
                time = float(row["timestamp_s"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid frame, track ID, or timestamp at tracks.csv row {reader.line_num}") from exc
            if (frame not in quality or not math.isclose(time, frame_info[frame]["timestamp_s"],
                                                        rel_tol=0, abs_tol=1e-9)
                    or row["mapping_quality"] != quality[frame] or (frame, player) in seen):
                raise ValueError(f"Inconsistent observation at tracks.csv row {reader.line_num}")
            seen.add((frame, player))
            yield frame, player, row
    if len(seen) != metadata["rows"]:
        raise ValueError("tracks.csv row count does not match the saved run")


def _mapped_position(row, pitch):
    if row["mapping_quality"] in TRUSTED and row["mapping_status"] == "mapped":
        point = pipeline._finite_position((row["pitch_x_m"], row["pitch_y_m"]))
        if point is not None and (point >= 0).all() and (point <= pitch).all():
            return point
    return None


def _read_observations(path, metadata, frame_info, quality, teams, pitch):
    visible = {team: defaultdict(set) for team in teams}
    positions = {team: defaultdict(dict) for team in teams}
    unclassified = Counter()
    for frame, player, row in _read_track_rows(path, metadata, frame_info, quality):
        team = row["team"]
        if team not in visible:
            continue
        if row["role"] == pipeline.UNKNOWN_KIT_LABEL:
            unclassified[team] += 1
        if row["role"] == "player":
            visible[team][frame].add(player)
            point = _mapped_position(row, pitch)
            if point is not None:
                positions[team][frame][player] = point
    return visible, positions, unclassified


def _shape_row(team, frame, time, quality, visible_count, points, expected, shot):
    count = len(points)
    width = depth = None
    partial = 0 < count < expected if quality in TRUSTED else None
    if shot is not None and shot["kind"] != shot_timeline.WIDE:
        status = "excluded_shot"
    elif quality == "unprocessed":
        status = "unprocessed"
    elif quality not in TRUSTED:
        status = "mapping_unavailable"
    elif count < 2:
        status = "insufficient_observations"
    else:
        depth, width = np.ptp(list(points.values()), axis=0).tolist()
        status = "partial_team" if partial else ("full_team" if count == expected else "excess_tracks")
    return dict(team=team, source_frame=frame, timestamp_s=time, mapping_quality=quality,
                visible_outfield_count=visible_count if status not in {"unprocessed", "excluded_shot"} else None,
                mapped_outfield_count=count if status not in {"unprocessed", "excluded_shot"} else None,
                expected_outfield_count=expected, partial_team=partial,
                shape_status=status, width_m=width, depth_m=depth,
                **(shot_timeline.csv_fields(shot) if shot is not None else {}))


def _team_metrics(team, schedule, times, intervals, quality, visible, positions, expected, bins, shot_by_frame):
    shapes = [_shape_row(team, f, t, quality.get(f, "unprocessed"), len(visible.get(f, ())),
                         positions.get(f, {}), expected, shot_by_frame.get(f)) for f, t in zip(schedule, times, strict=True)]
    moments = defaultdict(lambda: np.zeros(3))
    shape_totals = {scope: np.zeros(3) for scope in SHAPE_SCOPES}
    points, weights = [], []
    observed_slots = 0.0
    for left, seconds in enumerate(intervals):
        if not seconds:
            continue
        before, after = (positions.get(f, {}) for f in schedule[left:left + 2])
        shared = before.keys() & after.keys()
        observed_slots += seconds * min(len(shared), expected)
        for player in sorted(shared):
            first, last = before[player], after[player]
            moments[player] += seconds * np.r_[1, (first + last) / 2]
            points.extend((first, last))
            weights.extend((seconds / 2, seconds / 2))
        start, end = shapes[left:left + 2]
        scope = start["shape_status"]
        # Comparing extents over time requires the same tracked cohort at both ends.
        if scope in shape_totals and before.keys() == after.keys():
            shape_totals[scope] += seconds * np.array([
                1, (start["width_m"] + end["width_m"]) / 2, (start["depth_m"] + end["depth_m"]) / 2,
            ])
    seen = Counter(player for ids in visible.values() for player in ids)
    valid = Counter(player for sample in positions.values() for player in sample)
    averages = []
    for player, count in sorted(seen.items()):
        seconds, x, y = map(float, moments[player])
        averages.append(dict(team=team, track_id=player, visible_samples=count, valid_samples=valid[player],
                             observed_seconds=seconds, position_status="ok" if seconds else "insufficient_observations",
                             average_x_m=x / seconds if seconds else None, average_y_m=y / seconds if seconds else None))
    xy = np.asarray(points).reshape(-1, 2)
    heatmap, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=bins, weights=weights)
    summaries = {}
    for scope, totals in shape_totals.items():
        seconds, width, depth = map(float, totals)
        summaries[scope] = dict(
            usable_samples=sum(row["shape_status"] == scope for row in shapes),
            observed_seconds=seconds, status="ok" if seconds else "insufficient_observations",
            mean_width_m=width / seconds if seconds else None,
            mean_depth_m=depth / seconds if seconds else None,
        )
    return shapes, averages, heatmap.T, summaries, observed_slots


def _plot(shapes, averages, heatmaps, summary):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 9), layout="constrained")
    axes = figure.subplots(3, len(heatmaps), squeeze=False, sharey="row")
    x_bins, y_bins = summary["heatmap"]["x_edges_m"], summary["heatmap"]["y_edges_m"]
    maximum = max(grid.max() for grid in heatmaps.values())
    coverage = summary["mapping"]
    denominator = coverage.get("eligible_seconds", coverage["scheduled_seconds"])
    figure.suptitle(f"Tactical report  |  Usable mapping {coverage['usable_seconds']:.2f} / {denominator:.2f} s", fontsize=15)
    for column, (team, grid) in enumerate(heatmaps.items()):
        pitch, shape, counts = axes[:, column]
        heat = pitch.pcolormesh(x_bins, y_bins, grid, cmap="YlGnBu", vmin=0, vmax=maximum or 1)
        slots = summary["teams"][team]["outfield_slot_coverage"]
        slot_label = f"{slots:.1%} outfield coverage" if slots is not None else "No elapsed time"
        pitch.axvline(x_bins[-1] / 2, color="grey", linewidth=0.65)
        pitch.set(xlabel="Pitch length (m)", ylabel="Pitch width (m)", aspect="equal", title=f"{team}  |  {slot_label}")
        positions = [row for row in averages[team] if row["position_status"] == "ok"]
        if positions:
            pitch.scatter([p["average_x_m"] for p in positions], [p["average_y_m"] for p in positions],
                          marker="+", color="#db3828", label="Track mean", s=28)
            pitch.legend(loc="upper right", fontsize=8)
        else:
            pitch.text(0.5, 0.5, "Insufficient observed time", ha="center", transform=pitch.transAxes)

        rows = shapes[team]
        for metric, colour in (("width", "#106e89"), ("depth", "#aa4900")):
            for scope, marker in zip(SHAPE_SCOPES, ("o", "x", "^"), strict=True):
                selected = [r for r in rows if r["shape_status"] == scope]
                if selected:
                    shape.scatter([r["timestamp_s"] for r in selected], [r[f"{metric}_m"] for r in selected],
                                  s=14, marker=marker, color=colour, label=f"{metric.title()} · {scope.replace('_', ' ')}")
        if shape.collections:
            shape.legend(loc="best", fontsize=7)
        else:
            shape.text(0.5, 0.5, "Fewer than two mapped outfield tracks", ha="center", transform=shape.transAxes)
        eligible = [row for row in rows if row["shape_status"] != "excluded_shot"]
        unavailable = sum(r["width_m"] is None for r in eligible)
        shape.set(xlabel="Source time (s)", ylabel="Observed extent (m)",
                  title=f"Shape unavailable on {unavailable}/{len(eligible)} eligible samples")
        times = [r["timestamp_s"] for r in rows]
        for key, style, label in (("visible_outfield_count", "-", "Visible"), ("mapped_outfield_count", ":", "Mapped")):
            counts.step(times, [np.nan if r[key] is None else r[key] for r in rows], where="post", linestyle=style,
                        label=label, linewidth=1.4)
        counts.axhline(rows[0]["expected_outfield_count"], linestyle="--", color="grey", label="Expected")
        counts.set(xlabel="Source time (s)", ylabel="Outfield tracks", ylim=(0, None))
        counts.legend(loc="best", fontsize=8)
        if times[0] != times[-1]:
            shape.set_xlim(times[0], times[-1])
            counts.set_xlim(times[0], times[-1])
    figure.colorbar(heat, ax=list(axes[0]), shrink=0.75, label="Observed player-seconds per cell")
    return figure


def _write_csv(path, columns, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    pipeline._atomic_write(str(path), lambda handle: handle.write(buffer.getvalue().encode("utf-8")))


def generate_report(run_dir, output_dir, *, expected_outfield=10):
    """Read the analyzer CSV and manifest and write four tactical report artifacts."""
    expected = pipeline._config_integer(expected_outfield, "expected_outfield", 2)
    run_dir = Path(run_dir)
    manifest, schedule, pitch, teams = _load_run(run_dir)
    shots = manifest.get("shots", ())
    shot_by_frame = shot_timeline.by_frame(shots, schedule)
    quality = {int(frame): evidence["status"] for frame, evidence in manifest["mapping_quality"].items()}
    frame_info = {f: pipeline._frame_info(f, manifest["sampling"]["source_fps"]) for f in schedule}
    invalid = {f for f in schedule if quality.get(f) not in TRUSTED}
    resets = {f for f, status in quality.items() if status == "calibrated" and f != schedule.start}
    _, times, groups = pipeline._stats_timing((), None, frame_info, invalid, resets)
    usable_intervals = (groups[:-1] >= 0) & (groups[:-1] == groups[1:])
    if shots:
        usable_intervals &= np.array([shot_by_frame[left] is shot_by_frame[right]
                                     for left, right in zip(schedule, schedule[1:])], dtype=bool)
    intervals = np.diff(times) * usable_intervals
    scheduled_seconds = float(times[-1] - times[0])
    mapping_seconds = float(intervals.sum())
    track_file = manifest["files"]["tracks.csv"]
    visible, positions, unclassified = _read_observations(
        run_dir / "tracks.csv", track_file, frame_info, quality, teams, pitch,
    )
    bins = tuple(np.r_[np.arange(0, dimension, BIN_METRES), dimension] for dimension in pitch)
    summary = {
        "schema_version": 1,
        "source_video_sha256": manifest["source_video"]["sha256"],
        "tracks_sha256": track_file["sha256"],
        "sampling": manifest["sampling"],
        "pitch": dict(length_m=pitch[0], width_m=pitch[1]),
        "expected_outfield_per_team": expected,
        "mapping": dict(scheduled_frames=len(schedule), processed_frames=len(quality),
                        usable_frames=len(schedule) - len(invalid), scheduled_seconds=scheduled_seconds,
                        usable_seconds=mapping_seconds,
                        usable_time_fraction=mapping_seconds / scheduled_seconds if scheduled_seconds else None),
        "heatmap": dict(x_edges_m=bins[0].tolist(), y_edges_m=bins[1].tolist(),
                        units="observed_player_seconds", teams={}),
        "teams": {},
    }
    if shots:
        membership = set(schedule) - invalid
        summary["mapping"].update(shot_timeline.coverage(shots, schedule, manifest["sampling"]["source_fps"], membership, resets))
        summary["shots"] = shots
    eligible_seconds = summary["mapping"].get("eligible_seconds", scheduled_seconds)
    shapes, averages, heatmaps = {}, {}, {}
    for team in teams:
        shape, average, grid, metrics, slots = _team_metrics(
            team, schedule, times, intervals, quality, visible[team], positions[team], expected, bins, shot_by_frame,
        )
        shapes[team], averages[team], heatmaps[team] = shape, average, grid
        denominator = expected * eligible_seconds
        summary["teams"][team] = dict(
            visible_outfield_observations=sum(map(len, visible[team].values())),
            mapped_outfield_observations=sum(map(len, positions[team].values())),
            unknown_role_observations=unclassified[team],
            observed_player_seconds=float(grid.sum()), covered_outfield_slot_seconds=slots,
            expected_outfield_slot_seconds=denominator, outfield_slot_coverage=slots / denominator if denominator else None,
            shape_frames_by_status=dict(sorted(Counter(r["shape_status"] for r in shape
                                                       if r["shape_status"] != "excluded_shot").items())),
            shape=metrics,
        )
        summary["heatmap"]["teams"][team] = grid.tolist()

    output = Path(output_dir)
    paths = {Path(name).stem: output / name for name in
             ("coverage.json", "team_shape.csv", "average_positions.csv", "tactical_report.png")}
    figure = _plot(shapes, averages, heatmaps, summary)
    with pipeline._chunk_write_lock(output):
        columns = (*SHAPE_COLUMNS, *shot_timeline.CSV_COLUMNS) if shots else SHAPE_COLUMNS
        _write_csv(paths["team_shape"], columns, (r for rows in shapes.values() for r in rows))
        _write_csv(paths["average_positions"], POSITION_COLUMNS, (r for rows in averages.values() for r in rows))
        pipeline._atomic_write(str(paths["tactical_report"]), lambda handle: figure.savefig(handle, format="png", dpi=125))
        pipeline.save_json(summary, str(paths["coverage"]))
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Saved analyzer directory containing run.json and tracks.csv")
    parser.add_argument("output_dir", help="Directory for the tactical report files")
    parser.add_argument("--expected-outfield", type=int, default=10, help="Expected outfield players per team (default 10)")
    args = parser.parse_args(argv)
    try:
        artifacts = generate_report(args.run_dir, args.output_dir, expected_outfield=args.expected_outfield)
    except (ValueError, OSError, KeyError, TypeError, csv.Error) as exc:
        parser.exit(1, f"error: {exc}\n")
    for name, path in artifacts.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

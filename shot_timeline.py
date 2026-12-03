"""Shared timeline helpers for explicit source-frame shot boundaries."""

from bisect import bisect_right


WIDE = "wide"
KINDS = {WIDE, "close_up", "replay"}
CSV_COLUMNS = ("shot_id", "shot_kind")


def by_frame(shots, frames):
    """Map sampled source frames to their original half-open shot intervals."""
    starts = [shot["start_source_frame"] for shot in shots]
    return {frame: shots[bisect_right(starts, frame) - 1] for frame in frames} if starts else {}


def eligible_seconds(shots, start, stop, fps):
    """Measure overlap with wide shots on the original, possibly strided, timeline."""
    if not shots:
        return (stop - start) / fps
    frames = sum(max(0, min(stop, shot["end_source_frame_exclusive"]) - max(start, shot["start_source_frame"]))
                 for shot in shots if shot["kind"] == WIDE)
    return frames / fps


def csv_fields(shot):
    return dict(shot_id=shot["start_source_frame"], shot_kind=shot["kind"])


def from_manifest(manifest, schedule):
    shots = manifest.get("shots", [])
    if not isinstance(shots, list) or ("shots" in manifest and not shots):
        raise ValueError("Saved run shots must be a nonempty array")
    start = schedule.start
    for shot in shots:
        if (not isinstance(shot, dict) or type(shot.get("start_source_frame")) is not int
                or shot["start_source_frame"] != start or not isinstance(shot.get("kind"), str)
                or shot["kind"] not in KINDS or type(shot.get("end_source_frame_exclusive")) is not int
                or not start < shot["end_source_frame_exclusive"] <= schedule.stop):
            raise ValueError("Saved run shots must form a contiguous original-frame timeline")
        start = shot["end_source_frame_exclusive"]
    if shots and start != schedule.stop:
        raise ValueError("Saved run shots must cover the entire clip")
    return shots


def coverage(shots, schedule, fps, usable_frames, resets):
    timeline = by_frame(shots, schedule)
    eligible_frames = {frame for frame, shot in timeline.items() if shot["kind"] == WIDE}
    usable = eligible_frames.intersection(usable_frames)
    wide_seconds = eligible_seconds(shots, schedule.start, schedule.stop, fps)
    scheduled_seconds = (schedule.stop - schedule.start) / fps
    mapped_seconds = sum(right - left for left, right in zip(schedule, schedule[1:])
                         if left in usable and right in usable and right not in resets
                         and timeline[left] is timeline[right]) / fps
    return dict(scheduled_frames=len(schedule), scheduled_seconds=scheduled_seconds,
                eligible_frames=len(eligible_frames), eligible_seconds=wide_seconds,
                excluded_frames=len(schedule) - len(eligible_frames), excluded_seconds=scheduled_seconds - wide_seconds,
                usable_frames=len(usable), usable_seconds=mapped_seconds,
                usable_frame_fraction=len(usable) / len(eligible_frames) if eligible_frames else None,
                usable_time_fraction=mapped_seconds / wide_seconds if wide_seconds else None)


def split_frames(records, shots):
    """Yield consecutive record groups with their shot, including excluded groups."""
    from itertools import groupby

    lookup = by_frame(shots, (row["source_frame"] for row in records))
    return groupby(records, key=lambda row: lookup.get(row["source_frame"]))

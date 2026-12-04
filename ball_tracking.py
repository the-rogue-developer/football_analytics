"""Associate a single match ball on the saved source timeline."""

from collections import deque
import math

import numpy as np


BALL_CLASS_ID = 32
COLUMNS = ("source_frame", "timestamp_s", "image_x_px", "image_y_px", "detection_confidence",
           "observation_status", "height_status", "pitch_x_m", "pitch_y_m")
RETRY_COLUMNS = ("detection_source", "retry_attempted")
POLICY = {
    "version": 1,
    "max_gap_s": 0.20,
    "max_speed_diagonals_per_s": 1.10,
    "position_slack_diagonals": 0.006,
    "prediction_growth_diagonals_per_s": 0.16,
    "onset_motion_diagonals": 0.003,
    "onset_stationary_confidence": 0.60,
    "ambiguity_margin": 0.10,
    "max_candidates": 8,
    "height_match_px": 10.0,
}
CROP_POLICY = {"version": 1, "half_side_diagonals": 0.045, "min_half_side_px": 32,
               "max_half_side_px": 192, "max_imgsz": 320}


def detector_options(imgsz, conf, *, iou=0.7, device=None):
    """Shared YOLO options for the continuous tracker and detector benchmark."""
    options = dict(imgsz=imgsz, conf=conf, iou=iou)
    if device is not None:
        options["device"] = device
    options.update(rect=True, half=False, max_det=300, agnostic_nms=False, augment=False)
    return options


def _candidates(record):
    rows = sorted(record["detections"], key=lambda item: item["confidence"], reverse=True)
    candidates = []
    for row in rows[:POLICY["max_candidates"]]:
        x1, y1, x2, y2 = row["xyxy"]
        candidates.append((np.asarray([(x1 + x2) / 2, (y1 + y2) / 2]), y2, row["confidence"]))
    return candidates


def _plausible(previous, current, dt, diagonal):
    maximum = diagonal * (POLICY["max_speed_diagonals_per_s"] * dt + POLICY["position_slack_diagonals"])
    return np.linalg.norm(current - previous) <= maximum


def _fit_cost(previous, current, predicted, dt, diagonal):
    point, _, confidence = current
    if not _plausible(previous, point, dt, diagonal):
        return None
    radius = diagonal * (POLICY["position_slack_diagonals"] + POLICY["prediction_growth_diagonals_per_s"] * dt)
    residual = np.linalg.norm(point - predicted)
    return residual / radius + 0.20 * (1 - confidence) if residual <= radius else None


def _unique_best(choices):
    ordered = sorted(choices, key=lambda choice: choice[0])
    if not ordered or (len(ordered) > 1 and ordered[1][0] - ordered[0][0] < POLICY["ambiguity_margin"]):
        return None
    return ordered[0][1]


def _start_track(candidates, times, index, diagonal):
    if index + 2 >= len(candidates):
        return None
    dt = times[index + 1] - times[index]
    tail_dt = times[index + 2] - times[index + 1]
    if max(dt, tail_dt) > POLICY["max_gap_s"] + 1e-9:
        return None
    choices = []
    for first in candidates[index]:
        for second in candidates[index + 1]:
            if not _plausible(first[0], second[0], dt, diagonal):
                continue
            prediction = second[0] + (second[0] - first[0]) * tail_dt / dt
            for third in candidates[index + 2]:
                cost = _fit_cost(second[0], third, prediction, tail_dt, diagonal)
                if cost is None:
                    continue
                confidence = min(item[2] for item in (first, second, third))
                span = np.linalg.norm(third[0] - first[0])
                if span >= POLICY["onset_motion_diagonals"] * diagonal or confidence >= POLICY["onset_stationary_confidence"]:
                    choices.append((cost + 0.10 * (2 - first[2] - second[2]), (first, second, third)))
    return _unique_best(choices)


def crop_bounds(predicted, image_size):
    """Return a bounded, half-open image crop or None if the crop is outside the frame."""
    if not np.isfinite(predicted).all():
        return None
    half = math.ceil(math.hypot(*image_size) * CROP_POLICY["half_side_diagonals"])
    half = max(CROP_POLICY["min_half_side_px"], min(half, CROP_POLICY["max_half_side_px"]))
    x, y = predicted
    width, height = image_size
    left, top = max(0, math.floor(x - half)), max(0, math.floor(y - half))
    right, bottom = min(width, math.ceil(x + half)), min(height, math.ceil(y + half))
    return (left, top, right, bottom) if left < right and top < bottom else None


def _continue_track(options, previous, predicted, gap, diagonal):
    choices = [(cost, option) for option in options
               if (cost := _fit_cost(previous, option, predicted, gap, diagonal)) is not None]
    return _unique_best(choices)


def associate(records, image_size, *, retry=None):
    """Return one observation per frame. Retry may supply filtered original-image boxes.

    The callback returns None if no crop was attempted and a list for each detector call.
    """
    records = list(records)
    diagonal = math.hypot(*image_size)
    times = [record["timestamp_s"] for record in records]
    if not diagonal > 0 or any(not math.isfinite(time) for time in times) or any(
        second <= first for first, second in zip(times, times[1:])
    ):
        raise ValueError("Ball tracking requires nonempty image dimensions and increasing finite timestamps")
    candidates = [_candidates(record) for record in records]
    rows = [
        dict(source_frame=record["source_frame"], timestamp_s=record["timestamp_s"],
             observation_status="uncertain" if options else "missing", position=None,
             detection_confidence=None, contact_y=None)
        for record, options in zip(records, candidates, strict=True)
    ]
    active = deque(maxlen=2)

    def observe(index, candidate, source="full_frame"):
        point, contact_y, confidence = candidate
        rows[index].update(observation_status="observed", position=point,
                           detection_confidence=confidence, contact_y=contact_y)
        if retry is not None:
            rows[index]["detection_source"] = source
        active.append(index)

    index = 0
    while index < len(rows):
        if active and times[index] - times[active[-1]] > POLICY["max_gap_s"] + 1e-9:
            active.clear()
        if not active:
            seed = _start_track(candidates, times, index, diagonal)
            if seed is not None:
                for candidate in seed:
                    observe(index, candidate)
                    index += 1
                continue
        elif candidates[index] or retry is not None:
            before, last = active
            first, previous = rows[before]["position"], rows[last]["position"]
            gap = times[index] - times[last]
            predicted = previous + (previous - first) * gap / (times[last] - times[before])
            selected = _continue_track(candidates[index], previous, predicted, gap, diagonal)
            source = "full_frame"
            if selected is None and retry is not None:
                detections = retry(rows[index]["source_frame"], predicted)
                if detections is not None:
                    rows[index]["retry_attempted"] = True
                    source = "crop_retry"
                    selected = _continue_track(_candidates({"detections": detections}), previous, predicted, gap, diagonal)
                    if selected is None and detections:
                        rows[index]["observation_status"] = "uncertain"
            if selected is not None:
                observe(index, selected, source)
                if all(row["observation_status"] == "missing" for row in rows[last + 1:index]):
                    for middle in range(last + 1, index):
                        fraction = (times[middle] - times[last]) / gap
                        rows[middle].update(observation_status="interpolated",
                                            position=previous + fraction * (selected[0] - previous))
        index += 1
    return rows

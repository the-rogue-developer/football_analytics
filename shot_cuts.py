"""Suggest hard-cut source frames and optionally score a local labelled clip."""

import argparse
import math
from pathlib import Path

import cv2
from scipy.optimize import linear_sum_assignment
import numpy as np

import pipeline


POLICY = {"resize_wh": [160, 90], "layout_min": 0.45, "chroma_min": 0.30, "value_min": 0.28}
TOLERANCE_FRAMES = 1


def _histogram(image, channels, bins, bounds):
    hist = cv2.calcHist([image], channels, None, bins, bounds)
    return cv2.normalize(hist, None, alpha=1, norm_type=cv2.NORM_L1)


def _signature(frame):
    image = cv2.resize(frame, POLICY["resize_wh"], interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    chroma = _histogram(hsv, [0, 1], [18, 8], [0, 180, 0, 256])
    value = _histogram(hsv, [2], [16], [0, 256])
    tiles = [_histogram(tile, [0, 1], [18, 8], [0, 180, 0, 256])
             for band in np.array_split(hsv, 2, axis=0) for tile in np.array_split(band, 3, axis=1)]
    return chroma, value, tiles


def _distance(before, after):
    return cv2.compareHist(before, after, cv2.HISTCMP_BHATTACHARYYA)


def detect_hard_cuts(video):
    """Decode sequentially and return candidate boundaries, without changing any config."""
    candidates = []
    previous = None
    frame = 0
    with pipeline._open_video(video) as (capture, fps, expected):
        while True:
            ok, image = capture.read()
            if not ok:
                break
            current = _signature(image)
            if previous is not None:
                chroma = _distance(previous[0], current[0])
                value = _distance(previous[1], current[1])
                layout = math.fsum(_distance(a, b) for a, b in zip(previous[2], current[2], strict=True)) / 6
                if layout >= POLICY["layout_min"] and (chroma >= POLICY["chroma_min"] or value >= POLICY["value_min"]):
                    candidates.append(dict(source_frame=frame, timestamp_s=frame / fps,
                                           layout_distance=layout, chroma_distance=chroma, value_distance=value))
            previous = current
            frame += 1
    if frame != expected:
        raise ValueError(f"Cut review decoded {frame} frames, expected {expected}")
    return dict(schema_version=1, policy=POLICY, source_fps=fps, decoded_frames=frame, detected_cuts=candidates)


def score_cuts(report, labels):
    """Match predictions to reviewed cut frames one-to-one within one source frame."""
    labels = pipeline._config_object(labels, "Cut annotations")
    if (labels.get("schema_version") != 1 or labels.get("source_video_sha256") != report["source_video_sha256"]
            or labels.get("source_fps") != report["source_fps"] or labels.get("frame_count") != report["decoded_frames"]
            or labels.get("match_tolerance_frames") != TOLERANCE_FRAMES):
        raise ValueError("Cut labels must match the exact video, frame clock, and review tolerance")
    truth = labels.get("cut_source_frames")
    if (not isinstance(truth, list) or any(type(frame) is not int or not 0 < frame < report["decoded_frames"]
                                          for frame in truth) or truth != sorted(set(truth))):
        raise ValueError("Cut labels must be unique increasing source frames inside the clip")
    predictions = [entry["source_frame"] for entry in report["detected_cuts"]]
    delta = np.abs(np.asarray(truth)[:, None] - np.asarray(predictions)[None, :])
    allowed = delta <= TOLERANCE_FRAMES
    rows, cols = linear_sum_assignment(np.where(allowed, delta, 1 + min(delta.shape)))
    matched = [(truth[i], predictions[j]) for i, j in zip(rows, cols) if allowed[i, j]]
    missed = sorted(set(truth) - {frame for frame, _ in matched})
    alarms = sorted(set(predictions) - {frame for _, frame in matched})
    pan = labels.get("pan_source_frames") or None
    if pan is not None and (not isinstance(pan, list) or len(pan) != 2 or any(type(frame) is not int for frame in pan)
                            or not 0 <= pan[0] < pan[1] <= report["decoded_frames"]):
        raise ValueError("Pan review expects a half-open source-frame range inside the clip")
    return dict(match_tolerance_frames=TOLERANCE_FRAMES, labelled_cuts=len(truth), detected_cuts=len(predictions),
                matched_cuts=[dict(label=expected, detection=actual) for expected, actual in matched],
                missed_cuts=missed, false_alarms=alarms, pan_source_frames=pan,
                pan_false_alarms=[frame for frame in alarms if pan and pan[0] <= frame < pan[1]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.report.resolve() in {path.resolve() for path in (args.video, args.labels) if path is not None}:
            raise ValueError("Choose a separate output path for the cut report")
        digest, stamp = pipeline._fingerprint(args.video, "edited video")
        report = detect_hard_cuts(args.video)
        pipeline._verify_input_files({"edited video": (args.video, stamp)}, args.report.parent)
        report["source_video_sha256"] = digest
        if args.labels:
            report["review"] = score_cuts(report, pipeline.load_json(args.labels))
        pipeline.save_json(report, str(args.report.resolve()))
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

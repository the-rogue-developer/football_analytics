"""Benchmark the top sports-ball detection on reviewed source frames."""

import argparse
from collections import Counter
import csv
import math
from pathlib import Path
from statistics import median

import cv2

import ball_tracking
import pipeline
import shot_timeline


BALL_CLASS_ID = ball_tracking.BALL_CLASS_ID
DEFAULT_TOLERANCE_PX = 10.0
STATUSES = {"visible", "not_visible", "uncertain"}


def _read_labels(annotations, video_hash, image_size, fps, schedule):
    annotations = Path(annotations)
    label_stamp = pipeline._file_stamp(annotations.stat())
    spec = pipeline.load_json(annotations)
    if pipeline._file_stamp(annotations.stat()) != label_stamp:
        raise ValueError(f"Ball annotations changed while reading: {annotations}")
    label_hash = pipeline._identity_key(spec)
    if spec.get("schema_version") != 1 or spec.get("source_video_sha256") != video_hash:
        raise ValueError(f"Ball annotations must have schema version 1 and match the source video SHA-256: {annotations}")
    clip_id = pipeline._config_text(spec.get("clip_id"), "clip_id")
    width, height = image_size
    if width <= 0 or height <= 0 or spec.get("image_size_px") != list(image_size) or spec.get("source_fps") != fps:
        raise ValueError(f"Ball annotations disagree with source dimensions or FPS: {annotations}")

    raw_frames = pipeline._config_object(spec.get("frames"), "frames")
    if not raw_frames:
        raise ValueError(f"No ball annotation frames in {annotations}")
    frames = {}
    for key, record in raw_frames.items():
        if not key.isascii() or not key.isdecimal() or str(int(key)) != key or int(key) not in schedule:
            raise ValueError(f"Label frame {key!r} in {annotations} is outside the source-frame schedule")
        record = pipeline._config_object(record, f"frame {key}")
        status = pipeline._config_text(record.get("status"), f"frame {key} status")
        if status not in STATUSES:
            raise ValueError(f"Invalid ball visibility status at frame {key}: {status}")
        center = record.get("center_px")
        if status == "visible":
            if not isinstance(center, list) or len(center) != 2:
                raise ValueError(f"Visible ball at frame {key} needs a [x, y] center_px")
            center = [pipeline._config_number(value, f"frame {key} center_px") for value in center]
            if not 0 <= center[0] < width or not 0 <= center[1] < height:
                raise ValueError(f"Ball center is outside the original image at frame {key}")
        elif center is not None:
            raise ValueError(f"Only visible frames can supply center_px, got one at frame {key}")
        frames[int(key)] = {"status": status, "center_px": center}
    return dict(clip_id=clip_id, video_hash=video_hash,
                label_hash=label_hash, image_size_px=[width, height], source_fps=fps, frames=frames)


def _read_clip(video, annotations):
    video = Path(video)
    video_hash, video_stamp = pipeline._fingerprint(video, "source video")
    with pipeline._open_video(video) as (capture, fps, total):
        size = tuple(int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    return dict(_read_labels(annotations, video_hash, size, fps, range(total)), video=video, video_stamp=video_stamp)


def _score_rows(frames, predictions, tolerance):
    if frames.keys() != predictions.keys():
        raise ValueError("Predictions must cover each annotated frame, with an explicit empty list when needed")
    for frame, truth in sorted(frames.items()):
        status = truth["status"]
        expected = truth.get("center_px")
        top = max(predictions[frame], key=lambda prediction: prediction["confidence"], default=None)
        error = None
        if status == "uncertain":
            outcome = "excluded_uncertain"
        elif status == "not_visible":
            outcome = "false_positive" if top is not None else "true_negative"
        elif status == "visible":
            if top is None:
                outcome = "miss"
            else:
                center = top.get("center_px")
                if center is None:
                    x1, y1, x2, y2 = top["bbox_xyxy_px"]
                    center = ((x1 + x2) / 2, (y1 + y2) / 2)
                error = math.hypot(center[0] - expected[0], center[1] - expected[1])
                outcome = "true_positive" if error <= tolerance else "mislocalized"
        else:
            raise ValueError(f"Invalid ball visibility status at frame {frame}: {status}")
        yield dict(source_frame=frame, label=status, label_center_px=expected,
                   top_detection=top, center_error_px=error, outcome=outcome)


def _metrics(rows):
    counts = Counter(row["outcome"] for row in rows)
    errors = [row["center_error_px"] for row in rows if row["outcome"] == "true_positive"]
    tp = counts["true_positive"]
    fp = counts["false_positive"] + counts["mislocalized"]
    misses = counts["miss"] + counts["mislocalized"]
    excluded = counts["excluded_uncertain"]
    return {
        "labelled_frames": len(rows),
        "scored_frames": len(rows) - excluded,
        "visible_frames": tp + misses,
        "not_visible_frames": counts["false_positive"] + counts["true_negative"],
        "uncertain_excluded": excluded,
        "true_positives": tp,
        "false_positives": fp,
        "misses": misses,
        "true_negatives": counts["true_negative"],
        "mislocalized_detections": counts["mislocalized"],
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + misses) if tp + misses else None,
        "median_center_error_px": median(errors) if errors else None,
    }


def score_detections(frames, predictions, *, tolerance_px=DEFAULT_TOLERANCE_PX):
    """Score candidate boxes keyed by source frame, including empty candidate lists."""
    tolerance = pipeline._config_number(tolerance_px, "tolerance_px")
    if tolerance <= 0:
        raise ValueError("tolerance_px must be positive")
    rows = list(_score_rows(frames, predictions, tolerance))
    return {"metrics": _metrics(rows), "frames": rows}


def _detect(model, clip, settings, log):
    predictions = {}
    with pipeline._open_video(clip["video"]) as (capture, fps, _):
        if fps != clip["source_fps"]:
            raise ValueError(f"Source FPS changed while reading {clip['clip_id']}")
        for frame, image in pipeline._decode_schedule(capture, sorted(clip["frames"])):
            if image is None or list(image.shape[:2][::-1]) != clip["image_size_px"]:
                raise ValueError(f"Cannot decode {clip['clip_id']} source frame {frame} at the annotated resolution")
            boxes = model.predict(image, **settings, verbose=False)[0].boxes
            if boxes is None:
                raise ValueError(f"Expected YOLO detection boxes for {clip['clip_id']} frame {frame}")
            predictions[frame] = [
                dict(bbox_xyxy_px=xyxy.tolist(), confidence=float(confidence))
                for xyxy, confidence in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), strict=True)
            ]
    log(f"Predicted {len(predictions)} selected frames from {clip['clip_id']}")
    return predictions


def run_benchmark(clips, weights, *, imgsz=1280, conf=0.2, iou=0.7, device="cpu",
                  tolerance_px=DEFAULT_TOLERANCE_PX, log=print):
    """Run YOLO on reviewed frames and return the pooled and per-clip report."""
    sources = [_read_clip(video, labels) for video, labels in clips]
    if not sources or len({clip["clip_id"] for clip in sources}) != len(sources):
        raise ValueError("Supply at least one clip with distinct clip IDs")
    weights = Path(weights)
    weight_hash, weight_stamp = pipeline._fingerprint(weights, "detector weights")
    settings = dict(classes=[BALL_CLASS_ID], **ball_tracking.detector_options(
        pipeline._config_integer(imgsz, "imgsz", 1), pipeline._config_number(conf, "conf"),
        iou=pipeline._config_number(iou, "iou"), device=pipeline._config_text(device, "device"),
    ))
    if not 0 < settings["conf"] <= 1 or not 0 < settings["iou"] <= 1:
        raise ValueError("conf and iou must be greater than zero and at most one")
    tolerance = pipeline._config_number(tolerance_px, "tolerance_px")
    if tolerance <= 0:
        raise ValueError("tolerance_px must be positive")
    inputs = {clip["clip_id"]: (clip["video"], clip["video_stamp"]) for clip in sources}
    inputs["YOLO weights"] = weights, weight_stamp
    model = pipeline.get_model(str(weights))
    if model.names[BALL_CLASS_ID] != "sports ball":
        raise ValueError("The selected weights must map COCO class 32 to sports ball")

    import torch
    import ultralytics

    runtime = dict(ultralytics=ultralytics.__version__, torch=str(torch.__version__), opencv=cv2.__version__)
    reports = []
    for clip in sources:
        predictions = _detect(model, clip, settings, log)
        metrics = score_detections(clip["frames"], predictions, tolerance_px=tolerance)
        reports.append(dict(clip_id=clip["clip_id"], source_video_sha256=clip["video_hash"],
                            annotations_sha256=clip["label_hash"], image_size_px=clip["image_size_px"],
                            source_fps=clip["source_fps"], **metrics))
    changed = next(pipeline._changed_input_files(inputs), None)
    if changed is not None:
        raise ValueError(f"Input changed while running the ball benchmark: {changed}")
    return dict(schema_version=1, match_tolerance_px=tolerance, weights=dict(name=weights.name, sha256=weight_hash),
                class_name="sports ball", detector=settings, runtime=runtime, clips=reports,
                overall=_metrics([row for report in reports for row in report["frames"]]))


def _score_saved_ball_run(run, annotations, tolerance):
    run = Path(run)
    manifest = pipeline.load_json(run / "run.json")
    provenance = manifest.get("provenance", {}).get("ball_tracking")
    if manifest.get("status") != "complete" or not provenance or provenance["schema_version"] != 1:
        raise ValueError(f"Expected a complete run with a version 1 ball export in {run}")
    sampling = manifest["sampling"]
    start, stop = sampling["start"], sampling["start"] + sampling["n_frames"]
    schedule = pipeline._source_frame_schedule(dict(sampling, total_frames=stop))
    fps, size = sampling["source_fps"], provenance["image_size_px"]
    truth = _read_labels(annotations, manifest["source_video"]["sha256"], size, fps, schedule)
    by_frame = shot_timeline.by_frame(shot_timeline.from_manifest(manifest, schedule), schedule)
    path = run / "ball.csv"
    digest, _ = pipeline._fingerprint(path, "ball export")
    if manifest["files"]["ball.csv"] != {"sha256": digest, "rows": len(schedule)}:
        raise ValueError(f"ball.csv does not match the saved run manifest in {run}")
    observations, selected, statuses = Counter(), {}, {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if set(ball_tracking.COLUMNS) - set(reader.fieldnames or ()):
            raise ValueError(f"Missing ball.csv columns in {run}")
        for index, row in enumerate(reader):
            frame, status = int(row["source_frame"]), row["observation_status"]
            excluded = frame in by_frame and by_frame[frame]["kind"] != shot_timeline.WIDE
            allowed = {"excluded"} if excluded else {"observed", "interpolated", "missing", "uncertain"}
            if (index >= len(schedule) or frame != schedule[index] or float(row["timestamp_s"]) != frame / fps
                    or status not in allowed):
                raise ValueError(f"Unexpected ball.csv frame, timestamp, or status on line {reader.line_num} in {run}")
            observations[status] += 1
            if excluded or frame not in truth["frames"]:
                continue
            statuses[frame], selected[frame] = status, []
            if status == "observed":
                x, y, confidence = (float(row[name]) for name in ("image_x_px", "image_y_px", "detection_confidence"))
                if not (0 <= x < size[0] and 0 <= y < size[1] and 0 <= confidence <= 1):
                    raise ValueError(f"Invalid saved observation at source frame {frame} in {run}")
                selected[frame] = [dict(center_px=[x, y], confidence=confidence)]
    if sum(observations.values()) != len(schedule):
        raise ValueError(f"ball.csv does not cover every sampled frame in {run}")
    labels = {frame: item for frame, item in truth["frames"].items() if frame in selected}
    report = score_detections(labels, selected, tolerance_px=tolerance)
    if by_frame:
        report["excluded_annotation_frames"] = len(truth["frames"]) - len(labels)
    for row in report["frames"]:
        row["tracker_observation_status"] = statuses[row["source_frame"]]
    return dict(clip_id=truth["clip_id"], source_video_sha256=truth["video_hash"],
                annotations_sha256=truth["label_hash"], window=dict(start=start, stop_exclusive=stop,
                stride=sampling["stride"], source_fps=fps), detection_and_association=provenance,
                window_observation_statuses=dict(sorted(observations.items())), **report)


def score_saved_ball_runs(runs, *, tolerance_px=DEFAULT_TOLERANCE_PX):
    """Score accepted observations from ball.csv using the frozen detector protocol."""
    reports = [_score_saved_ball_run(run, labels, tolerance_px) for run, labels in runs]
    if not reports or len({clip["clip_id"] for clip in reports}) != len(reports):
        raise ValueError("Supply at least one saved run with a distinct clip ID")
    return dict(schema_version=1, method="observed_ball_track", match_tolerance_px=tolerance_px, clips=reports,
                overall=_metrics([row for report in reports for row in report["frames"]]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--clip", nargs=2, metavar=("VIDEO", "LABELS"), action="append",
                      help="Source video and reviewed labels for detector inference. Repeat for each clip.")
    mode.add_argument("--tracked-run", nargs=2, metavar=("RUN", "LABELS"), action="append",
                      help="Saved analyzer directory with ball.csv and reviewed labels. Repeat for each clip.")
    parser.add_argument("--weights", default="yolo11s.pt", help="Local COCO weights file")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tolerance-px", type=float, default=DEFAULT_TOLERANCE_PX)
    parser.add_argument("--out", type=Path, required=True, help="Path for the JSON report")
    args = parser.parse_args(argv)
    try:
        if args.tracked_run:
            inputs = [path for run, labels in args.tracked_run
                      for path in (Path(run) / "ball.csv", Path(run) / "run.json", labels)]
        else:
            inputs = [args.weights, *(path for clip in args.clip for path in clip)]
        if args.out.resolve() in {Path(path).resolve() for path in inputs}:
            raise ValueError("Choose a report path separate from the weights, videos, and annotations")
        if args.tracked_run:
            report = score_saved_ball_runs(args.tracked_run, tolerance_px=args.tolerance_px)
        else:
            report = run_benchmark(args.clip, args.weights, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                   device=args.device, tolerance_px=args.tolerance_px)
        pipeline.save_json(report, str(args.out))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError, cv2.error) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(f"Ball benchmark report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

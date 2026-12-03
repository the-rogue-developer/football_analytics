"""Benchmark the top sports-ball detection on reviewed source frames."""

import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import median

import cv2

import pipeline


BALL_CLASS_ID = 32
DEFAULT_TOLERANCE_PX = 10.0
STATUSES = {"visible", "not_visible", "uncertain"}


def _read_clip(video, annotations):
    video, annotations = Path(video), Path(annotations)
    video_hash, video_stamp = pipeline._fingerprint(video, "source video")
    label_stamp = pipeline._file_stamp(annotations.stat())
    spec = pipeline.load_json(annotations)
    if pipeline._file_stamp(annotations.stat()) != label_stamp:
        raise ValueError(f"Ball annotations changed while reading: {annotations}")
    label_hash = pipeline._identity_key(spec)
    if spec.get("schema_version") != 1 or spec.get("source_video_sha256") != video_hash:
        raise ValueError(f"Ball annotations must have schema version 1 and match the source video SHA-256: {annotations}")
    clip_id = pipeline._config_text(spec.get("clip_id"), "clip_id")
    with pipeline._open_video(video) as (capture, fps, total):
        width, height = (int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0 or spec.get("image_size_px") != [width, height] or spec.get("source_fps") != fps:
        raise ValueError(f"Ball annotations disagree with source dimensions or FPS: {annotations}")

    raw_frames = pipeline._config_object(spec.get("frames"), "frames")
    if not raw_frames:
        raise ValueError(f"No ball annotation frames in {annotations}")
    frames = {}
    for key, record in raw_frames.items():
        if not key.isascii() or not key.isdecimal() or str(int(key)) != key or int(key) >= total:
            raise ValueError(f"Invalid zero-based source frame {key!r} in {annotations}")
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
    return dict(clip_id=clip_id, video=video, video_hash=video_hash, video_stamp=video_stamp,
                label_hash=label_hash, image_size_px=[width, height], source_fps=fps, frames=frames)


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
                x1, y1, x2, y2 = top["bbox_xyxy_px"]
                error = math.hypot((x1 + x2) / 2 - expected[0], (y1 + y2) / 2 - expected[1])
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
    settings = dict(classes=[BALL_CLASS_ID], imgsz=pipeline._config_integer(imgsz, "imgsz", 1),
                    conf=pipeline._config_number(conf, "conf"), iou=pipeline._config_number(iou, "iou"),
                    device=pipeline._config_text(device, "device"), rect=True, half=False,
                    max_det=300, agnostic_nms=False, augment=False)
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", nargs=2, metavar=("VIDEO", "LABELS"), action="append", required=True,
                        help="Source video and reviewed ball annotation JSON. Repeat for each clip.")
    parser.add_argument("--weights", default="yolo11s.pt", help="Local COCO weights file")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tolerance-px", type=float, default=DEFAULT_TOLERANCE_PX)
    parser.add_argument("--out", type=Path, required=True, help="Path for the JSON report")
    args = parser.parse_args(argv)
    try:
        inputs = [args.weights, *(path for clip in args.clip for path in clip)]
        if args.out.resolve() in {Path(path).resolve() for path in inputs}:
            raise ValueError("Choose a report path separate from the weights, videos, and annotations")
        report = run_benchmark(args.clip, args.weights, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                               device=args.device, tolerance_px=args.tolerance_px)
        pipeline.save_json(report, str(args.out))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError, cv2.error) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(f"Ball benchmark report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

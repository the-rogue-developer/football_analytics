"""Isolate the effect of verified ball positions near pass endpoints."""

import argparse
from collections import defaultdict
from copy import deepcopy
import math
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.passes.diagnostic import trace_passes
import ball_tracking
import pass_network
import pipeline
import possession
import tactical_report


HERE = Path(__file__).resolve().parent
DIAGNOSTIC = HERE.parent / "diagnostic"
BASELINE = HERE.parent / "crop-retry" / "report.json"
MANUAL_CONFIDENCE = pass_network.POLICY["min_confidence"]
METRICS = ("reference_passes", "true_positives", "false_positives", "missed_passes", "precision", "recall")


def _endpoints(labels, fps, schedule):
    pad = math.floor(pass_network.MATCH_TOLERANCE_S * fps + 1e-9)
    return {frame for event in labels["events"] if event["type"] == "pass"
            for endpoint in (event["release_frame"], event["reception_frame"])
            for frame in range(endpoint - pad, endpoint + pad + 1) if frame in schedule}


def _manual_rows(refs, frames, contact_review, image_size, fps):
    offsets = {}
    for span in contact_review:
        for frame in range(span["first_frame"], span["last_frame"] + 1):
            if frame in offsets:
                raise ValueError(f"Duplicate turf contact estimate at frame {frame}")
            offsets[frame] = span["centre_to_turf_px"]
    rows, heights = [], {}
    for frame in sorted(frames):
        label = refs.get(frame, {})
        if label.get("status") != "visible":
            continue
        point = np.asarray(label["center_px"], dtype=float)
        height = label.get("height_status", "unknown")
        bottom = None
        if height == "grounded":
            offset = offsets.pop(frame, None)
            if not pipeline._is_finite_number(offset) or offset <= 0:
                raise ValueError(f"A positive turf contact offset is required at frame {frame}")
            bottom = point[1] + offset
            if bottom >= image_size[1]:
                raise ValueError(f"Invalid turf contact estimate at frame {frame}")
        if height != "unknown":
            heights[frame] = (height, point)
        rows.append(dict(source_frame=frame, timestamp_s=frame / fps, position=point, contact_y=bottom,
                         detection_confidence=MANUAL_CONFIDENCE, observation_status="observed"))
    if offsets:
        raise ValueError("Turf contact offsets must refer to reviewed grounded endpoint frames")
    return rows, heights


def _assist(run, output, manifest, schedule, pitch, rows, heights, input_hashes):
    output.mkdir(parents=True, exist_ok=True)
    folder = manifest["provenance"]["run_dir"]
    checkpoint, last = pipeline._load_run_chunks(pipeline._checkpoints(folder), cfg=None)
    if (last is None or last.get("run_identity") != manifest["provenance"]["checkpoint_identity"]
            or len(pipeline._export_timing(checkpoint, schedule)) != len(schedule)):
        raise ValueError("The saved homographies do not match the automatic run")
    matrices = {i: checkpoint["Hs"][schedule.index(row["source_frame"])] for i, row in enumerate(rows)}
    with TemporaryDirectory(dir=output) as staging:
        manual = Path(staging) / "manual.csv"
        pipeline._write_ball_csv(manual, rows, heights, matrices, manifest["mapping_quality"], pitch)
        manual = {int(row["source_frame"]): row for row in trace_passes._rows(manual)}

    mixed = trace_passes._rows(run / "ball.csv")
    for original in mixed:
        frame = int(original["source_frame"])
        source = "automatic"
        if frame in manual:
            original.update(manual[frame], detection_source="")
            source = "manual_diagnostic"
        original["diagnostic_ball_source"] = source
    path = output / "ball.csv"
    tactical_report._write_csv(path, (*ball_tracking.COLUMNS, *ball_tracking.RETRY_COLUMNS, "diagnostic_ball_source"), mixed)
    shutil.copyfile(run / "tracks.csv", output / "tracks.csv")
    assisted = deepcopy(manifest)
    assisted["files"] = {"tracks.csv": manifest["files"]["tracks.csv"], "ball.csv": {
        "sha256": pipeline._fingerprint(path, "assisted ball CSV")[0], "rows": len(mixed),
    }}
    retry = assisted["provenance"]["ball_tracking"].pop("crop_retry")
    assisted["provenance"]["diagnostic_pass_assistance"] = dict(
        automatic_ball_sha256=manifest["files"]["ball.csv"]["sha256"],
        automatic_crop_retry=retry, manual_frames=sorted(manual),
        manual_confidence_placeholder=MANUAL_CONFIDENCE, **input_hashes,
    )
    pipeline.save_json(assisted, str(output / "run.json"))


def _reasons(controls, frames):
    reasons = defaultdict(list)
    for frame in frames:
        row = controls[frame]
        reasons[row["reason"]].append(frame)
    return dict(sorted(reasons.items()))


def _score(run, output, labels, refs, schedule, pitch, size):
    control = possession.export_possession(run, output / "control")
    scored = pass_network.export_pass_network(run, output / "control", output / "passes", labels_path=labels)
    report = pipeline.load_json(scored["summary"])
    manifest = pipeline.load_json(run / "run.json")
    balls = {int(r["source_frame"]): r for r in trace_passes._rows(run / "ball.csv")}
    controls = {int(r["source_frame"]): r for r in trace_passes._rows(control["possession"])}
    candidates = trace_passes._rows(scored["passes"])
    fps = manifest["sampling"]["source_fps"]
    pad = math.floor(pass_network.MATCH_TOLERANCE_S * fps + 1e-9)
    events = []
    for event in report["review"]["events"]:
        if event["type"] != "pass":
            continue
        endpoints = {}
        for key, identity in (("release", "passer_track_id"), ("reception", "receiver_track_id")):
            frame = event[f"{key}_frame"]
            nearby = [i for i in schedule if abs(i - frame) <= pad]
            ground = [i for i in nearby if possession._credible_ball(balls[i], pitch)[0] is not None]
            endpoints[key] = dict(label_frame=frame, track_id=event[identity],
                                  confirmed_frames=[i for i in nearby if controls[i]["track_id"] == str(event[identity])
                                                    and controls[i]["team"] == event["team"]],
                                  grounded_reasons=_reasons(controls, ground), reasons=_reasons(controls, nearby),
                                  grounded_nearest_distance_m={str(i): float(controls[i]["nearest_distance_m"])
                                                               for i in ground if controls[i]["nearest_distance_m"]},
                                  observed_frames=[i for i in nearby if pass_network._ball_image(balls[i], size) is not None],
                                  hidden_or_uncertain_frames=[i for i in nearby if refs.get(i, {}).get("status") in
                                                              {"occluded", "uncertain"}])
        related = trace_passes._related_candidates(event, candidates, pad)
        for row in related:
            if row["reception_frame"] is not None:
                row["missing_travel_frames"] = [i for i in schedule if row["release_frame"] <= i <= row["reception_frame"]
                                                and pass_network._ball_image(balls[i], size) is None]
        events.append(dict(**endpoints, candidates=related, matched_pass=event["matched_prediction"]))
    return dict(metrics={key: report["review"][key] for key in METRICS}, coverage=report["coverage"], events=events)


def diagnose(runs, output, baseline, contact):
    results = []
    for expected in baseline["clips"]:
        clip = expected["clip_id"]
        run = runs / "ball-crop-retry" / clip / "on"
        dest = output / clip
        manifest, schedule, pitch, _ = tactical_report._load_run(run)
        if manifest["status"] != "complete" or manifest.get("shots"):
            raise ValueError(f"Endpoint assistance expects a complete continuous saved run for {clip}")
        provenance = manifest["provenance"]["ball_tracking"]
        size, fps = provenance["image_size_px"], manifest["sampling"]["source_fps"]
        source = manifest["source_video"]["sha256"]
        if source != expected["source_video_sha256"] or provenance["crop_retry"] != expected["crop_retry"]:
            raise ValueError(f"Saved automatic run does not match the frozen comparison for {clip}")
        record = HERE.parent / "task-23" if clip == "SNGS-090" else DIAGNOSTIC
        labels = record / f"{clip}-labels.json"
        refs, _, review_sha = trace_passes._review(DIAGNOSTIC / f"{clip}-ball-review.json", source, schedule, size)
        automatic = _score(run, dest / "automatic", labels, refs, schedule, pitch, size)
        if automatic["metrics"] != expected["on"]["passes"] or automatic["coverage"] != expected["on"]["coverage"]:
            raise ValueError(f"Automatic pass score or coverage changed for {clip}")
        before = pipeline.load_json(labels)
        manual, heights = _manual_rows(refs, _endpoints(before, fps, schedule), contact["clips"][clip], size, fps)
        assisted_run = dest / "assisted-run"
        _assist(run, assisted_run, manifest, schedule, pitch, manual, heights,
                dict(review_sha256=review_sha, contact_sha256=pipeline._identity_key(contact)))
        assisted = _score(assisted_run, dest / "assisted", labels, refs, schedule, pitch, size)
        results.append(dict(clip_id=clip, source_video_sha256=source, pass_labels_sha256=pipeline._identity_key(before),
                            tracks_sha256=manifest["files"]["tracks.csv"]["sha256"],
                            automatic_ball_sha256=manifest["files"]["ball.csv"]["sha256"],
                            manual_position_frames=len(manual), manual_grounded_frames=sum(h == "grounded" for h, _ in heights.values()),
                            automatic=automatic, diagnostic_assisted=assisted))
    pipeline.save_json(dict(schema_version=1, automatic_baseline="crop_retry_enabled", automatic_reproduced=True,
                            event_match_tolerance_s=pass_network.MATCH_TOLERANCE_S, foot_match_tolerance_px=pass_network.FOOT_TOLERANCE_PX,
                            possession_policy=possession.POLICY, pass_policy=pass_network.POLICY,
                            manual_confidence_placeholder=MANUAL_CONFIDENCE, clips=results), str(output / "report.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Local benchmark-runs directory containing the cropped retry replay")
    parser.add_argument("output", type=Path, help="A separate diagnostic output directory")
    args = parser.parse_args()
    try:
        diagnose(args.runs, args.output.resolve(), pipeline.load_json(BASELINE), pipeline.load_json(HERE / "contact-review.json"))
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(args.output / "report.json")


if __name__ == "__main__":
    main()

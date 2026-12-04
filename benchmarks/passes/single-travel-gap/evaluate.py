"""Replay the bounded travel-gap rule on frozen pass and false-pass reviews."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.passes.diagnostic import trace_passes
import pass_network
import pipeline
import possession


HERE = Path(__file__).resolve().parent
OLD_DIAGNOSTIC = HERE.parent / "endpoint-assistance" / "report.json"
METRICS = ("reference_passes", "true_positives", "false_positives", "missed_passes", "precision", "recall")


def _event(row):
    return dict(release_frame=int(row["release_frame"]),
                reception_frame=int(row["reception_frame"]) if row["reception_frame"] else None,
                status=row["status"], reason=row["reason"],
                sampled_frames=int(row["sampled_frames"]), observed_frames=int(row["observed_ball_frames"]),
                gap_frame=int(row["travel_gap_frame"]) if row.get("travel_gap_frame") else None,
                gap_span_s=float(row["travel_gap_span_s"]) if row.get("travel_gap_span_s") else None)


def _compare(run, target, *, labels=None, release_window=None):
    control = possession.export_possession(run, target / "possession")
    ball = run / "ball.csv"
    digest = pipeline._fingerprint(ball, "saved ball export")[0]
    results = {}
    for mode in ("off", "on"):
        files = pass_network.export_pass_network(run, target / "possession", target / mode, labels_path=labels,
                                                 allow_single_travel_gap=(mode == "on"))
        report = pipeline.load_json(files["summary"])
        events = [_event(row) for row in trace_passes._rows(files["passes"])
                  if release_window is None or int(row["release_frame"]) in release_window]
        retained = {"coverage": report["coverage"], "candidates": events,
                    "applied_gaps": sum(e["gap_frame"] is not None for e in events),
                    "accepted_with_gap": sum(e["gap_frame"] is not None and e["status"] == "accepted" for e in events)}
        if labels is not None:
            retained["metrics"] = {key: report["review"][key] for key in METRICS}
            retained["label_reviews"] = report["review"]["events"]
        else:
            retained["false_passes"] = sum(e["status"] == "accepted" for e in events)
        retained["input_sha256"] = report["input_sha256"]
        results[mode] = retained
    if (results["on"]["input_sha256"] != results["off"]["input_sha256"]
            or results["on"]["coverage"] != results["off"]["coverage"]
            or pipeline._fingerprint(ball, "saved ball export")[0] != digest):
        raise ValueError("Rule comparison changed inputs or coverage")
    missing = {int(row["source_frame"]) for row in trace_passes._rows(ball) if row["observation_status"] == "missing"}
    if any(event["gap_frame"] is not None and event["gap_frame"] not in missing
           for event in results["on"]["candidates"]):
        raise ValueError("A waived sample was not still marked missing in ball.csv")
    return results


def evaluate(runs, output):
    frozen = []
    for clip in pipeline.load_json(OLD_DIAGNOSTIC)["clips"]:
        name = clip["clip_id"]
        record = HERE.parent / ("task-23" if name == "SNGS-090" else "diagnostic")
        labels = record / f"{name}-labels.json"
        if pipeline._identity_key(pipeline.load_json(labels)) != clip["pass_labels_sha256"]:
            raise ValueError(f"Frozen pass labels changed for {name}")
        variants = {}
        for name_of_run, path in (
            ("automatic", runs / "ball-crop-retry" / name / "on"),
            ("diagnostic_assisted", runs / "pass-endpoint-assistance" / name / "assisted-run"),
        ):
            paired = _compare(path, output / name / name_of_run, labels=labels)
            base = paired["off"]
            if (base["input_sha256"]["tracks.csv"] != clip["tracks_sha256"]
                    or base["metrics"] != clip[name_of_run]["metrics"]
                    or base["coverage"] != clip[name_of_run]["coverage"]):
                raise ValueError(f"Strict scoring differs from the preceding diagnostic for {name} ({name_of_run})")
            variants[name_of_run] = paired
        frozen.append(dict(clip_id=name, pass_labels_sha256=clip["pass_labels_sha256"], **variants))

    negative = pipeline.load_json(HERE / "SNGS-045-negative-labels.json")
    run = runs / "SNGS-045-task-22"
    manifest = pipeline.load_json(run / "run.json")
    sampling = manifest["sampling"]
    window = negative["scored_releases"]
    releases = range(window["first_frame"], window["stop_exclusive"])
    if (negative["schema_version"] != 1 or manifest["source_video"]["sha256"] != negative["source_video_sha256"]
            or sampling["source_fps"] != negative["source_fps"] or negative["completed_passes"]
            or not releases or releases[0] < sampling["start"] or releases[-1] >= sampling["start"] + sampling["n_frames"]):
        raise ValueError("Negative review does not match the saved SNGS-045 run")
    comparison = _compare(run, output / "SNGS-045-negative", release_window=releases)
    return dict(schema_version=1, max_single_travel_gap_s=pass_network.MAX_SINGLE_TRAVEL_GAP_S,
                pass_match_tolerance_s=pass_network.MATCH_TOLERANCE_S, frozen_clips=frozen,
                independent_no_pass_review=dict(clip_id=negative["clip_id"], scored_releases=window,
                                                scored_frames=len(releases), completed_passes=0,
                                                labels_sha256=pipeline._identity_key(negative), **comparison))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Local benchmark-runs folder")
    parser.add_argument("output", type=Path, help="Directory for the paired exports and scored report")
    args = parser.parse_args()
    try:
        report_path = args.output.resolve() / "report.json"
        pipeline.save_json(evaluate(args.runs, args.output), str(report_path))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(report_path)


if __name__ == "__main__":
    main()

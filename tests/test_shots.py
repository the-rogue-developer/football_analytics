"""Exercise an edited source through the saved-run analyzer and readers on CPU."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import benchmark
import pass_network
import pipeline
import possession
import shot_cuts
import tactical_report
from tests.test_detection_cache import tensor


FPS = 25
SIZE = (64, 48)
ROOT = Path(pipeline.__file__).parent


def _write_clip(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    try:
        if not writer.isOpened():
            raise OSError("Cannot write the CPU edited-clip fixture")
        for colour, length in [((30, 110, 35), 10), ((130, 40, 35), 10), ((30, 110, 35), 4), ((40, 40, 150), 3)]:
            for _ in range(length):
                writer.write(np.full((SIZE[1], SIZE[0], 3), colour, np.uint8))
    finally:
        writer.release()


def _read(path):
    with path.open(encoding="utf-8", newline="") as rows:
        return list(csv.DictReader(rows))


def _anchor(frame, shift):
    image = [[0, 0], [40, 0], [40, 40], [0, 40]]
    return dict(source_frame=frame, image_points=image, pitch_points=[[x + shift, y] for x, y in image])


def _prediction(frame, *, ball=False):
    x = 12 + .4 * (frame % 10)
    if ball and frame in {8, 9}:
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=tensor(np.empty((0, 4))),
                                                      cls=tensor(np.empty(0)), conf=tensor(np.empty(0))))]
    box = [x - 1, 18, x + 1, 20] if ball else [x - 4, 7, x + 4, 20]
    return [SimpleNamespace(boxes=SimpleNamespace(xyxy=tensor(np.array([box])),
                                                 cls=tensor(np.array([32 if ball else 0])),
                                                 conf=tensor(np.array([.95]))))]


class EditedShotTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.clip = self.root / "edited.mp4"
        _write_clip(self.clip)
        weights = self.root / "stub.pt"
        weights.write_bytes(b"fixture weights")
        self.config = self.root / "config.json"
        self.spec = dict(video_path=self.clip.name, start=0, n_frames=27, stride=1, chunk=11,
                         pitch=dict(length_m=105, width_m=68), teams=["North", "South"],
                         tracker=str(ROOT / "bytetrack_football.yaml"), team_map={"0": {"team": "North", "role": "player"}},
                         detector=dict(weights=weights.name, conf=.20, imgsz=64),
                         shots=[dict(source_frame=0, kind="wide", calibration=_anchor(0, 0)),
                                dict(source_frame=10, kind="wide", calibration=_anchor(10, 25),
                                     track_overrides={"1": {"role": "goalkeeper"}}),
                                dict(source_frame=20, kind="replay"), dict(source_frame=24, kind="close_up")])
        self.source, _ = pipeline._fingerprint(self.clip, "CPU source")

    def test_analyzer_reports_disjoint_tracks_and_never_uses_the_replay_as_evidence(self):
        heights = self.root / "height.json"
        pipeline.save_json(dict(schema_version=1, source_video_sha256=self.source,
                                frames={str(f): dict(center_px=[12 + .4 * (f % 10), 19], height_status="grounded")
                                        for f in range(27)}), str(heights))
        self.spec["ball_tracking"] = dict(device="cpu", height_annotations=heights.name)
        pipeline.save_json(self.spec, str(self.config))
        detector = Mock(side_effect=[_prediction(f) for f in range(27)], names={32: "sports ball"})
        detector.predict.side_effect = [_prediction(f, ball=True) for f in range(27)]
        flow = (np.eye(3), pipeline._camera_evidence("accepted", 100, .4, .1))
        output = self.root / "run"
        with (patch.object(pipeline, "get_model", return_value=detector),
              patch.object(pipeline, "pitch_mask", side_effect=lambda im: np.full(im.shape[:2], 255, dtype=np.uint8)),
              patch.object(pipeline, "camera_step", side_effect=lambda *args: (flow[0], dict(flow[1]))) as camera):
            files = pipeline.analyze_clip(self.config, output, log=lambda text: None)
        self.assertEqual(camera.call_count, 18)
        manifest = pipeline.load_json(files["run"])
        self.assertEqual([anchor["source_frame"] for anchor in manifest["provenance"]["calibration_anchors"]], [0, 10])
        self.assertEqual(manifest["mapping_quality"]["10"]["reference_source_frame"], None)
        self.assertEqual(manifest["mapping_quality"]["11"]["reference_source_frame"], 10)
        self.assertEqual(manifest["mapping_quality"]["20"]["status"], "excluded")
        coverage = manifest["shot_coverage"]
        self.assertEqual((coverage["eligible_frames"], coverage["excluded_frames"], coverage["usable_frames"]), (20, 7, 20))
        self.assertAlmostEqual(coverage["eligible_seconds"], .8)
        self.assertAlmostEqual(coverage["usable_seconds"], .72)
        with pipeline._open_video(files["minimap"]) as (_, fps, count):
            self.assertEqual((fps, count), (FPS, 27))

        tracks = _read(files["tracks"])
        self.assertEqual([int(row["source_frame"]) for row in tracks], list(range(20)))
        self.assertEqual({row["raw_track_id"] for row in tracks}, {"1"})
        self.assertEqual({(row["shot_id"], row["track_id"], row["role"]) for row in tracks},
                         {("0", "1", "player"), ("10", "2", "goalkeeper")})
        self.assertAlmostEqual(float(tracks[10]["pitch_x_m"]) - float(tracks[0]["pitch_x_m"]), 25)
        stats = pipeline.export_run(pipeline.load_clip_config(self.config), manifest["provenance"]["run_dir"],
                                    self.root / "stats", min_seconds=.12)
        movement = _read(stats["player_stats"])
        self.assertEqual({(row["player_id"], row["shot_id"]) for row in movement}, {("1", "0"), ("2", "10")})
        for row in movement:
            self.assertAlmostEqual(float(row["distance_m"]), 3.6, delta=.3)
            self.assertAlmostEqual(float(row["seconds_visible"]), .36)

        ball = _read(files["ball"])
        self.assertEqual([row["observation_status"] for row in ball[8:11]], ["missing", "missing", "observed"])
        self.assertEqual({row["observation_status"] for row in ball[20:]}, {"excluded"})
        report = tactical_report.generate_report(output, self.root / "tactics")
        self.assertEqual(pipeline.load_json(report["coverage"])["mapping"]["eligible_frames"], 20)
        self.assertEqual({row["shape_status"] for row in _read(report["team_shape"]) if row["shot_id"] in {"20", "24"}},
                         {"excluded_shot"})
        labels = self.root / "evaluation.json"
        frames = {str(f): dict(landmarks=[dict(image_xy=[20, 30], pitch_xy_m=[20 + shift, 30])],
                               players=[dict(player_id="reference", team="North", image_xy=[12, 20])])
                  for f, shift in ((0, 0), (10, 25), (11, 25), (20, 0))}
        pipeline.save_json(dict(schema_version=1, clip_id="CPU edit", source_video_sha256=self.source, frames=frames),
                           str(labels))
        evaluation = benchmark.evaluate_clip(output, labels)
        self.assertEqual(evaluation["mapping"]["excluded_annotation_frames"], 1)
        self.assertEqual(evaluation["tracking"]["identity_comparisons"], 1)
        self.assertEqual(evaluation["tracking"]["id_switches"], 0)
        controls = possession.export_possession(output, self.root / "possession")
        control = _read(controls["possession"])
        self.assertEqual((control[7]["track_id"], control[10]["track_id"], control[13]["track_id"]), ("1", "", "2"))
        self.assertTrue(all(row["reason"] == "excluded_shot" and float(row["eligible_interval_seconds"]) == 0
                            for row in control[20:]))
        self.assertAlmostEqual(pipeline.load_json(controls["summary"])["window"]["eligible_seconds"], .8)
        passes = pass_network.export_pass_network(output, self.root / "possession", self.root / "passes")
        self.assertEqual(_read(passes["network"]), [])
        event, = _read(passes["passes"])
        self.assertEqual((event["release_frame"], event["reception_frame"], event["shot_id"], event["status"]),
                         ("7", "", "0", "unresolved"))

    def test_cut_can_fall_between_samples_but_wide_anchor_must_use_first_sample(self):
        self.spec.update(stride=2, shots=[dict(source_frame=0, kind="replay"),
                                         dict(source_frame=3, kind="wide", calibration=_anchor(4, 25))])
        pipeline.save_json(self.spec, str(self.config))
        config = pipeline.load_clip_config(self.config)
        self.assertEqual(config["shots"][1]["start_source_frame"], 3)
        self.spec["shots"][1]["calibration"]["source_frame"] = 3
        pipeline.save_json(self.spec, str(self.config))
        with self.assertRaisesRegex(ValueError, "first scheduled source frame.*4"):
            pipeline.load_clip_config(self.config)

    def test_single_shot_format_and_cut_review_still_work(self):
        self.spec.pop("shots")
        self.spec["calibration"] = _anchor(0, 0)
        pipeline.save_json(self.spec, str(self.config))
        cfg = pipeline.load_clip_config(self.config)
        self.assertNotIn("shots", cfg)
        self.assertEqual(cfg["calibration"]["source_frame"], 0)
        result = shot_cuts.detect_hard_cuts(self.clip)
        result["source_video_sha256"] = self.source
        labels = dict(schema_version=1, source_video_sha256=self.source, source_fps=25, frame_count=27,
                      cut_source_frames=[10, 20, 24], match_tolerance_frames=1)
        scored = shot_cuts.score_cuts(result, labels)
        self.assertEqual([pair["detection"] for pair in scored["matched_cuts"]], [10, 20, 24])
        self.assertEqual(scored["false_alarms"], [])

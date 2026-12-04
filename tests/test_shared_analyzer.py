"""End-to-end checks of the CLI and actual notebook code with cached CPU detections."""

import contextlib
import csv
import io
import json
import runpy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

import ball_benchmark
import pipeline
from tests.synthetic_fixture import FRAME_COUNT, FRAME_LEVELS, write_frame_clip
from tests.test_detection_cache import tensor


ROOT = Path(pipeline.__file__).parent
ARTIFACTS = {"tracks.csv", "player_stats.csv", "run.json", "minimap.mp4"}


class SharedAnalyzerTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        clip = write_frame_clip(self.directory)
        weights = self.directory / "stub.pt"
        weights.write_bytes(b"fixture detector weights")
        spec = pipeline.load_json(ROOT / "configs" / "example.json")
        spec.update(
            video_path=clip.name,
            n_frames=FRAME_COUNT,
            stride=2,
            chunk=1,
            tracker=str(ROOT / "bytetrack_football.yaml"),
            calibration={
                "source_frame": 0,
                "image_points": [[0, 0], [40, 0], [40, 40], [0, 40]],
                "pitch_points": [[0, 0], [40, 0], [40, 40], [0, 40]],
            },
            detector=dict(spec["detector"], weights=weights.name),
            team_map={"0": "North FC", "1": "South FC"},
        )
        self.spec = spec
        self.config = self.directory / "match.json"
        self.write_config()

        boxes = SimpleNamespace(
            xyxy=tensor(np.array([[4.0, 5.0, 14.0, 17.0]])),
            cls=tensor(np.array([0.0])),
            conf=tensor(np.array([0.95])),
        )
        self.detector = Mock(return_value=[SimpleNamespace(boxes=boxes)])
        self.detector.track.side_effect = AssertionError("YOLO tracking should never run")
        self.get_model = self.enterContext(patch.object(pipeline, "get_model", return_value=self.detector))
        # The five-frame fixture uses gray pixels. Supply a fixture grass mask.
        self.enterContext(patch.object(pipeline, "pitch_mask",
                                      side_effect=lambda image: np.full(image.shape[:2], 255, dtype=np.uint8)))

    def write_config(self):
        self.config.write_text(json.dumps(self.spec), encoding="utf-8")

    def cli(self, output):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (patch.object(sys, "argv", [str(ROOT / "analyze.py"), str(self.config), str(output)]),
              contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr)):
            with self.assertRaises(SystemExit) as exit_result:
                runpy.run_path(str(ROOT / "analyze.py"), run_name="__main__")
        return exit_result.exception.code, stdout.getvalue(), stderr.getvalue()

    def notebook_cell(self, tag, scope):
        notebook = pipeline.load_json(ROOT / "notebooks" / "football_analytics.ipynb")
        (cell,) = [cell for cell in notebook["cells"] if tag in cell["metadata"].get("tags", [])]
        exec(compile("".join(cell["source"]), f"<notebook {tag}>", "exec"), scope)

    def assert_artifacts(self, output):
        self.assertEqual({path.name for path in output.iterdir() if not path.name.startswith(".")}, ARTIFACTS)
        with (output / "tracks.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([int(row["source_frame"]) for row in rows], [0, 2, 4])
        self.assertEqual([float(row["timestamp_s"]) for row in rows], [0.0, 1.0, 2.0])
        self.assertEqual([row["mapping_quality"] for row in rows],
                         ["calibrated", "featureless", "featureless"])
        self.assertEqual([row["mapping_status"] for row in rows],
                         ["mapped", "unmapped", "unmapped"])
        self.assertTrue(all(row["pitch_x_m"] == "" and row["pitch_y_m"] == "" for row in rows[1:]))
        self.assertIn(rows[0]["team"], self.spec["teams"])
        with (output / "player_stats.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(list(csv.DictReader(handle)), [])
        manifest = pipeline.load_json(output / "run.json")
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["provenance"]["checkpoint_identity"]["processing mode"], "cached ByteTrack replay")
        self.assertEqual(manifest["mapping_quality"]["4"]["reference_source_frame"], 0)
        self.assertEqual(set(manifest["files"]), ARTIFACTS - {"run.json"})
        capture = cv2.VideoCapture(str(output / "minimap.mp4"))
        try:
            self.assertTrue(capture.isOpened())
            self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 1.0)
            self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 3)
        finally:
            capture.release()

    def test_cli_and_notebook_produce_the_same_artifact_types(self):
        cli_output = self.directory / "cli output"
        code, stdout, stderr = self.cli(cli_output)
        self.assertEqual(code, 0, stderr)
        self.assertIn(str(cli_output / "minimap.mp4"), stdout)
        self.assert_artifacts(cli_output)
        self.assertEqual(self.detector.call_count, 3)
        self.detector.reset_mock()

        import matplotlib.pyplot as plt

        self.addCleanup(plt.close, "all")
        notebook_output = self.directory / "notebook"
        scope = {"config_path": self.config, "output_dir": notebook_output}
        with patch.object(plt, "show"), contextlib.redirect_stdout(io.StringIO()):
            self.notebook_cell("landmark-preview", scope)
            self.assertAlmostEqual(float(scope["frame"].mean()), FRAME_LEVELS[0], delta=8)
            self.notebook_cell("team-preview", scope)
            self.assertEqual(scope["sheet"].shape[0], 220)
        self.assertEqual(self.detector.call_count, 3)
        models_loaded = self.get_model.call_count
        with contextlib.redirect_stdout(io.StringIO()):
            self.notebook_cell("analysis", scope)
        self.assertEqual(self.detector.call_count, 3)
        self.assertEqual(self.get_model.call_count, models_loaded)
        self.assertEqual({path.name for path in scope["files"].values()}, ARTIFACTS)
        self.assert_artifacts(notebook_output)
        for name in ("tracks.csv", "player_stats.csv"):
            self.assertEqual((cli_output / name).read_bytes(), (notebook_output / name).read_bytes())
        self.detector.track.assert_not_called()

    def test_invalid_config_exits_before_inference(self):
        self.spec["calibration"]["source_frame"] = 2
        self.write_config()
        output = self.directory / "invalid"
        code, _, stderr = self.cli(output)
        self.assertEqual(code, 1)
        self.assertIn("error:", stderr)
        self.assertIn("first scheduled source frame", stderr)
        self.get_model.assert_not_called()
        self.assertFalse(output.exists())

    def test_invalid_tracker_exits_before_inference(self):
        invalid_tracker = self.directory / "invalid.yaml"
        invalid_tracker.write_text("tracker_type: botsort\n", encoding="utf-8")
        self.spec["tracker"] = invalid_tracker.name
        self.write_config()
        code, _, stderr = self.cli(self.directory / "invalid-tracker")
        self.assertEqual(code, 1)
        self.assertIn("Set tracker_type to bytetrack", stderr)
        self.get_model.assert_not_called()

    def test_cli_incomplete_detection_keeps_saved_chunks_for_retry(self):
        output = self.directory / "retry"
        decode = pipeline._decode_schedule

        def decode_prefix(capture, schedule):
            yield next(decode(capture, schedule))
            yield schedule[1], None

        with patch.object(pipeline, "_decode_schedule", side_effect=decode_prefix):
            code, _, stderr = self.cli(output)
        self.assertEqual(code, 1)
        self.assertIn("Detection incomplete", stderr)
        self.assertIn("Rerun with the same config and output directory", stderr)
        (first_chunk,) = (output / ".work" / "detections").glob("*/chunk_*.json")
        self.assertEqual(pipeline.load_json(first_chunk)["frames"][0]["source_frame"], 0)
        self.assertTrue(all(not (output / artifact).exists() for artifact in ARTIFACTS))

        self.detector.reset_mock()
        code, stdout, stderr = self.cli(output)
        self.assertEqual(code, 0, stderr)
        self.assertIn("Detecting from source frame 2", stdout)
        self.assertEqual(self.detector.call_count, 2)
        self.assert_artifacts(output)

    def test_optional_ball_stage_keeps_player_exports_and_cache_compatible(self):
        output = self.directory / "optional-ball"
        files = pipeline.analyze_clip(self.config, output, log=lambda _: None)
        expected = {name: files[name].read_bytes() for name in ("tracks", "player_stats")}
        before = pipeline.load_json(files["run"])
        cfg = pipeline.load_clip_config(self.config)
        saved_track_dir = before["provenance"]["run_dir"]
        legacy = pipeline.load_run(saved_track_dir, cfg)
        self.assertEqual(len(legacy["frames"]), 3)
        self.assert_artifacts(output)
        self.detector.predict.assert_not_called()

        self.spec["ball_tracking"] = {"device": "cpu"}
        self.write_config()
        empty = SimpleNamespace(xyxy=tensor(np.empty((0, 4))), cls=tensor(np.empty((0,))),
                                conf=tensor(np.empty((0,))))
        one = SimpleNamespace(xyxy=tensor(np.array([[20., 20., 26., 26.]])),
                              cls=tensor(np.array([32.])), conf=tensor(np.array([.8])))
        self.detector.names = {32: "sports ball"}
        self.detector.predict.side_effect = [[SimpleNamespace(boxes=boxes)] for boxes in (one, empty, one)]
        files = pipeline.analyze_clip(self.config, output, log=lambda _: None)
        self.assertEqual(self.detector.call_count, 3)
        self.assertEqual(self.detector.predict.call_count, 3)
        for name, blob in expected.items():
            self.assertEqual(files[name].read_bytes(), blob)
        with files["ball"].open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([int(r["source_frame"]) for r in rows], [0, 2, 4])
        self.assertEqual([float(r["timestamp_s"]) for r in rows], [0, 1, 2])
        self.assertEqual([r["observation_status"] for r in rows], ["uncertain", "missing", "uncertain"])
        manifest = pipeline.load_json(files["run"])
        self.assertEqual(manifest["provenance"]["run_dir"], saved_track_dir)
        self.assertEqual(manifest["files"]["ball.csv"]["rows"], 3)

        annotation = self.directory / "ball-labels.json"
        pipeline.save_json({
            "schema_version": 1, "clip_id": "CPU fixture", "image_size_px": [64, 48], "source_fps": 2,
            "source_video_sha256": manifest["source_video"]["sha256"],
            "frames": {"0": {"status": "visible", "center_px": [23, 23]}, "2": {"status": "not_visible"}},
        }, str(annotation))
        scored = ball_benchmark.score_saved_ball_runs([(output, annotation)])
        self.assertEqual(scored["overall"]["misses"], 1)
        self.assertEqual(scored["overall"]["true_negatives"], 1)

        baseline_ball = files["ball"].read_bytes()
        self.spec["ball_tracking"]["crop_retry"] = False
        self.write_config()
        files = pipeline.analyze_clip(self.config, output, log=lambda _: None)
        self.assertEqual(files["ball"].read_bytes(), baseline_ball)
        self.assertEqual(pipeline.load_json(files["run"]), manifest)
        self.assertEqual(self.detector.predict.call_count, 3)

        self.spec["ball_tracking"] = False
        self.write_config()
        files = pipeline.analyze_clip(self.config, output, log=lambda _: None)
        self.assert_artifacts(output)
        self.assertEqual(self.detector.predict.call_count, 3)
        self.assertEqual(pipeline.load_json(files["run"]), before)

    def test_crop_retry_reports_extra_calls_and_observation_source(self):
        write_frame_clip(self.directory, fps=25)
        self.spec.update(stride=1, ball_tracking={"device": "cpu", "crop_retry": True})
        self.write_config()

        def boxes(x):
            coords = np.array([[x - 2, 20., x + 2, 26.]]) if x is not None else np.empty((0, 4))
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=tensor(coords), cls=tensor(np.full(len(coords), 32)),
                                                          conf=tensor(np.full(len(coords), .85))))]

        self.detector.names = {32: "sports ball"}
        self.detector.predict.side_effect = [boxes(x) for x in (20, 21, 22, None, 24, 23)]
        files = pipeline.analyze_clip(self.config, self.directory / "retry-ball", log=lambda _: None)
        with files["ball"].open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["retry_attempted"] for row in rows], ["0", "0", "0", "1", "0"])
        self.assertEqual(rows[3]["detection_source"], "crop_retry")
        self.assertEqual(rows[3]["image_x_px"], "23.0")
        retry = pipeline.load_json(files["run"])["provenance"]["ball_tracking"]["crop_retry"]
        self.assertEqual((retry["extra_detector_calls"], retry["accepted_observations"]), (1, 1))
        self.assertEqual(self.detector.predict.call_count, 6)
        self.assertEqual(self.detector.predict.call_args.kwargs["classes"], [32])
        self.assertEqual(self.detector.predict.call_args.kwargs["imgsz"], 320)

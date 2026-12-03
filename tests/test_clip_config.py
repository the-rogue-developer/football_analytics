"""Exercise per-clip JSON configuration with synthetic video and stub inference."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np

import pipeline
from tests.synthetic_fixture import FRAME_COUNT, write_frame_clip


def stub_detector():
    boxes = MagicMock()
    boxes.__len__.return_value = 1
    boxes.xyxy.cpu.return_value.numpy.return_value = np.array([[10, 10, 30, 30]])
    boxes.id.cpu.return_value.numpy.return_value = np.array([1])
    detector = Mock()
    detector.return_value = detector.track.return_value = [SimpleNamespace(boxes=boxes)]
    return detector


class ClipConfigTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))

    def make_match(self, name):
        directory = self.directory / name
        directory.mkdir()
        clip = write_frame_clip(directory)
        original_tracker = Path(pipeline.__file__).with_name("bytetrack_football.yaml")
        (directory / "bytetrack.yaml").write_bytes(original_tracker.read_bytes())
        (directory / "yolo11n.pt").write_bytes(b"stub detector n")
        return directory / "match.json", {
            "video_path": clip.name,
            "start": 0,
            "n_frames": FRAME_COUNT,
            "stride": 2,
            "pitch": {"length_m": 105, "width_m": 68},
            "calibration": {
                "source_frame": 0,
                "image_points": [[0, 0], [40, 0], [40, 40], [0, 40]],
                "pitch_points": [[0, 0], [40, 0], [40, 40], [0, 40]],
            },
            "teams": ["North FC", "South FC"],
            "team_map": {"0": "North FC", "1": "South FC"},
            "detector": {"weights": "yolo11n.pt", "conf": 0.2, "imgsz": 640},
            "tracker": "bytetrack.yaml",
        }

    def load_match(self, path, spec):
        path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
        return pipeline.load_clip_config(path)

    def test_calibration_keyframes_use_original_frame_numbers_and_change_run_identity(self):
        path, spec = self.make_match("keyframes")
        spec.update(start=1, n_frames=4, chunk=1)
        spec["calibration"]["source_frame"] = 1
        spec["calibration_keyframes"] = [dict(spec["calibration"], source_frame=3)]
        cfg = self.load_match(path, spec)
        anchor = cfg["calibration_keyframes"][3]
        self.assertEqual(anchor["timestamp_s"], 1.5)
        run = path.parent / "run"
        detector = stub_detector()
        with patch.object(pipeline, "get_model", return_value=detector):
            detector.track.side_effect = [detector.track.return_value, RuntimeError("interrupted")]
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                pipeline.run(cfg, run, team_map={}, log=Mock())
            detector.track.side_effect = None
            self.assertEqual(pipeline.run(cfg, run, team_map={}, log=Mock()), "complete")
        data = pipeline.load_run(run)
        self.assertEqual(data["mapping_quality"][1]["status"], "calibrated")
        self.assertIsNone(data["mapping_quality"][1]["reference_source_frame"])
        spec["calibration_keyframes"][0]["pitch_points"] = [[5, 0], [45, 0], [45, 40], [5, 40]]
        changed = self.load_match(path, spec)
        with patch.object(pipeline, "get_model") as get_model:
            with self.assertRaisesRegex(pipeline.CheckpointMismatchError, "changed input.*calibration"):
                pipeline.run(changed, run, team_map={}, log=Mock())
            get_model.assert_not_called()

    def test_invalid_calibration_keyframes_fail_validation(self):
        path, spec = self.make_match("invalid_keyframes")
        anchor = dict(spec["calibration"], source_frame=2)
        for anchors, error in (
            (None, "must be an array"),
            ([dict(anchor, source_frame=3)], "must be a sampled source frame"),
            ([dict(anchor, source_frame=6)], "must be a sampled source frame"),
            ([dict(anchor, source_frame=0)], "duplicates"),
            ([anchor, anchor], "duplicates"),
            ([dict(anchor, image_points=[[0, 0], [10, 0], [20, 0], [30, 0]])], "usable landmark"),
            ([dict(anchor, pitch_points=[[0, 0], [400, 0], [40, 40], [0, 40]])], "pitch dimensions"),
        ):
            with self.subTest(anchors=anchors), self.assertRaisesRegex(ValueError, error):
                self.load_match(path, dict(spec, calibration_keyframes=anchors))

    def test_two_matches_use_their_own_calibration_teams_and_models(self):
        first_path, first_spec = self.make_match("first")
        second_path, second_spec = self.make_match("second")
        tracker = second_path.with_name("custom_tracker.yaml")
        original_tracker = Path(pipeline.__file__).with_name("bytetrack_football.yaml")
        tracker.write_bytes(original_tracker.read_bytes())
        (second_path.parent / "yolo11s.pt").write_bytes(b"stub detector s")

        second_spec.update(
            start=1,
            n_frames=4,
            pitch={"length_m": 90, "width_m": 50},
            teams=["City", "Atl\u00e9tico"],
            team_map={"0": "Atl\u00e9tico", "1": "City"},
            detector={"weights": "yolo11s.pt", "conf": 0.4, "imgsz": 320},
            tracker=tracker.name,
        )
        second_spec["calibration"].update(
            source_frame=1, pitch_points=[[5, 10], [85, 10], [85, 30], [5, 30]]
        )
        first = self.load_match(first_path, first_spec)
        second = self.load_match(second_path, second_spec)
        self.assertNotEqual(first["clip"], second["clip"])
        self.assertEqual(second["pitch"], {"length_m": 90.0, "width_m": 50.0})

        detectors = [stub_detector() for _ in range(4)]
        yolo = Mock(side_effect=detectors)
        kmeans = SimpleNamespace(n_clusters=2, cluster_centers_=np.array([[10, 20, 30], [40, 50, 60]]),
                                 predict=Mock(return_value=np.array([0])))
        with (patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=yolo)}),
              patch.object(pipeline, "in_pitch_dynamic", return_value=True)):
            for cfg, run_dir, sample_count in (
                (first, first_path.parent / "run", 3),
                (second, second_path.parent / "run", 2),
            ):
                colors, _ = pipeline.collect_color_samples(cfg, log=Mock())
                self.assertEqual(colors.shape, (sample_count, 3))
                self.assertEqual(pipeline.run(cfg, run_dir, kmeans=kmeans, log=Mock()), "complete")

        self.assertEqual(
            yolo.call_args_list,
            [call(first["weights"]), call(first["weights"]),
             call(second["weights"]), call(second["weights"])],
        )
        for sample_model, track_model, conf, imgsz, tracker_setting in (
            (*detectors[:2], 0.2, 640, first["tracker"]),
            (*detectors[2:], 0.4, 320, str(tracker)),
        ):
            self.assertEqual(sample_model.call_args.kwargs["conf"], conf)
            self.assertEqual(sample_model.call_args.kwargs["imgsz"], imgsz)
            self.assertEqual(track_model.track.call_args.kwargs["conf"], conf)
            self.assertEqual(track_model.track.call_args.kwargs["imgsz"], imgsz)
            self.assertEqual(track_model.track.call_args.kwargs["tracker"], tracker_setting)

        for config_path, frames, team, point in (
            (first_path, [0, 2, 4], "North FC", [20, 30]),
            (second_path, [1, 3], "Atl\u00e9tico", [45, 25]),
        ):
            data = pipeline.load_run(config_path.parent / "run")
            self.assertEqual([info["source_frame"] for info in data["frame_info"].values()], frames)
            for offset, rows in data["frames"].items():
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0][5], team)
                if offset == 0:
                    np.testing.assert_allclose(rows[0][6:8], point, atol=1e-6)
                else:
                    self.assertEqual(rows[0][6:8], (None, None))
                    self.assertEqual(data["mapping_quality"][offset]["status"], "featureless")
                self.assertEqual(rows[0][8], "unknown")

    def test_invalid_landmark_arrays_fail_before_inference(self):
        path, spec = self.make_match("invalid_landmarks")
        valid = spec["calibration"]
        with patch.object(pipeline, "get_model") as get_model:
            for updates, message in (
                ({"image_points": [[0, 0], [40, 0], [40, 40]]}, "at least four pairs"),
                ({"image_points": [[0, 0], [40, 0], [40, 40], [0]]}, "finite"),
                ({"image_points": [[0, 0], [40, 0], [40, 40], [0, float("inf")]]}, "finite"),
                ({"image_points": [[0, 0], [40, 0], [40, 40], [0, True]]}, "finite"),
                ({"image_points": [[0, 0], [0, 0], [40, 40], [0, 40]]}, "usable landmark"),
                ({
                    "image_points": [[0, 0], [10, 0], [20, 0], [0, 10]],
                    "pitch_points": [[0, 0], [20, 0], [40, 0], [0, 20]],
                }, "usable landmark"),
                ({"pitch_points": [[0, 0], [106, 0], [105, 68], [0, 68]]}, "pitch dimensions"),
            ):
                with self.subTest(updates=updates):
                    with self.assertRaisesRegex(ValueError, message):
                        self.load_match(path, dict(spec, calibration=dict(valid, **updates)))
            get_model.assert_not_called()

    def test_invalid_pitch_or_calibration_frame_fails_before_inference(self):
        path, spec = self.make_match("invalid_config")
        with patch.object(pipeline, "get_model") as get_model:
            for length, width in ((0, 68), (105, -1), (105, float("inf"))):
                with self.subTest(length=length, width=width):
                    with self.assertRaisesRegex(ValueError, "positive|finite"):
                        self.load_match(path, dict(spec, pitch={"length_m": length, "width_m": width}))

            with self.assertRaisesRegex(ValueError, r"first scheduled source frame \(1\), got 0"):
                self.load_match(path, dict(spec, start=1, n_frames=4))
            get_model.assert_not_called()

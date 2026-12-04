"""Raw detection cache checks using decoded CPU fixture frames and stub inference."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import pipeline
from tests.synthetic_fixture import FRAME_COUNT, FRAME_LEVELS, write_frame_clip


def tensor(values):
    return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: values))


class DetectionCacheTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.clip = write_frame_clip(directory)
        self.weights = directory / "stub.pt"
        self.weights.write_bytes(b"fake detector weights")
        self.tracker = directory / "tracker.yaml"
        tracker_settings = Path(pipeline.__file__).with_name("bytetrack_football.yaml")
        self.tracker.write_bytes(tracker_settings.read_bytes())
        self.config_path = directory / "match.json"
        self.cache_root = directory / "detections"
        self.spec = {
            "video_path": self.clip.name,
            "start": 0,
            "n_frames": FRAME_COUNT,
            "stride": 2,
            "chunk": 1,
            "pitch": {"length_m": 105, "width_m": 68},
            "calibration": {
                "source_frame": 0,
                "image_points": [[0, 0], [40, 0], [40, 40], [0, 40]],
                "pitch_points": [[0, 0], [40, 0], [40, 40], [0, 40]],
            },
            "teams": ["North FC", "South FC"],
            "team_map": {"0": "North FC", "1": "South FC"},
            "detector": {"weights": self.weights.name, "conf": 0.2, "imgsz": 640},
            "tracker": self.tracker.name,
        }
        self.model = Mock(side_effect=self.detect)
        self.get_model = self.enterContext(patch.object(pipeline, "get_model", return_value=self.model))
        self.enterContext(patch.object(pipeline, "pitch_mask", side_effect=AssertionError("used pitch mask")))
        self.model.track.side_effect = AssertionError("used tracking")

    def config(self, **updates):
        self.config_path.write_text(json.dumps(dict(self.spec, **updates)), encoding="utf-8")
        return pipeline.load_clip_config(self.config_path)

    def detect(self, frame, *, classes, conf, imgsz, verbose):
        self.assertEqual(classes, [0])
        source_index = int(np.argmin(np.abs(np.asarray(FRAME_LEVELS) - frame.mean())))
        boxes, scores = {
            0: ([[2, 3, 10, 12]], [0.9]),
            2: ([], []),
            4: ([[1, 2, 10, 14], [12, 13, 26, 30]], [0.8, 0.5]),
        }[source_index]
        return [SimpleNamespace(boxes=SimpleNamespace(
            xyxy=tensor(np.asarray(boxes, dtype=float).reshape(-1, 4)),
            cls=tensor(np.zeros(len(scores))), conf=tensor(np.asarray(scores)),
        ))]

    def run_detector(self, cfg, log=None):
        return pipeline.run_detection(cfg, self.cache_root, log=log if log is not None else Mock())

    def assert_frames_seen(self, indexes):
        decoded_levels = [float(result.args[0].mean()) for result in self.model.call_args_list]
        np.testing.assert_allclose(decoded_levels, [FRAME_LEVELS[i] for i in indexes], atol=8)

    def test_resume_after_saved_chunk_matches_uninterrupted_detection(self):
        cfg = self.config()

        def stop_after_first_chunk(message):
            if message.startswith("Saved detections for 1/3"):
                raise RuntimeError("interrupted after first chunk")

        with self.assertRaisesRegex(RuntimeError, "interrupted after first chunk"):
            self.run_detector(cfg, log=stop_after_first_chunk)
        self.assert_frames_seen([0])
        (partial_cache,) = self.cache_root.iterdir()
        with self.assertRaisesRegex(pipeline.DetectionCacheError, "Incomplete detection cache.*1/3"):
            next(pipeline.iter_cached_detections(partial_cache))

        self.model.reset_mock()
        logs = []
        status, resumed_cache = self.run_detector(cfg, log=logs.append)
        self.assertEqual((status, resumed_cache), ("complete", partial_cache))
        self.assertIn("Detecting from source frame 2", logs[0])
        self.assert_frames_seen([2, 4])
        resumed = list(pipeline.iter_cached_detections(resumed_cache))

        uninterrupted_root = self.cache_root.with_name("uninterrupted")
        status, uninterrupted_cache = pipeline.run_detection(
            self.config(chunk=2), uninterrupted_root, log=Mock()
        )
        self.assertEqual(status, "complete")
        self.assertEqual(resumed_cache.name, uninterrupted_cache.name)
        self.assertEqual(resumed, list(pipeline.iter_cached_detections(uninterrupted_cache)))
        self.get_model.reset_mock()
        resumed_tracks = pipeline.replay_tracks(resumed_cache, cfg["tracker"])
        self.assertEqual(resumed_tracks, pipeline.replay_tracks(uninterrupted_cache, cfg["tracker"]))
        self.assertTrue(resumed_tracks[0]["tracks"])
        self.get_model.assert_not_called()
        self.assertEqual([record["source_frame"] for record in resumed], [0, 2, 4])
        self.assertEqual([record["timestamp_s"] for record in resumed], [0.0, 1.0, 2.0])
        self.assertEqual([len(record["detections"]) for record in resumed], [1, 0, 2])
        self.assertEqual(resumed[0]["detections"], [
            {"xyxy": [2.0, 3.0, 10.0, 12.0], "class_id": 0, "confidence": 0.9},
        ])
        self.model.track.assert_not_called()

    def test_replay_uses_fresh_trackers_and_advances_empty_frames(self):
        from ultralytics.trackers.byte_tracker import BYTETracker

        cfg = self.config()
        status, cache = self.run_detector(cfg)
        self.assertEqual(status, "complete")
        self.get_model.reset_mock()
        with patch.object(BYTETracker, "update", autospec=True, side_effect=BYTETracker.update) as update:
            first = pipeline.replay_tracks(cache, cfg["tracker"])
            second = pipeline.replay_tracks(cache, cfg["tracker"])

        self.get_model.assert_not_called()
        self.assertEqual(first, second)
        self.assertEqual([frame["source_frame"] for frame in first], [0, 2, 4])
        self.assertEqual([frame["timestamp_s"] for frame in first], [0.0, 1.0, 2.0])
        self.assertEqual([[track["raw_track_id"] for track in frame["tracks"]] for frame in first],
                         [[1], [], [1]])
        calls = [call.args for call in update.call_args_list]
        self.assertEqual([len(boxes) for _, boxes in calls], [1, 0, 2, 1, 0, 2])
        self.assertIsNot(calls[0][0], calls[3][0])
        self.assertEqual(calls[0][0].frame_id, 3)
        self.assertEqual(calls[3][0].frame_id, 3)
        np.testing.assert_allclose(calls[0][1].xyxy, [[2, 3, 10, 12]])
        np.testing.assert_allclose(calls[0][1].conf, [0.9])
        np.testing.assert_array_equal(calls[0][1].cls, [0])

    def test_camera_compensated_replay_uses_the_matching_source_frames(self):
        from ultralytics.trackers.utils.gmc import GMC

        cfg = self.config()
        _, cache = self.run_detector(cfg)
        self.tracker.write_text(
            self.tracker.read_text(encoding="utf-8") + "\ngmc_method: sparseOptFlow\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "needs the original video path"):
            pipeline.replay_tracks(cache, self.tracker)
        with self.assertRaisesRegex(ValueError, "does not match the detection cache"):
            pipeline.replay_tracks(cache, self.tracker, video_path=self.weights)
        self.get_model.reset_mock()
        with patch.object(GMC, "apply", autospec=True, return_value=np.eye(2, 3)) as compensate:
            frames = pipeline.replay_tracks(cache, self.tracker, video_path=self.clip)
        self.assertEqual([frame["source_frame"] for frame in frames], [0, 2, 4])
        np.testing.assert_allclose(
            [call.args[1].mean() for call in compensate.call_args_list],
            FRAME_LEVELS[::2],
            atol=8,
        )
        self.get_model.assert_not_called()

    def test_same_cache_accepts_different_tracker_settings(self):
        cfg = self.config()
        status, cache = self.run_detector(cfg)
        self.assertEqual(status, "complete")
        self.get_model.reset_mock()

        strict_tracker = self.tracker.with_name("strict_tracker.yaml")
        strict_tracker.write_text(
            self.tracker.read_text(encoding="utf-8").replace("track_high_thresh: 0.25", "track_high_thresh: 0.95"),
            encoding="utf-8",
        )
        standard = pipeline.replay_tracks(cache, cfg["tracker"])
        strict = pipeline.replay_tracks(cache, strict_tracker)

        self.get_model.assert_not_called()
        self.assertEqual([frame["source_frame"] for frame in standard],
                         [frame["source_frame"] for frame in strict])
        self.assertEqual([len(frame["tracks"]) for frame in standard], [1, 0, 1])
        self.assertEqual([len(frame["tracks"]) for frame in strict], [0, 0, 0])

    def test_calibration_and_team_and_tracker_changes_reuse_the_cache(self):
        status, original = self.run_detector(self.config())
        self.assertEqual(status, "complete")
        self.get_model.reset_mock()
        new_tracker = self.tracker.with_name("other_tracker.yaml")
        new_tracker.write_text("tracker_type: bytetrack\ntrack_buffer: 20\n", encoding="utf-8")
        changed = self.config(
            calibration=dict(self.spec["calibration"], pitch_points=[[0, 0], [60, 0], [60, 60], [0, 60]]),
            teams=["East FC", "West FC"],
            team_map={"0": "West FC", "1": "East FC"},
            tracker=new_tracker.name,
        )
        self.assertEqual(self.run_detector(changed), ("complete", original))
        self.get_model.assert_not_called()

    def test_detector_settings_and_weights_bytes_build_new_caches(self):
        status, original = self.run_detector(self.config())
        self.assertEqual(status, "complete")
        baseline = list(pipeline.iter_cached_detections(original))
        self.get_model.reset_mock()
        self.model.reset_mock()
        changed_cfg = self.config(detector=dict(self.spec["detector"], conf=0.4, imgsz=320))
        status, changed = self.run_detector(changed_cfg)
        self.assertEqual(status, "complete")
        self.assertNotEqual(changed, original)
        self.assert_frames_seen([0, 2, 4])
        self.assertEqual(self.model.call_args.kwargs["conf"], 0.4)
        self.assertEqual(self.model.call_args.kwargs["imgsz"], 320)
        self.get_model.assert_called_once_with(str(self.weights))

        self.weights.write_bytes(b"updated detector weights")
        self.get_model.reset_mock()
        status, new_weights = self.run_detector(changed_cfg)
        self.assertEqual(status, "complete")
        self.assertNotIn(new_weights, (original, changed))
        self.get_model.assert_called_once()
        self.assertEqual(list(pipeline.iter_cached_detections(original)), baseline)

    def test_gaps_and_malformed_records_fail_before_inference_or_read(self):
        cfg = self.config()
        _, cache = self.run_detector(cfg)
        chunks = sorted(cache.glob("chunk_*.json"))
        first = chunks[0]
        first_text = first.read_text(encoding="utf-8")
        second = chunks[1]
        second_text = second.read_text(encoding="utf-8")

        def require_invalid(message):
            self.get_model.reset_mock()
            with self.assertRaisesRegex(pipeline.DetectionCacheError, message):
                self.run_detector(cfg)
            self.get_model.assert_not_called()
            with self.assertRaisesRegex(pipeline.DetectionCacheError, message):
                next(pipeline.iter_cached_detections(cache))

        second.unlink()
        require_invalid("contiguous coverage")
        second.write_text(second_text, encoding="utf-8")
        first.write_text("not valid JSON", encoding="utf-8")
        require_invalid("cannot read JSON")

        for change, message in (
            ({"source_frame": 2}, "expected source frame 0"),
            ({"timestamp_s": 1.0}, "wrong timestamp"),
            ({"detections": [{"xyxy": [0, 2], "class_id": 0, "confidence": 0.5}]}, "invalid xyxy box"),
        ):
            with self.subTest(change=change):
                data = json.loads(first_text)
                data["frames"][0].update(change)
                first.write_text(json.dumps(data), encoding="utf-8")
                require_invalid(message)

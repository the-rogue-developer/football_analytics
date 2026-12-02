"""Checkpoint and video-cache validation on CPU with synthetic input files."""

import json
import os
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

import pipeline
from tests.synthetic_fixture import FRAME_COUNT, FRAME_LEVELS, write_frame_clip


class CheckpointIdentityTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.clip = write_frame_clip(self.directory)
        self.tracker = self.directory / "tracker.yaml"
        self.tracker.write_text("tracker_type: bytetrack\ntrack_buffer: 90\n", encoding="utf-8")
        self.weights = self.directory / "detector.pt"
        self.weights.write_bytes(b"stub model weights")
        self.run_dir = self.directory / "run"
        self.config_path = self.directory / "match.json"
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

        self.centres = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])
        self.kmeans = SimpleNamespace(n_clusters=2, cluster_centers_=self.centres)
        boxes = MagicMock(id=None)
        self.model = Mock()
        self.model.track.return_value = [SimpleNamespace(boxes=boxes)]
        self.get_model = self.enterContext(patch.object(pipeline, "get_model", return_value=self.model))
        self.logs = []

    def load_config(self, **updates):
        self.config_path.write_text(json.dumps(dict(self.spec, **updates)), encoding="utf-8")
        return pipeline.load_clip_config(self.config_path)

    def run_clip(self, cfg):
        return pipeline.run(cfg, self.run_dir, kmeans=self.kmeans, log=self.logs.append)

    def assert_checkpoint_mismatch(self, cfg, field):
        self.get_model.reset_mock()
        self.logs.clear()
        previous = self.checkpoint_contents()
        pattern = re.escape(field) + r".*Start a new run directory"
        with self.assertRaisesRegex(pipeline.CheckpointMismatchError, pattern):
            self.run_clip(cfg)
        self.get_model.assert_not_called()
        self.assertEqual(self.logs, [])
        self.assertEqual(self.checkpoint_contents(), previous)

    def checkpoint_contents(self):
        return {path.name: path.read_bytes() for path in self.run_dir.glob("checkpoints/ckpt_*.pkl")}

    def replacement_clip(self):
        replacement_dir = self.directory / "replacement"
        replacement_dir.mkdir()
        with patch("tests.synthetic_fixture.FRAME_LEVELS", tuple(reversed(FRAME_LEVELS))):
            return write_frame_clip(replacement_dir)

    def test_identical_inputs_resume_then_report_complete(self):
        cfg = self.load_config()
        self.model.track.side_effect = [self.model.track.return_value, RuntimeError("interrupted")]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_clip(cfg)
        self.assertEqual(pipeline.progress(cfg, self.run_dir), (1, 3))

        first = self.run_dir / "checkpoints" / "ckpt_000000.pkl"
        checkpoint = pipeline.load_pickle(first)
        self.assertEqual(checkpoint["schema_version"], pipeline.CHECKPOINT_SCHEMA_VERSION)
        self.assertEqual(checkpoint["run_identity"]["team cluster centres"]["values"], self.centres.tolist())

        self.model.track.side_effect = None
        self.model.track.reset_mock()
        self.logs.clear()
        self.assertEqual(self.run_clip(self.load_config()), "complete")
        self.assertIn("Starting at source frame 2", self.logs[0])
        means = [float(result.args[0].mean()) for result in self.model.track.call_args_list]
        np.testing.assert_allclose(means, [FRAME_LEVELS[2], FRAME_LEVELS[4]], atol=8)

        self.get_model.reset_mock()
        self.logs.clear()
        self.assertEqual(self.run_clip(self.load_config()), "complete")
        self.assertIn("Already finished", self.logs[0])
        self.get_model.assert_not_called()

    def test_video_replaced_at_same_path_invalidates_checkpoint(self):
        cfg = self.load_config()
        self.assertEqual(self.run_clip(cfg), "complete")
        os.replace(self.replacement_clip(), self.clip)
        changed = self.load_config()
        self.assertEqual((cfg["fps"], cfg["total_frames"]), (changed["fps"], changed["total_frames"]))
        self.assert_checkpoint_mismatch(changed, "source video")

    def test_tracker_replaced_at_same_path_invalidates_checkpoint(self):
        cfg = self.load_config()
        self.assertEqual(self.run_clip(cfg), "complete")
        self.tracker.write_text("tracker_type: bytetrack\ntrack_buffer: 45\n", encoding="utf-8")
        self.assert_checkpoint_mismatch(self.load_config(), "tracker YAML")

    def test_completed_run_rejects_changed_processing_inputs(self):
        cfg = self.load_config()
        self.assertEqual(self.run_clip(cfg), "complete")
        options = (
            ("calibration", {"calibration": dict(
                self.spec["calibration"], pitch_points=[[0, 0], [60, 0], [60, 40], [0, 40]]
            )}),
            ("detector settings", {"detector": dict(self.spec["detector"], conf=0.4)}),
            ("frame range", {"start": 1, "n_frames": 4,
                             "calibration": dict(self.spec["calibration"], source_frame=1)}),
            ("stride", {"stride": 1}),
            ("team labels", {"team_map": {"0": "South FC", "1": "North FC"}}),
        )
        for field, updates in options:
            with self.subTest(field=field):
                self.assert_checkpoint_mismatch(self.load_config(**updates), field)

        self.kmeans.cluster_centers_ = self.centres + 1
        self.assert_checkpoint_mismatch(cfg, "team cluster centres")
        self.kmeans.cluster_centers_ = self.centres
        self.weights.write_bytes(b"new weights at same path")
        self.assert_checkpoint_mismatch(cfg, "detector weights")

    def test_stale_local_cache_is_rejected_before_inference(self):
        cache = self.directory / "cache.avi"
        cfg = self.load_config(local_clip=cache.name)
        os.replace(self.replacement_clip(), cache)
        original = cache.read_bytes()

        for operation in (self.run_clip, pipeline.collect_color_samples):
            with self.subTest(operation=operation.__name__):
                with self.assertRaisesRegex(ValueError, "Stale local video cache.*does not match source"):
                    operation(cfg)
        with self.assertRaisesRegex(ValueError, "Stale local video cache"):
            pipeline.read_frame(cfg, 0)
        self.get_model.assert_not_called()
        self.assertEqual(cache.read_bytes(), original)
        self.assertEqual(self.checkpoint_contents(), {})

    def test_missing_local_cache_is_copied_and_verified(self):
        cache = self.directory / "cache.avi"
        cfg = self.load_config(local_clip=cache.name)
        self.assertEqual(self.run_clip(cfg), "complete")
        self.assertEqual(cache.read_bytes(), self.clip.read_bytes())
        self.assertEqual(self.run_clip(cfg), "complete")

    def test_tracker_change_during_processing_prevents_append(self):
        cfg = self.load_config()

        def edit_tracker(_frame, **_options):
            self.tracker.write_text("tracker_type: bytetrack\ntrack_buffer: 450\n", encoding="utf-8")
            return self.model.track.return_value

        self.model.track.side_effect = edit_tracker
        with self.assertRaisesRegex(pipeline.CheckpointMismatchError, "tracker YAML changed during processing"):
            self.run_clip(cfg)
        self.assertEqual(self.checkpoint_contents(), {})

    def test_changed_checkpoint_identity_prevents_append(self):
        cfg = self.load_config()
        first = self.run_dir / "checkpoints" / "ckpt_000000.pkl"

        def change_saved_identity(message):
            if message.startswith("Saved 1/3"):
                checkpoint = pipeline.load_pickle(first)
                checkpoint["run_identity"]["source video"] = "different digest"
                pipeline.save_pickle(checkpoint, str(first))

        with self.assertRaisesRegex(pipeline.CheckpointMismatchError, "changed input.*source video"):
            pipeline.run(cfg, self.run_dir, kmeans=self.kmeans, log=change_saved_identity)
        self.assertEqual(list(self.checkpoint_contents()), [first.name])

    def test_legacy_chunks_are_readable_without_being_reused(self):
        cfg = self.load_config()
        self.assertEqual(self.run_clip(cfg), "complete")
        for path in self.run_dir.glob("checkpoints/ckpt_*.pkl"):
            chunk = pipeline.load_pickle(path)
            self.assertEqual(chunk.pop("schema_version"), pipeline.CHECKPOINT_SCHEMA_VERSION)
            del chunk["run_identity"]
            del chunk["frame_info"]
            pipeline.save_pickle(chunk, str(path))

        data = pipeline.load_run(self.run_dir, cfg=cfg)
        self.assertEqual(list(data["frames"]), [0, 1, 2])
        self.assertEqual(data["frame_info"][2], {"source_frame": 4, "timestamp_s": 2.0})
        self.assert_checkpoint_mismatch(cfg, "lack a versioned run identity")

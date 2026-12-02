"""Verify source-frame scheduling and checkpoint behavior without running YOLO."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np

import pipeline
from tests.synthetic_fixture import FRAME_COUNT, FRAME_LEVELS, write_frame_clip


class FrameScheduleTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.clip = write_frame_clip(directory)
        self.weights = directory / "detector.pt"
        self.weights.write_bytes(b"stub detector")
        self.tracker = Path(pipeline.__file__).with_name("bytetrack_football.yaml")
        self.run_dir = directory / "run"
        self.logs = []
        self.model = Mock()
        boxes = MagicMock(id=None)
        boxes.xyxy.cpu.return_value.numpy.return_value = np.empty((0, 4))
        self.model.return_value = self.model.track.return_value = [SimpleNamespace(boxes=boxes)]
        self.get_model = self.enterContext(patch.object(pipeline, "get_model", return_value=self.model))

    def config(self, **overrides):
        options = dict(n_frames=FRAME_COUNT, stride=2, weights=self.weights, tracker=self.tracker)
        options.update(overrides)
        return pipeline.make_config(self.clip, local_clip=self.clip, **options)

    def run_clip(self, cfg):
        return pipeline.run(cfg, self.run_dir, np.eye(3), None, {}, log=self.logs.append)

    def assert_decoded_frames(self, model_call, expected):
        levels = [float(call.args[0].mean()) for call in model_call.call_args_list]
        np.testing.assert_allclose(levels, [FRAME_LEVELS[index] for index in expected], atol=8)

    def assert_frame_info(self, info, source_frames, timestamps):
        self.assertEqual(
            info,
            {
                offset: {"source_frame": frame, "timestamp_s": timestamp}
                for offset, (frame, timestamp) in enumerate(zip(source_frames, timestamps))
            },
        )

    def test_stride_uses_same_schedule_for_sampling_processing_and_progress(self):
        cfg = self.config()
        self.assertEqual(pipeline.progress(cfg, self.run_dir), (0, 3))

        pipeline.collect_color_samples(cfg, log=self.logs.append)
        self.assert_decoded_frames(self.model, [0, 2, 4])
        self.assertEqual(self.run_clip(cfg), "complete")
        self.assert_decoded_frames(self.model.track, [0, 2, 4])
        self.assertEqual(pipeline.progress(cfg, self.run_dir), (3, 3))

        data = pipeline.load_run(self.run_dir)
        self.assertEqual(list(data["frames"]), [0, 1, 2])
        self.assertEqual(list(data["Hs"]), [0, 1, 2])
        self.assert_frame_info(data["frame_info"], [0, 2, 4], [0.0, 1.0, 2.0])

    def test_nonzero_start_keeps_original_timestamps(self):
        cfg = self.config(start=1, n_frames=4)
        self.assertEqual(self.run_clip(cfg), "complete")
        self.assert_decoded_frames(self.model.track, [1, 3])
        self.assert_frame_info(pipeline.load_run(self.run_dir)["frame_info"], [1, 3], [0.5, 1.5])

    def test_resume_uses_saved_schedule_offset(self):
        cfg = self.config(chunk=1)
        self.model.track.side_effect = [self.model.track.return_value, RuntimeError("interrupted")]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_clip(cfg)
        self.assertEqual(pipeline.progress(cfg, self.run_dir), (1, 3))
        first_chunk = self.run_dir / "checkpoints" / "ckpt_000000.pkl"
        checkpoint = pipeline.load_pickle(first_chunk)
        self.assertEqual(checkpoint["state"]["f_next"], 1)
        self.assert_frame_info(checkpoint["frame_info"], [0], [0.0])

        self.model.track.side_effect = None
        self.model.track.reset_mock()
        self.logs.clear()

        self.assertEqual(self.run_clip(cfg), "complete")
        self.assert_decoded_frames(self.model.track, [2, 4])
        self.assertIn("Starting at source frame 2", self.logs[0])
        self.assertEqual(pipeline.progress(cfg, self.run_dir), (3, 3))
        data = pipeline.load_run(self.run_dir, cfg=cfg)
        self.assert_frame_info(data["frame_info"], [0, 2, 4], [0.0, 1.0, 2.0])

    def test_invalid_inputs_fail_before_inference(self):
        unreadable = self.clip.with_name("unreadable.avi")
        unreadable.write_bytes(b"not video data")
        with self.assertRaisesRegex(ValueError, "Cannot open video"):
            pipeline.make_config(unreadable, local_clip=unreadable, n_frames=1)

        for options, message in (
            ({"stride": 0}, "stride must be an integer"),
            ({"stride": 1.5}, "stride must be an integer"),
            ({"start": -1}, "start must be an integer"),
            ({"n_frames": 0}, "n_frames must be an integer"),
            ({"start": 1}, "exceeds the video's 5 frames"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                self.config(**options)

        cfg = self.config()
        with self.assertRaisesRegex(ValueError, "Cannot open video"):
            self.run_clip(dict(cfg, drive_clip=unreadable, clip=unreadable))
        for property_id, value, message in (
            (cv2.CAP_PROP_FPS, float("nan"), "Invalid video FPS"),
            (cv2.CAP_PROP_FRAME_COUNT, 0, "Invalid video frame count"),
        ):
            with self.subTest(property_id=property_id):
                capture = cv2.VideoCapture(str(self.clip))
                simulated = Mock(wraps=capture)
                simulated.get.side_effect = (
                    lambda key: value if key == property_id else capture.get(key)
                )
                with patch.object(pipeline.cv2, "VideoCapture", return_value=simulated):
                    with self.assertRaisesRegex(ValueError, message):
                        self.run_clip(cfg)
                simulated.release.assert_called_once()
        self.get_model.assert_not_called()

    def test_early_eof_saves_partial_progress_and_reports_incomplete(self):
        cfg = self.config()
        capture = cv2.VideoCapture(str(self.clip))
        truncated = Mock(wraps=capture)

        def read_until_eof():
            if capture.get(cv2.CAP_PROP_POS_FRAMES) >= 4:
                return False, None
            return capture.read()

        truncated.read.side_effect = read_until_eof
        with patch.object(pipeline.cv2, "VideoCapture", return_value=truncated):
            self.assertEqual(self.run_clip(cfg), "incomplete")

        truncated.release.assert_called_once()
        self.assert_decoded_frames(self.model.track, [0, 2])
        self.assertEqual(pipeline.progress(cfg, self.run_dir), (2, 3))
        self.assertIn("Incomplete: could not decode source frame 4", self.logs[-1])
        self.assert_frame_info(pipeline.load_run(self.run_dir)["frame_info"], [0, 2], [0.0, 1.0])

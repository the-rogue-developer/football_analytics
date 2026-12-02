"""Smoke checks for the inputs shared by frame-selection and stats tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from tests.synthetic_fixture import FRAME_TIMESTAMPS_S, make_track_cases, write_frame_clip


class SyntheticFixtureSmokeTest(unittest.TestCase):
    def test_video_decodes_five_frames_in_order(self):
        with TemporaryDirectory() as directory:
            clip = write_frame_clip(Path(directory))
            capture = cv2.VideoCapture(str(clip))
            try:
                self.assertTrue(capture.isOpened())
                self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 2.0)
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 5)
                self.assertEqual(FRAME_TIMESTAMPS_S, (0.0, 0.5, 1.0, 1.5, 2.0))

                for index, expected_level in enumerate((32, 80, 128, 176, 224)):
                    with self.subTest(frame=index):
                        ok, frame = capture.read()
                        self.assertTrue(ok, f"Could not decode source frame {index}")
                        self.assertEqual(frame.shape, (48, 64, 3))
                        self.assertAlmostEqual(float(frame.mean()), expected_level, delta=8)
                        timestamp_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                        self.assertAlmostEqual(timestamp_s, FRAME_TIMESTAMPS_S[index])

                self.assertFalse(capture.read()[0], "Found a sixth frame")
            finally:
                capture.release()

    def test_track_cases_have_known_timing_and_motion(self):
        cases = make_track_cases()
        constant = cases["constant_speed"]
        gap = cases["long_gap"]
        empty = cases["empty"]

        self.assertEqual(constant["source_frame"].tolist(), [0, 1, 2, 3, 4])
        np.testing.assert_allclose(constant["timestamp_s"], FRAME_TIMESTAMPS_S)
        np.testing.assert_allclose(constant["pitch_x_m"], [10, 11, 12, 13, 14])
        stride_two = constant.iloc[::2]
        speed_mps = np.diff(stride_two["pitch_x_m"]) / np.diff(stride_two["timestamp_s"])
        np.testing.assert_allclose(speed_mps, [2, 2])

        self.assertEqual(gap["source_frame"].tolist(), [0, 1, 2, 20, 21, 22])
        np.testing.assert_allclose(gap["timestamp_s"], [0, 0.5, 1, 10, 10.5, 11])
        np.testing.assert_allclose(gap["pitch_x_m"], [10, 11, 12, 50, 51, 52])

        for case in (constant, gap):
            self.assertEqual(case["track_id"].unique().tolist(), [1])
            self.assertEqual(case["team"].unique().tolist(), ["barca"])
            np.testing.assert_allclose(case["pitch_y_m"], 15.0)

        self.assertEqual(empty.shape, (0, 6))
        self.assertTrue(empty.dtypes.equals(constant.dtypes))
        self.assertTrue(empty.dtypes.equals(gap.dtypes))


if __name__ == "__main__":
    unittest.main()

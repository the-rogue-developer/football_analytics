"""CPU checks for elapsed-time ball association and safe pitch projection."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import ball_tracking
import pipeline


def candidate(x, y=100, confidence=0.65):
    return dict(xyxy=[x - 4, y - 4, x + 4, y + 4], confidence=confidence)


def record(source_frame, options):
    return dict(source_frame=source_frame, timestamp_s=source_frame / 25, detections=options)


class BallTrackingTest(unittest.TestCase):
    def test_consistent_motion_interpolates_a_short_bounded_gap(self):
        sequence = [record(f, [] if f == 6 else [candidate(100 + 4*f)]) for f in range(0, 10, 2)]
        rows = ball_tracking.associate(sequence, (1920, 1080))
        self.assertEqual([r["source_frame"] for r in rows], [0, 2, 4, 6, 8])
        self.assertEqual([r["timestamp_s"] for r in rows], [0, .08, .16, .24, .32])
        self.assertEqual([r["observation_status"] for r in rows],
                         ["observed", "observed", "observed", "interpolated", "observed"])
        np.testing.assert_allclose([r["position"] for r in rows], [[100 + 4*f, 100] for f in range(0, 10, 2)])
        self.assertIsNone(rows[3]["detection_confidence"])

    def test_nearby_false_positive_cannot_replace_the_motion_consistent_candidate(self):
        sequence = [record(f, [candidate(100 + 10*f)]) for f in range(3)]
        sequence += [record(3, [candidate(142, confidence=.95), candidate(130, confidence=.35)])]
        rows = ball_tracking.associate(sequence, (1920, 1080))
        self.assertEqual(rows[3]["observation_status"], "observed")
        np.testing.assert_array_equal(rows[3]["position"], [130, 100])
        self.assertEqual(rows[3]["detection_confidence"], .35)
        choices = [candidate(125), candidate(135)]
        ambiguous = ball_tracking.associate(sequence[:3] + [record(3, choices)], (1920, 1080))[-1]
        self.assertEqual(ambiguous["observation_status"], "uncertain")
        self.assertIsNone(ambiguous["position"])

    def test_gap_over_the_limit_cannot_extend_old_track(self):
        sequence = [record(f, [candidate(100 + 5*f)] if f < 3 or f == 8 else []) for f in range(9)]
        rows = ball_tracking.associate(sequence, (1920, 1080))
        self.assertEqual([r["observation_status"] for r in rows],
                         ["observed"] * 3 + ["missing"] * 5 + ["uncertain"])
        self.assertTrue(all(r["position"] is None for r in rows[3:]))
        fresh = ball_tracking.associate(sequence + [record(9, [candidate(145)]),
                                                   record(10, [candidate(150)])], (1920, 1080))
        self.assertEqual([r["observation_status"] for r in fresh[3:]], ["missing"] * 5 + ["observed"] * 3)

    def test_retry_recovers_one_missing_ball_with_an_established_track(self):
        sequence = [record(f, [candidate(100 + 5*f)] if f != 3 else []) for f in range(5)]
        retry = Mock(return_value=[candidate(115)])
        rows = ball_tracking.associate(sequence, (1920, 1080), retry=retry)
        self.assertEqual(retry.call_count, 1)
        frame, predicted = retry.call_args.args
        self.assertEqual(frame, 3)
        np.testing.assert_allclose(predicted, [115, 100])
        self.assertTrue(rows[3]["retry_attempted"])
        self.assertEqual(rows[3]["detection_source"], "crop_retry")
        np.testing.assert_allclose(rows[3]["position"], [115, 100])
        self.assertEqual(rows[4]["detection_source"], "full_frame")

    def test_retry_rejects_distractor_outside_the_motion_gate(self):
        sequence = [record(f, [candidate(100 + 5*f)]) for f in range(3)] + [record(3, [candidate(180)])]
        retry = Mock(return_value=[candidate(170, confidence=.99)])
        last = ball_tracking.associate(sequence, (1920, 1080), retry=retry)[-1]
        self.assertEqual(retry.call_count, 1)
        self.assertTrue(last["retry_attempted"])
        self.assertEqual(last["observation_status"], "uncertain")
        self.assertNotIn("detection_source", last)

    def test_crop_clips_at_edge_and_restores_original_coordinates_and_filters_boxes(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        bounds = ball_tracking.crop_bounds((1908, 2), (1920, 1080))
        self.assertEqual(bounds, (1808, 0, 1920, 102))
        box = dict(xyxy=[96, -3, 108, 8], class_id=32, confidence=.38)
        with patch.object(pipeline, "_raw_detections", return_value=[box, dict(box, confidence=.19),
                                                                   dict(box, class_id=0)]) as predict:
            rows = pipeline._crop_ball_detections(None, frame, bounds, {"class_id": 32, "conf": .2})
        self.assertEqual(predict.call_args.args[1].shape, (102, 112, 3))
        self.assertEqual(rows, [dict(box, xyxy=[1904, 0, 1916, 8])])

    def test_retry_stops_after_the_existing_gap_limit(self):
        sequence = [record(f, [candidate(100 + 5*f)] if f < 3 else []) for f in range(10)]
        retry = Mock(return_value=[])
        rows = ball_tracking.associate(sequence, (1920, 1080), retry=retry)
        self.assertEqual([call.args[0] for call in retry.call_args_list], [3, 4, 5, 6, 7])
        self.assertTrue(rows[7]["retry_attempted"])
        self.assertNotIn("retry_attempted", rows[8])

    def test_height_unknown_and_airborne_remain_in_image_space(self):
        rows = ball_tracking.associate([record(f, [candidate(50 + f, y=25)]) for f in range(5)], (64, 48))
        matrices = {f: np.eye(3) for f in range(5)}
        quality = {str(f): {"status": "featureless" if f == 3 else "accepted"} for f in range(5)}
        heights = {
            1: ("grounded", [51, 25]), 2: ("airborne", [52, 25]),
            3: ("grounded", [53, 25]), 4: ("grounded", [5, 25]),
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ball.csv"
            pipeline._write_ball_csv(path, rows, heights, matrices, quality, (105, 68))
            with path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, list(ball_tracking.COLUMNS))
                exported = list(reader)
        self.assertEqual([r["height_status"] for r in exported],
                         ["unknown", "grounded", "airborne", "grounded", "unknown"])
        self.assertEqual([r["image_x_px"] for r in exported], ["50.0", "51.0", "52.0", "53.0", "54.0"])
        self.assertEqual([(r["pitch_x_m"], r["pitch_y_m"]) for r in exported],
                         [("", ""), ("51.0", "29.0"), ("", ""), ("", ""), ("", "")])

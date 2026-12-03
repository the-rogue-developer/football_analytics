"""CPU checks for top-detection ball scoring."""

import unittest

from ball_benchmark import score_detections


def box(x, y, confidence):
    return {"bbox_xyxy_px": [x - 4, y - 4, x + 4, y + 4], "confidence": confidence}


class BallBenchmarkTest(unittest.TestCase):
    def test_correct_detection_at_inclusive_tolerance(self):
        result = score_detections(
            {12: {"status": "visible", "center_px": [100, 80]}},
            {12: [box(106, 88, 0.8)]},
        )
        self.assertEqual(result["frames"][0]["outcome"], "true_positive")
        self.assertEqual(result["metrics"]["true_positives"], 1)
        self.assertEqual(result["metrics"]["precision"], 1)
        self.assertEqual(result["metrics"]["recall"], 1)
        self.assertEqual(result["metrics"]["median_center_error_px"], 10)

    def test_top_detection_outside_tolerance_counts_as_false_positive_and_miss(self):
        result = score_detections(
            {19: {"status": "visible", "center_px": [100, 80]}},
            {19: [box(100, 80, 0.4), box(111, 80, 0.8)]},
        )
        self.assertEqual(result["frames"][0]["outcome"], "mislocalized")
        self.assertEqual(result["frames"][0]["center_error_px"], 11)
        self.assertEqual(result["metrics"]["false_positives"], 1)
        self.assertEqual(result["metrics"]["misses"], 1)
        self.assertEqual(result["metrics"]["precision"], 0)
        self.assertEqual(result["metrics"]["recall"], 0)
        self.assertIsNone(result["metrics"]["median_center_error_px"])

    def test_detection_on_confirmed_not_visible_frame(self):
        result = score_detections({21: {"status": "not_visible"}}, {21: [box(50, 80, 0.9)]})
        self.assertEqual(result["frames"][0]["outcome"], "false_positive")
        self.assertEqual(result["metrics"]["false_positives"], 1)
        self.assertEqual(result["metrics"]["misses"], 0)
        self.assertEqual(result["metrics"]["precision"], 0)
        self.assertIsNone(result["metrics"]["recall"])

    def test_empty_prediction_on_visible_and_not_visible_frames(self):
        result = score_detections(
            {30: {"status": "visible", "center_px": [100, 80]}, 45: {"status": "not_visible"}},
            {30: [], 45: []},
        )
        self.assertEqual([row["outcome"] for row in result["frames"]], ["miss", "true_negative"])
        self.assertEqual(result["metrics"]["misses"], 1)
        self.assertEqual(result["metrics"]["true_negatives"], 1)
        self.assertEqual(result["metrics"]["false_positives"], 0)
        self.assertIsNone(result["metrics"]["precision"])
        self.assertEqual(result["metrics"]["recall"], 0)
        self.assertIsNone(result["metrics"]["median_center_error_px"])

    def test_uncertain_frames_are_excluded_even_with_a_detection(self):
        result = score_detections(
            {1: {"status": "uncertain"}, 9: {"status": "visible", "center_px": [50, 80]}},
            {1: [box(11, 20, 0.99)], 9: [box(52, 80, 0.4)]},
        )
        self.assertEqual(result["metrics"]["uncertain_excluded"], 1)
        self.assertEqual(result["metrics"]["scored_frames"], 1)
        self.assertEqual(result["metrics"]["false_positives"], 0)
        self.assertEqual(result["metrics"]["precision"], 1)
        self.assertEqual(result["metrics"]["median_center_error_px"], 2)

    def test_missing_prediction_row_is_not_an_empty_prediction(self):
        with self.assertRaisesRegex(ValueError, "Predictions must cover each annotated frame"):
            score_detections({9: {"status": "visible", "center_px": [50, 80]}}, {})

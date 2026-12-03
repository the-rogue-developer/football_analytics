"""Verify that diagnostic attribution separates missed evidence from an occlusion."""

import unittest

from benchmarks.passes.diagnostic import trace_passes


class PassDiagnosticTest(unittest.TestCase):
    def setUp(self):
        self.label = dict(status="visible", center_px=[25, 50], height_status="grounded")
        self.ball = dict(timestamp_s="4.0", image_x_px="25", image_y_px="50", detection_confidence=".8",
                         observation_status="observed", height_status="grounded", pitch_x_m="5", pitch_y_m="10")
        self.control = dict(track_id="4", team="North", reason="confirmed", nearest_distance_m=".4")
        self.on_ball = dict(xyxy=[20, 46, 30, 54], confidence=.8)
        self.distractor = dict(xyxy=[70, 30, 100, 55], confidence=.9)

    def test_raw_match_checks_every_candidate_and_gap_fill_is_an_association_loss(self):
        row = trace_passes._evidence(100, self.label, [self.distractor, self.on_ball], self.ball, self.control,
                                     "accepted", [105, 68])
        self.assertEqual((row["raw_match"], row["associated_match"], row["grounded_pitch_match"]), (1, 1, 1))
        self.assertEqual(row["raw_match_confidence"], .8)
        filled = dict(self.ball, observation_status="interpolated")
        lost = trace_passes._evidence(100, self.label, [self.on_ball], filled, self.control, "accepted", [105, 68])
        self.assertEqual((lost["raw_match"], lost["associated_match"], lost["image_loss"]), (1, 0, "association"))

    def test_occlusion_and_visible_detector_miss_are_separate(self):
        visible = trace_passes._evidence(100, self.label, [self.distractor], self.ball, self.control,
                                         "accepted", [105, 68])
        hidden = trace_passes._evidence(100, {"status": "occluded"}, [], self.ball, self.control, "accepted", [105, 68])
        self.assertEqual(visible["image_loss"], "detection")
        self.assertIsNone(hidden["raw_match"])
        self.assertEqual(hidden["image_loss"], "occlusion")

    def test_endpoint_needs_independent_ground_and_matching_confirmed_identity(self):
        airborne = dict(self.label, height_status="airborne")
        bad_height = trace_passes._evidence(100, airborne, [self.on_ball], self.ball, self.control,
                                            "accepted", [105, 68])
        self.assertEqual(trace_passes._endpoint([bad_height], 100, 25, "North", 4)["first_empty_gate"], "ground_contact")
        grounded = trace_passes._evidence(100, self.label, [self.on_ball], self.ball, self.control, "accepted", [105, 68])
        self.assertEqual(trace_passes._endpoint([grounded], 100, 25, "North", 9)["first_empty_gate"], "possession")
        self.assertEqual(trace_passes._endpoint([grounded], 100, 25, "North", 4)["confirmed_frames"], [100])

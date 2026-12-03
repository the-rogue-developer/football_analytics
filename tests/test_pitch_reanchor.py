"""CPU tests for registration against painted pitch geometry."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import pipeline
import pitch_reanchor
from tests.synthetic_fixture import write_frame_clip


def painted_pitch(partial=False):
    # Draw an independent, metric overhead image then view it through a trapezoid.
    scale = 8
    margin = 25
    image = np.full((68 * scale + 2 * margin, 105 * scale + 2 * margin, 3), (35, 120, 36), np.uint8)
    white = (230, 230, 230)

    def point(x, y):
        return round(x * scale) + margin, round(y * scale) + margin

    cv2.rectangle(image, point(0, 0), point(105, 68), white, 3)
    cv2.line(image, point(52.5, 0), point(52.5, 68), white, 3)
    cv2.circle(image, point(52.5, 34), round(9.15 * scale), white, 3)
    for front, back in ((0, 16.5), (105, 88.5)):
        cv2.rectangle(image, point(front, 13.84), point(back, 54.16), white, 3)
    for front, back in ((0, 5.5), (105, 99.5)):
        cv2.rectangle(image, point(front, 24.84), point(back, 43.16), white, 3)
    length = 38 if partial else 105
    physical = np.float32([[0, 0], [length, 0], [length, 68], [0, 68]])
    corners = np.float32([[180, 96], [735, 119], [855, 451], [85, 461]])
    projection = cv2.getPerspectiveTransform(physical, corners)
    overhead = np.array([[scale, 0, margin], [0, scale, margin], [0, 0, 1.0]])
    frame = cv2.warpPerspective(image, projection @ np.linalg.inv(overhead), (960, 540),
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(35, 120, 36))
    return frame, np.linalg.inv(projection)


class AutomaticReanchorTest(unittest.TestCase):
    def test_clean_painted_pitch_recovers_anchor(self):
        frame, expected = painted_pitch()
        shift = np.array([[1., 0, 7], [0, 1, -5], [0, 0, 1]])
        seed = expected @ shift
        matrix, audit = pitch_reanchor.estimate_anchor(frame, pipeline.pitch_mask(frame), seed, 105, 68)
        self.assertEqual(audit["status"], "accepted", audit)
        self.assertGreater(audit["inlier_coverage"], 0.1)
        sample = np.array([[[270., 226.], [680., 314.], [430., 395.]]])
        truth = cv2.perspectiveTransform(sample, expected)
        original_error = np.linalg.norm(cv2.perspectiveTransform(sample, seed) - truth)
        error = np.linalg.norm(cv2.perspectiveTransform(sample, matrix) - truth)
        self.assertLess(error, 0.4 * original_error)

    def test_partial_view_with_only_one_penalty_area_is_ambiguous(self):
        frame, seed = painted_pitch(partial=True)
        matrix, audit = pitch_reanchor.estimate_anchor(frame, pipeline.pitch_mask(frame), seed, 105, 68)
        self.assertIsNone(matrix)
        self.assertEqual(audit["reason"], "ambiguous_markings")
        self.assertGreater(audit["support"]["left_penalty_near"][0], 10)

    def test_attempts_follow_the_source_schedule_and_reset_the_trusted_reference(self):
        frame, matrix = painted_pitch()
        cfg = {"start": 10, "stride": 2, "fps": 25, "automatic_reanchor": {"interval_samples": 2},
               "pitch": {"length_m": 105, "width_m": 68}}
        mapping = pipeline._PitchMapping(matrix, {}, cfg)
        mask = pipeline.pitch_mask(frame)
        flow_ok = np.eye(3), pipeline._camera_evidence("accepted", 20, 0.3, 0.2)
        flow_bad = None, pipeline._camera_evidence("featureless")
        with patch.object(pipeline, "camera_step", side_effect=[flow_ok] * 7 + [flow_bad]) as flow:
            for source in (10, 12):
                _, quality = mapping.advance(source, frame, mask, [[10, 10, 20, 20]])
                self.assertNotIn("automatic_reanchor", quality)
            _, quality = mapping.advance(14, frame, mask, [])
            self.assertEqual(quality["status"], "calibrated")
            self.assertEqual(quality["automatic_reanchor"]["timestamp_s"], 14 / 25)
            self.assertEqual(flow.call_args_list[0].args[-1], [[10, 10, 20, 20]])
            self.assertEqual(flow.call_args.args[-1], ())
            _, quality = mapping.advance(16, frame, mask, [])
            self.assertEqual(quality["reference_source_frame"], 14)
            homography, quality = mapping.advance(18, frame, mask, [])
            self.assertIsNotNone(homography)
            self.assertEqual(quality["status"], "accepted")
            self.assertEqual(quality["automatic_reanchor"]["reason"], "no_trusted_camera_link")
            state = mapping.checkpoint()
            self.assertEqual(state["reference_source_frame"], 18)
            self.assertEqual(state["automatic_reference"]["reference_source_frame"], 16)

    def test_export_splits_movement_at_an_accepted_reset(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = write_frame_clip(root)
            cfg = pipeline.make_config(video, local_clip=video, n_frames=5)
            quality = {i: dict(pipeline._camera_evidence("accepted"), reference_source_frame=0)
                       for i in range(5)}
            quality[2].update(status="calibrated", reference_source_frame=None,
                              automatic_reanchor={"status": "accepted", "source_frame": 2})
            checkpoint = {
                "frames": {i: [(10, 10., 10., 20., 20., "North", x, 12., "player")]
                           for i, x in enumerate([10., 11., 50., 51., 52.])},
                "mapping_quality": quality,
                "Hs": {i: np.eye(3) for i in range(5)},
            }
            pipeline.save_pickle(checkpoint, str(root / "checkpoints" / "ckpt_000000.pkl"))
            files = pipeline.export_run(cfg, root, root / "out", min_seconds=0)
            with files["player_stats"].open(newline="", encoding="utf-8") as handle:
                (stats,) = list(csv.DictReader(handle))
            self.assertAlmostEqual(float(stats["distance_m"]), 3.0)
            self.assertAlmostEqual(float(stats["seconds_visible"]), 1.5)
            self.assertEqual(pipeline.load_json(files["run"])["mapping_quality"]["2"]
                             ["automatic_reanchor"]["status"], "accepted")

    def test_resume_restores_both_video_references(self):
        with TemporaryDirectory() as directory:
            video = write_frame_clip(Path(directory))
            cfg = pipeline.make_config(video, local_clip=video, n_frames=5)
            cfg["automatic_reanchor"] = {"interval_samples": 2}
            mapping = pipeline._PitchMapping(np.eye(3), {}, cfg)
            flow_ok = np.eye(3), pipeline._camera_evidence("accepted", 20, 0.3, 0.2)
            flow_bad = None, pipeline._camera_evidence("featureless")
            with pipeline._open_scheduled_clip(cfg) as capture:
                with patch.object(pipeline, "camera_step", side_effect=[flow_ok, flow_bad]):
                    for source, frame in pipeline._decode_schedule(capture, range(2)):
                        mapping.advance(source, frame, pipeline.pitch_mask(frame), [])
                resumed = pipeline._PitchMapping(np.eye(3), {}, cfg)
                self.assertIsNone(resumed.restore(capture, mapping.checkpoint()))
            self.assertEqual(resumed.source_frame, 1)
            self.assertEqual(resumed.automatic_reference.source_frame, 0)
            np.testing.assert_array_equal(resumed.gray, mapping.gray)
            np.testing.assert_array_equal(resumed.automatic_reference.gray, mapping.automatic_reference.gray)

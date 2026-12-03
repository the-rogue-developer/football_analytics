"""Exercise CPU motion estimation, recovery, and exported mapping evidence."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import benchmark
import pipeline


def pitch_image():
    image = np.full((192, 320, 3), (32, 120, 32), dtype=np.uint8)
    rng = np.random.default_rng(31)
    for y in range(16, 181, 16):
        for x in range(16, 305, 16):
            dx, dy = rng.integers(-4, 5, size=2).tolist()
            size = int(rng.integers(2, 5))
            shade = int(rng.integers(155, 255))
            cv2.rectangle(image, (x + dx, y + dy), (x + dx + size, y + dy + size),
                          (shade, shade, shade), -1)
    return image


def shift(image, x, y=0):
    return cv2.warpAffine(image, np.array([[1., 0., x], [0., 1., y]]),
                          (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(32, 120, 32))


class CameraQualityTest(unittest.TestCase):
    def test_calibration_keyframe_restores_mapping_and_becomes_the_reference(self):
        previous = pitch_image()
        # A different view appears after the failed interval.
        new_view = cv2.rotate(previous, cv2.ROTATE_180)
        homography = np.array([[0.2, 0., 4.], [0., 0.3, 5.], [0., 0., 1.]])
        image_points = np.array([[10., 10.], [300., 10.], [300., 180.], [10., 180.]])
        pitch_points = cv2.perspectiveTransform(image_points[None, :], homography)[0]
        fitted = pipeline.calibrate(image_points, pitch_points)
        mapping = pipeline._PitchMapping(np.eye(3), {3: {"homography": fitted.tolist()}})
        mask = np.full(previous.shape[:2], 255, dtype=np.uint8)
        mapping.advance(0, previous, mask, [])
        for frame in (1, 2):
            matrix, evidence = mapping.advance(frame, np.full_like(previous, 80), mask, [])
            self.assertIsNone(matrix)
            self.assertEqual(evidence["status"], "featureless")
        matrix, evidence = mapping.advance(3, new_view, mask, [])
        self.assertEqual(evidence["status"], "calibrated")
        self.assertIsNone(evidence["reference_source_frame"])
        point = np.array([[[150., 100.]]])
        expected = cv2.perspectiveTransform(point, homography)
        np.testing.assert_allclose(cv2.perspectiveTransform(point, matrix), expected, atol=1e-5)
        matrix, evidence = mapping.advance(4, shift(new_view, 8, -5), mask, [])
        self.assertEqual(evidence["status"], "accepted")
        self.assertEqual(evidence["reference_source_frame"], 3)
        np.testing.assert_allclose(cv2.perspectiveTransform(point + [8, -5], matrix), expected, atol=0.05)

    def test_clean_pan_maps_stationary_point_back_to_reference(self):
        image = pitch_image()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        moved = cv2.cvtColor(shift(image, 9, -6), cv2.COLOR_BGR2GRAY)
        matrix, evidence = pipeline.camera_step(gray, moved, np.full_like(gray, 255), [])
        self.assertEqual(evidence["status"], "accepted")
        self.assertGreaterEqual(evidence["inlier_count"], 12)
        self.assertGreater(evidence["inlier_coverage"], 0.5)
        self.assertLess(evidence["residual_px"], 0.2)
        H0 = np.diag([0.2, 0.3, 1.0])
        stationary = np.array([[[160., 90.]]])
        shifted = stationary + [9, -6]
        expected = cv2.perspectiveTransform(stationary, H0)
        actual = cv2.perspectiveTransform(shifted, H0 @ matrix)
        np.testing.assert_allclose(actual, expected, atol=0.05)

    def test_featureless_and_unrelated_frames_explicitly_rejected(self):
        gray = cv2.cvtColor(pitch_image(), cv2.COLOR_BGR2GRAY)
        unrelated = np.random.default_rng(41).integers(0, 256, gray.shape, dtype=np.uint8)
        for frame, status in ((np.full_like(gray, 70), "featureless"), (unrelated, "discontinuity")):
            with self.subTest(status=status):
                matrix, evidence = pipeline.camera_step(gray, frame, np.full_like(gray, 255), [])
                self.assertIsNone(matrix)
                self.assertEqual(evidence["status"], status)

    def test_weak_homography_and_concentrated_inliers_are_rejected(self):
        gray = cv2.cvtColor(pitch_image(), cv2.COLOR_BGR2GRAY)
        full_mask = np.full_like(gray, 255)
        texture = np.random.default_rng(97).integers(0, 256, gray.shape, dtype=np.uint8)
        points = np.array([[[x, y]] for x in range(100, 134, 11) for y in range(70, 104, 11)],
                          dtype=np.float32)
        with patch.object(cv2, "goodFeaturesToTrack", return_value=points):
            _, evidence = pipeline.camera_step(texture, texture, full_mask, [])
        self.assertEqual(evidence["status"], "poor_spread")
        self.assertLess(evidence["inlier_coverage"], 0.02)
        with patch.object(cv2, "findHomography", return_value=(np.zeros((3, 3)), np.ones((12, 1)))):
            matrix, evidence = pipeline.camera_step(gray, gray, full_mask, [])
        self.assertIsNone(matrix)
        self.assertEqual(evidence["status"], "invalid_transform")

    def test_recovery_uses_trusted_frame_and_exports_split_movement(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        clip = root / "motion.avi"
        fps = 4
        schedule = range(12)
        grass = pitch_image()
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 192))
        self.assertTrue(writer.isOpened())
        try:
            for i in schedule:
                if i == 5:
                    frame = np.full_like(grass, 95)
                elif i == 6:
                    frame = np.random.default_rng(77).integers(0, 256, grass.shape, dtype=np.uint8)
                else:
                    frame = shift(grass, 2 * i)
                writer.write(frame)
        finally:
            writer.release()

        cfg = pipeline.make_config(clip, local_clip=clip, n_frames=len(schedule))
        anchors = [[0, 0], [100, 0], [100, 100], [0, 100]]
        cfg.update(H0=np.eye(3), team_map={"0": "North"},
                   calibration={"source_frame": 0, "image_points": anchors, "pitch_points": anchors})
        detections, replayed = [], []
        for i in schedule:
            x = (50 + 2 * i if i < 5 else 140 + 2 * (i - 7)) + 2 * i
            box = [x - 4, 121, x + 4, 135]
            tracks = [] if i == 6 else [{"raw_track_id": 7, "xyxy": box}]
            detections.append({"source_frame": i, "detections": [{"xyxy": box}] if tracks else []})
            replayed.append({"source_frame": i, "timestamp_s": i / fps, "tracks": tracks})
        cluster = SimpleNamespace(cluster_centers_=np.zeros((1, 3)),
                                  predict=lambda colours: [0] * len(colours))
        with patch.object(pipeline, "iter_cached_detections", return_value=iter(detections)):
            checkpoint = pipeline._project_replayed_tracks(cfg, root, replayed, cluster)

        quality = checkpoint["mapping_quality"]
        self.assertEqual(quality[5]["status"], "featureless")
        self.assertEqual(quality[6]["status"], "discontinuity")
        self.assertEqual(quality[7]["status"], "accepted")
        self.assertEqual([quality[i]["reference_source_frame"] for i in (5, 6, 7)], [4, 4, 4])
        self.assertIsNone(checkpoint["Hs"][5])
        self.assertIsNone(checkpoint["Hs"][6])

        source_hash, _ = pipeline._fingerprint(clip, "CPU clip")
        checkpoint.update(schema_version=pipeline.CHECKPOINT_SCHEMA_VERSION,
                          run_identity=pipeline._run_identity(cfg, cfg["H0"], cluster, cfg["team_map"], source_hash))
        run = root / "saved"
        pipeline.save_pickle(checkpoint, str(run / "checkpoints" / "ckpt_000000.pkl"))
        outputs = pipeline.export_run(cfg, run, root / "export", min_seconds=1, max_gap_seconds=1)
        with outputs["tracks"].open(encoding="utf-8", newline="") as handle:
            tracks = {int(row["source_frame"]): row for row in csv.DictReader(handle)}
        self.assertEqual(tracks[5]["mapping_status"], "unmapped")
        self.assertEqual(tracks[5]["mapping_quality"], "featureless")
        self.assertEqual(tracks[5]["pitch_x_m"], "")
        self.assertEqual(tracks[5]["pitch_y_m"], "")
        self.assertEqual(float(tracks[5]["image_y_px"]), 135)
        self.assertNotIn(6, tracks)
        self.assertEqual(tracks[7]["camera_reference_frame"], "4")
        with outputs["player_stats"].open(encoding="utf-8", newline="") as handle:
            (stats,) = list(csv.DictReader(handle))
        self.assertEqual(float(stats["seconds_visible"]), 2)
        self.assertAlmostEqual(float(stats["distance_m"]), 16, delta=0.2)
        self.assertAlmostEqual(float(stats["top_speed_kmh"]), 28.8, delta=0.2)

        annotations = root / "labels.json"
        labelled = (0, 4, 5, 6, 7, 11)
        labels = {str(i): {"landmarks": [{"image_xy": [160 + 2 * i, 90], "pitch_xy_m": [160, 90]}]}
                  for i in labelled}
        labels["5"]["players"] = [{"player_id": "player", "team": "North",
                                   "image_xy": [float(tracks[5]["image_x_px"]), 135]}]
        pipeline.save_json({"schema_version": 1, "clip_id": "CPU pan", "source_video_sha256": source_hash,
                            "frames": labels}, str(annotations))
        report = benchmark.evaluate_clip(outputs["run"].parent, annotations)
        self.assertEqual(report["mapping"]["coverage"], 10 / 12)
        self.assertEqual(report["mapping"]["quality_counts"],
                         {"accepted": 9, "calibrated": 1, "discontinuity": 1, "featureless": 1})
        self.assertEqual(report["pitch"]["projected"], 4)
        self.assertLess(report["pitch"]["p95_error_m"], 0.2)
        self.assertEqual(report["tracking"]["matched_observations"], 1)

        # Rejected frames still split movement when the player has no rows on any of them.
        checkpoint["frames"][5] = []
        pipeline.save_pickle(checkpoint, str(run / "checkpoints" / "ckpt_000000.pkl"))
        missing = pipeline.export_run(cfg, run, root / "no gap observations", min_seconds=1)
        self.assertEqual(missing["player_stats"].read_bytes(), outputs["player_stats"].read_bytes())

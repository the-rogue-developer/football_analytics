"""Known projection errors and tracking outcomes from the five-frame CPU fixture."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import benchmark
import pipeline
from tests.synthetic_fixture import FRAME_COUNT, write_frame_clip


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        clip = write_frame_clip(root)
        self.exports = root / "exports"
        self.run_dir = root / "saved"
        self.report = root / "reports" / "fixture.json"
        self.annotations = root / "fixture-annotations.json"
        cfg = pipeline.make_config(clip, local_clip=clip, n_frames=FRAME_COUNT, stride=2)
        anchor_points = [[0, 0], [40, 0], [40, 40], [0, 40]]
        cfg.update(calibration={"source_frame": 0, "image_points": anchor_points, "pitch_points": anchor_points})
        self.cfg = cfg
        source_hash, _ = pipeline._fingerprint(clip, "fixture video")
        identity = pipeline._run_identity(cfg, np.eye(3), None, {"0": "North FC", "1": "South FC"}, source_hash)
        pipeline.save_pickle({
            "schema_version": pipeline.CHECKPOINT_SCHEMA_VERSION,
            "run_identity": identity,
            "frames": {
                0: [(10, 2, 3, 10, 12, "North FC", 6, 12)],
                1: [(20, 2, 3, 10, 12, "South FC", 9, 16),
                    (30, 25, 20, 35, 35, "North FC", 40, 39)],
                2: [(20, 2, 3, 10, 12, "South FC", None, None)],
            },
            "Hs": {0: np.eye(3), 1: np.array([[1., 0., 3.], [0., 1., 4.], [0., 0., 1.]]),
                   2: np.zeros((3, 3))},
            "frame_info": {i: {"source_frame": i * 2, "timestamp_s": float(i)} for i in range(3)},
            "state": {"f_next": 3},
        }, str(self.run_dir / "checkpoints" / "ckpt_000000.pkl"))
        pipeline.export_run(cfg, self.run_dir, self.exports)
        alice = {"player_id": "A", "team": "North FC", "image_xy": [6, 12]}
        self.labels = {
            "schema_version": 1,
            "clip_id": "cpu-fixture",
            "source_video_sha256": source_hash,
            "frames": {
                "0": {"players": [alice], "landmarks": [{"image_xy": [8, 9], "pitch_xy_m": [8, 9]}]},
                "2": {"players": [alice, {"player_id": "B", "team": "North FC", "image_xy": [40, 39]}],
                      "landmarks": [{"image_xy": [12, 15], "pitch_xy_m": [12, 15]}]},
                "4": {"players": [alice], "landmarks": [{"image_xy": [3, 7], "pitch_xy_m": [3, 7]}]},
            },
        }
        self.save_labels()

    def save_labels(self):
        pipeline.save_json(self.labels, str(self.annotations))

    def test_fixture_report_separates_mapping_tracking_and_team_errors(self):
        self.assertEqual(benchmark.main([
            str(self.exports), str(self.annotations), "--max-match-px", "5",
            "--run-dir", str(self.run_dir), "--out", str(self.report),
        ]), 0)
        result = pipeline.load_json(self.report)
        self.assertEqual(result["clip_id"], "cpu-fixture")
        self.assertEqual(result["mapping"], {
            "scheduled_frames": 3, "processed_frames": 3, "usable_frames": 2, "coverage": 2 / 3,
            "quality_counts": {"invalid_transform": 1, "legacy_unverified": 2},
        })
        self.assertEqual(result["pitch"]["annotated_frames"], 3)
        self.assertEqual(result["pitch"]["annotations"], 3)
        self.assertEqual(result["pitch"]["projected"], 2)
        self.assertAlmostEqual(result["pitch"]["projection_coverage"], 2 / 3)
        self.assertAlmostEqual(result["pitch"]["median_error_m"], 2.5)
        self.assertAlmostEqual(result["pitch"]["p95_error_m"], 4.75)
        self.assertEqual(result["tracking"], {
            "annotated_frames": 3, "annotated_observations": 4, "candidate_tracks": 4,
            "matched_observations": 3, "unmatched_observations": 1, "unassigned_tracks": 1,
            "match_coverage": 0.75, "identity_comparisons": 2, "id_switches": 1,
        })
        self.assertEqual(result["team"], {"correct": 1, "matched": 3, "accuracy": 1 / 3,
                                          "annotated": 4, "unknown": 0, "unknown_rate": 0.0})
        self.assertEqual(result["role"], {"correct": 0, "matched": 0, "accuracy": None,
                                          "annotated": 0, "unknown": 0, "unknown_rate": None})

    def test_rejects_calibration_landmark_reused_on_later_frame(self):
        self.labels["frames"]["2"]["landmarks"][0]["pitch_xy_m"] = [40, 40]
        self.save_labels()
        with self.assertRaisesRegex(ValueError, "reuses a calibration pitch point"):
            benchmark.evaluate_clip(self.exports, self.annotations)

    def test_rejects_first_frame_label_reused_in_later_calibration_keyframe(self):
        (path,) = pipeline._checkpoints(self.run_dir)
        saved = pipeline.load_pickle(path)
        points = [[8, 9], [40, 0], [40, 40], [0, 40]]
        self.cfg["calibration_keyframes"] = {
            4: {"source_frame": 4, "timestamp_s": 2.0, "image_points": points,
                "pitch_points": points, "homography": np.eye(3).tolist()},
        }
        saved["run_identity"]["calibration"] = pipeline._calibration_identity(self.cfg, np.eye(3))
        pipeline.save_pickle(saved, path)
        pipeline.export_run(self.cfg, self.run_dir, self.exports)
        with self.assertRaisesRegex(ValueError, "source frame 0 reuses a calibration pitch point"):
            benchmark.evaluate_clip(self.exports, self.annotations)

    def test_matching_maximizes_in_gate_assignment_before_distance(self):
        players = {"A": ("North", np.array([0, 0])), "B": ("South", np.array([5, 0]))}
        tracks = {1: ("South", np.array([1, 0])), 2: ("North", np.array([-3, 0]))}
        self.assertEqual(benchmark._match_players(players, tracks, 4), [("A", 2), ("B", 1)])

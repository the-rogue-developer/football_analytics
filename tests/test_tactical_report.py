"""Read tactical reports generated from CPU fixture exports."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import pipeline
import tactical_report
from tests.synthetic_fixture import write_frame_clip


def track(player, x, y, team="North", role="player"):
    return player, 2., 3., 10., 12., team, x, y, role


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class TacticalReportTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.clip = write_frame_clip(self.root)

    def export(self, frames, quality, stride=1):
        cfg = pipeline.make_config(self.clip, local_clip=self.clip, n_frames=5, stride=stride)
        cfg.update(pitch={"length_m": 100, "width_m": 60}, teams=["North", "South"])
        source_hash, _ = pipeline._fingerprint(self.clip, "fixture video")
        checkpoint = {
            "schema_version": pipeline.CHECKPOINT_SCHEMA_VERSION,
            "run_identity": pipeline._run_identity(cfg, np.eye(3), None, {}, source_hash),
            "frames": frames,
            "Hs": {f: None if status == "featureless" else np.eye(3) for f, status in quality.items()},
            "mapping_quality": {
                f: dict(pipeline._camera_evidence(status), reference_source_frame=None)
                for f, status in quality.items()
            },
        }
        checkpoint_dir = self.root / "checkpoint-run"
        pipeline.save_pickle(checkpoint, str(checkpoint_dir / "checkpoints" / "ckpt_000000.pkl"))
        saved = self.root / "saved-export"
        pipeline.export_run(cfg, checkpoint_dir, saved)
        # Only the portable export is needed to generate the new report.
        self.clip.unlink()
        (checkpoint_dir / "checkpoints" / "ckpt_000000.pkl").unlink()
        return tactical_report.generate_report(saved, self.root / "report", expected_outfield=3)

    def test_known_shape_missing_player_and_invalid_mapping_interval(self):
        files = self.export({
            0: [track(1, 10, 10), track(2, 30, 20), track(3, 50, 40), track(9, 0, 60, role="goalkeeper")],
            1: [track(1, 14, 12), track(2, 34, 22), track(3, 54, 42), track(8, 60, 58, role="unknown")],
            2: [track(1, 18, 16), track(2, 38, 26), track(3, 58, 46)],
            3: [track(1, 24, 30), track(2, 34, 36), track(3, 101, 25)],
            4: [track(1, 26, 32), track(2, 36, 38), track(5, 40, 21, team="South")],
        }, {0: "calibrated", 1: "accepted", 2: "featureless", 3: "accepted", 4: "accepted"})

        shapes = {(r["team"], int(r["source_frame"])): r for r in read_rows(files["team_shape"])}
        first, gap, partial = (shapes["North", i] for i in (0, 2, 3))
        self.assertEqual(first["shape_status"], "full_team")
        self.assertEqual((float(first["width_m"]), float(first["depth_m"])), (30, 40))
        self.assertEqual((gap["visible_outfield_count"], gap["mapped_outfield_count"]), ("3", "0"))
        self.assertEqual((gap["shape_status"], gap["width_m"]), ("mapping_unavailable", ""))
        self.assertEqual((partial["visible_outfield_count"], partial["mapped_outfield_count"]), ("3", "2"))
        self.assertEqual((partial["shape_status"], partial["partial_team"]), ("partial_team", "True"))
        self.assertEqual((float(partial["width_m"]), float(partial["depth_m"])), (6, 10))
        self.assertEqual(shapes["South", 4]["shape_status"], "insufficient_observations")
        self.assertEqual(shapes["South", 4]["depth_m"], "")

        averages = {r["track_id"]: r for r in read_rows(files["average_positions"])}
        self.assertEqual(set(averages), {"1", "2", "3", "5"})
        self.assertEqual(tuple(float(averages["1"][k]) for k in (
            "observed_seconds", "average_x_m", "average_y_m",
        )), (1, 18.5, 21))
        self.assertEqual(float(averages["3"]["observed_seconds"]), 0.5)
        self.assertEqual((averages["5"]["position_status"], averages["5"]["average_x_m"]),
                         ("insufficient_observations", ""))

        report = pipeline.load_json(files["coverage"])
        self.assertEqual(report["mapping"], {
            "scheduled_frames": 5, "processed_frames": 5, "usable_frames": 4, "scheduled_seconds": 2,
            "usable_seconds": 1, "usable_time_fraction": 0.5,
        })
        north = report["teams"]["North"]
        self.assertEqual(north["unknown_role_observations"], 1)
        self.assertEqual(north["expected_outfield_slot_seconds"], 6)
        self.assertEqual(north["covered_outfield_slot_seconds"], 2.5)
        self.assertAlmostEqual(north["outfield_slot_coverage"], 2.5 / 6)
        np.testing.assert_allclose(np.sum(report["heatmap"]["teams"]["North"]), 2.5)
        self.assertEqual(north["shape"]["partial_team"], {
            "status": "ok", "usable_samples": 2, "observed_seconds": 0.5, "mean_width_m": 6, "mean_depth_m": 10,
        })
        self.assertEqual(report["teams"]["South"]["shape"]["partial_team"]["status"], "insufficient_observations")
        self.assertTrue(files["tactical_report"].read_bytes().startswith(b"\x89PNG"))

    def test_stride_is_observed_but_calibration_boundaries_split_time(self):
        rows = [track(1, 10, 10), track(2, 20, 20)]
        files = self.export({0: rows, 1: rows, 2: rows}, {0: "calibrated", 1: "accepted", 2: "calibrated"}, stride=2)
        report = pipeline.load_json(files["coverage"])
        self.assertEqual(report["mapping"]["usable_frames"], 3)
        self.assertEqual(report["mapping"]["usable_seconds"], 1)
        self.assertEqual(report["teams"]["North"]["observed_player_seconds"], 2)
        self.assertEqual(report["teams"]["North"]["shape"]["partial_team"]["observed_seconds"], 1)
        self.assertEqual([int(r["source_frame"]) for r in read_rows(files["team_shape"])[:3]], [0, 2, 4])

    def test_unverified_and_unprocessed_samples_stay_in_coverage_denominator(self):
        rows = [track(1, 10, 10), track(2, 20, 20)]
        files = self.export({0: rows, 1: rows, 2: rows}, {0: "calibrated", 1: "accepted", 2: "legacy_unverified"})
        report = pipeline.load_json(files["coverage"])
        self.assertEqual((report["mapping"]["scheduled_frames"], report["mapping"]["processed_frames"]), (5, 3))
        self.assertEqual(report["mapping"]["usable_time_fraction"], 0.25)
        first_team = read_rows(files["team_shape"])[:5]
        self.assertEqual([r["shape_status"] for r in first_team],
                         ["partial_team", "partial_team", "mapping_unavailable", "unprocessed", "unprocessed"])
        self.assertEqual(first_team[2]["mapped_outfield_count"], "0")
        self.assertEqual(first_team[3]["mapped_outfield_count"], "")

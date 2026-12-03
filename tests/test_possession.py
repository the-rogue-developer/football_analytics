"""Exercise possession intervals with portable saved exports and a strided clock."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import ball_tracking
import pipeline
import possession


SCHEDULE = range(40, 60, 2)
FPS = 25
SOURCE_SHA = "1" * 64


def write_rows(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(rows)
    digest, _ = pipeline._fingerprint(path, path.name)
    return {"sha256": digest, "rows": len(rows)}


class PossessionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def export(self, ball_x, *, opponent_x=16, ball_overrides=None, bad_mapping=(), has_ball=True, labels=None):
        run = self.root / "saved"
        run.mkdir()
        tracked, balls, quality = [], [], {}
        for f in SCHEDULE:
            status = "featureless" if f in bad_mapping else ("calibrated" if f == SCHEDULE.start else "accepted")
            quality[str(f)] = {"status": status}
            for track, team, x in ((1, "North", 10), (2, "South", opponent_x)):
                tracked.append(dict(source_frame=f, timestamp_s=f / FPS, track_id=track, team=team, role="player",
                                    image_x_px=x * 5, image_y_px=80, pitch_x_m=x, pitch_y_m=20,
                                    mapping_status="mapped", mapping_quality=status, raw_track_id=track))
            if f in ball_x:
                row = dict(source_frame=f, timestamp_s=f / FPS, image_x_px=ball_x[f] * 5, image_y_px=80,
                           pitch_x_m=ball_x[f], pitch_y_m=20, observation_status="observed",
                           detection_confidence=.8, height_status="grounded")
                row.update((ball_overrides or {}).get(f, {}))
                balls.append(row)
        files = {"tracks.csv": write_rows(run / "tracks.csv", pipeline.TRACK_EXPORT_COLUMNS, tracked)}
        if has_ball:
            files["ball.csv"] = write_rows(run / "ball.csv", ball_tracking.COLUMNS, balls)
        manifest = {
            "schema_version": 4, "status": "complete", "source_video": {"sha256": SOURCE_SHA},
            "sampling": dict(start=40, n_frames=20, stride=2, source_fps=FPS,
                             expected_sampled_frames=10, processed_sampled_frames=10),
            "files": files, "mapping_quality": quality,
            "provenance": {"checkpoint_identity": {
                "team labels": {"teams": ["North", "South"]},
                "calibration": {"pitch": {"length_m": 105, "width_m": 68}},
            }},
        }
        pipeline.save_json(manifest, str(run / "run.json"))
        labels_path = None
        if labels is not None:
            labels_path = self.root / "labels.json"
            pipeline.save_json(dict(schema_version=1, clip_id="CPU", source_video_sha256=SOURCE_SHA, frames=labels),
                               str(labels_path))
        files = possession.export_possession(run, self.root / "report", labels_path=labels_path)
        with files["possession"].open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        return rows, pipeline.load_json(files["summary"])

    def test_isolated_detection_does_not_establish_control(self):
        rows, summary = self.export({44: 10.2})
        self.assertEqual(rows[2]["reason"], "awaiting_confirmation")
        self.assertEqual(rows[3]["reason"], "ball_missing")
        self.assertTrue(all(not row["track_id"] and row["team"] == "unknown" for row in rows))
        self.assertAlmostEqual(summary["unknown_seconds"], 0.8)
        self.assertEqual(summary["time_coverage"], 0)

    def test_change_requires_fresh_confirmation_and_credits_only_supported_intervals(self):
        rows, summary = self.export({f: 10.2 if f < 48 else 15.9 for f in SCHEDULE}, labels={
            "44": {"status": "controlled", "team": "North", "controller_foot_px": [50, 80]},
            "48": {"status": "no_control"},
            "50": {"status": "uncertain"},
            "52": {"status": "controlled", "team": "South", "controller_foot_px": [80, 80]},
        })
        self.assertEqual([int(row["source_frame"]) for row in rows], list(SCHEDULE))
        self.assertEqual([float(row["timestamp_s"]) for row in rows], [f / FPS for f in SCHEDULE])
        self.assertEqual([row["track_id"] for row in rows], ["", "", "1", "1", "", "", "2", "2", "2", "2"])
        self.assertEqual([row["reason"] for row in rows[4:6]], ["awaiting_confirmation"] * 2)
        self.assertEqual(rows[-1]["interval_team"], "unknown")
        self.assertEqual(float(rows[-1]["interval_end_s"]), 2.4)
        self.assertAlmostEqual(summary["teams"]["North"]["seconds"], .08)
        self.assertAlmostEqual(summary["teams"]["South"]["seconds"], .24)
        self.assertAlmostEqual(summary["unknown_seconds"], .48)
        self.assertAlmostEqual(summary["time_coverage"], .40)
        review = summary["review"]
        self.assertEqual(review["correct_track_frames"], 2)
        self.assertEqual(review["unknown_frames"], 2)
        self.assertEqual(review["reference_no_control_frames"], 1)
        self.assertEqual(review["false_claims_on_no_control_frames"], 0)

    def test_ambiguous_ball_between_players_stays_unknown(self):
        rows, summary = self.export({f: 10.7 for f in SCHEDULE}, opponent_x=11.3)
        self.assertTrue(all(row["reason"] == "competing_players" for row in rows))
        self.assertEqual(summary["confirmed_frames"], 0)
        self.assertAlmostEqual(summary["unknown_time_fraction"], 1)

    def test_empty_ball_export_keeps_every_frame_and_full_window(self):
        rows, summary = self.export({})
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(row["reason"] == "ball_missing" for row in rows))
        self.assertEqual(summary["known_seconds"], 0)
        self.assertAlmostEqual(summary["unknown_seconds"], .8)

    def test_player_only_run_has_unknown_possession(self):
        rows, summary = self.export({}, has_ball=False)
        self.assertEqual(len(rows), len(SCHEDULE))
        self.assertEqual(set(summary["input_files"]), {"tracks.csv"})
        self.assertTrue(all(row["team"] == "unknown" for row in rows))

    def test_untrusted_ball_and_mapping_interrupt_a_confirmed_track(self):
        rows, _ = self.export({f: 10.2 for f in SCHEDULE}, bad_mapping={50}, ball_overrides={
            46: {"height_status": "airborne"},
            48: {"observation_status": "interpolated"},
            52: {"height_status": "unknown"},
            54: {"detection_confidence": .18},
        })
        self.assertEqual([row["reason"] for row in rows[2:]], [
            "confirmed", "height_airborne", "ball_interpolated", "mapping_unavailable",
            "height_unknown", "ball_confidence", "awaiting_confirmation", "awaiting_confirmation",
        ])
        self.assertTrue(all(row["interval_team"] == "unknown" for row in rows))

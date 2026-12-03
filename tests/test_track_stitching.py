"""CPU checks for stitching saved tracking observations."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import pipeline
from tests.test_run_exports import read_csv


class TrackStitchingTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        clip = self.root / "stitch.avi"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
        try:
            self.assertTrue(writer.isOpened())
            for frame in range(20):
                writer.write(np.full((48, 64, 3), frame * 8, dtype=np.uint8))
        finally:
            writer.release()
        self.cfg = pipeline.make_config(clip, local_clip=clip, n_frames=20)
        self.cfg.update(pitch={"length_m": 105, "width_m": 68}, teams=["North", "South"])
        self.timing = {frame: pipeline._frame_info(frame, 25) for frame in range(20)}
        self.frames = {frame: [] for frame in self.timing}
        self.visibility = {frame: [] for frame in self.timing}
        self.homographies = {frame: np.eye(3) for frame in self.timing}
        self.quality = {frame: dict(pipeline._camera_evidence("accepted"), reference_source_frame=0)
                        for frame in self.timing}
        self.run_dir = self.root / "run"

    def fragment(self, track, frames, *, y=20, team="North", role="player", colour=(60, 90, 95)):
        for frame in frames:
            x = 10 + 2 * self.timing[frame]["timestamp_s"]
            self.frames[frame].append((track, x - 1, y - 4, x + 1, y, team, x, y, role, colour, True))
            self.visibility[frame].append(track)

    def export(self):
        pipeline.save_pickle({
            "frames": self.frames, "Hs": self.homographies, "frame_info": self.timing,
            "mapping_quality": self.quality, "raw_visibility": self.visibility,
        }, str(self.run_dir / "checkpoints" / "ckpt_000000.pkl"))
        files = pipeline.export_run(self.cfg, self.run_dir, self.root / "output", min_seconds=0)
        return (read_csv(files["tracks"])[1], read_csv(files["player_stats"])[1],
                pipeline.load_json(files["run"])["provenance"]["stitching"])

    def test_clear_break_preserves_raw_ids_and_override_on_the_final_track(self):
        self.fragment(9, range(7))
        self.fragment(3, range(10, 20))
        self.cfg["track_overrides"] = pipeline._track_overrides(
            {"3": {"team": "South", "role": "goalkeeper"}}, self.cfg["teams"]
        )
        rows, stats, audit = self.export()

        self.assertEqual({(r["raw_track_id"], r["track_id"]) for r in rows}, {("9", "9"), ("3", "9")})
        for row in rows:
            self.assertEqual((row["team"], row["role"]), ("South", "goalkeeper"))
        self.assertEqual([(r["player_id"], r["team"], r["role"]) for r in stats],
                         [("9", "South", "goalkeeper")])
        self.assertEqual(audit["applied_overrides"], {"9": {"team": "South", "role": "goalkeeper"}})
        (merge,) = audit["accepted_merges"]
        self.assertEqual((merge["from_raw_track_id"], merge["to_raw_track_id"]), (9, 3))
        self.assertEqual((merge["from_source_frame"], merge["to_source_frame"]), (6, 10))
        self.assertAlmostEqual(merge["gap_s"], 0.16)
        self.assertAlmostEqual(merge["forward_error_m"], 0)
        self.assertAlmostEqual(merge["backward_error_m"], 0)
        self.assertEqual(merge["appearance_distance_lab"], 0)

        teams, trajectories = pipeline.finalize(self.frames, {9: "North", 3: "North"},
                                                {3: 9}, force_other=[3])
        self.assertEqual(teams, {9: "other"})
        self.assertEqual(len(trajectories[9]), 17)

    def test_nearby_tracks_visible_at_the_same_time_stay_separate(self):
        self.fragment(9, range(10))
        self.fragment(3, range(9, 20), y=20.25)
        rows, _, audit = self.export()
        self.assertEqual({r["track_id"] for r in rows if r["source_frame"] == "9"}, {"9", "3"})
        self.assertEqual(audit["accepted_merges"], [])
        # The overlap still counts if pitch filtering hides the earlier raw observation.
        self.frames[9] = self.frames[9][1:]
        rows, _, audit = self.export()
        self.assertEqual({r["track_id"] for r in rows}, {"9", "3"})
        self.assertEqual(audit["accepted_merges"], [])

    def test_competing_reconnections_stay_separate(self):
        self.fragment(9, range(7))
        self.fragment(3, range(10, 20), y=20.05)
        self.fragment(8, range(10, 20), y=20.15)
        rows, _, audit = self.export()
        self.assertEqual({r["track_id"] for r in rows}, {"9", "3", "8"})
        self.assertEqual(audit["accepted_merges"], [])

    def test_conflicting_manual_overrides_keep_both_tracks(self):
        self.fragment(9, range(7))
        self.fragment(3, range(10, 20))
        self.cfg["track_overrides"] = pipeline._track_overrides(
            {"9": {"team": "North"}, "3": {"team": "South"}}, self.cfg["teams"]
        )
        rows, _, audit = self.export()
        self.assertEqual({(r["track_id"], r["team"]) for r in rows}, {("9", "North"), ("3", "South")})
        self.assertEqual(audit["accepted_merges"], [])

    def test_rejected_mapping_splits_otherwise_compatible_endpoints(self):
        self.fragment(9, range(7))
        self.fragment(3, range(10, 20))
        self.homographies[8] = None
        self.quality[8] = dict(pipeline._camera_evidence("featureless"), reference_source_frame=7)
        rows, _, audit = self.export()
        self.assertEqual({r["track_id"] for r in rows}, {"9", "3"})
        self.assertEqual(audit["accepted_merges"], [])

    def test_clipped_endpoint_keeps_an_offscreen_gap_unresolved(self):
        self.fragment(9, range(7))
        self.fragment(3, range(10, 20))
        (endpoint,) = self.frames[6]
        self.frames[6] = [(*endpoint[:-1], False)]
        rows, _, audit = self.export()
        self.assertEqual({r["track_id"] for r in rows}, {"9", "3"})
        self.assertEqual(audit["accepted_merges"], [])

    def test_label_or_appearance_disagreement_blocks_a_merge(self):
        for different in ({"team": "South"}, {"role": "goalkeeper"}, {"colour": (60, 20, 95)}):
            with self.subTest(different=different):
                self.frames = {frame: [] for frame in self.timing}
                self.visibility = {frame: [] for frame in self.timing}
                self.fragment(9, range(7))
                self.fragment(3, range(10, 20), **different)
                rows, _, audit = self.export()
                self.assertEqual({r["track_id"] for r in rows}, {"9", "3"})
                self.assertEqual(audit["accepted_merges"], [])

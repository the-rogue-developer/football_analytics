"""Exercise pass evidence and scoring from reproducible CPU-only saved exports."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import ball_tracking
import pass_network
import pipeline
import possession
from tests.test_possession import SOURCE_SHA, write_rows


FPS = 25
SCHEDULE = range(40, 76, 2)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class PassNetworkTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def export(self, *, return_to_passer=False, opponent=False, missing=(), resets=(), no_ball=False, labels=None,
               fps=FPS, gap_status="interpolated", jump_frame=None, allow_single_travel_gap=False):
        run = self.root / "run"
        run.mkdir()
        tracks, balls, quality = [], [], {}
        travel = (10, 10, 10, 10, 12, 14, 16, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18)
        if return_to_passer:
            travel = travel[:6] + (12, 10) + (10,) * 10
        for i, f in enumerate(SCHEDULE):
            status = "calibrated" if f in (SCHEDULE.start, *resets) else "accepted"
            quality[str(f)] = {"status": status}
            for track, x, team in ((1, 10, "North"), (2, 18, "South" if opponent else "North")):
                tracks.append(dict(source_frame=f, timestamp_s=f / fps, track_id=track, team=team, role="player",
                                   image_x_px=x * 5, image_y_px=80, pitch_x_m=x, pitch_y_m=20,
                                   mapping_status="mapped", mapping_quality=status, raw_track_id=track))
            x = travel[i]
            row = dict(source_frame=f, timestamp_s=f / fps, image_x_px=600 if f == jump_frame else x * 5, image_y_px=80,
                       pitch_x_m=x, pitch_y_m=20, observation_status="observed",
                       detection_confidence=.8, height_status="grounded")
            if 4 <= i <= 6:
                row.update(height_status="unknown", pitch_x_m=None, pitch_y_m=None)
            if f in missing:
                row.update(observation_status=gap_status, height_status="unknown", detection_confidence=None)
                if gap_status == "missing":
                    row.update(image_x_px=None, image_y_px=None)
            balls.append(row)
        files = {"tracks.csv": write_rows(run / "tracks.csv", pipeline.TRACK_EXPORT_COLUMNS, tracks)}
        if not no_ball:
            files["ball.csv"] = write_rows(run / "ball.csv", ball_tracking.COLUMNS, balls)
        manifest = {
            "schema_version": 4, "status": "complete", "source_video": {"sha256": SOURCE_SHA},
            "sampling": dict(start=SCHEDULE.start, n_frames=SCHEDULE.stop - SCHEDULE.start, stride=SCHEDULE.step,
                             source_fps=fps, expected_sampled_frames=len(SCHEDULE), processed_sampled_frames=len(SCHEDULE)),
            "files": files, "mapping_quality": quality,
            "provenance": {"checkpoint_identity": {
                "team labels": {"teams": ["North", "South"]},
                "calibration": {"pitch": {"length_m": 105, "width_m": 68}},
            }, "ball_tracking": {"image_size_px": [1920, 1080]}},
        }
        pipeline.save_json(manifest, str(run / "run.json"))
        labels_path = None
        if labels is not None:
            labels_path = self.root / "labels.json"
            pipeline.save_json(dict(schema_version=1, clip_id="CPU", source_video_sha256=SOURCE_SHA,
                                    event_match_tolerance_s=pass_network.MATCH_TOLERANCE_S,
                                    window=dict(start=SCHEDULE.start, stop_exclusive=SCHEDULE.stop,
                                                stride=SCHEDULE.step), events=labels),
                               str(labels_path))
        out = self.root / "possession"
        possession.export_possession(run, out)
        before = (run / "ball.csv").read_bytes() if not no_ball else None
        paths = pass_network.export_pass_network(run, out, self.root / "passes", labels_path=labels_path,
                                                 allow_single_travel_gap=allow_single_travel_gap)
        if before is not None:
            self.assertEqual((run / "ball.csv").read_bytes(), before)
        return read_rows(paths["passes"]), read_rows(paths["network"]), pipeline.load_json(paths["summary"])

    def test_completed_pass_uses_the_source_clock_and_produces_a_directed_edge(self):
        label = dict(type="pass", release_frame=46, reception_frame=54, team="North", receiver_team="North",
                     passer_foot_px=[50, 80], receiver_foot_px=[90, 80])
        events, edges, summary = self.export(labels=[label])
        self.assertEqual(len(events), 1)
        row, = events
        self.assertEqual((row["release_frame"], row["reception_frame"], row["status"]), ("46", "58", "accepted"))
        self.assertEqual(float(row["release_timestamp_s"]), 46 / FPS)
        self.assertEqual(float(row["reception_timestamp_s"]), 58 / FPS)
        self.assertEqual(float(row["ground_displacement_m"]), 8)
        self.assertEqual(edges, [dict(team="North", passer_track_id="1", receiver_track_id="2", pass_count="1")])
        self.assertEqual(summary["review"]["true_positives"], 1)
        self.assertEqual(summary["review"]["missed_passes"], 0)
        self.assertEqual(summary["coverage"]["credible_ball_image"]["frames"], len(SCHEDULE))

    def test_same_player_dribble_is_not_an_edge(self):
        events, edges, _ = self.export(return_to_passer=True)
        self.assertEqual([(row["status"], row["reason"]) for row in events], [("rejected", "same_player")])
        self.assertEqual(edges, [])

    def test_turnover_is_not_an_edge(self):
        events, edges, _ = self.export(opponent=True)
        self.assertEqual([(row["status"], row["reason"]) for row in events], [("rejected", "opposing_team")])
        self.assertEqual(edges, [])

    def test_interpolated_ball_gap_leaves_the_candidate_unresolved(self):
        events, edges, summary = self.export(missing={50})
        self.assertEqual([(row["status"], row["reason"]) for row in events], [("unresolved", "ball_observation_gap")])
        self.assertEqual(edges, [])
        self.assertEqual(summary["coverage"]["credible_ball_image"]["frames"], len(SCHEDULE) - 1)

    def test_one_missing_interior_sample_can_be_accepted_without_filling_it(self):
        events, edges, summary = self.export(fps=50, missing={50}, gap_status="missing", allow_single_travel_gap=True)
        event, = events
        self.assertEqual((event["status"], event["travel_gap_frame"]), ("accepted", "50"))
        self.assertAlmostEqual(float(event["travel_gap_span_s"]), .08)
        self.assertEqual(int(event["observed_ball_frames"]), int(event["sampled_frames"]) - 1)
        self.assertEqual(len(edges), 1)
        self.assertEqual(summary["accepted_with_single_travel_gap"], 1)
        missing = next(row for row in read_rows(self.root / "run" / "ball.csv") if row["source_frame"] == "50")
        self.assertEqual((missing["observation_status"], missing["image_x_px"]), ("missing", ""))
        strict = pass_network.export_pass_network(self.root / "run", self.root / "possession", self.root / "strict")
        self.assertEqual(read_rows(strict["passes"])[0]["reason"], "ball_observation_gap")

    def test_two_missing_samples_do_not_qualify(self):
        events, edges, _ = self.export(fps=50, missing={48, 50}, gap_status="missing", allow_single_travel_gap=True)
        self.assertEqual(events[0]["reason"], "ball_observation_gap")
        self.assertEqual(edges, [])

    def test_implausible_motion_over_a_single_gap_does_not_qualify(self):
        events, edges, _ = self.export(fps=50, missing={50}, gap_status="missing", jump_frame=52,
                                       allow_single_travel_gap=True)
        self.assertEqual(events[0]["reason"], "implausible_image_travel")
        self.assertEqual(events[0]["travel_gap_frame"], "")
        self.assertEqual(edges, [])

    def test_missing_release_and_reception_cannot_use_the_exception(self):
        controls = [dict(source_frame=i, timestamp_s=i / 25, track_id={0: 1, 4: 2}.get(i), team="North")
                    for i in range(5)]
        quality = dict.fromkeys(range(5), "accepted")
        images = {i: (np.array([5. * i, 80.]), .8) for i in range(5)}
        for unobserved in (0, 4):
            with self.subTest(frame=unobserved):
                event = pass_network._assess(controls, 0, 4, quality,
                                             {i: point for i, point in images.items() if i != unobserved},
                                             {}, {}, {0: .1, 4: .1}, (1920, 1080), missing_frames={unobserved})
                self.assertEqual((event["status"], event["reason"]), ("unresolved", "ball_observation_gap"))
                self.assertNotIn("travel_gap_frame", event)

    def test_one_missing_sample_with_bracket_over_point_zero_eight_seconds_is_rejected(self):
        events, edges, _ = self.export(missing={50}, gap_status="missing", allow_single_travel_gap=True)
        self.assertEqual(events[0]["reason"], "ball_observation_gap")
        self.assertEqual(edges, [])

    def test_interpolated_sample_cannot_use_the_gap_exception(self):
        events, edges, _ = self.export(fps=50, missing={50}, allow_single_travel_gap=True)
        self.assertEqual(events[0]["reason"], "ball_observation_gap")
        self.assertEqual(edges, [])

    def test_a_valid_travel_gap_does_not_turn_an_opponent_reception_into_a_pass(self):
        events, edges, summary = self.export(fps=50, missing={50}, gap_status="missing", opponent=True,
                                             allow_single_travel_gap=True)
        self.assertEqual((events[0]["status"], events[0]["reason"]), ("rejected", "opposing_team"))
        self.assertEqual(edges, [])
        self.assertEqual(summary["accepted_with_single_travel_gap"], 0)

    def test_repeated_receiver_observations_count_as_one_pass_and_one_match(self):
        label = dict(type="pass", release_frame=46, reception_frame=54, team="North", receiver_team="North",
                     passer_foot_px=[50, 80], receiver_foot_px=[90, 80])
        events, edges, summary = self.export(labels=[label, dict(label, reception_frame=56)])
        self.assertEqual(len(events), 1)
        self.assertEqual(edges[0]["pass_count"], "1")
        self.assertEqual(summary["review"]["true_positives"], 1)
        self.assertEqual(summary["review"]["missed_passes"], 1)

    def test_a_prediction_outside_the_endpoint_tolerance_is_a_false_positive(self):
        label = dict(type="pass", release_frame=46, reception_frame=50, team="North", receiver_team="North",
                     passer_foot_px=[50, 80], receiver_foot_px=[90, 80])
        _, _, summary = self.export(labels=[label])
        self.assertEqual(summary["review"]["true_positives"], 0)
        self.assertEqual(summary["review"]["false_positives"], 1)
        self.assertEqual(summary["review"]["missed_passes"], 1)

    def test_calibration_reset_blocks_an_otherwise_complete_pass(self):
        events, edges, _ = self.export(resets={52})
        self.assertEqual([(row["status"], row["reason"]) for row in events], [("unresolved", "mapping_boundary")])
        self.assertEqual(edges, [])

    def test_player_only_run_writes_empty_tables_with_coverage(self):
        events, edges, summary = self.export(no_ball=True)
        self.assertEqual((events, edges), ([], []))
        self.assertEqual(summary["coverage"]["confirmed_possession"]["frames"], 0)

"""CPU checks for movement measured on the source timeline."""

import unittest

from pandas.api.types import is_float_dtype, is_integer_dtype, is_string_dtype

import pipeline
from tests.synthetic_fixture import CLIP_FPS, FRAME_COUNT, make_track_cases


# The reported speed is rounded to one decimal place.
SPEED_TOLERANCE_KMH = 0.1
EXPECTED_COLUMNS = ["player_id", "team", "seconds_visible", "distance_m", "top_speed_kmh"]


def scheduled_trajectory(track_rows, *, stride=1, n_frames=FRAME_COUNT):
    schedule = pipeline._source_frame_schedule(
        dict(start=0, n_frames=n_frames, stride=stride, total_frames=n_frames)
    )
    observations = {row.source_frame: row for row in track_rows.itertuples(index=False)}
    frame_info, path = {}, {}
    for offset, frame in enumerate(schedule):
        row = observations.get(frame)
        frame_info[offset] = {
            "source_frame": frame,
            "timestamp_s": row.timestamp_s if row is not None else frame / CLIP_FPS,
        }
        if row is not None:
            path[offset] = (row.pitch_x_m, row.pitch_y_m)
    return {1: path}, frame_info


class MovementStatsTest(unittest.TestCase):
    def setUp(self):
        self.cases = make_track_cases()
        self.teams = {1: "barca"}

    def stats(self, trajectories, timing, **options):
        return pipeline.compute_stats(self.teams, trajectories, CLIP_FPS, frame_info=timing, **options)

    def assert_constant_speed(self, row):
        self.assertAlmostEqual(row.top_speed_kmh, 7.2, delta=SPEED_TOLERANCE_KMH)

    def assert_empty_schema(self, stats):
        self.assertTrue(stats.empty)
        self.assertEqual(list(stats.columns), EXPECTED_COLUMNS)
        self.assertTrue(is_integer_dtype(stats["player_id"]))
        self.assertTrue(is_string_dtype(stats["team"]))
        for column in ("seconds_visible", "distance_m", "top_speed_kmh"):
            self.assertTrue(is_float_dtype(stats[column]))

    def test_constant_speed_at_stride_one_and_two(self):
        speed = []
        for stride in (1, 2):
            with self.subTest(stride=stride):
                tracks, timing = scheduled_trajectory(self.cases["constant_speed"], stride=stride)
                result = self.stats(tracks, timing).iloc[0]
                self.assert_constant_speed(result)
                self.assertEqual(result.distance_m, 4.0)
                self.assertEqual(result.seconds_visible, 2.0)
                speed.append(result.top_speed_kmh)
        self.assertAlmostEqual(*speed, delta=SPEED_TOLERANCE_KMH)

    def test_one_second_window_on_source_timestamps_between_samples(self):
        tracks = {1: {0: (10.0, 15.0), 1: (13.0, 15.0)}}
        timing = {
            0: {"source_frame": 10, "timestamp_s": 5.0},
            1: {"source_frame": 13, "timestamp_s": 6.5},
        }
        row = self.stats(tracks, timing, min_seconds=0).iloc[0]
        self.assert_constant_speed(row)
        self.assertEqual(row.distance_m, 3.0)
        self.assertEqual(row.seconds_visible, 1.5)

    def test_nine_second_gap_does_not_add_distance_or_speed(self):
        tracks, timing = scheduled_trajectory(self.cases["long_gap"], n_frames=23)
        row = self.stats(tracks, timing).iloc[0]
        self.assertEqual(row.distance_m, 4.0)
        self.assertEqual(row.seconds_visible, 2.0)
        self.assert_constant_speed(row)

    def test_short_gap_interpolation_does_not_count_as_observed(self):
        tracks, timing = scheduled_trajectory(self.cases["constant_speed"])
        del tracks[1][2]
        row = self.stats(tracks, timing, min_seconds=0).iloc[0]
        self.assertEqual(row.distance_m, 4.0)
        self.assertEqual(row.seconds_visible, 1.0)
        self.assert_constant_speed(row)
        self.assert_empty_schema(self.stats(tracks, timing))

        split = self.stats(tracks, timing, min_seconds=0, max_gap_seconds=0.9).iloc[0]
        self.assertEqual(split.distance_m, 2.0)
        self.assertEqual(split.seconds_visible, 1.0)
        self.assertEqual(split.top_speed_kmh, 0.0)

    def test_invalid_mapping_splits_even_a_short_gap(self):
        rows = self.cases["long_gap"].copy()
        rows["source_frame"] = [0, 1, 2, 4, 5, 6]
        rows["timestamp_s"] = rows["source_frame"] / CLIP_FPS
        tracks, timing = scheduled_trajectory(rows, n_frames=7)
        for point in (None, (float("nan"), 15.0), (float("inf"), 15.0)):
            with self.subTest(point=point):
                tracks[1][3] = point
                result = self.stats(tracks, timing).iloc[0]
                self.assertEqual(result.distance_m, 4.0)
                self.assertEqual(result.seconds_visible, 2.0)
                self.assert_constant_speed(result)

        del tracks[1][3]
        result = self.stats(tracks, timing, invalid_frames={3}).iloc[0]
        self.assertEqual(result.distance_m, 4.0)
        self.assertEqual(result.seconds_visible, 2.0)
        self.assert_constant_speed(result)

    def test_empty_or_fully_invalid_tracks_keep_output_schema(self):
        tracks, timing = scheduled_trajectory(self.cases["empty"])
        self.assert_empty_schema(self.stats(tracks, timing))
        self.assert_empty_schema(pipeline.compute_stats({}, {}))
        self.assert_empty_schema(self.stats({1: {0: None}}, timing, min_seconds=0))

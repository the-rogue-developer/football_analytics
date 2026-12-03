"""Read back versioned exports from CPU fixture checkpoints."""

import csv
import hashlib
import json
import unittest
from unittest.mock import Mock, patch
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import pipeline
from tests.synthetic_fixture import CLIP_FPS, FRAME_COUNT, FRAME_LEVELS, make_track_cases, write_frame_clip


TRACK_COLUMNS = [
    "source_frame", "timestamp_s", "track_id", "team", "image_x_px", "image_y_px",
    "pitch_x_m", "pitch_y_m", "mapping_status",
    "mapping_quality", "camera_reference_frame", "camera_inlier_count",
    "camera_inlier_coverage", "camera_residual_px", "role", "raw_track_id",
]
STATS_COLUMNS = ["player_id", "team", "role", "seconds_visible", "distance_m", "top_speed_kmh"]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def blue_pixels(image):
    blue, green, red = np.moveaxis(image.astype(np.int16), -1, 0)
    return (blue > 130) & (blue > green + 35) & (blue > red + 35)


class RunExportsTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.clip = write_frame_clip(root)
        self.source_hash = hashlib.sha256(self.clip.read_bytes()).hexdigest()
        self.cfg = pipeline.make_config(self.clip, local_clip=self.clip, n_frames=FRAME_COUNT, stride=2)
        self.run_dir = root / "run"
        self.export_dir = root / "analyst" / "exports"
        source_rows = make_track_cases()["constant_speed"].iloc[::2]
        self.frame_info = {
            offset: {"source_frame": row.source_frame, "timestamp_s": row.timestamp_s}
            for offset, row in enumerate(source_rows.itertuples(index=False))
        }
        self.frames = {
            offset: [(41, 2.0, 3.0, 10.0, 12.0, row.team, row.pitch_x_m, row.pitch_y_m)]
            for offset, row in enumerate(source_rows.itertuples(index=False))
        }

    def write_run(self, frames, homographies):
        identity = pipeline._run_identity(self.cfg, np.eye(3), None, {"0": "barca"}, self.source_hash)
        pipeline.save_pickle(
            {
                "schema_version": pipeline.CHECKPOINT_SCHEMA_VERSION,
                "run_identity": identity,
                "frames": frames,
                "Hs": homographies,
                "frame_info": self.frame_info,
                "state": {"f_next": len(frames)},
            },
            str(self.run_dir / "checkpoints" / "ckpt_000000.pkl"),
        )

    def assert_manifest(self, outputs, track_count, stats_count):
        manifest = json.loads(outputs["run"].read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], 4)
        self.assertEqual(manifest["source_video"], {"path": str(self.clip), "sha256": self.source_hash})
        self.assertEqual(manifest["sampling"], {
            "start": 0, "n_frames": 5, "stride": 2, "source_fps": CLIP_FPS,
            "expected_sampled_frames": 3, "processed_sampled_frames": 3,
        })
        self.assertEqual(manifest["status"], "complete")
        provenance = manifest["provenance"]
        self.assertEqual(provenance["pipeline_version"], pipeline.__version__)
        self.assertEqual(provenance["checkpoint_schema_version"], pipeline.CHECKPOINT_SCHEMA_VERSION)
        self.assertEqual(provenance["checkpoint_identity"]["source video"], self.source_hash)
        self.assertEqual(provenance["run_dir"], str(self.run_dir))
        for output, rows in (("tracks", track_count), ("player_stats", stats_count)):
            path = outputs[output]
            self.assertEqual(manifest["files"][path.name], {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "rows": rows,
            })
        return manifest

    def test_tracks_use_original_timestamps_and_same_ids_as_stats(self):
        self.write_run(self.frames, {offset: np.eye(3) for offset in self.frames})
        outputs = pipeline.export_run(
            self.cfg, self.run_dir, self.export_dir, invalid_frames={2}, min_seconds=1.0
        )
        self.assertEqual(outputs, {
            "tracks": self.export_dir / "tracks.csv",
            "player_stats": self.export_dir / "player_stats.csv",
            "run": self.export_dir / "run.json",
        })
        columns, tracks = read_csv(outputs["tracks"])
        self.assertEqual(columns, TRACK_COLUMNS)
        self.assertEqual([int(row["source_frame"]) for row in tracks], [0, 2, 4])
        self.assertEqual([float(row["timestamp_s"]) for row in tracks], [0.0, 1.0, 2.0])
        self.assertTrue(all(row["raw_track_id"] == row["track_id"] == "41" for row in tracks))
        self.assertEqual([row["mapping_status"] for row in tracks], ["mapped", "mapped", "unmapped"])
        self.assertEqual([row["mapping_quality"] for row in tracks],
                         ["legacy_unverified", "legacy_unverified", "excluded"])
        self.assertEqual((float(tracks[0]["pitch_x_m"]), float(tracks[0]["pitch_y_m"])), (10.0, 15.0))
        self.assertEqual((tracks[2]["pitch_x_m"], tracks[2]["pitch_y_m"]), ("", ""))
        self.assertEqual((float(tracks[2]["image_x_px"]), float(tracks[2]["image_y_px"])), (6.0, 12.0))

        columns, stats = read_csv(outputs["player_stats"])
        self.assertEqual(columns, STATS_COLUMNS)
        self.assertEqual(len(stats), 1)
        self.assertEqual({row["track_id"] for row in tracks}, {stats[0]["player_id"]})
        self.assertEqual({row["team"] for row in tracks}, {stats[0]["team"]})
        self.assertEqual({row["role"] for row in tracks}, {stats[0]["role"]})
        self.assertEqual(stats[0]["role"], "unknown")
        self.assertEqual(float(stats[0]["seconds_visible"]), 1.0)
        self.assertEqual(float(stats[0]["distance_m"]), 2.0)
        self.assertEqual(float(stats[0]["top_speed_kmh"]), 7.2)
        self.assertEqual(self.assert_manifest(outputs, 3, 1)["provenance"]["stats"]["min_seconds"], 1.0)

    def test_missing_homography_or_pitch_coordinates_keep_pixels(self):
        self.frames[1] = [(*self.frames[1][0][:6], None, float("nan"))]
        self.write_run(self.frames, {1: np.eye(3), 2: np.zeros((3, 3))})
        outputs = pipeline.export_run(self.cfg, self.run_dir, self.export_dir)
        _, tracks = read_csv(outputs["tracks"])
        self.assertEqual(len(tracks), 3)
        for row in tracks:
            self.assertEqual(row["mapping_status"], "unmapped")
            self.assertEqual((row["pitch_x_m"], row["pitch_y_m"]), ("", ""))
            self.assertEqual((float(row["image_x_px"]), float(row["image_y_px"])), (6.0, 12.0))
        self.assertEqual(read_csv(outputs["player_stats"]), (STATS_COLUMNS, []))
        self.assert_manifest(outputs, 3, 0)

    def test_calibration_jump_splits_movement_without_discarding_the_anchor_position(self):
        points = [[0, 0], [40, 0], [40, 40], [0, 40]]
        calibration = {"source_frame": 0, "image_points": points, "pitch_points": points}
        self.cfg.update(calibration=calibration, calibration_keyframes={
            2: dict(calibration, source_frame=2, timestamp_s=1.0, homography=np.eye(3).tolist()),
        })
        self.frames[1] = [(*self.frames[1][0][:6], 40, 15)]
        self.frames[2] = [(*self.frames[2][0][:6], 42, 15)]
        homographies = {offset: np.eye(3) for offset in self.frames}
        self.write_run(self.frames, homographies)
        outputs = pipeline.export_run(self.cfg, self.run_dir, self.export_dir, min_seconds=1)
        _, tracks = read_csv(outputs["tracks"])
        self.assertEqual(float(tracks[1]["pitch_x_m"]), 40)
        _, (stats,) = read_csv(outputs["player_stats"])
        self.assertEqual(float(stats["seconds_visible"]), 1)
        self.assertEqual(float(stats["distance_m"]), 2)
        self.assertEqual(float(stats["top_speed_kmh"]), 7.2)
        anchors = pipeline.load_json(outputs["run"])["provenance"]["calibration_anchors"]
        self.assertEqual([(a["source_frame"], a["timestamp_s"]) for a in anchors], [(0, 0.0), (2, 1.0)])

        self.frames[1] = []
        self.write_run(self.frames, homographies)
        outputs = pipeline.export_run(self.cfg, self.run_dir, self.export_dir,
                                      min_seconds=0, max_gap_seconds=3)
        _, (stats,) = read_csv(outputs["player_stats"])
        self.assertEqual(float(stats["distance_m"]), 0)

    def test_empty_tracks_produce_both_headers_and_valid_manifest(self):
        self.write_run({offset: [] for offset in self.frames},
                       {offset: np.eye(3) for offset in self.frames})
        outputs = pipeline.export_run(self.cfg, self.run_dir, self.export_dir)
        self.assertEqual(read_csv(outputs["tracks"]), (TRACK_COLUMNS, []))
        self.assertEqual(read_csv(outputs["player_stats"]), (STATS_COLUMNS, []))
        self.assert_manifest(outputs, 0, 0)

    def test_export_rejects_video_mismatch_before_writing(self):
        self.write_run(self.frames, {offset: np.eye(3) for offset in self.frames})
        with self.clip.open("ab") as handle:
            handle.write(b"changed source")
        with self.assertRaisesRegex(pipeline.CheckpointMismatchError, "source video"):
            pipeline.export_run(self.cfg, self.run_dir, self.export_dir)
        self.assertFalse(self.export_dir.exists())

    def render_fixture_export(self):
        self.cfg.update(pitch={"length_m": 80.0, "width_m": 39.0}, teams=["barca", "madrid"])
        self.frames[1] = []
        self.frames[2] = [
            (41, 32.0, 12.0, 44.0, 24.0, "barca", 60.0, 30.0),
            (42, 46.0, 25.0, 54.0, 36.0, "barca", None, None),
            (43, 10.0, 29.0, 18.0, 40.0, "barca", 81.0, 17.0),
        ]
        self.write_run(self.frames, {offset: np.eye(3) for offset in self.frames})
        return pipeline.export_run(self.cfg, self.run_dir, self.export_dir)["tracks"]

    def assert_blue_marker(self, image, x, y):
        mask = blue_pixels(image)
        self.assertTrue(mask[y - 1:y + 2, x - 1:x + 2].any(), f"No marker at ({x}, {y})")

    def test_minimap_video_matches_export_and_keeps_empty_source_frames(self):
        tracks_csv = self.render_fixture_export()
        output = self.export_dir / "video" / "minimap.mp4"
        self.assertEqual(pipeline.render_minimap(self.cfg, tracks_csv, output), output)
        capture = cv2.VideoCapture(str(output))
        frames = []
        try:
            self.assertTrue(capture.isOpened())
            self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 1.0)
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
            for source_frame in (0, 2, 4):
                ok, frame = capture.read()
                self.assertTrue(ok, f"Missing rendered source frame {source_frame}")
                self.assertEqual(frame.shape, (48, 154, 3))
                self.assertAlmostEqual(float(frame[:6, :60].mean()), FRAME_LEVELS[source_frame], delta=8)
                frames.append(frame)
            self.assertFalse(capture.read()[0])
        finally:
            capture.release()

        _, rows = read_csv(tracks_csv)
        self.assertEqual({int(row["source_frame"]) for row in rows}, {0, 4})
        mapped = [row for row in rows if row["track_id"] == "41"]
        self.assertEqual([float(row["timestamp_s"]) for row in mapped], [0.0, 2.0])
        for rendered, row in zip((frames[0], frames[-1]), mapped, strict=True):
            x, y = (round(float(row[key])) for key in ("image_x_px", "image_y_px"))
            self.assert_blue_marker(rendered[:, :64], x, y)
            # This fixture's 80 x 39 m pitch fits at one pixel per metre with a 4 px margin.
            x, y = (round(float(row[key])) + 4 for key in ("pitch_x_m", "pitch_y_m"))
            pitch = rendered[:, 64:]
            self.assert_blue_marker(pitch, x, y)
            blue_y, blue_x = np.where(blue_pixels(pitch))
            self.assertTrue(np.all(np.abs(blue_x - x) <= 6))
            self.assertTrue(np.all(np.abs(blue_y - y) <= 6))

        self.assertFalse(blue_pixels(frames[1]).any())
        unmapped = next(row for row in rows if row["track_id"] == "42")
        self.assertEqual(unmapped["mapping_status"], "unmapped")
        self.assert_blue_marker(frames[-1][:, :64], 50, 36)
        self.assert_blue_marker(frames[-1][:, :64], 14, 40)

    def test_minimap_reports_unreadable_video(self):
        tracks_csv = self.render_fixture_export()
        unreadable = self.clip.with_name("unreadable.avi")
        unreadable.write_bytes(b"not video data")
        cfg = dict(self.cfg, drive_clip=unreadable, clip=unreadable)
        output = self.export_dir / "minimap.avi"
        with self.assertRaisesRegex(ValueError, "Cannot open video.*unreadable"):
            pipeline.render_minimap(cfg, tracks_csv, output)
        self.assertFalse(output.exists())

    def test_failed_minimap_writer_preserves_existing_output(self):
        tracks_csv = self.render_fixture_export()
        output = self.export_dir / "video" / "minimap.avi"
        output.parent.mkdir()
        output.write_bytes(b"previous output")
        for is_open, message in (
            (False, "Could not open video writer.*minimap"),
            (True, "Video writer produced an invalid or incomplete video.*minimap"),
        ):
            with self.subTest(is_open=is_open):
                writer = Mock()
                writer.isOpened.return_value = is_open
                with patch.object(pipeline.cv2, "VideoWriter", return_value=writer):
                    with self.assertRaisesRegex(OSError, message):
                        pipeline.render_minimap(self.cfg, tracks_csv, output)
                writer.release.assert_called_once()
                self.assertEqual(output.read_bytes(), b"previous output")
                self.assertEqual(list(output.parent.iterdir()), [output])

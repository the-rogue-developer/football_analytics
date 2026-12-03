"""Exercise per-clip reviewed kits through the shared CPU workflow."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import benchmark
import pipeline
from tests.test_camera_quality import pitch_image
from tests.test_detection_cache import tensor


class KitRoleTest(unittest.TestCase):
    def test_two_clips_use_only_config_to_choose_teams_and_roles(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        boxes = np.array([[x - 9, 55, x + 9, 95] for x in (55, 108, 161, 214, 267)], dtype=float)
        detector_result = SimpleNamespace(boxes=SimpleNamespace(
            xyxy=tensor(boxes), cls=tensor(np.zeros(len(boxes))), conf=tensor(np.full(len(boxes), 0.95)),
        ))
        trainer = Path(pipeline.__file__).with_name("bytetrack_football.yaml")
        weights = root / "stub.pt"
        weights.write_bytes(b"same detector fixture")
        cases = [
            (["North", "South"], "North", [(24, 31, 205), (10, 213, 242), (212, 44, 15),
                                           (223, 219, 212), (156, 12, 146)]),
            (["East", "West"], "West", [(45, 44, 149), (199, 15, 169), (17, 167, 251),
                                        (24, 18, 22), (175, 169, 138)]),
        ]
        for index, (teams, keeper_team, palette) in enumerate(cases):
            with self.subTest(teams=teams), patch.object(
                pipeline, "get_model", return_value=Mock(return_value=[detector_result])
            ) as get_model:
                clip = root / f"fixture-{index}.avi"
                image = pitch_image()
                for (x1, y1, x2, _), colour in zip(boxes.astype(int), palette, strict=True):
                    image[y1 + 3:y1 + 28, x1:x2] = colour
                writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 2, (320, 192))
                self.assertTrue(writer.isOpened())
                try:
                    for _ in range(5):
                        writer.write(image)
                finally:
                    writer.release()
                config_path = root / f"fixture-{index}.json"
                output = root / f"out-{index}"
                image_anchors = [[0, 0], [319, 0], [319, 191], [0, 191]]
                pitch_anchors = [[0, 0], [105, 0], [105, 68], [0, 68]]
                spec = {
                    "video_path": str(clip), "start": 0, "n_frames": 5, "stride": 1,
                    "pitch": {"length_m": 105, "width_m": 68},
                    "calibration": {"source_frame": 0, "image_points": image_anchors,
                                    "pitch_points": pitch_anchors},
                    "teams": teams, "team_map": {str(i): "other" for i in range(len(boxes))},
                    "detector": {"weights": str(weights), "imgsz": 128, "conf": 0.2},
                    "tracker": str(trainer),
                }
                pipeline.save_json(spec, str(config_path))
                cfg, _, cache, _ = pipeline._analyzer_inputs(config_path, output, Mock())
                kmeans, _ = pipeline._fit_cached_team_clusters(cfg, cache, Mock())
                decoded = pipeline.read_frame(cfg, 0)
                cluster_ids = kmeans.predict(np.asarray([pipeline.torso_color(decoded, box) for box in boxes]))
                self.assertEqual(len(set(cluster_ids)), len(boxes))
                expected = [(teams[0], "player"), (keeper_team, "goalkeeper"),
                            (teams[1], "player"), ("other", "referee"), ("unknown", "unknown")]
                spec["team_map"] = {
                    str(cluster): {"team": team, "role": role}
                    for cluster, (team, role) in zip(cluster_ids, expected, strict=True)
                }
                pipeline.save_json(spec, str(config_path))
                artifacts = pipeline.analyze_clip(config_path, output, log=Mock())
                self.assertEqual(get_model.call_count, 1)
                manifest = pipeline.load_json(artifacts["run"])
                identity = manifest["provenance"]["checkpoint_identity"]
                self.assertEqual(identity["team labels"]["clusters"], spec["team_map"])
                self.assertEqual(identity["detection cache key"], cache.name)

                with artifacts["tracks"].open(encoding="utf-8", newline="") as handle:
                    tracks = list(csv.DictReader(handle))
                for frame in range(5):
                    rows = sorted((row for row in tracks if int(row["source_frame"]) == frame),
                                  key=lambda row: float(row["image_x_px"]))
                    self.assertEqual([(r["team"], r["role"]) for r in rows], expected)
                with artifacts["player_stats"].open(encoding="utf-8", newline="") as handle:
                    stats = list(csv.DictReader(handle))
                self.assertEqual(sorted(row["role"] for row in stats), ["goalkeeper", "player", "player"])
                self.assertEqual(next(row["team"] for row in stats if row["role"] == "goalkeeper"), keeper_team)

                truth = [dict(player_id=str(i), team=None if role == "referee" else team,
                              role=role, image_xy=[(box[0] + box[2]) / 2, box[3]])
                         for i, (box, (team, role)) in enumerate(zip(
                                boxes, [*expected[:-1], (teams[1], "player")], strict=True))]
                labels = root / f"annotations-{index}.json"
                pipeline.save_json({
                    "schema_version": 1, "clip_id": f"kit-fixture-{index}",
                    "source_video_sha256": manifest["source_video"]["sha256"],
                    "frames": {"0": {"players": truth, "landmarks": [
                        {"image_xy": [159.5, 95.5], "pitch_xy_m": [52.5, 34.]},
                    ]}},
                }, str(labels))
                report = benchmark.evaluate_clip(output, labels)
                self.assertEqual(report["team"], {"annotated": 4, "matched": 4, "correct": 3,
                                                  "accuracy": 0.75, "unknown": 1, "unknown_rate": 0.25})
                self.assertEqual(report["role"], {"annotated": 5, "matched": 5, "correct": 4,
                                                  "accuracy": 0.8, "unknown": 1, "unknown_rate": 0.2})

    def test_ambiguity_is_independent_for_team_and_role(self):
        centres = SimpleNamespace(cluster_centers_=np.array([[0, 0, 0], [2, 0, 0], [4, 0, 0]]))
        reviewed = {"0": {"team": "North", "role": "goalkeeper"},
                    "1": {"team": "North", "role": "player"},
                    "2": {"team": "South", "role": "player"}}
        self.assertEqual(pipeline._kit_labels(reviewed, centres, np.array([[1, 0, 0], [3, 0, 0]])),
                         [("North", "unknown"), ("unknown", "player")])
        tracks = {i: [(9, 0, 0, 8, 8, "North", 4, 8, role)]
                  for i, role in enumerate(("player", "goalkeeper"))}
        self.assertEqual(pipeline.vote_teams(tracks, min_frames=1)[0], {9: "North"})
        self.assertEqual(pipeline.vote_roles(tracks, min_frames=1)[0], {9: "unknown"})
        frame = pitch_image()
        with patch.object(pipeline, "torso_color", return_value=None):
            (row,) = pipeline._classify_track_rows(frame, np.full(frame.shape[:2], 255, dtype=np.uint8),
                                                   [[4, 4, 16, 20]], [1], np.eye(3), centres, reviewed)
        self.assertEqual((row[5], row[8]), ("unknown", "unknown"))

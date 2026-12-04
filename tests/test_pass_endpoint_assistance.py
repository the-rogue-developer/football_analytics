"""Check which reviewed samples are eligible for a manual endpoint override."""

from pathlib import Path
import runpy
import unittest


DIAGNOSTIC = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks" / "passes" /
                               "endpoint-assistance" / "evaluate.py"))


class EndpointAssistanceTest(unittest.TestCase):
    def test_overrides_use_original_clock_and_only_visible_reviewed_endpoint_frames(self):
        labels = {"events": [dict(type="pass", release_frame=50, reception_frame=70),
                             dict(type="turnover", release_frame=120, reception_frame=125)]}
        endpoints = DIAGNOSTIC["_endpoints"](labels, 25, range(150))
        self.assertEqual(endpoints, set(range(44, 57)) | set(range(64, 77)))
        refs = {50: dict(status="visible", height_status="grounded", center_px=[40, 50]),
                51: dict(status="visible", height_status="airborne", center_px=[42, 52]),
                52: dict(status="occluded"), 70: dict(status="uncertain"),
                60: dict(status="visible", height_status="unknown", center_px=[70, 60])}
        rows, heights = DIAGNOSTIC["_manual_rows"](
            refs, endpoints, [dict(first_frame=50, last_frame=50, centre_to_turf_px=6)], (1920, 1080), 25,
        )
        self.assertEqual([row["source_frame"] for row in rows], [50, 51])
        self.assertEqual([row["timestamp_s"] for row in rows], [2.0, 2.04])
        self.assertEqual([row["contact_y"] for row in rows], [56, None])
        self.assertEqual([heights[i][0] for i in (50, 51)], ["grounded", "airborne"])

    def test_ground_height_requires_a_separate_contact_estimate(self):
        refs = {50: dict(status="visible", height_status="grounded", center_px=[40, 50])}
        with self.assertRaisesRegex(ValueError, "turf contact offset.*50"):
            DIAGNOSTIC["_manual_rows"](refs, {50}, [], (1920, 1080), 25)

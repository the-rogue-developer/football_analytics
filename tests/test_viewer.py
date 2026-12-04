"""Exercise the saved-viewer timeline and local video serving without inference."""

from functools import partial
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

import pipeline
import tactical_report
from tests.synthetic_fixture import FRAME_LEVELS, write_frame_clip
import viewer


class ViewerTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.clip = write_frame_clip(self.root)
        self.run = self.root / "saved"
        self.report = self.root / "report"
        cfg = pipeline.make_config(self.clip, local_clip=self.clip, start=1, n_frames=4, stride=2)
        cfg.update(pitch={"length_m": 100, "width_m": 60}, teams=["North", "South"])
        hash_value, _ = pipeline._fingerprint(self.clip, "fixture video")
        frames = {
            0: [(10, 1., 1., 12., 14., "North", 20., 25., "player"),
                (11, 1., 1., 12., 14., "North", 105., 25., "player"),
                (12, 1., 1., 12., 14., "South", 23., 4., "goalkeeper"),
                (14, 1., 1., 12., 14., "other", 5., 4., "referee")],
            1: [(10, 1., 1., 12., 14., "North", 22., 25., "player")],
        }
        checkpoint_dir = self.root / "checkpoint-run"
        checkpoint = {
            "schema_version": pipeline.CHECKPOINT_SCHEMA_VERSION,
            "run_identity": pipeline._run_identity(cfg, np.eye(3), None, {}, hash_value),
            "frames": frames,
            "Hs": {0: np.eye(3), 1: None},
            "mapping_quality": {
                0: dict(pipeline._camera_evidence("calibrated"), reference_source_frame=None),
                1: dict(pipeline._camera_evidence("featureless"), reference_source_frame=1),
            },
        }
        pipeline.save_pickle(checkpoint, str(checkpoint_dir / "checkpoints" / "ckpt_000000.pkl"))
        pipeline.export_run(cfg, checkpoint_dir, self.run)
        tactical_report.generate_report(self.run, self.report)
        shutil.rmtree(checkpoint_dir)

    def test_loads_saved_source_timing_and_keeps_unmapped_visibility(self):
        with patch.object(pipeline, "get_model", side_effect=AssertionError("Viewer requested inference")):
            data, _, _ = viewer._load_viewer(self.run, self.report)
        self.assertEqual((data["start_s"], data["last_video_frame_s"], data["end_s"]), (0.5, 2.0, 2.5))
        first, rejected = data["timeline"]
        self.assertEqual((first["source_frame"], first["timestamp_s"]), (1, 0.5))
        self.assertEqual((rejected["source_frame"], rejected["timestamp_s"]), (3, 1.5))
        self.assertTrue(first["mapping_usable"])
        self.assertFalse(rejected["mapping_usable"])
        self.assertEqual(rejected["mapping_quality"], "featureless")
        self.assertEqual({r["id"]: r["pitch"] for r in first["tracks"]}, {
            "10": [20.0, 25.0], "11": None, "12": [23.0, 4.0],
        })
        self.assertEqual([(r["id"], r["pitch"]) for r in rejected["tracks"]], [("10", None)])

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for the browser timeline unit check")
    def test_browser_clock_resolves_fixture_source_samples(self):
        data, _, _ = viewer._load_viewer(self.run, self.report)
        data["video_origin_s"] = data["start_s"]
        script = """
          import assert from 'node:assert/strict';
          import fs from 'node:fs';
          import { sampleAtTime, filterTracks, mediaTime, presentedFrameTime, sourceTime } from './viewer/timeline.mjs';
          const run = JSON.parse(fs.readFileSync(0, 'utf-8'));
          const times = [0, 0.499999, 0.5, 1.0, 1.499, 1.499999, 1.5, 2.49, 2.5, 0.5];
          assert.deepEqual(times.map(time => sampleAtTime(run, time)?.source_frame),
                           [undefined, 1, 1, 1, 1, 3, 3, 3, undefined, 1]);
          assert.equal(sampleAtTime(run, 1.5).mapping_usable, false);
          assert.equal(sampleAtTime(run, sourceTime(run, 0)).source_frame, 1);
          assert.equal(sampleAtTime(run, sourceTime(run, 1)).source_frame, 3);
          assert.equal(mediaTime(run, 1.5), 1);
          const fractionalFps = 30000 / 1001;
          assert.equal(presentedFrameTime({source_fps: fractionalFps, video_origin_s: 0}, 0.033), 1 / fractionalFps);
          assert.deepEqual(filterTracks(sampleAtTime(run, 0.5).tracks, 'North', '10')[0].pitch, [20, 25]);
          assert.equal(filterTracks(sampleAtTime(run, 0.5).tracks, 'South', '10').length, 0);
          run.shots = [
            {start_source_frame: 1, end_source_frame_exclusive: 2, kind: 'wide'},
            {start_source_frame: 2, end_source_frame_exclusive: 3, kind: 'replay'},
            {start_source_frame: 3, end_source_frame_exclusive: 5, kind: 'wide'},
          ];
          run.timeline[0].shot_id = 1;
          run.timeline[1].shot_id = 3;
          assert.equal(sampleAtTime(run, 0.5).tracks.length, 3);
          assert.equal(sampleAtTime(run, 1.0).shot_kind, 'replay');
          assert.deepEqual(sampleAtTime(run, 1.0).tracks, []);
          assert.equal(sampleAtTime(run, 1.5).shot_id, 3);
        """
        result = subprocess.run(["node", "--input-type=module", "-e", script],
                                cwd=viewer.ASSETS.parent, input=json.dumps(data), text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for the pitch marker unit check")
    def test_pitch_markers_fill_short_gaps_between_trusted_observations(self):
        script = """
          import assert from 'node:assert/strict';
          import { buildPitchMarkers, filterTracks } from './viewer/timeline.mjs';

          const track = {id: '7', team: 'North', role: 'player', pitch: [10, 20]};
          const next = {...track, pitch: [12, 22]};
          const sample = (frame, tracks, options = {}) => ({
            timestamp_s: frame / 25, mapping_usable: true, shot_id: 1, tracks, ...options,
          });
          const first = sample(0, [track]);
          const gap = sample(1, []);
          const last = sample(2, [next]);
          const after = sample(3, []);
          const markers = buildPitchMarkers([first, gap, last, after]);
          assert.deepEqual(markers.get(gap), [{...track, pitch: [11, 21], interpolated: true}]);
          assert.equal(filterTracks(markers.get(gap), 'South', '7').length, 0);
          assert.deepEqual(markers.get(first), [track]);
          assert.deepEqual(markers.get(last), [next]);
          assert.deepEqual(markers.get(after), []);
          assert.deepEqual(gap.tracks, []);

          for (const timeline of [
            [first, gap, sample(7, [next])],
            [first, gap, sample(2, [{...next, pitch: [30, 20]}])],
            [first, gap, sample(2, [{...next, team: 'South'}])],
            [first, gap, sample(2, [{...next, id: '8'}])],
            [first, gap, sample(2, [next], {shot_id: 2})],
            [first, gap, sample(2, [next], {mapping_quality: 'calibrated'})],
            [first, gap, sample(2, [], {mapping_usable: false}), sample(3, [next])],
            [first, gap, sample(2, [{...track, pitch: null}]), sample(3, [next])],
          ]) {
            assert.deepEqual(buildPitchMarkers(timeline).get(gap), []);
          }
        """
        result = subprocess.run(["node", "--input-type=module", "-e", script],
                                cwd=viewer.ASSETS.parent, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_http_serves_seekable_video_and_only_named_artifacts(self):
        cache = self.root / "playback-cache"
        with viewer.create_server(self.run, self.report, port=0, cache_dir=cache) as server:
            (playback,) = cache.glob("*/clip.webm")
            with pipeline._open_video(playback) as (capture, fps, frames):
                self.assertEqual((fps, frames), (2, 4))
                for expected in FRAME_LEVELS[1:]:
                    ok, image = capture.read()
                    self.assertTrue(ok)
                    self.assertAlmostEqual(float(image.mean()), expected, delta=8)
                self.assertFalse(capture.read()[0])
            thread = Thread(target=partial(server.serve_forever, poll_interval=0.05), daemon=True)
            thread.start()
            origin = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlopen(origin + "/match.json", timeout=5) as response:
                    match = json.load(response)
                    self.assertEqual(match["video_origin_s"], 0.5)
                    self.assertEqual([r["source_frame"] for r in match["timeline"]], [1, 3])
                with urlopen(Request(origin + "/video", headers={"Range": "bytes=3-11"}), timeout=5) as response:
                    self.assertEqual(response.status, 206)
                    self.assertEqual(response.headers["Content-Range"], f"bytes 3-11/{playback.stat().st_size}")
                    self.assertEqual(response.read(), playback.read_bytes()[3:12])
                with urlopen(Request(origin + "/video", method="HEAD"), timeout=5) as response:
                    self.assertEqual(response.headers["Accept-Ranges"], "bytes")
                    self.assertEqual(response.read(), b"")
                with self.assertRaises(HTTPError) as invalid:
                    urlopen(Request(origin + "/video", headers={"Range": "bytes=-0"}), timeout=5)
                self.assertEqual(invalid.exception.code, 416)
                invalid.exception.close()
                with self.assertRaises(HTTPError) as private:
                    urlopen(origin + "/run.json", timeout=5)
                self.assertEqual(private.exception.code, 404)
                private.exception.close()
            finally:
                server.shutdown()
                thread.join()

    def test_rejects_mismatched_report_or_video(self):
        wrong = self.root / "wrong.avi"
        wrong.write_bytes(b"a different file")
        with self.assertRaisesRegex(ValueError, "source SHA-256"):
            viewer._load_viewer(self.run, self.report, wrong)
        summary = pipeline.load_json(self.report / "coverage.json")
        summary["tracks_sha256"] = "different"
        pipeline.save_json(summary, str(self.report / "coverage.json"))
        with self.assertRaisesRegex(ValueError, "different analyzer run"):
            viewer._load_viewer(self.run, self.report)

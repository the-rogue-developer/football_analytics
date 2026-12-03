"""Serve saved football analysis and its tactical report on localhost."""

import argparse
import csv
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit
import webbrowser

import cv2

import pipeline
import tactical_report
import shot_timeline


ASSETS = Path(__file__).resolve().parent / "viewer"
VIDEO_TYPES = {
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime",
    ".webm": "video/webm", ".avi": "video/x-msvideo", ".mkv": "video/x-matroska",
}
NATIVE_CODECS = {".mp4": {"h264", "avc1", "avc3"}, ".m4v": {"h264", "avc1", "avc3"},
                 ".webm": {"vp80", "vp90", "av01"}}
PREVIEW_LONG_EDGE = 1280


def _load_viewer(run_dir, report_dir, video_override=None):
    manifest, schedule, pitch, teams = tactical_report._load_run(run_dir)
    source = manifest["source_video"]
    tracks = manifest["files"]["tracks.csv"]
    report = pipeline.load_json(report_dir / "coverage.json")
    if (report["schema_version"] != 1 or report["source_video_sha256"] != source["sha256"]
            or report["tracks_sha256"] != tracks["sha256"] or report["sampling"] != manifest["sampling"]
            or report["pitch"] != {"length_m": pitch[0], "width_m": pitch[1]}
            or report["teams"].keys() != set(teams) or report.get("shots") != manifest.get("shots")):
        raise ValueError("The tactical report belongs to a different analyzer run")
    plot_path = report_dir / "tactical_report.png"
    if not plot_path.is_file():
        raise ValueError(f"Cannot find the saved tactical plot: {plot_path}")
    video_path = Path(video_override or source["path"])
    digest, stamp = pipeline._fingerprint(video_path, "source video")
    if digest != source["sha256"]:
        raise ValueError("The playback video does not match the analyzer run's source SHA-256")

    sampling = manifest["sampling"]
    fps = sampling["source_fps"]
    frame_info = {frame: pipeline._frame_info(frame, fps) for frame in schedule}
    quality = {int(frame): evidence["status"] for frame, evidence in manifest["mapping_quality"].items()}
    timeline = {
        frame: dict(info, mapping_quality=quality.get(frame, "unprocessed"),
                    mapping_usable=quality.get(frame) in tactical_report.TRUSTED, tracks=[])
        for frame, info in frame_info.items()
    }
    shots = manifest.get("shots", ())
    for frame, shot in shot_timeline.by_frame(shots, schedule).items():
        timeline[frame].update(shot_timeline.csv_fields(shot))
        if shot["kind"] != shot_timeline.WIDE:
            timeline[frame].update(mapping_quality="excluded", mapping_usable=False)
    all_tracks = {}
    for frame, player, row in tactical_report._read_track_rows(run_dir / "tracks.csv", tracks, frame_info, quality):
        if timeline[frame].get("shot_kind", shot_timeline.WIDE) != shot_timeline.WIDE:
            continue
        team, role = row["team"], row["role"]
        if role in {"other", "referee"} or (team not in teams and team != pipeline.UNKNOWN_KIT_LABEL):
            continue
        point = tactical_report._mapped_position(row, pitch)
        identity = dict(id=str(player), team=team, role=role)
        timeline[frame]["tracks"].append(dict(identity, pitch=point.tolist() if point is not None else None))
        all_tracks[player] = identity

    data = {
        "title": video_path.stem,
        "start_s": schedule.start / fps,
        "end_s": (sampling["start"] + sampling["n_frames"]) / fps,
        "last_video_frame_s": (sampling["start"] + sampling["n_frames"] - 1) / fps,
        "source_fps": fps,
        "stride": sampling["stride"],
        "timeline": list(timeline.values()),
        "teams": teams,
        "pitch": report["pitch"],
        "tracks": [all_tracks[key] for key in sorted(all_tracks)],
        "coverage": {
            "mapping": report["mapping"],
            "expected_outfield_per_team": report["expected_outfield_per_team"],
            "outfield_fractions": {team: report["teams"][team]["outfield_slot_coverage"] for team in teams},
        },
    }
    if shots:
        data["shots"] = shots
    return data, (video_path, digest, stamp), plot_path


def _playback_file(source, source_hash, source_stamp, data, cache_dir, log):
    """Use a native browser stream or cache a frame-preserving VP8 clip."""
    fps = data["source_fps"]
    start = data["timeline"][0]["source_frame"]
    stop = round(data["end_s"] * fps)
    source_frames = range(start, stop)
    with pipeline._open_video(source) as (capture, actual_fps, total):
        if not math.isclose(actual_fps, fps) or stop > total:
            raise ValueError("Source video FPS or frame count disagrees with the saved timeline")
        codec = int(capture.get(cv2.CAP_PROP_FOURCC)) & 0xffffffff
        fourcc = codec.to_bytes(4, "little").decode("ascii", errors="replace")
        if fourcc.lower().strip() in NATIVE_CODECS.get(source.suffix.lower(), ()):
            return source, source_stamp, 0.0

        identity = {"source": source_hash, "start": start, "stop": stop, "fps": fps,
                    "codec": "vp8", "long_edge": PREVIEW_LONG_EDGE, "version": 1}
        folder = Path(cache_dir) / pipeline._identity_key(identity)
        movie, signature = folder / "clip.webm", folder / "preview.json"
        with pipeline._chunk_write_lock(folder):
            if movie.is_file() and signature.is_file():
                try:
                    digest, stamp = pipeline._fingerprint(movie, "playback cache")
                    if pipeline.load_json(signature) == {"sha256": digest}:
                        return movie, stamp, start / fps
                except (OSError, ValueError):
                    pass

            if log is not None:
                log(f"Preparing local playback video for source frames {start}–{stop - 1}.")
            decoded = pipeline._decode_schedule(capture, source_frames)
            first, image = next(decoded)
            if image is None:
                raise ValueError(f"Cannot decode playback video at source frame {first}")
            height, width = image.shape[:2]
            scale = min(1, PREVIEW_LONG_EDGE / max(width, height))
            size = tuple(max(2, round(dimension * scale / 2) * 2) for dimension in (width, height))
            with pipeline._minimap_writer(movie, "VP80", fps, size, len(source_frames)) as writer:
                writer.write(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
                for frame, image in decoded:
                    if image is None:
                        raise ValueError(f"Cannot decode playback video at source frame {frame}")
                    writer.write(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
                if pipeline._file_stamp(source.stat()) != source_stamp:
                    raise ValueError("Source video changed while preparing playback")
            digest, stamp = pipeline._fingerprint(movie, "playback cache")
            pipeline.save_json({"sha256": digest}, str(signature))
    return movie, stamp, start / fps


def _byte_range(value, size):
    if value is None:
        return 0, size - 1
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", value, flags=re.ASCII)
    if match is None or not any(match.groups()):
        raise ValueError("Expected a single byte range")
    left, right = match.groups()
    if not left:
        start, stop = max(0, size - int(right)), size - 1
    else:
        start, stop = int(left), min(size - 1, int(right)) if right else size - 1
    if not 0 <= start <= stop:
        raise ValueError("Requested bytes are outside the source file")
    return start, stop


class ViewerHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, files, payload, video_stamp, **kwargs):
        self.files, self.payload, self.video_stamp = files, payload, video_stamp
        super().__init__(*args, **kwargs)

    def do_HEAD(self):
        self._serve(send_body=False)

    def do_GET(self):
        self._serve(send_body=True)

    def _headers(self, code, mime, length):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")

    def _serve(self, send_body):
        port = self.server.server_port
        if self.headers.get("Host") not in {f"localhost:{port}", f"127.0.0.1:{port}"}:
            self.send_error(403, "The viewer only accepts requests addressed to localhost")
            return
        route = urlsplit(self.path).path
        if route == "/match.json":
            self._headers(200, "application/json", len(self.payload))
            self.end_headers()
            if send_body:
                self.wfile.write(self.payload)
            return
        if route not in self.files:
            self.send_error(404)
            return
        path, mime = self.files[route]
        try:
            handle = path.open("rb")
        except OSError:
            self.send_error(404, "Saved file is unavailable")
            return
        with handle:
            stat = os.fstat(handle.fileno())
            if route == "/video":
                try:
                    unchanged = pipeline._file_stamp(path.stat()) == self.video_stamp
                except OSError:
                    unchanged = False
                if not unchanged or stat.st_size != self.video_stamp[2]:
                    self.send_error(409, "Playback video changed. Restart the viewer with the intended clip.")
                    return
            request_range = self.headers.get("Range") if route == "/video" else None
            try:
                start, stop = _byte_range(request_range, stat.st_size)
            except ValueError:
                self._headers(416, "text/plain", 0)
                self.send_header("Content-Range", f"bytes */{stat.st_size}")
                self.end_headers()
                return
            remaining = stop - start + 1
            self._headers(206 if request_range else 200, mime, remaining)
            if route == "/video":
                self.send_header("Accept-Ranges", "bytes")
            if request_range:
                self.send_header("Content-Range", f"bytes {start}-{stop}/{stat.st_size}")
            self.end_headers()
            if send_body:
                handle.seek(start)
                while remaining:
                    block = handle.read(min(remaining, 256 * 1024))
                    if not block:
                        break
                    try:
                        self.wfile.write(block)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        return  # The browser cancels stale range requests when seeking.
                    remaining -= len(block)

    def log_message(self, format, *args):
        pass


def create_server(run_dir, report_dir, *, port=8000, video=None, cache_dir=None, log=None):
    """Load and verify saved inputs before binding a loopback HTTP server."""
    data, source, plot = _load_viewer(Path(run_dir), Path(report_dir), video)
    playback, stamp, data["video_origin_s"] = _playback_file(
        *source, data, cache_dir or Path(tempfile.gettempdir()) / "football-viewer", log,
    )
    files = {
        "/": (ASSETS / "index.html", "text/html; charset=utf-8"),
        "/viewer.css": (ASSETS / "viewer.css", "text/css; charset=utf-8"),
        "/app.mjs": (ASSETS / "app.mjs", "text/javascript; charset=utf-8"),
        "/timeline.mjs": (ASSETS / "timeline.mjs", "text/javascript; charset=utf-8"),
        "/tactical-report.png": (plot, "image/png"),
        "/video": (playback, VIDEO_TYPES[playback.suffix.lower()]),
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    handler = partial(ViewerHandler, files=files, payload=payload, video_stamp=stamp)
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Saved analyzer run containing run.json and tracks.csv")
    parser.add_argument("report_dir", help="Task 18 output containing coverage.json and tactical_report.png")
    parser.add_argument("--video", help="Path to an identical copy of the run's original source video")
    parser.add_argument("--port", type=int, default=8000, help="Local port (default 8000, or 0 for an available port)")
    parser.add_argument("--open", action="store_true", help="Open the viewer in the default browser")
    args = parser.parse_args(argv)
    try:
        if not 0 <= args.port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        with create_server(args.run_dir, args.report_dir, port=args.port, video=args.video,
                           log=lambda message: print(message, flush=True)) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(f"Viewer ready at {url}", flush=True)
            if args.open:
                webbrowser.open(url)
            server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except (ValueError, OSError, KeyError, TypeError, csv.Error, cv2.error) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())

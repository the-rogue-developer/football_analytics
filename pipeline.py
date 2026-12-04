"""
pipeline.py - football tracking pipeline that survives Colab disconnects.

Everything slow (detection, tracking, camera motion) runs in chunks and is saved to
disk after each chunk. If Colab disconnects, run the processing step again and it
continues from the last saved chunk.

Typical use (shared by the CLI and notebook):
    import pipeline as pl
    files = pl.analyze_clip("match.json", "runs/match")
"""
import csv
import glob
import hashlib
import io
import json
import math
import os
import pickle
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from bisect import bisect_right
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from itertools import chain
from numbers import Integral, Real
from pathlib import Path

import cv2
import numpy as np

import ball_tracking
import pitch_reanchor
import shot_timeline

__version__ = "1.0"

CHECKPOINT_SCHEMA_VERSION = 1
DETECTION_CACHE_SCHEMA_VERSION = 1
TRACK_EXPORT_SCHEMA_VERSION = 4
SHOT_EXPORT_SCHEMA_VERSION = 5
TRACK_EXPORT_BASE_COLUMNS = (
    "source_frame", "timestamp_s", "track_id", "team", "image_x_px", "image_y_px",
    "pitch_x_m", "pitch_y_m", "mapping_status",
)
TRACK_EXPORT_COLUMNS = (*TRACK_EXPORT_BASE_COLUMNS, "mapping_quality", "camera_reference_frame",
                        "camera_inlier_count", "camera_inlier_coverage", "camera_residual_px", "role",
                        "raw_track_id")
UNKNOWN_KIT_LABEL = "unknown"
KIT_ROLES = {"player", "goalkeeper", "referee", "other", UNKNOWN_KIT_LABEL}
KIT_AMBIGUITY_DISTANCE_RATIO = 1.15
CAMERA_MAPPING_POLICY = {
    "version": 1, "min_inliers": 12, "min_inlier_ratio": 0.5, "min_coverage": 0.02,
    "max_round_trip_px": 1.5, "max_patch_error": 22.0, "ransac_px": 3.0,
    "max_residual_px": 2.0, "min_area_ratio": 0.5, "max_area_ratio": 2.0,
    "max_corner_shift_diagonals": 0.35,
}
USABLE_MAPPING_QUALITY = {"calibrated", "accepted", "legacy_unverified"}
STITCH_POLICY = {
    "version": 1, "require_unclipped_boxes": True,
    "max_gap_s": 0.8, "motion_window_s": 0.28, "min_samples": 4,
    "min_motion_span_s": 0.12, "max_fit_error_m": 0.6, "max_speed_mps": 11.5,
    "displacement_slack_m": 0.5, "prediction_slack_m": 0.6, "prediction_growth_mps": 1.6,
    "min_appearance_samples": 2, "max_appearance_lab": 22.0,
    "no_appearance_gap_s": 0.4, "no_appearance_error_m": 0.75,
}
PERSON_CLASS_ID = 0
MAX_INTERPOLATION_GAP_S = 1.0
_TIME_EPSILON_S = 1e-9
DEFAULT_WEIGHTS = "yolo11x.pt"
SESSION_STEP = 100000        # id offset per Colab session (tracker ids restart after a disconnect)


# --------------------------------------------------------------------------
# small file helpers (writes are atomic, so a disconnect mid-write can't corrupt a file)
# --------------------------------------------------------------------------
def _atomic_write(path, writer):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        writer(f)
    os.replace(tmp, path)


def save_json(obj, path):
    _atomic_write(path, lambda f: f.write(json.dumps(obj, indent=2).encode()))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_pickle(obj, path):
    _atomic_write(path, lambda f: pickle.dump(obj, f))


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------
@contextmanager
def _open_video(path):
    cap = cv2.VideoCapture(os.fspath(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid video FPS ({fps}): {path}")
        if not total.is_integer() or total <= 0:
            raise ValueError(f"Invalid video frame count ({total}): {path}")
        yield cap, fps, int(total)
    finally:
        cap.release()


def _source_frame_schedule(cfg):
    start = _config_integer(cfg["start"], "start", 0)
    stop = start + _config_integer(cfg["n_frames"], "n_frames", 1)
    stride = _config_integer(cfg["stride"], "stride", 1)
    total = cfg["total_frames"]
    if stop > total:
        raise ValueError(f"Clip range [{start}, {stop}) exceeds the video's {total} frames")
    return range(start, stop, stride)


def make_config(drive_clip, local_clip="/content/clip.mp4", start=0, n_frames=1800, stride=1,
                chunk=300, conf=0.2, imgsz=1280, tracker="bytetrack.yaml", weights=DEFAULT_WEIGHTS):
    """Select stride-spaced frames in the source range [start, start + n_frames)."""
    with _open_video(drive_clip) as (_, fps, total):
        cfg = dict(drive_clip=drive_clip, clip=local_clip, start=start, n_frames=n_frames,
                   stride=stride, chunk=int(chunk), conf=conf, imgsz=int(imgsz),
                   tracker=tracker, weights=weights, fps=fps, total_frames=total)
    schedule = _source_frame_schedule(cfg)
    cfg.update(start=schedule.start, n_frames=schedule.stop - schedule.start,
               stride=schedule.step)
    return cfg


def _config_object(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _config_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def _config_number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _config_integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _pitch_dimensions(pitch):
    pitch = _config_object(pitch, "pitch")
    length = _config_number(pitch.get("length_m"), "pitch.length_m")
    width = _config_number(pitch.get("width_m"), "pitch.width_m")
    if length <= 0 or width <= 0:
        raise ValueError("Pitch dimensions must be positive")
    return length, width


def _calibration_anchor(value, name, pitch_dimensions):
    anchor = _config_object(value, name)
    source_frame = _config_integer(anchor.get("source_frame"), f"{name}.source_frame", 0)
    image_points = _landmark_array(anchor.get("image_points"), f"{name}.image_points")
    pitch_points = _landmark_array(anchor.get("pitch_points"), f"{name}.pitch_points")
    if np.any(pitch_points < 0) or np.any(pitch_points > pitch_dimensions):
        raise ValueError(f"{name}.pitch_points must be within the configured pitch dimensions")
    try:
        homography = calibrate(image_points, pitch_points)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc
    return {"source_frame": source_frame, "image_points": image_points.tolist(),
            "pitch_points": pitch_points.tolist()}, homography.tolist()


def _track_overrides(value, teams):
    overrides = {}
    for key, item in _config_object(value, "track_overrides").items():
        if not isinstance(key, str) or not key.isascii() or not key.isdecimal() or str(int(key)) != key:
            raise ValueError(f"track_overrides key {key!r} must be a nonnegative raw track ID")
        label = _config_object(item, f"track_overrides[{key}]")
        if not label or label.keys() - {"team", "role"}:
            raise ValueError(f"track_overrides[{key}] requires a team, role, or both")
        if "team" in label and _config_text(label["team"], "override team") not in set(teams) | {
            "other", UNKNOWN_KIT_LABEL
        }:
            raise ValueError(f"Unknown override team for track {key}: {label['team']!r}")
        if "role" in label and _config_text(label["role"], "override role") not in KIT_ROLES:
            raise ValueError(f"Unknown override role for track {key}: {label['role']!r}")
        overrides[int(key)] = {field: text.strip() for field, text in label.items()}
    return overrides


def _clip_anchors(spec, name, schedule, fps, pitch):
    calibration, homography = _calibration_anchor(spec.get("calibration"), f"{name}calibration", pitch)
    if calibration["source_frame"] != schedule[0]:
        raise ValueError(f"{name}calibration.source_frame must match the first scheduled source frame "
                         f"({schedule[0]}), got {calibration['source_frame']}")
    first = dict(calibration, timestamp_s=schedule[0] / fps, homography=homography)
    keyframes = spec.get("calibration_keyframes", [])
    if not isinstance(keyframes, list):
        raise ValueError(f"{name}calibration_keyframes must be an array")
    anchors = {}
    for index, value in enumerate(keyframes):
        label = f"{name}calibration_keyframes[{index}]"
        anchor, transform = _calibration_anchor(value, label, pitch)
        frame = anchor["source_frame"]
        if frame not in schedule:
            raise ValueError(f"{label}.source_frame {frame} must be a sampled source frame in its shot")
        if frame == schedule[0] or frame in anchors:
            raise ValueError(f"{label}.source_frame {frame} duplicates a calibration anchor")
        anchors[frame] = dict(anchor, timestamp_s=frame / fps, homography=transform)
    return first, [anchors[frame] for frame in sorted(anchors)]


def _clip_shots(value, schedule, fps, pitch, teams):
    if not isinstance(value, list) or not value:
        raise ValueError("shots must be a nonempty array starting at the clip start")
    specs = [_config_object(item, f"shots[{index}]") for index, item in enumerate(value)]
    starts = [_config_integer(item.get("source_frame"), f"shots[{index}].source_frame", 0)
              for index, item in enumerate(specs)]
    if starts[0] != schedule.start or starts != sorted(set(starts)) or starts[-1] >= schedule.stop:
        raise ValueError("Shot boundaries must start at the clip start and increase within the original frame range")
    shots = []
    for index, (item, start, stop) in enumerate(zip(specs, starts, [*starts[1:], schedule.stop], strict=True)):
        name = f"shots[{index}]"
        kind = _config_text(item.get("kind"), f"{name}.kind")
        if kind not in shot_timeline.KINDS:
            raise ValueError(f"{name}.kind must be wide, close_up, or replay")
        shot = dict(start_source_frame=start, end_source_frame_exclusive=stop, kind=kind)
        anchors = {"calibration", "calibration_keyframes", "track_overrides"}
        allowed = {"source_frame", "kind"} | (anchors if kind == shot_timeline.WIDE else set())
        if item.keys() - allowed:
            raise ValueError(f"{name} has unsupported fields for a {kind} shot")
        if kind == shot_timeline.WIDE:
            first_offset = (start - schedule.start + schedule.step - 1) // schedule.step
            end_offset = (stop - schedule.start + schedule.step - 1) // schedule.step
            sampled = schedule[first_offset:end_offset]
            if not sampled:
                raise ValueError(f"{name} needs a sampled source frame for calibration")
            anchor, keyframes = _clip_anchors(item, f"{name}.", sampled, fps, pitch)
            shot.update(calibration=anchor, calibration_keyframes=keyframes,
                        track_overrides=_track_overrides(item.get("track_overrides", {}), teams))
        shots.append(shot)
    return shots


def load_clip_config(path):
    """Read and validate a per-clip JSON file before loading any detector."""
    spec = _config_object(load_json(path), "Clip config")
    directory = Path(path).resolve().parent
    video = directory / _config_text(spec.get("video_path"), "video_path")
    cache = directory / _config_text(spec.get("local_clip", str(video)), "local_clip")

    length, width = _pitch_dimensions(spec.get("pitch"))

    teams = spec.get("teams")
    if not isinstance(teams, list) or len(teams) != 2:
        raise ValueError("teams must contain two team names")
    teams = [_config_text(name, "Team name") for name in teams]
    if teams[0] == teams[1] or {"other", UNKNOWN_KIT_LABEL}.intersection(teams):
        raise ValueError("Team names must be distinct. 'other' and 'unknown' are reserved.")
    team_map = _config_object(spec.get("team_map"), "team_map")
    if not team_map:
        raise ValueError("team_map must assign at least one cluster")
    team_map = check_team_map(team_map, len(team_map), teams)

    detector = _config_object(spec.get("detector"), "detector")
    weights = _config_text(detector.get("weights"), "detector.weights")
    weights_path = directory / weights
    if os.path.dirname(weights) or weights_path.is_file():
        if not weights_path.is_file():
            raise ValueError(f"Cannot find detector weights: {weights_path}")
        weights = str(weights_path)
    conf = _config_number(detector.get("conf"), "detector.conf")
    if not 0 < conf <= 1:
        raise ValueError("detector.conf must be greater than 0 and at most 1")
    imgsz = _config_integer(detector.get("imgsz"), "detector.imgsz", 1)

    tracker = _config_text(spec.get("tracker"), "tracker")
    tracker_path = directory / tracker
    if tracker_path.is_file():
        tracker = str(tracker_path)
    elif tracker not in {"bytetrack.yaml", "botsort.yaml"}:
        raise ValueError(f"Cannot find tracker YAML: {tracker_path}")

    cfg = make_config(
        str(video), local_clip=str(cache),
        start=spec.get("start"), n_frames=spec.get("n_frames"), stride=spec.get("stride"),
        chunk=_config_integer(spec.get("chunk", 300), "chunk", 1),
        conf=conf, imgsz=imgsz, tracker=tracker, weights=weights,
    )
    schedule = _source_frame_schedule(cfg)
    shots = []
    if "shots" in spec:
        if spec.keys() & {"calibration", "calibration_keyframes", "track_overrides"}:
            raise ValueError("Place calibration, calibration_keyframes and track_overrides inside each wide shot")
        shots = _clip_shots(spec["shots"], schedule, cfg["fps"], (length, width), teams)
        calibration, H0, anchors = None, np.eye(3).tolist(), {}
    else:
        first, keyframes = _clip_anchors(spec, "", schedule, cfg["fps"], (length, width))
        H0 = first.pop("homography")
        first.pop("timestamp_s")
        calibration = first
        anchors = {anchor["source_frame"]: anchor for anchor in keyframes}

    automatic = spec.get("automatic_reanchor")
    if automatic is not None:
        automatic = _config_object(automatic, "automatic_reanchor")
        if automatic.keys() - {"interval_samples"}:
            raise ValueError("automatic_reanchor only supports interval_samples")
        automatic = {"interval_samples": _config_integer(
            automatic.get("interval_samples", 25), "automatic_reanchor.interval_samples", 1
        )}
        if anchors or any(shot.get("calibration_keyframes") for shot in shots):
            raise ValueError("Choose either automatic_reanchor or calibration_keyframes for a clip")

    ball = spec.get("ball_tracking", False)
    if ball is True:
        ball = {}
    elif ball is False:
        ball = None
    else:
        ball = _config_object(ball, "ball_tracking")
    if ball is not None:
        if ball.keys() - {"device", "height_annotations", "crop_retry"}:
            raise ValueError("ball_tracking supports device, height_annotations and crop_retry")
        ball = dict(ball)
        if not isinstance(ball.get("crop_retry", False), bool):
            raise ValueError("ball_tracking.crop_retry must be true or false")
        if "device" in ball:
            ball["device"] = _config_text(ball["device"], "ball_tracking.device")
        if "height_annotations" in ball:
            ball["height_annotations"] = directory / _config_text(
                ball["height_annotations"], "ball_tracking.height_annotations",
            )

    cfg.update(
        pitch={"length_m": length, "width_m": width},
        calibration=calibration,
        calibration_keyframes=dict(sorted(anchors.items())),
        automatic_reanchor=automatic,
        ball_tracking=ball,
        H0=H0,
        teams=teams,
        team_map=team_map,
        track_overrides=_track_overrides(spec.get("track_overrides", {}), teams),
    )
    if shots:
        cfg["shots"] = shots
    return cfg


def _file_stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _fingerprint(path, label):
    """Hash an input without loading it into memory or accepting a moving target."""
    try:
        stamp = _file_stamp(os.stat(path))
        with open(path, "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if _file_stamp(os.stat(path)) != stamp:
            raise ValueError(f"{label} changed while it was being read: {path}")
    except OSError as exc:
        raise ValueError(f"Cannot read {label}: {path}") from exc
    return digest, stamp


def _verified_local_clip(cfg, source_hash):
    source = Path(cfg["drive_clip"]).resolve()
    cache = Path(cfg["clip"]).resolve()
    if source == cache:
        return cache, None

    if cache.exists():
        cached_hash, stamp = _fingerprint(cache, "local video cache")
        if cached_hash != source_hash:
            raise ValueError(
                f"Stale local video cache {cache} does not match source video {source}. "
                "Choose a fresh local_clip path or replace the cache with a copy of the source."
            )
        return cache, stamp

    with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        shutil.copyfile(source, temporary)
        copied_hash, _ = _fingerprint(temporary, "copied video")
        if copied_hash != source_hash:
            raise ValueError(f"Source video changed while copying it: {source}")
        os.replace(temporary, cache)
    finally:
        temporary.unlink(missing_ok=True)
    return cache, _file_stamp(cache.stat())


def ensure_local_clip(cfg):
    """Return the source or a local copy verified against the source's bytes."""
    source = Path(cfg["drive_clip"]).resolve()
    if source == Path(cfg["clip"]).resolve():
        return str(source)
    source_hash, _ = _fingerprint(source, "source video")
    path, _ = _verified_local_clip(cfg, source_hash)
    return str(path)


@contextmanager
def _open_scheduled_clip(cfg, path=None):
    if path is None:
        path = ensure_local_clip(cfg)
    with _open_video(path) as (cap, fps, total):
        if not math.isclose(fps, cfg["fps"]) or total != cfg["total_frames"]:
            raise ValueError(
                f"Video metadata changed at {path}: got {fps} FPS and {total} frames, "
                f"expected {cfg['fps']} FPS and {cfg['total_frames']} frames. "
                "Create a new clip configuration."
            )
        yield cap


def _read_frame_at(cap, index):
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
        return None
    ok, frame = cap.read()
    return frame if ok else None


def read_frame(cfg, index):
    """Read one frame by its index in the original video."""
    cap = cv2.VideoCapture(ensure_local_clip(cfg))
    try:
        return _read_frame_at(cap, index)
    finally:
        cap.release()


def _decode_schedule(cap, schedule):
    """Seek once, then read the selected frames while skipping intervening frames."""
    next_index = schedule[0]
    if next_index and not cap.set(cv2.CAP_PROP_POS_FRAMES, next_index):
        yield next_index, None
        return
    for source_frame in schedule:
        if not all(cap.grab() for _ in range(next_index, source_frame)):
            yield source_frame, None
            return
        ok, frame = cap.read()
        yield source_frame, frame if ok else None
        if not ok:
            return
        next_index = source_frame + 1


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def _weights_file(weights):
    path = Path(weights)
    if not path.is_file():
        from ultralytics.utils.downloads import attempt_download_asset

        path = Path(attempt_download_asset(weights))
    return path.resolve()


def _tracker_file(tracker):
    path = Path(tracker)
    if not path.is_file():
        from ultralytics.utils.checks import check_yaml

        path = Path(check_yaml(str(tracker)))
    return path.resolve()


def get_model(weights=DEFAULT_WEIGHTS):
    """Create a model whose tracker state is local to this invocation."""
    from ultralytics import YOLO

    return YOLO(weights)


# --------------------------------------------------------------------------
# vision building blocks (the same ones that worked in the prototype notebook)
# --------------------------------------------------------------------------
def pitch_mask(frame):
    """Largest green region of the frame = the pitch. Follows the camera automatically."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(green)
    if cnts:
        biggest = max(cnts, key=cv2.contourArea)
        cv2.drawContours(mask, [biggest], -1, 255, -1)
    return mask


def in_pitch_dynamic(mask, box):
    x1, y1, x2, y2 = box
    fx = int(min(max((x1 + x2) / 2, 0), mask.shape[1] - 1))
    fy = int(min(max(y2, 0), mask.shape[0] - 1))
    return mask[fy, fx] > 0


def torso_color(frame, box):
    """Median chest colour (LAB), ignoring green pixels. None if the box is too small."""
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(x1, 0), max(y1, 0)
    h, w = y2 - y1, x2 - x1
    if h < 4 or w < 3:
        return None
    crop = frame[y1 + int(0.2 * h): y1 + int(0.55 * h), x1 + int(0.2 * w): x2 - int(0.2 * w)]
    if not crop.size:
        return None
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    notgreen = ~((hsv[..., 0] > 35) & (hsv[..., 0] < 85) & (hsv[..., 1] > 40))
    pix = crop[notgreen]
    if len(pix) < 5:
        pix = crop.reshape(-1, 3)
    lab = cv2.cvtColor(pix.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab, axis=0)


def _camera_evidence(status, inlier_count=None, inlier_coverage=None, residual_px=None):
    return dict(status=status, inlier_count=inlier_count, inlier_coverage=inlier_coverage,
                residual_px=residual_px)


def _warp_points(matrix, points):
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        projected = np.column_stack((points, np.ones(len(points)))) @ matrix.T
        denominators = projected[:, 2]
        scale = np.abs(matrix[2]).max()
        xy = projected[:, :2] / denominators[:, None]
    valid = np.isfinite(xy).all(axis=1) & (np.abs(denominators) > 1e-12 * scale)
    return xy, valid, denominators


def _plausible_camera_warp(matrix, shape):
    height, width = shape
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=float)
    mapped, valid, denominators = _warp_points(matrix, corners)
    if not valid.all() or np.any(np.sign(denominators) != np.sign(denominators[0])):
        return False
    policy = CAMERA_MAPPING_POLICY
    if np.linalg.norm(mapped - corners, axis=1).max() > (
        policy["max_corner_shift_diagonals"] * math.hypot(width, height)
    ):
        return False
    area = cv2.contourArea(mapped.astype(np.float32), oriented=True) / (width * height)
    return policy["min_area_ratio"] <= area <= policy["max_area_ratio"]


def camera_step(prev_gray, gray, prev_mask, prev_boxes):
    """Return (current-to-reference homography or None, fit quality evidence)."""
    policy = CAMERA_MAPPING_POLICY
    minimum = policy["min_inliers"]
    if prev_gray.shape != gray.shape:
        return None, _camera_evidence("discontinuity")
    mask = prev_mask.copy()
    for x1, y1, x2, y2 in prev_boxes:
        cv2.rectangle(mask, (int(x1) - 8, int(y1) - 8), (int(x2) + 8, int(y2) + 8), 0, -1)
    p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=800, qualityLevel=0.01,
                                 minDistance=10, mask=mask)
    current_features = cv2.goodFeaturesToTrack(gray, maxCorners=minimum, qualityLevel=0.01,
                                               minDistance=10)
    if p0 is None or len(p0) < minimum or current_features is None or len(current_features) < minimum:
        return None, _camera_evidence("featureless")

    p1, forward, patch_error = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None)
    if p1 is None:
        return None, _camera_evidence("discontinuity")
    good = (forward.ravel().astype(bool) & np.isfinite(p1).all(axis=(1, 2))
            & (patch_error.ravel() <= policy["max_patch_error"]))
    if good.sum() < minimum:
        return None, _camera_evidence("discontinuity")
    p0, p1 = p0[good], p1[good]
    returned, backward, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None)
    if returned is None:
        return None, _camera_evidence("discontinuity")
    good = (backward.ravel().astype(bool)
            & (np.linalg.norm((returned - p0)[:, 0], axis=1) <= policy["max_round_trip_px"]))
    if good.sum() < minimum:
        return None, _camera_evidence("discontinuity")

    reference, current = p0[good, 0], p1[good, 0]
    try:
        matrix, inliers = cv2.findHomography(current, reference, cv2.RANSAC, policy["ransac_px"])
    except cv2.error:
        return None, _camera_evidence("invalid_transform")
    if inliers is None or not _has_pitch_transform(matrix):
        return None, _camera_evidence("invalid_transform")
    keep = inliers.ravel().astype(bool)
    count = int(keep.sum())
    if not count:
        return None, _camera_evidence("too_few_inliers", inlier_count=0, inlier_coverage=0.0)

    coverage = min(cv2.contourArea(cv2.convexHull(points[keep])) for points in (current, reference)) / gray.size
    fitted, valid, _ = _warp_points(matrix, current[keep])
    residual = float(np.sqrt(np.mean(np.sum((fitted - reference[keep]) ** 2, axis=1)))) if valid.all() else None
    status = "accepted"
    if residual is None or not _plausible_camera_warp(matrix, gray.shape):
        status = "invalid_transform"
    elif count < minimum or count / len(keep) < policy["min_inlier_ratio"]:
        status = "too_few_inliers"
    elif coverage < policy["min_coverage"]:
        status = "poor_spread"
    elif residual > policy["max_residual_px"]:
        status = "high_residual"
    return (matrix if status == "accepted" else None), _camera_evidence(status, count, coverage, residual)


class _PitchMapping:
    """Only the last calibrated or accepted frame can become a motion reference."""

    def __init__(self, homography, keyframes, cfg=None):
        self.homography = homography
        self.keyframes = keyframes
        self.automatic = cfg if cfg is not None and cfg.get("automatic_reanchor") is not None else None
        self.automatic_reference = _PitchMapping(homography, {}) if self.automatic is not None else None
        self.source_frame = None
        self.gray = self.mask = self.boxes = None

    def _trust(self, source_frame, gray, mask, boxes, homography):
        self.source_frame, self.gray, self.mask, self.boxes = source_frame, gray, mask, boxes
        self.homography = homography

    def _try_automatic_anchor(self, source_frame, frame, mask, homography, quality):
        cfg = self.automatic
        sample = (source_frame - cfg["start"]) // cfg["stride"]
        if not sample or sample % cfg["automatic_reanchor"]["interval_samples"]:
            return None, None
        if homography is None:
            candidate, attempt = None, {"status": "rejected", "reason": "no_trusted_camera_link"}
        else:
            candidate, attempt = pitch_reanchor.estimate_anchor(
                frame, mask, homography, *_pitch_dimensions(cfg["pitch"])
            )
            if candidate is not None and (not _has_pitch_transform(candidate) or not _plausible_camera_warp(
                np.linalg.solve(homography, candidate), frame.shape[:2]
            )):
                candidate, attempt = None, dict(attempt, status="rejected", reason="invalid_geometry")
        return candidate, dict(attempt, source_frame=source_frame, timestamp_s=source_frame / cfg["fps"],
                               seed_status=quality)

    def advance(self, source_frame, frame, mask, boxes):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return self._advance(source_frame, frame, gray, mask, boxes)

    def _advance(self, source_frame, frame, gray, mask, boxes):
        reference = self.source_frame
        anchor = self.keyframes.get(source_frame)
        if reference is None or anchor is not None:
            reference = None
            homography = self.homography if anchor is None else np.asarray(anchor["homography"], dtype=float)
            evidence = _camera_evidence("calibrated" if _has_pitch_transform(homography) else "invalid_transform")
            if evidence["status"] == "invalid_transform":
                homography = None
        else:
            transform, evidence = camera_step(self.gray, gray, self.mask, self.boxes)
            homography = None if transform is None else self.homography @ transform
            if transform is not None and not _has_pitch_transform(homography):
                evidence["status"] = "invalid_transform"
                homography = None
        if self.automatic_reference is not None:
            # Keep the registration seed video-only and leave ordinary camera mapping
            # in use when the template cannot establish an anchor.
            seed, seed_evidence = self.automatic_reference._advance(source_frame, frame, gray, mask, ())
            candidate, attempt = self._try_automatic_anchor(source_frame, frame, mask, seed,
                                                            seed_evidence["status"])
            if candidate is not None:
                homography, reference = candidate, None
                self.automatic_reference._trust(source_frame, gray, mask, (), candidate)
                evidence = _camera_evidence("calibrated", attempt["inlier_count"],
                                            attempt["inlier_coverage"], attempt["residual_px"])
            if attempt is not None:
                evidence["automatic_reanchor"] = attempt
        if homography is not None:
            self._trust(source_frame, gray, mask, boxes, homography)
        return homography, dict(evidence, reference_source_frame=reference)

    def checkpoint(self):
        saved = dict(reference_source_frame=self.source_frame,
                     reference_homography=self.homography.tolist(),
                     reference_boxes=np.asarray(self.boxes).tolist())
        if self.automatic_reference is not None:
            saved["automatic_reference"] = self.automatic_reference.checkpoint()
        return saved

    def restore(self, capture, state):
        """Restore trusted video references and return the index of any unreadable frame."""
        reference = state["reference_source_frame"]
        if reference is not None:
            frame = _read_frame_at(capture, reference)
            if frame is None:
                return reference
            self._trust(reference, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), pitch_mask(frame),
                        state["reference_boxes"], np.asarray(state["reference_homography"], dtype=float))
        if self.automatic_reference is not None:
            return self.automatic_reference.restore(capture, state["automatic_reference"])
        return None


def _landmark_array(points, name):
    message = f"{name} must be an array of finite [x, y] landmark coordinates"
    array = np.asarray(points, dtype=object)
    if array.ndim != 2 or array.shape[1] != 2 or any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
        for value in array.flat
    ):
        raise ValueError(message)
    try:
        array = array.astype(np.float64)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not np.isfinite(array).all():
        raise ValueError(message)
    return array


def _landmark_constraint_rank(image, pitch):
    """Measure whether the inlier pairs constrain the eight homography parameters."""
    x, y = image.T
    u, v = pitch.T
    one, zero = np.ones(len(image)), np.zeros(len(image))
    horizontal = np.column_stack((x, y, one, zero, zero, zero, -u * x, -u * y, -u))
    vertical = np.column_stack((zero, zero, zero, x, y, one, -v * x, -v * y, -v))
    return np.linalg.matrix_rank(np.vstack((horizontal, vertical)))


def calibrate(img_pts, pitch_pts):
    """Fit a homography from paired image pixels to pitch metres."""
    image = _landmark_array(img_pts, "image_points")
    pitch = _landmark_array(pitch_pts, "pitch_points")
    if len(image) < 4 or len(image) != len(pitch):
        raise ValueError("Need equal image_points and pitch_points arrays with at least four pairs.")

    message = "Calibration needs at least four usable landmark pairs that determine a homography"
    try:
        H, inliers = cv2.findHomography(image, pitch, cv2.RANSAC)
    except cv2.error as exc:
        raise ValueError(message) from exc
    if H is None or inliers is None or not np.isfinite(H).all():
        raise ValueError(message)
    keep = inliers.ravel().astype(bool)
    image_inliers, pitch_inliers = image[keep], pitch[keep]
    if (len(np.unique(image_inliers, axis=0)) < 4
            or len(np.unique(pitch_inliers, axis=0)) < 4
            or np.linalg.matrix_rank(H) < 3
            or _landmark_constraint_rank(image_inliers, pitch_inliers) < 8):
        raise ValueError(message)
    return H


# --------------------------------------------------------------------------
# team colours
# --------------------------------------------------------------------------
def collect_color_samples(cfg, n_frames=14, log=print, *, cache_dir=None):
    """Collect crops and LAB colours from evenly spaced frames."""
    schedule = _source_frame_schedule(cfg)
    if cfg.get("shots"):
        schedule = [frame for frame, shot in shot_timeline.by_frame(cfg["shots"], schedule).items()
                    if shot["kind"] == shot_timeline.WIDE]
    picks = [schedule[index] for index in np.linspace(0, len(schedule) - 1,
                                                      min(n_frames, len(schedule)), dtype=int)]
    cached_boxes = None
    if cache_dir is not None:
        selected = set(picks)
        cached_boxes = {record["source_frame"]: [item["xyxy"] for item in record["detections"]]
                        for record in iter_cached_detections(cache_dir) if record["source_frame"] in selected}
    colors, crops = [], []
    model = None
    with _open_scheduled_clip(cfg) as cap:
        for source_frame in picks:
            frame = _read_frame_at(cap, source_frame)
            if frame is None:
                raise ValueError(f"Video ended early while sampling source frame {source_frame}")
            if cached_boxes is None:
                if model is None:
                    model = get_model(cfg.get("weights", DEFAULT_WEIGHTS))
                res = model(frame, classes=[0], conf=cfg["conf"], imgsz=cfg["imgsz"], verbose=False)[0]
                boxes = res.boxes.xyxy.cpu().numpy()
            else:
                boxes = cached_boxes[source_frame]
            mask = pitch_mask(frame)
            for b in boxes:
                if not in_pitch_dynamic(mask, b):
                    continue
                c = torso_color(frame, b)
                if c is None:
                    continue
                x1, y1, x2, y2 = map(int, b)
                crop = frame[max(y1, 0):y2, max(x1, 0):x2]
                if crop.size == 0:
                    continue
                colors.append(c)
                crops.append(cv2.resize(crop, (50, 110)))
    log(f"Collected {len(colors)} player samples from {len(picks)} frames")
    return np.array(colors), crops


def contact_sheet(crops, labels, k, per_row=14):
    rows = []
    for c in range(k):
        sel = [cr for cr, l in zip(crops, labels) if l == c][:per_row]
        while len(sel) < per_row:
            sel.append(np.zeros((110, 50, 3), np.uint8))
        row = np.hstack(sel)
        cv2.putText(row, f"cluster {c}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        rows.append(row)
    return np.vstack(rows)


def check_team_map(team_map, k, teams=None):
    allowed = set(teams) | {"other", UNKNOWN_KIT_LABEL} if teams is not None else None
    bad = [c for c in range(k) if str(c) not in team_map and c not in team_map]
    if bad:
        raise ValueError(f"team_map is missing clusters {bad}")
    out = {}
    for c in range(k):
        entry = team_map.get(c, team_map.get(str(c)))
        name = f"team_map cluster {c}"
        if isinstance(entry, dict):
            if entry.keys() - {"team", "role"}:
                raise ValueError(f"{name} accepts only 'team' and 'role'")
            team = _config_text(entry.get("team", UNKNOWN_KIT_LABEL), f"{name}.team")
            role = _config_text(entry.get("role", UNKNOWN_KIT_LABEL), f"{name}.role")
            if role not in KIT_ROLES:
                raise ValueError(f"Unknown role {role!r} for cluster {c}. Use one of {sorted(KIT_ROLES)}.")
            out[str(c)] = {"team": team, "role": role}
        else:
            team = _config_text(entry, name)
            out[str(c)] = team
        if allowed is not None and team not in allowed:
            raise ValueError(f"Unknown team {team!r} for cluster {c}. Use one of {sorted(allowed)}.")
    return out


def _kit_labels(team_map, kmeans, colours):
    labels = [team_map[str(i)] for i in range(len(team_map))]
    if all(isinstance(label, str) for label in labels):
        return [(labels[int(i)], UNKNOWN_KIT_LABEL) for i in kmeans.predict(colours)]
    reviewed = [
        (label, UNKNOWN_KIT_LABEL) if isinstance(label, str) else (label["team"], label["role"])
        for label in labels
    ]
    distances = np.linalg.norm(colours[:, None, :] - np.asarray(kmeans.cluster_centers_, dtype=float), axis=2)
    plausible = distances <= distances.min(axis=1, keepdims=True) * KIT_AMBIGUITY_DISTANCE_RATIO + 1e-9
    assignments = []
    for mask in plausible:
        votes = [reviewed[i] for i in np.flatnonzero(mask)]
        teams, roles = map(set, zip(*votes))
        assignments.append((teams.pop() if len(teams) == 1 else UNKNOWN_KIT_LABEL,
                            roles.pop() if len(roles) == 1 else UNKNOWN_KIT_LABEL))
    return assignments


# --------------------------------------------------------------------------
# the long, resumable run
# --------------------------------------------------------------------------
def _checkpoints(run_dir):
    return sorted(glob.glob(os.path.join(run_dir, "checkpoints", "ckpt_*.pkl")))


class CheckpointMismatchError(ValueError):
    """A checkpoint cannot be reused safely with the current inputs."""


def _reject_checkpoint(run_dir, reason):
    raise CheckpointMismatchError(f"Cannot reuse checkpoints in {run_dir}: {reason}. "
                                  "Start a new run directory.")


def _saved_identity(checkpoint, run_dir):
    if checkpoint is None:
        return None
    version = checkpoint.get("schema_version")
    identity = checkpoint.get("run_identity")
    if version is None:
        _reject_checkpoint(run_dir, "the checkpoints lack a versioned run identity; "
                           "load_run() can still inspect their contents")
    if version != CHECKPOINT_SCHEMA_VERSION or not isinstance(identity, dict):
        _reject_checkpoint(run_dir, f"the checkpoint schema or identity is unsupported (version {version!r})")
    return identity


def _verify_identity(saved, current, run_dir):
    if saved is not None:
        changed = [name for name, value in current.items() if name not in saved or saved[name] != value]
        if changed:
            _reject_checkpoint(run_dir, "changed input(s): " + ", ".join(changed))


@contextmanager
def _chunk_write_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    # Closing the handle releases the lock, including after a runtime disconnect.
    with (directory / ".writer.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def _append_checkpoint(run_dir, files, first, checkpoint):
    with _chunk_write_lock(Path(run_dir) / "checkpoints"):
        if _checkpoints(run_dir) != files:
            _reject_checkpoint(run_dir, "the checkpoint set changed during processing")
        if files:
            saved = _saved_identity(load_pickle(files[-1]), run_dir)
            _verify_identity(saved, checkpoint["run_identity"], run_dir)
        path = os.path.join(run_dir, "checkpoints", f"ckpt_{first:06d}.pkl")
        save_pickle(checkpoint, path)
        files.append(path)


def _calibration_identity(cfg, H0):
    calibration = {"homography": H0.tolist(), "landmarks": cfg.get("calibration"),
                   "pitch": cfg.get("pitch")}
    keyframes = cfg.get("calibration_keyframes")
    if keyframes:
        calibration["keyframes"] = [keyframes[frame] for frame in sorted(keyframes)]
    if cfg.get("shots"):
        calibration["shots"] = [dict(shot, track_overrides={str(track): label for track, label in
                                                           shot.get("track_overrides", {}).items()})
                                for shot in cfg["shots"]]
    if cfg.get("automatic_reanchor") is not None:
        calibration["automatic_reanchor"] = {
            **cfg["automatic_reanchor"], "policy": pitch_reanchor.POLICY.copy(),
            "seed_flow": "independent video-only", "fallback_flow": "standard",
        }
    return calibration


def _calibration_anchors(identity):
    if identity is None:
        return []
    calibration = identity["calibration"]
    if calibration.get("shots"):
        return [dict(anchor, shot_id=shot["start_source_frame"]) for shot in calibration["shots"]
                if shot["kind"] == shot_timeline.WIDE
                for anchor in (shot["calibration"], *shot["calibration_keyframes"])]
    initial = calibration["landmarks"]
    if initial is None:
        return []
    return [
        dict(initial, timestamp_s=initial["source_frame"] / identity["frame range"]["fps"],
             homography=calibration["homography"]),
        *calibration.get("keyframes", ()),
    ]


def _run_identity(cfg, H0, kmeans, team_map, source_hash):
    if H0.shape != (3, 3) or not np.isfinite(H0).all():
        raise ValueError("Calibration homography must be a finite 3x3 matrix")
    centres = None
    if kmeans is not None:
        fitted = np.asarray(getattr(kmeans, "cluster_centers_", None))
        if (fitted.ndim != 2 or not len(fitted) or fitted.shape[1] != 3
                or fitted.dtype.kind not in "iuf" or not np.isfinite(fitted).all()):
            raise ValueError("The fitted K-means model must provide finite LAB cluster centres")
        centres = {"values": fitted.tolist(), "dtype": fitted.dtype.name}
    return {
        "source video": source_hash,
        "frame range": {"start": cfg["start"], "n_frames": cfg["n_frames"], "fps": cfg["fps"]},
        "stride": cfg["stride"],
        "calibration": _calibration_identity(cfg, H0),
        "camera mapping": dict(CAMERA_MAPPING_POLICY),
        "team cluster centres": centres,
        "team labels": {"teams": cfg.get("teams"), "clusters": team_map},
        "kit classification": {"version": 1, "ambiguity distance ratio": KIT_AMBIGUITY_DISTANCE_RATIO},
        "track appearance": "torso LAB and box visibility v1",
        "detector settings": {"confidence": cfg["conf"], "image size": cfg["imgsz"]},
        "camera mapping": CAMERA_MAPPING_POLICY.copy(),
    }


def _changed_input_files(files):
    for name, (path, stamp) in files.items():
        try:
            unchanged = _file_stamp(path.stat()) == stamp
        except OSError:
            unchanged = False
        if not unchanged:
            yield name


def _verify_input_files(files, run_dir):
    changed = next(_changed_input_files(files), None)
    if changed is not None:
        _reject_checkpoint(run_dir, f"{changed} changed during processing")


def progress(cfg, run_dir):
    n_proc = len(_source_frame_schedule(cfg))
    files = _checkpoints(run_dir)
    done = load_pickle(files[-1])["state"]["f_next"] if files else 0
    return done, n_proc


def _frame_info(source_frame, fps):
    return dict(source_frame=source_frame, timestamp_s=source_frame / fps)


def _classify_track_rows(frame, mask, boxes, ids, homography, kmeans, team_map):
    if ids is None:
        return []
    mapped = _has_pitch_transform(homography)
    keep, coloured, colours = [], [], []
    for box, track_id in zip(boxes, ids):
        if not mapped or in_pitch_dynamic(mask, box):
            colour = torso_color(frame, box)
            if colour is not None and np.isfinite(colour).all():
                coloured.append(len(keep))
                colours.append(colour)
            keep.append((int(track_id), box))
    if not keep:
        return []

    assignments = [(UNKNOWN_KIT_LABEL, UNKNOWN_KIT_LABEL)] * len(keep)
    appearance = [None] * len(keep)
    for index, colour in zip(coloured, colours, strict=True):
        appearance[index] = colour.tolist()
    if kmeans is not None and colours:
        for index, labels in zip(coloured, _kit_labels(team_map, kmeans, np.asarray(colours)), strict=True):
            assignments[index] = labels
    points = [(None, None)] * len(keep)
    if mapped:
        feet = np.array([[(box[0] + box[2]) / 2, box[3]] for _, box in keep], dtype=float)
        projected, valid, _ = _warp_points(homography, feet)
        for index in np.flatnonzero(valid):
            points[index] = projected[index].tolist()
    height, width = frame.shape[:2]
    return [(track_id, *map(float, box), team, *point, role, colour,
             bool(0 < box[0] < box[2] < width - 1 and 0 < box[1] < box[3] < height - 1))
            for (track_id, box), (team, role), point, colour in zip(keep, assignments, points, appearance, strict=True)]


def run(cfg, run_dir, H0=None, kmeans=None, team_map=None, log=print):
    """Resume by sampled-frame offset and return 'complete' or 'incomplete'.

    A loaded clip config provides H0 and team_map when they are omitted.
    """
    if cfg.get("shots"):
        raise ValueError("Explicit shots require the shared analyzer (analyze.py or analyze_clip)")
    schedule = _source_frame_schedule(cfg)
    n_proc = len(schedule)
    chunk = cfg["chunk"]
    if H0 is None:
        H0 = cfg["H0"]
    if team_map is None:
        team_map = cfg["team_map"]
        if getattr(kmeans, "n_clusters", None) != len(team_map):
            raise ValueError("Fit a K-means model with one cluster per team_map entry before running")
    else:
        team_map = check_team_map(team_map, len(team_map), cfg.get("teams"))

    team_map = dict(team_map)
    H0 = np.array(H0, dtype=np.float64)
    files = _checkpoints(run_dir)
    checkpoint = load_pickle(files[-1]) if files else None
    saved = _saved_identity(checkpoint, run_dir)
    source = Path(cfg["drive_clip"]).resolve()
    source_hash, source_stamp = _fingerprint(source, "source video")
    identity = deepcopy(_run_identity(cfg, H0, kmeans, team_map, source_hash))
    _verify_identity(saved, identity, run_dir)

    path, cache_stamp = _verified_local_clip(cfg, source_hash)
    input_files = {"source video": (source, source_stamp)}
    if cache_stamp is not None:
        input_files["local video cache"] = path, cache_stamp

    state = checkpoint["state"] if checkpoint else None
    f = state["f_next"] if state else 0
    session = (state["session"] + 1) if state else 0

    with _open_scheduled_clip(cfg, path) as cap:
        tracker_path = _tracker_file(cfg["tracker"])
        tracker_hash, tracker_stamp = _fingerprint(tracker_path, "tracker YAML")
        _verify_identity(saved, {"tracker YAML": tracker_hash}, run_dir)
        weights_path = _weights_file(cfg.get("weights", DEFAULT_WEIGHTS))
        weights_hash, weights_stamp = _fingerprint(weights_path, "detector weights")
        identity.update({"detector weights": weights_hash, "tracker YAML": tracker_hash})
        _verify_identity(saved, identity, run_dir)
        input_files.update({"detector weights": (weights_path, weights_stamp),
                            "tracker YAML": (tracker_path, tracker_stamp)})
        _verify_input_files(input_files, run_dir)
        if f >= n_proc:
            log(f"Already finished ({f}/{n_proc} sampled frames).")
            return "complete"
        log(f"Starting at source frame {schedule[f]} ({f}/{n_proc} sampled frames saved, "
            f"session {session})")

        mapping = _PitchMapping(H0, cfg.get("calibration_keyframes", {}), cfg)
        unreadable = mapping.restore(cap, state) if state else None
        if unreadable is not None:
            log(f"Incomplete: could not decode checkpoint source frame {unreadable} "
                f"({f}/{n_proc} sampled frames saved).")
            return "incomplete"
        decoded = _decode_schedule(cap, schedule[f:])

        buf_rows, buf_H, buf_info, buf_quality, buf_visibility = {}, {}, {}, {}, {}
        settings = identity["detector settings"]
        fps = identity["frame range"]["fps"]
        t0, f_at_t0 = time.time(), f

        def flush():
            if not buf_rows:
                return
            _verify_input_files(input_files, run_dir)
            _verify_identity(identity, _run_identity(cfg, H0, kmeans, team_map, source_hash), run_dir)
            state_out = dict(f_next=f, session=session, **mapping.checkpoint())
            _append_checkpoint(
                run_dir, files, min(buf_rows),
                dict(schema_version=CHECKPOINT_SCHEMA_VERSION, run_identity=identity,
                     frames=buf_rows, Hs=buf_H, frame_info=buf_info, mapping_quality=buf_quality,
                     raw_visibility=buf_visibility,
                     state=state_out),
            )
            rate = (f - f_at_t0) / max(time.time() - t0, 1e-6)
            left = (n_proc - f) / max(rate, 1e-6) / 60
            log(f"Saved {f}/{n_proc} sampled frames at {rate:.1f} frames/s "
                f"(about {left:.0f} min left)")
            buf_rows.clear()
            buf_H.clear()
            buf_info.clear()
            buf_quality.clear()
            buf_visibility.clear()

        model = None
        for source_frame, frame in decoded:
            if frame is None:
                break
            if model is None:
                model = get_model(str(weights_path))
            mask = pitch_mask(frame)

            res = model.track(frame, persist=True, tracker=str(tracker_path), classes=[0],
                              conf=settings["confidence"], imgsz=settings["image size"], verbose=False)[0]
            boxes_all = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4))
            ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else None

            homography, evidence = mapping.advance(source_frame, frame, mask, boxes_all)
            rows = _classify_track_rows(frame, mask, boxes_all, ids, homography, kmeans, team_map)
            buf_rows[f] = [(track_id + session * SESSION_STEP, *data) for track_id, *data in rows]
            buf_visibility[f] = [int(track_id) + session * SESSION_STEP for track_id in ids] if ids is not None else []
            buf_H[f] = homography
            buf_info[f] = _frame_info(source_frame, fps)
            buf_quality[f] = evidence
            f += 1
            if len(buf_rows) >= chunk:
                flush()
        flush()

    if f < n_proc:
        log(f"Incomplete: could not decode source frame {schedule[f]} "
            f"({f}/{n_proc} sampled frames saved).")
        return "incomplete"
    log(f"Finished ({f}/{n_proc} sampled frames).")
    return "complete"


def load_run(run_dir, cfg=None):
    """Load frames, homographies and source timings keyed by sampled-frame offset.

    Each row is (id, x1, y1, x2, y2, team_guess, pitch_x, pitch_y, role_guess,
    torso_lab, unclipped_box). Older rows may omit the fields after pitch_y.
    Older chunks can still be inspected. Pass the original cfg to recover
    timings from chunks without frame_info.
    """
    data, _ = _load_run_chunks(_checkpoints(run_dir), cfg)
    return data


def _load_run_chunks(files, cfg):
    frames, Hs, frame_info, mapping_quality = {}, {}, {}, {}
    raw_visibility, track_origins = {}, {}
    checkpoint = None
    for path in files:
        checkpoint = load_pickle(path)
        frames.update(checkpoint["frames"])
        Hs.update(checkpoint["Hs"])
        frame_info.update(checkpoint.get("frame_info", {}))
        mapping_quality.update(checkpoint.get("mapping_quality", {}))
        raw_visibility.update(checkpoint.get("raw_visibility", {}))
        track_origins.update(checkpoint.get("track_origins", {}))
    if cfg is not None:
        schedule = _source_frame_schedule(cfg)
        for f in frames:
            if f not in frame_info:
                frame_info[f] = _frame_info(schedule[f], cfg["fps"])
    return dict(frames=frames, Hs=Hs, frame_info=frame_info, mapping_quality=mapping_quality,
                raw_visibility=raw_visibility, track_origins=track_origins), checkpoint


# --------------------------------------------------------------------------
# resumable raw detections
# --------------------------------------------------------------------------
class DetectionCacheError(ValueError):
    """Cached detections cannot be safely resumed or read."""


def _identity_key(identity):
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _detection_chunk_name(offset):
    return f"chunk_{offset:012d}.json"


def _detection_paths(directory):
    return sorted(directory.glob("chunk_*.json"))


def _invalid_detection_chunk(path, reason):
    raise DetectionCacheError(f"Invalid detection chunk {path}: {reason}")


def _load_detection_chunk(path):
    try:
        chunk = load_json(path)
    except (ValueError, OSError) as exc:
        raise DetectionCacheError(f"Invalid detection chunk {path}: cannot read JSON ({exc})") from exc
    if not isinstance(chunk, dict):
        _invalid_detection_chunk(path, "expected a JSON object")
    return chunk


def _is_finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_detection_rows(records, schedule, offset, fps, path, class_id):
    if not isinstance(records, list) or not records:
        _invalid_detection_chunk(path, "expected a nonempty frames list")
    stop = offset + len(records)
    if stop > len(schedule):
        _invalid_detection_chunk(path, "frame coverage extends beyond the source-frame schedule")
    for source_frame, record in zip(schedule[offset:stop], records, strict=True):
        if (not isinstance(record, dict) or type(record.get("source_frame")) is not int
                or record["source_frame"] != source_frame):
            _invalid_detection_chunk(path, f"expected source frame {source_frame} in schedule order")
        seconds = record.get("timestamp_s")
        if not _is_finite_number(seconds) or seconds != source_frame / fps:
            _invalid_detection_chunk(path, f"wrong timestamp for source frame {source_frame}")
        detections = record.get("detections")
        if not isinstance(detections, list):
            _invalid_detection_chunk(path, f"expected a detections list for source frame {source_frame}")
        for item in detections:
            if not isinstance(item, dict):
                _invalid_detection_chunk(path, f"expected a detection object at source frame {source_frame}")
            box, candidate_class, confidence = item.get("xyxy"), item.get("class_id"), item.get("confidence")
            if (not isinstance(box, list) or len(box) != 4
                    or not all(_is_finite_number(value) for value in box)
                    or box[0] > box[2] or box[1] > box[3]):
                _invalid_detection_chunk(path, f"invalid xyxy box at source frame {source_frame}")
            if type(candidate_class) is not int or candidate_class != class_id:
                _invalid_detection_chunk(path, f"expected class {class_id} at source frame {source_frame}")
            if not _is_finite_number(confidence) or not 0 <= confidence <= 1:
                _invalid_detection_chunk(path, f"invalid confidence at source frame {source_frame}")


def _read_detection_chunks(paths, identity, schedule):
    offset = 0
    for path in paths:
        if path.name != _detection_chunk_name(offset):
            _invalid_detection_chunk(path, f"expected {_detection_chunk_name(offset)} for contiguous coverage")
        chunk = _load_detection_chunk(path)
        if chunk.get("identity") != identity:
            _invalid_detection_chunk(path, "cache identity does not match")
        records = chunk.get("frames")
        _validate_detection_rows(records, schedule, offset, identity["sampling"]["fps"], path,
                                 identity["detector"]["class_id"])
        offset += len(records)
        yield records


def _cached_frame_count(paths, identity, schedule):
    return sum(len(records) for records in _read_detection_chunks(paths, identity, schedule))


def _raw_detections(model, frame, settings):
    class_id = settings["class_id"]
    options = {key: value for key, value in settings.items() if key != "class_id"}
    predict = model if class_id == PERSON_CLASS_ID else model.predict
    boxes = predict(frame, classes=[class_id], **options, verbose=False)[0].boxes
    if boxes is None:
        raise ValueError("Expected YOLO detection boxes for the raw person detection cache")
    return [
        dict(xyxy=xyxy.tolist(), class_id=int(class_id), confidence=float(confidence))
        for xyxy, class_id, confidence in zip(
            boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy(), strict=True
        )
    ]


def run_detection(cfg, cache_root, log=print, *, class_id=PERSON_CLASS_ID):
    """Save raw detections for one supported class and return the cache status and path."""
    if class_id == PERSON_CLASS_ID:
        settings = {"class_id": class_id, "conf": cfg["conf"], "imgsz": cfg["imgsz"]}
    elif class_id == ball_tracking.BALL_CLASS_ID:
        options = ball_tracking.detector_options(cfg["imgsz"], cfg["conf"],
                                                device=(cfg.get("ball_tracking") or {}).get("device"))
        settings = dict(class_id=class_id, **options)
    else:
        raise ValueError(f"Unsupported detection cache class {class_id}")
    schedule = _source_frame_schedule(cfg)
    chunk_size = _config_integer(cfg["chunk"], "chunk", 1)
    source = Path(cfg["drive_clip"]).resolve()
    source_hash, source_stamp = _fingerprint(source, "source video")
    path, cache_stamp = _verified_local_clip(cfg, source_hash)
    input_files = {"source video": (source, source_stamp)}
    if cache_stamp is not None:
        input_files["local video cache"] = path, cache_stamp

    with _open_scheduled_clip(cfg, path) as cap:
        weights = _weights_file(cfg.get("weights", DEFAULT_WEIGHTS))
        weights_hash, weights_stamp = _fingerprint(weights, "detector weights")
        input_files["detector weights"] = weights, weights_stamp
        fps = cfg["fps"]
        identity = {
            "schema_version": DETECTION_CACHE_SCHEMA_VERSION,
            "source_video_sha256": source_hash,
            "weights_sha256": weights_hash,
            "sampling": {key: cfg[key] for key in ("start", "n_frames", "stride", "fps", "total_frames")},
            "detector": settings,
        }
        directory = Path(cache_root) / _identity_key(identity)
        paths = _detection_paths(directory)
        done = _cached_frame_count(paths, identity, schedule)

        def verify_inputs():
            changed = next(_changed_input_files(input_files), None)
            if changed is not None:
                raise DetectionCacheError(f"{changed} changed during detection. Rerun with stable inputs.")

        verify_inputs()
        if done == len(schedule):
            log(f"Detection cache complete ({done}/{len(schedule)} sampled frames).")
            return "complete", directory

        log(f"Detecting from source frame {schedule[done]} ({done}/{len(schedule)} sampled frames saved).")
        buffer = []

        def flush():
            if not buffer:
                return
            offset = done - len(buffer)
            chunk_path = directory / _detection_chunk_name(offset)
            _validate_detection_rows(buffer, schedule, offset, fps, chunk_path, class_id)
            with _chunk_write_lock(directory):
                verify_inputs()
                if _detection_paths(directory) != paths:
                    raise DetectionCacheError(f"Detection cache {directory} changed while writing. "
                                              "Rerun detection to resume from the saved chunks.")
                save_json(dict(identity=identity, frames=buffer), str(chunk_path))
                paths.append(chunk_path)
            buffer.clear()
            log(f"Saved detections for {done}/{len(schedule)} sampled frames.")

        model = None
        for source_frame, frame in _decode_schedule(cap, schedule[done:]):
            if frame is None:
                break
            if model is None:
                model = get_model(str(weights))
                if class_id == ball_tracking.BALL_CLASS_ID and model.names.get(class_id) != "sports ball":
                    raise ValueError("Ball tracking needs weights with COCO class 32 (sports ball)")
            record = _frame_info(source_frame, fps)
            record["detections"] = _raw_detections(model, frame, settings)
            buffer.append(record)
            done += 1
            if len(buffer) >= chunk_size:
                flush()
        flush()

    if done < len(schedule):
        log(f"Incomplete detection cache: could not decode source frame {schedule[done]} "
            f"({done}/{len(schedule)} sampled frames saved).")
        return "incomplete", directory
    return "complete", directory


def _detection_catalog(cache_dir):
    directory = Path(cache_dir)
    paths = _detection_paths(directory)
    if not paths:
        raise DetectionCacheError(f"No detection chunks in {directory}. Run detection first.")
    identity = _load_detection_chunk(paths[0]).get("identity")
    try:
        if (not isinstance(identity, dict)
                or identity.get("schema_version") != DETECTION_CACHE_SCHEMA_VERSION
                or directory.name != _identity_key(identity)):
            raise ValueError("unknown schema or cache key")
        sampling = identity["sampling"]
        if identity["detector"]["class_id"] not in (PERSON_CLASS_ID, ball_tracking.BALL_CLASS_ID):
            raise ValueError("unsupported detection class")
        if not isinstance(sampling, dict) or not _is_finite_number(sampling.get("fps")) or sampling["fps"] <= 0:
            raise ValueError("invalid video sampling metadata")
        schedule = _source_frame_schedule(sampling)
    except (KeyError, TypeError, ValueError) as exc:
        raise DetectionCacheError(f"Invalid detection cache identity in {paths[0]}: {exc}") from exc
    return paths, identity, schedule


def iter_cached_detections(cache_dir):
    """Yield source-ordered frame records from a complete detection cache."""
    paths, identity, schedule = _detection_catalog(cache_dir)
    done = _cached_frame_count(paths, identity, schedule)
    if done != len(schedule):
        raise DetectionCacheError(f"Incomplete detection cache {cache_dir}: {done}/{len(schedule)} "
                                  "sampled frames saved. Rerun detection to finish it.")
    for records in _read_detection_chunks(paths, identity, schedule):
        yield from records


# --------------------------------------------------------------------------
# ByteTrack replay from raw detections
# --------------------------------------------------------------------------
def _read_bytetrack_settings(tracker_path):
    from ultralytics.utils import YAML

    if tracker_path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError(f"Expected a ByteTrack YAML file: {tracker_path}")
    settings = YAML.load(tracker_path)
    if settings.get("tracker_type") != "bytetrack":
        raise ValueError(f"Set tracker_type to bytetrack in {tracker_path} to replay detections")
    required = {"track_high_thresh", "track_low_thresh", "new_track_thresh",
                "track_buffer", "match_thresh", "fuse_score"}
    missing = sorted(required - settings.keys())
    if missing:
        raise ValueError(f"Missing ByteTrack settings in {tracker_path}: {', '.join(missing)}")
    for key in ("track_high_thresh", "track_low_thresh", "new_track_thresh", "match_thresh"):
        if not 0 <= _config_number(settings[key], key) <= 1:
            raise ValueError(f"{key} must be between 0 and 1 in {tracker_path}")
    _config_integer(settings["track_buffer"], "track_buffer", 0)
    if not isinstance(settings["fuse_score"], bool):
        raise ValueError(f"fuse_score must be true or false in {tracker_path}")
    if settings.get("gmc_method") not in (None, "sparseOptFlow"):
        raise ValueError(f"gmc_method must be sparseOptFlow or omitted in {tracker_path}")
    return settings


def replay_tracks(cache_dir, tracker_yaml, *, shots=(), video_path=None):
    """Return one ByteTrack result per cached source frame, in source order."""
    _, identity, schedule = _detection_catalog(cache_dir)
    if identity["detector"]["class_id"] != PERSON_CLASS_ID:
        raise ValueError("Player replay requires a person detection cache")
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.utils.gmc import GMC
    from ultralytics.utils import IterableSimpleNamespace

    settings = _read_bytetrack_settings(_tracker_file(tracker_yaml))
    method = settings.get("gmc_method")
    if method:
        if video_path is None:
            raise ValueError("Camera-compensated replay needs the original video path")
        video_hash, video_stamp = _fingerprint(video_path, "source video")
        if video_hash != identity["source_video_sha256"]:
            raise ValueError("Camera compensation video does not match the detection cache")
    reader = _open_scheduled_clip(identity["sampling"], video_path) if method else nullcontext()
    shot_by_frame = shot_timeline.by_frame(shots, schedule)
    tracker, active_shot = None, None
    frames = []
    with reader as capture:
        images = _decode_schedule(capture, schedule) if method else ((f, None) for f in schedule)
        for frame, (source_frame, image) in zip(iter_cached_detections(cache_dir), images, strict=True):
            if source_frame != frame["source_frame"] or (method and image is None):
                raise ValueError(f"Could not decode source frame {frame['source_frame']} for camera compensation")
            shot = shot_by_frame.get(source_frame)
            if shot is not active_shot:
                active_shot, tracker = shot, None
            tracks = []
            if shot is None or shot["kind"] == shot_timeline.WIDE:
                if tracker is None:
                    tracker = BYTETracker(IterableSimpleNamespace(**settings))
                    if method:
                        tracker.gmc = GMC(method=method)
                tracks = _replay_frame(frame, tracker, Boxes, image)
            frames.append(dict(source_frame=source_frame, timestamp_s=frame["timestamp_s"], tracks=tracks))
    if method and next(_changed_input_files({"source video": (Path(video_path), video_stamp)}), None):
        raise ValueError("Source video changed during camera-compensated replay")
    return frames


def _replay_frame(frame, tracker, boxes_type, image=None):
    rows = np.asarray(
        [(*item["xyxy"], item["confidence"], item["class_id"]) for item in frame["detections"]],
        dtype=np.float32,
    ).reshape(-1, 6)
    # ByteTrack consumes pixel coordinates. Boxes uses orig_shape for normalization.
    boxes = boxes_type(rows, orig_shape=image.shape[:2] if image is not None else (0, 0))
    tracked = tracker.update(boxes, img=image) if image is not None else tracker.update(boxes)
    return [
        dict(raw_track_id=int(track_id), xyxy=[float(x1), float(y1), float(x2), float(y2)],
             confidence=float(confidence), class_id=int(class_id))
        for x1, y1, x2, y2, track_id, confidence, class_id, _ in tracked
    ]


# --------------------------------------------------------------------------
# after the run: team vote, ID merging, trajectories, stats
# --------------------------------------------------------------------------
def _vote_track_labels(frames, column, min_frames):
    votes = defaultdict(list)
    for rows in frames.values():
        for r in rows:
            votes[r[0]].append(r[column] if len(r) > column else UNKNOWN_KIT_LABEL)
    labels = {}
    for track, observations in votes.items():
        if len(observations) >= min_frames:
            best = Counter(observations).most_common(2)
            labels[track] = best[0][0] if len(best) == 1 or best[0][1] > best[1][1] else UNKNOWN_KIT_LABEL
    return labels, len(votes) - len(labels)


def vote_teams(frames, min_frames=15):
    return _vote_track_labels(frames, 5, min_frames)


def vote_roles(frames, min_frames=15):
    return _vote_track_labels(frames, 8, min_frames)


def trajectories(frames, ids=None):
    traj = defaultdict(dict)
    for f, rows in frames.items():
        for r in rows:
            if ids is None or r[0] in ids:
                traj[r[0]][f] = (r[6], r[7])
    return traj


def _stitch_endpoint(observations, frame_info, groups, pitch_size, tail):
    ordered = reversed(observations) if tail else iter(observations)
    offset = observations[-1 if tail else 0][0]
    reference = frame_info[offset]
    timestamp = reference["timestamp_s"]
    group = groups[offset]
    if group < 0:
        return None

    times, points, colours = [], [], []
    previous = None
    for frame, row in ordered:
        elapsed = frame_info[frame]["timestamp_s"] - timestamp
        if (len(row) < 11 or not row[10]
                or abs(elapsed) > STITCH_POLICY["motion_window_s"] + _TIME_EPSILON_S or groups[frame] != group
                or (previous is not None and abs(previous - frame) != 1)):
            break
        point = _finite_position(row[6:8])
        if point is None or np.any(point < 0) or np.any(point > pitch_size):
            break
        times.append(elapsed)
        points.append(point)
        colour = np.asarray(row[9], dtype=float)
        if colour.shape == (3,) and np.isfinite(colour).all():
            colours.append(colour)
        previous = frame
    if (len(times) < STITCH_POLICY["min_samples"]
            or abs(times[-1]) < STITCH_POLICY["min_motion_span_s"] - _TIME_EPSILON_S):
        return None

    centered = np.asarray(times) - np.mean(times)
    positions = np.asarray(points)
    mean = positions.mean(axis=0)
    velocity = centered @ (positions - mean) / (centered @ centered)
    fitted = mean + centered[:, None] * velocity
    fit_error = float(np.sqrt(np.mean(np.sum((positions - fitted) ** 2, axis=1))))
    if fit_error > STITCH_POLICY["max_fit_error_m"] or np.linalg.norm(velocity) > STITCH_POLICY["max_speed_mps"]:
        return None
    colour = np.median(colours, axis=0) if len(colours) >= STITCH_POLICY["min_appearance_samples"] else None
    return dict(source_frame=reference["source_frame"], timestamp_s=timestamp, group=group,
                point=positions[0], velocity=velocity, fit_error_m=fit_error, appearance=colour)


def _stitch_evidence(tail, head):
    gap = head["timestamp_s"] - tail["timestamp_s"]
    if not 0 < gap <= STITCH_POLICY["max_gap_s"] + _TIME_EPSILON_S or tail["group"] != head["group"]:
        return None
    displacement = head["point"] - tail["point"]
    if np.linalg.norm(displacement) > STITCH_POLICY["max_speed_mps"] * gap + STITCH_POLICY["displacement_slack_m"]:
        return None
    forward = float(np.linalg.norm(displacement - gap * tail["velocity"]))
    backward = float(np.linalg.norm(displacement - gap * head["velocity"]))
    limit = STITCH_POLICY["prediction_slack_m"] + STITCH_POLICY["prediction_growth_mps"] * gap
    if max(forward, backward) > limit:
        return None
    appearance = None
    if tail["appearance"] is not None and head["appearance"] is not None:
        appearance = float(np.linalg.norm(tail["appearance"] - head["appearance"]))
        if appearance > STITCH_POLICY["max_appearance_lab"]:
            return None
    elif (gap > STITCH_POLICY["no_appearance_gap_s"] + _TIME_EPSILON_S
          or max(forward, backward) > STITCH_POLICY["no_appearance_error_m"]):
        return None
    return dict(gap_s=gap, displacement_m=float(np.linalg.norm(displacement)),
                forward_error_m=forward, backward_error_m=backward, appearance_distance_lab=appearance)


def merge_ids(tracks, frame_info, teams, roles, groups, pitch_size, overrides, spans):
    """Link only mutually unique, nonoverlapping endpoints with compatible player labels."""
    starts, ends = {}, {}
    for track, observations in tracks.items():
        if teams[track] in {"other", UNKNOWN_KIT_LABEL} or roles[track] not in {"player", "goalkeeper"}:
            continue
        for endpoints, tail in ((starts, False), (ends, True)):
            index = -1 if tail else 0
            if track not in spans or observations[index][0] != spans[track][index]:
                continue
            endpoint = _stitch_endpoint(observations, frame_info, groups, pitch_size, tail)
            if endpoint is not None:
                endpoints[track] = endpoint

    sorted_ends = sorted(ends, key=lambda track: ends[track]["timestamp_s"])
    end_times = [ends[track]["timestamp_s"] for track in sorted_ends]
    candidates, outgoing = [], Counter()
    incoming = Counter()
    for new in sorted(starts, key=lambda track: (starts[track]["timestamp_s"], track)):
        head = starts[new]
        timestamp = head["timestamp_s"]
        first = bisect_right(end_times, timestamp - STITCH_POLICY["max_gap_s"] - _TIME_EPSILON_S)
        stop = bisect_right(end_times, timestamp - _TIME_EPSILON_S)
        for old in sorted_ends[first:stop]:
            if (teams[old], roles[old]) != (teams[new], roles[new]):
                continue
            tail = ends[old]
            evidence = _stitch_evidence(tail, head)
            if evidence is not None:
                candidates.append((old, new, evidence))
                outgoing[old] += 1
                incoming[new] += 1

    merges, accepted = {}, []
    final_overrides = dict(overrides)
    for old, new, evidence in candidates:
        if outgoing[old] != 1 or incoming[new] != 1:
            continue
        root = root_of(old, merges)
        earlier, later = final_overrides.get(root, {}), final_overrides.get(new, {})
        if any(earlier[key] != later[key] for key in earlier.keys() & later.keys()):
            continue
        if earlier or later:
            final_overrides[root] = {**earlier, **later}
            final_overrides.pop(new, None)
        merges[new] = old
        tail, head = ends[old], starts[new]
        accepted.append(dict(
            from_raw_track_id=old, to_raw_track_id=new, track_id=root,
            team=teams[old], role=roles[old],
            from_source_frame=tail["source_frame"], to_source_frame=head["source_frame"],
            from_pitch_m=tail["point"].tolist(), to_pitch_m=head["point"].tolist(),
            from_velocity_mps=tail["velocity"].tolist(), to_velocity_mps=head["velocity"].tolist(),
            from_fit_error_m=tail["fit_error_m"], to_fit_error_m=head["fit_error_m"], **evidence,
        ))
    return merges, accepted, final_overrides


def root_of(t, merge):
    while t in merge:
        t = merge[t]
    return t


def finalize(frames, id_team, merge, force_other=()):
    """Apply merges and manual overrides. Returns final_team {id: team}, final_traj {id: {f: (x, y)}}."""
    traj = trajectories(frames, set(id_team))
    final_team, final_traj = {}, defaultdict(dict)
    for t in id_team:
        if t in traj:
            r = root_of(t, merge)
            if final_traj[r].keys() & traj[t].keys():
                raise ValueError(f"Overlapping tracks would share final track {r}")
            final_team[r] = id_team[t]
            final_traj[r].update(traj[t])
    for t in force_other:
        if t in traj:
            final_team[root_of(t, merge)] = "other"
    return final_team, final_traj


def describe_ids(final_team, final_traj, fps):
    """One line per player-ID, to spot staff and mistakes by eye."""
    out = []
    for t, path in final_traj.items():
        frs = sorted(path)
        xy = np.array([path[f] for f in frs])
        out.append(dict(id=t, team=final_team[t], first=frs[0], last=frs[-1],
                        seconds=round(len(frs) / fps, 1),
                        median_x=round(float(np.median(xy[:, 0])), 1),
                        median_y=round(float(np.median(xy[:, 1])), 1)))
    return sorted(out, key=lambda r: (r["team"], r["id"]))


def _stats_timing(paths, fps, frame_info, invalid_frames, segment_starts):
    if frame_info is None:
        # Legacy callers use dense frame keys and the FPS for those keys.
        fps = _config_number(fps, "fps")
        if fps <= 0:
            raise ValueError("fps must be positive")
        keys = invalid_frames.union(segment_starts, *(path.keys() for path in paths))
        keys = range(min(keys), max(keys) + 1)
        timestamps = np.asarray(keys, dtype=float) / fps
    else:
        keys = sorted(frame_info)
        try:
            timestamps = np.asarray([frame_info[key]["timestamp_s"] for key in keys], dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Each scheduled frame must have a numeric timestamp_s") from exc
    if timestamps.ndim != 1 or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Scheduled frame timestamps must be finite and strictly increasing")

    offsets = {key: offset for offset, key in enumerate(keys)}
    invalid = np.asarray([key in invalid_frames for key in keys], dtype=bool)
    starts = np.asarray([key in segment_starts for key in keys], dtype=bool)
    groups = np.cumsum(invalid | starts)
    groups[invalid] = -1
    return offsets, timestamps, groups


def _finite_position(position):
    try:
        xy = np.asarray(position, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None
    return xy if xy.shape == (2,) and np.isfinite(xy).all() else None


def _movement_segments(path, offsets, timestamps, groups, gap_limit):
    segment = []
    for frame, position in sorted(path.items()):
        if frame not in offsets:
            raise ValueError(f"Missing source timestamp for trajectory frame {frame}")
        offset = offsets[frame]
        xy = _finite_position(position)
        if groups[offset] < 0 or xy is None:
            if segment:
                yield segment
                segment = []
            continue
        if segment:
            previous = segment[-1][0]
            missed_frames = offset - previous > 1
            elapsed = timestamps[offset] - timestamps[previous]
            if groups[offset] != groups[previous] or (missed_frames and elapsed > gap_limit + _TIME_EPSILON_S):
                yield segment
                segment = []
        segment.append((offset, xy))
    if segment:
        yield segment


def _interpolate_positions(timestamps, observed_times, positions):
    return np.column_stack([
        np.interp(timestamps, observed_times, positions[:, axis]) for axis in (0, 1)
    ])


def _smooth_positions(timestamps, positions):
    # Center a half-second moving average and narrow it at the segment edges.
    radius = np.minimum(0.25, np.minimum(timestamps, timestamps[-1] - timestamps))
    left = np.searchsorted(timestamps, timestamps - radius, side="left")
    right = np.searchsorted(timestamps, timestamps + radius, side="right")
    sums = np.vstack((np.zeros((1, 2)), np.cumsum(positions, axis=0)))
    return (sums[right] - sums[left]) / (right - left)[:, None]


def _segment_motion(segment, timestamps):
    indices, xy = zip(*segment)
    times = timestamps[indices[0]:indices[-1] + 1] - timestamps[indices[0]]
    observed_times = timestamps[list(indices)] - timestamps[indices[0]]
    observed = float(np.diff(observed_times)[np.diff(indices) == 1].sum())
    filled = _interpolate_positions(times, observed_times, np.asarray(xy))
    smoothed = _smooth_positions(times, filled)
    distance = float(np.linalg.norm(np.diff(smoothed, axis=0), axis=1).sum())

    if times[-1] < 1.0 - _TIME_EPSILON_S:
        return observed, distance, 0.0
    # The displacement changes piecewise linearly when either window edge passes a sample.
    candidates = np.concatenate((times, times - 1.0))
    last_start = max(0.0, times[-1] - 1.0)
    starts = candidates[(candidates >= -_TIME_EPSILON_S)
                        & (candidates <= last_start + _TIME_EPSILON_S)].clip(0.0, last_start)
    start_xy = _interpolate_positions(starts, times, smoothed)
    end_xy = _interpolate_positions(starts + 1.0, times, smoothed)
    top_speed = float(np.linalg.norm(end_xy - start_xy, axis=1).max() * 3.6)
    return observed, distance, top_speed


def compute_stats(final_team, final_traj, fps=None, min_seconds=2.0, *,
                  frame_info=None, invalid_frames=(), segment_starts=(),
                  max_gap_seconds=MAX_INTERPOLATION_GAP_S):
    """Measure valid pitch paths over source timestamps and report seconds_visible.

    Pass the full scheduled frame_info from load_run(), keyed like final_traj.
    Adjacent valid observations contribute their elapsed time to seconds_visible.
    A missed scheduled frame can be interpolated when its bracketing observations
    are at most max_gap_seconds apart. Null or non-finite positions and keys in
    invalid_frames always split the path. A segment_starts key ends the previous
    segment while keeping the position at that key. Legacy callers can pass dense-key FPS.
    """
    import pandas as pd

    gap_limit = _config_number(max_gap_seconds, "max_gap_seconds")
    min_seconds = _config_number(min_seconds, "min_seconds")
    if gap_limit < 0 or min_seconds < 0:
        raise ValueError("max_gap_seconds and min_seconds must be nonnegative")
    columns = {
        "player_id": "int64", "team": "string", "seconds_visible": "float64",
        "distance_m": "float64", "top_speed_kmh": "float64",
    }
    players = {pid: path for pid, path in final_traj.items() if path and final_team[pid] != "other"}
    rows = []
    if players:
        offsets, timestamps, groups = _stats_timing(players.values(), fps, frame_info,
                                                    set(invalid_frames), set(segment_starts))
        for pid, path in players.items():
            observed = distance = top_speed = 0.0
            has_valid_position = False
            for segment in _movement_segments(path, offsets, timestamps, groups, gap_limit):
                seconds, metres, speed = _segment_motion(segment, timestamps)
                observed += seconds
                distance += metres
                top_speed = max(top_speed, speed)
                has_valid_position = True
            if has_valid_position and observed + _TIME_EPSILON_S >= min_seconds:
                rows.append(dict(player_id=pid, team=final_team[pid],
                                 seconds_visible=round(observed, 3), distance_m=round(distance, 1),
                                 top_speed_kmh=round(top_speed, 1)))
    table = pd.DataFrame.from_records(rows, columns=list(columns))
    if table.empty:
        return table.astype(columns)
    return table.sort_values(["team", "player_id"]).reset_index(drop=True)

# --------------------------------------------------------------------------
# versioned analytics exports
# --------------------------------------------------------------------------
def _export_timing(data, schedule):
    frames, frame_info = data["frames"], data["frame_info"]
    offsets = sorted(frames)
    if (len(offsets) > len(schedule) or offsets != list(range(len(offsets)))
            or frames.keys() != frame_info.keys()):
        raise ValueError("Saved frame coverage must be a contiguous prefix of the sampling schedule")
    previous_time = -math.inf
    for offset, source_frame in zip(offsets, schedule):
        info = frame_info[offset]
        if info.get("source_frame") != source_frame:
            raise ValueError(f"Saved source frame at offset {offset} must be {source_frame}")
        timestamp = info.get("timestamp_s")
        if not _is_finite_number(timestamp) or timestamp <= previous_time:
            raise ValueError(f"Invalid saved timestamp at source frame {source_frame}")
        previous_time = timestamp
    return offsets


def _has_pitch_transform(matrix):
    try:
        homography = np.asarray(matrix, dtype=float)
        return (homography.shape == (3, 3) and np.isfinite(homography).all()
                and np.linalg.matrix_rank(homography) == 3)
    except (TypeError, ValueError, OverflowError, np.linalg.LinAlgError):
        return False


def _frame_mapping_quality(matrix, evidence, excluded=False):
    if evidence is None:
        evidence = dict(_camera_evidence("legacy_unverified"), reference_source_frame=None)
    quality = dict(evidence)
    if excluded:
        quality["status"] = "excluded"
    elif quality["status"] in USABLE_MAPPING_QUALITY and not _has_pitch_transform(matrix):
        quality["status"] = "invalid_transform"
    return quality


def _stitch_export_tracks(data, offsets, quality, cfg, segment_starts):
    frames, timing = data["frames"], data["frame_info"]
    teams, _ = vote_teams(frames, min_frames=1)
    roles, _ = vote_roles(frames, min_frames=1)
    requested = cfg.get("track_overrides", {})
    origins = {track: track for track in teams}
    if cfg.get("shots"):
        requested = {(shot["start_source_frame"], raw): label for shot in cfg["shots"]
                     for raw, label in shot.get("track_overrides", {}).items()}
        origins = {origin: scope for scope, origin in data["track_origins"].items() if scope in teams}
    overrides = {origins[key]: label for key, label in requested.items() if key in origins}
    if len(offsets) == len(_source_frame_schedule(cfg)) and len(overrides) != len(requested):
        missing = sorted(requested.keys() - origins.keys())
        raise ValueError(f"No exported observations for overridden raw track IDs {missing}")

    merges, accepted, final_overrides = {}, [], overrides
    if cfg.get("pitch") and offsets and set(data["raw_visibility"]) == set(offsets):
        invalid = {i for i in offsets if quality[str(timing[i]["source_frame"])]["status"]
                   not in {"calibrated", "accepted"}}
        _, _, groups = _stats_timing((), None, timing, invalid, segment_starts)
        tracks = defaultdict(list)
        spans = {}
        for offset in offsets:
            for row in frames[offset]:
                tracks[row[0]].append((offset, row))
            for track in data["raw_visibility"][offset]:
                first, _ = spans.get(track, (offset, offset))
                spans[track] = (first, offset)
        merges, accepted, final_overrides = merge_ids(
            tracks, timing, teams, roles, groups, _pitch_dimensions(cfg["pitch"]), overrides, spans,
        )
    for track, override in final_overrides.items():
        teams[track] = override.get("team", teams[track])
        roles[track] = override.get("role", roles[track])
    audit = dict(policy=STITCH_POLICY, accepted_merges=accepted, applied_overrides=final_overrides)
    return merges, teams, roles, audit


def _export_track_rows(data, offsets, quality_by_frame, merges, teams, roles, shot_by_frame):
    frames, frame_info = data["frames"], data["frame_info"]
    paths = defaultdict(dict)
    rows = []
    for offset in offsets:
        source_frame = frame_info[offset]["source_frame"]
        quality = quality_by_frame[str(source_frame)]
        mapped_frame = quality["status"] in USABLE_MAPPING_QUALITY

        for scope, x1, _, x2, y2, _, pitch_x, pitch_y, *_ in frames[offset]:
            track_id = root_of(scope, merges)
            if offset in paths[track_id]:
                raise ValueError(f"Duplicate track ID {track_id} at source frame "
                                 f"{frame_info[offset]['source_frame']}")
            foot = _finite_position(((x1 + x2) / 2, y2))
            if foot is None:
                raise ValueError(f"Invalid image-space foot position for track ID {track_id} "
                                 f"at source frame {frame_info[offset]['source_frame']}")
            point = _finite_position((pitch_x, pitch_y)) if mapped_frame else None
            paths[track_id][offset] = point
            rows.append(dict(
                source_frame=source_frame,
                timestamp_s=frame_info[offset]["timestamp_s"],
                track_id=track_id, team=teams[track_id], image_x_px=foot[0], image_y_px=foot[1],
                pitch_x_m=point[0] if point is not None else None,
                pitch_y_m=point[1] if point is not None else None,
                mapping_status="mapped" if point is not None else "unmapped",
                mapping_quality=quality["status"],
                camera_reference_frame=quality["reference_source_frame"],
                camera_inlier_count=quality["inlier_count"],
                camera_inlier_coverage=quality["inlier_coverage"],
                camera_residual_px=quality["residual_px"],
                role=roles[track_id],
                raw_track_id=data["track_origins"][scope][1] if shot_by_frame else scope,
                **(shot_timeline.csv_fields(shot_by_frame[source_frame]) if shot_by_frame else {}),
            ))
    return rows, paths


def export_run(cfg, run_dir, output_dir, *, invalid_frames=(), min_seconds=2.0,
               max_gap_seconds=MAX_INTERPOLATION_GAP_S):
    """Export saved tracks, movement stats and run provenance. Return their paths."""
    import pandas as pd

    schedule = _source_frame_schedule(cfg)
    shots = cfg.get("shots", ())
    shot_by_frame = shot_timeline.by_frame(shots, schedule)
    data, checkpoint = _load_run_chunks(_checkpoints(run_dir), cfg)
    offsets = _export_timing(data, schedule)
    source = Path(cfg["drive_clip"]).resolve()
    source_hash, _ = _fingerprint(source, "source video")
    identity = checkpoint.get("run_identity") if checkpoint is not None else None
    if identity is not None:
        _verify_identity(_saved_identity(checkpoint, run_dir), {
            "source video": source_hash,
            "frame range": {"start": cfg["start"], "n_frames": cfg["n_frames"], "fps": cfg["fps"]},
            "stride": cfg["stride"],
        }, run_dir)
    if shots or (identity and identity["calibration"].get("shots")):
        if identity is None:
            raise ValueError("Edited runs require a checkpoint with a saved shot identity")
        _verify_identity(identity, {"calibration": _calibration_identity(cfg, np.asarray(cfg["H0"]))}, run_dir)

    anchors = _calibration_anchors(identity)
    reset_frames = {anchor["source_frame"] for anchor in anchors if anchor["source_frame"] != schedule.start}
    invalid_frames = set(invalid_frames)
    segment_starts = set()
    quality_by_frame = {}
    for offset in offsets:
        source_frame = data["frame_info"][offset]["source_frame"]
        quality = _frame_mapping_quality(data["Hs"].get(offset), data["mapping_quality"].get(offset),
                                         offset in invalid_frames)
        quality_by_frame[str(source_frame)] = quality
        if quality["status"] not in USABLE_MAPPING_QUALITY:
            invalid_frames.add(offset)
        if source_frame in reset_frames or quality.get("automatic_reanchor", {}).get("status") == "accepted":
            segment_starts.add(offset)
    merges, teams, roles, stitching = _stitch_export_tracks(data, offsets, quality_by_frame, cfg, segment_starts)
    rows, paths = _export_track_rows(data, offsets, quality_by_frame, merges, teams, roles, shot_by_frame)
    columns = (*TRACK_EXPORT_COLUMNS, *shot_timeline.CSV_COLUMNS) if shots else TRACK_EXPORT_COLUMNS
    tracks = pd.DataFrame.from_records(rows, columns=columns)
    for column in ("camera_reference_frame", "camera_inlier_count"):
        tracks[column] = tracks[column].astype("Int64")
    player_paths = {track: path for track, path in paths.items()
                    if roles[track] in {"player", "goalkeeper"} or
                    (roles[track] == UNKNOWN_KIT_LABEL and teams[track] not in {"other", UNKNOWN_KIT_LABEL})}
    stats = compute_stats(teams, player_paths, frame_info=data["frame_info"], invalid_frames=invalid_frames,
                          segment_starts=segment_starts, min_seconds=min_seconds,
                          max_gap_seconds=max_gap_seconds)
    stats.insert(2, "role", stats["player_id"].map(roles).astype("string"))
    if shots:
        identifiers = {scope: origin[0] for scope, origin in data["track_origins"].items()}
        stats.insert(1, "shot_id", stats["player_id"].map(identifiers).astype("Int64"))
    metadata = {
        "schema_version": SHOT_EXPORT_SCHEMA_VERSION if shots else TRACK_EXPORT_SCHEMA_VERSION,
        "source_video": {"path": str(source), "sha256": source_hash},
        "sampling": {
            "start": schedule.start,
            "n_frames": schedule.stop - schedule.start,
            "stride": schedule.step,
            "source_fps": float(cfg["fps"]),
            "expected_sampled_frames": len(schedule),
            "processed_sampled_frames": len(offsets),
        },
        "status": "complete" if len(offsets) == len(schedule) else "incomplete",
        "mapping_quality": quality_by_frame,
        "provenance": {
            "pipeline_version": __version__,
            "run_dir": str(Path(run_dir).resolve()),
            "checkpoint_schema_version": checkpoint.get("schema_version") if checkpoint else None,
            "checkpoint_identity": identity,
            "calibration_anchors": anchors,
            "stitching": stitching,
            "stats": {"min_seconds": float(min_seconds), "max_gap_seconds": float(max_gap_seconds)},
        },
    }
    if shots:
        fields = ("start_source_frame", "end_source_frame_exclusive", "kind")
        metadata["shots"] = [{key: shot[key] for key in fields} for shot in shots]
        usable = {int(frame) for frame, evidence in quality_by_frame.items()
                  if evidence["status"] in {"calibrated", "accepted"}}
        resets = {data["frame_info"][offset]["source_frame"] for offset in segment_starts}
        metadata["shot_coverage"] = shot_timeline.coverage(shots, schedule, cfg["fps"], usable, resets)
    # Validate the manifest before publishing either CSV.
    json.dumps(metadata, allow_nan=False)
    directory = Path(output_dir)
    outputs = {
        "tracks": directory / "tracks.csv",
        "player_stats": directory / "player_stats.csv",
        "run": directory / "run.json",
    }
    with _chunk_write_lock(directory):
        files = {}
        for key, table in (("tracks", tracks), ("player_stats", stats)):
            path = outputs[key]
            _atomic_write(str(path), lambda handle: table.to_csv(
                handle, index=False, na_rep="", encoding="utf-8", lineterminator="\n"
            ))
            digest, _ = _fingerprint(path, key)
            files[path.name] = {"sha256": digest, "rows": len(table)}
        metadata["files"] = files
        save_json(metadata, str(outputs["run"]))
    return outputs

# --------------------------------------------------------------------------
# synchronized footage and pitch minimap
# --------------------------------------------------------------------------
def _render_observations(tracks_csv, schedule):
    observations = defaultdict(list)
    with open(tracks_csv, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(TRACK_EXPORT_BASE_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Tracks CSV {tracks_csv} is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            try:
                source_frame = int(row["source_frame"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid source_frame in {tracks_csv} at line {reader.line_num}") from exc
            if source_frame in schedule:
                foot = _finite_position((row["image_x_px"], row["image_y_px"]))
                pitch = None
                if row["mapping_status"] == "mapped":
                    pitch = _finite_position((row["pitch_x_m"], row["pitch_y_m"]))
                observations[source_frame].append((row["track_id"], row["team"], foot, pitch))
    return observations


def _pitch_background(height, length, width):
    margin = max(4, min(24, height // 16))
    scale = min((height - 2 * margin - 1) / width, (2 * height - 2 * margin - 1) / length)
    pitch_length = round(length * scale)
    pitch_width = round(width * scale)
    left, top = margin, (height - pitch_width) // 2
    right, bottom = left + pitch_length, top + pitch_width
    panel_width = right + margin + 1
    panel_width += panel_width % 2
    panel = np.full((height, panel_width, 3), (50, 110, 40), dtype=np.uint8)
    centre = (left + pitch_length // 2, top + pitch_width // 2)
    white = (245, 245, 245)
    cv2.rectangle(panel, (left, top), (right, bottom), white, 1)
    cv2.line(panel, (centre[0], top), (centre[0], bottom), white, 1)
    circle_radius = min(round(9.15 * scale), pitch_length // 2, pitch_width // 2)
    cv2.circle(panel, centre, circle_radius, white, 1)
    return panel, (left, top), scale


def _draw_player(image, point, player_id, colour, radius):
    x, y = map(round, point)
    if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
        cv2.circle(image, (x, y), radius, colour, -1, cv2.LINE_AA)
        cv2.putText(image, player_id, (x + radius + 2, max(9, y - radius)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (245, 245, 245), 1, cv2.LINE_AA)


@contextmanager
def _minimap_writer(output, codec, fps, size, expected_frames):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=output.suffix, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        try:
            writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*codec), fps, size)
        except cv2.error as exc:
            raise OSError(f"Could not open video writer for {output} ({codec} at {fps:g} FPS)") from exc
        try:
            if not writer.isOpened():
                raise OSError(f"Could not open video writer for {output} ({codec} at {fps:g} FPS)")
            yield writer
        finally:
            writer.release()
        try:
            with _open_video(temporary) as (_, written_fps, written_frames):
                if written_frames != expected_frames or not math.isclose(written_fps, fps, rel_tol=1e-3, abs_tol=1e-3):
                    raise ValueError(f"expected {expected_frames} frames at {fps:g} FPS, "
                                     f"got {written_frames} at {written_fps:g} FPS")
        except ValueError as exc:
            raise OSError(f"Video writer produced an invalid or incomplete video for {output}: {exc}") from exc
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def render_minimap(cfg, tracks_csv, output_path):
    """Write scheduled source frames beside a pitch minimap joined by source_frame."""
    schedule = _source_frame_schedule(cfg)
    length, width = _pitch_dimensions(cfg.get("pitch"))
    output = Path(output_path)
    codec = {".mp4": "mp4v", ".avi": "MJPG"}.get(output.suffix.lower())
    if codec is None:
        raise ValueError("Minimap output must have an .mp4 or .avi extension")
    inputs = {Path(path).resolve() for path in (cfg["drive_clip"], cfg["clip"], tracks_csv)}
    if output.resolve() in inputs:
        raise ValueError(f"Minimap output path would replace an input: {output}")

    observations = _render_observations(tracks_csv, schedule)
    colours = dict(zip(cfg.get("teams", ()), ((255, 55, 25), (245, 245, 245))))
    output_fps = cfg["fps"] / schedule.step
    with _open_scheduled_clip(cfg) as capture:
        decoded = _decode_schedule(capture, schedule)
        first_index, first_frame = next(decoded)
        if first_frame is None:
            raise ValueError(f"Could not decode source frame {first_index} from {cfg['clip']}")
        source_height, source_width = first_frame.shape[:2]
        height = max(24, source_height + source_height % 2)
        left_width = source_width + source_width % 2
        background, (left, top), scale = _pitch_background(height, length, width)
        size = (left_width + background.shape[1], height)
        radius = max(2, min(6, round(scale)))

        with _minimap_writer(output, codec, output_fps, size, len(schedule)) as writer:
            for source_frame, frame in chain(((first_index, first_frame),), decoded):
                if frame is None:
                    raise ValueError(f"Could not decode source frame {source_frame} from {cfg['clip']}")
                left_panel = cv2.copyMakeBorder(frame, 0, height - source_height, 0,
                                                left_width - source_width, cv2.BORDER_CONSTANT)
                pitch_panel = background.copy()
                for track_id, team, foot, pitch in observations.get(source_frame, ()):
                    colour = colours.get(team, (40, 65, 245))
                    if foot is not None:
                        _draw_player(left_panel, foot, track_id, colour, radius)
                    if pitch is not None and 0 <= pitch[0] <= length and 0 <= pitch[1] <= width:
                        point = (left + pitch[0] * scale, top + pitch[1] * scale)
                        _draw_player(pitch_panel, point, track_id, colour, radius)
                try:
                    writer.write(np.hstack((left_panel, pitch_panel)))
                except cv2.error as exc:
                    raise OSError(f"Could not write source frame {source_frame} to {output}") from exc
    return output

# --------------------------------------------------------------------------
# shared clip analyzer
# --------------------------------------------------------------------------
class IncompleteProcessingError(RuntimeError):
    """A required stage ended before the complete clip could be processed."""


def _analyzer_inputs(config_path, output_dir, log):
    cfg = load_clip_config(config_path)
    tracker_path = _tracker_file(cfg["tracker"])
    _read_bytetrack_settings(tracker_path)
    work = Path(output_dir) / ".work"
    cache_root = work / "detections"
    cache_root.mkdir(parents=True, exist_ok=True)
    status, cache_dir = run_detection(cfg, cache_root, log=log)
    if status != "complete":
        raise IncompleteProcessingError(
            f"Detection incomplete. Saved chunks are in {cache_dir}. "
            "Rerun with the same config and output directory to resume."
        )
    return cfg, work, cache_dir, tracker_path


def _fit_cached_team_clusters(cfg, cache_dir, log):
    from sklearn.cluster import KMeans

    colours, crops = collect_color_samples(cfg, cache_dir=cache_dir, log=log)
    if not len(colours):
        return None, crops
    count = len(cfg["team_map"])
    available = len(np.unique(colours, axis=0))
    if available < count:
        raise ValueError(f"Cannot fit {count} team clusters from {available} distinct colour samples. "
                         "Use a clip with more visible kits or reduce the number of team_map entries.")
    return KMeans(n_clusters=count, n_init=10, random_state=0).fit(colours), crops


def preview_team_clusters(config_path, output_dir, *, log=print):
    """Return the kit contact sheet for the clusters used by analyze_clip()."""
    cfg, _, cache_dir, _ = _analyzer_inputs(config_path, output_dir, log)
    kmeans, crops = _fit_cached_team_clusters(cfg, cache_dir, log)
    if kmeans is None:
        raise ValueError("No usable shirt-colour samples. Check the footage and pitch visibility.")
    return contact_sheet(crops, kmeans.labels_, kmeans.n_clusters)


def _project_replayed_tracks(cfg, cache_dir, replayed, kmeans):
    schedule = _source_frame_schedule(cfg)
    frames, homographies, frame_info, mapping_quality, raw_visibility = {}, {}, {}, {}, {}
    scoped_ids, track_origins = {}, {}
    shot_by_frame = shot_timeline.by_frame(cfg.get("shots", ()), schedule)
    active_shot = None
    mapping = _PitchMapping(np.asarray(cfg["H0"], dtype=float), cfg.get("calibration_keyframes", {}), cfg)
    with _open_scheduled_clip(cfg) as capture:
        decoded = _decode_schedule(capture, schedule)
        cached = iter_cached_detections(cache_dir)
        for offset, ((source_frame, image), detection, tracked) in enumerate(
            zip(decoded, cached, replayed, strict=True)
        ):
            if image is None:
                raise IncompleteProcessingError(f"Pitch mapping incomplete at source frame {source_frame}. "
                                                "Saved detection chunks are available for retry.")
            if source_frame != detection["source_frame"] or source_frame != tracked["source_frame"]:
                raise ValueError(f"Cached detections and replay are out of sync at source frame {source_frame}")
            shot = shot_by_frame.get(source_frame)
            if shot is not active_shot:
                active_shot = shot
                mapping = _shot_mapping(shot, cfg)
            frame_info[offset] = _frame_info(source_frame, cfg["fps"])
            if mapping is None:
                frames[offset], raw_visibility[offset] = [], []
                homography, evidence = None, dict(_camera_evidence("excluded"), reference_source_frame=None)
            else:
                mask = pitch_mask(image)
                boxes = [item["xyxy"] for item in detection["detections"]]
                homography, evidence = mapping.advance(source_frame, image, mask, boxes)
                tracks = tracked["tracks"]
                ids = [item["raw_track_id"] for item in tracks]
                if shot is not None:
                    internal = []
                    for raw_id in ids:
                        key = shot["start_source_frame"], raw_id
                        track = scoped_ids.setdefault(key, len(scoped_ids) + 1)
                        track_origins[track] = key
                        internal.append(track)
                    ids = internal
                raw_visibility[offset] = ids
                frames[offset] = _classify_track_rows(
                    image, mask, [item["xyxy"] for item in tracks], ids, homography, kmeans, cfg["team_map"],
                )
            homographies[offset] = homography
            mapping_quality[offset] = evidence
    state = dict(f_next=len(frames), session=0, **(mapping.checkpoint() if mapping is not None else {}))
    return dict(frames=frames, Hs=homographies, frame_info=frame_info, mapping_quality=mapping_quality,
                raw_visibility=raw_visibility, track_origins=track_origins, state=state)


def _shot_mapping(shot, cfg):
    if shot["kind"] != shot_timeline.WIDE:
        return None
    calibration = shot["calibration"]
    return _PitchMapping(np.asarray(calibration["homography"], dtype=float),
                         {anchor["source_frame"]: anchor for anchor in shot["calibration_keyframes"]},
                         dict(cfg, start=calibration["source_frame"]))


def _read_ball_heights(path, source_hash, schedule, image_size, inputs):
    digest, stamp = _fingerprint(path, "reviewed ball heights")
    data = _config_object(load_json(path), "Reviewed ball heights")
    if data.get("schema_version") != 1 or data.get("source_video_sha256") != source_hash:
        raise ValueError("Reviewed ball heights must use schema 1 and match the source video SHA-256")
    heights = {}
    for key, record in _config_object(data.get("frames"), "Reviewed ball height frames").items():
        if not key.isascii() or not key.isdecimal() or str(int(key)) != key or int(key) not in schedule:
            raise ValueError(f"Ball height review must refer to a sampled source frame, got {key!r}")
        record = _config_object(record, f"Ball height at source frame {key}")
        height = record.get("height_status")
        if height not in ("grounded", "airborne"):
            raise ValueError(f"Expected grounded or airborne ball height at source frame {key}")
        (center,) = _landmark_array([record.get("center_px")], f"Ball height centre at source frame {key}")
        if np.any(center < 0) or np.any(center >= image_size):
            raise ValueError(f"Reviewed ball centre is outside the source image at frame {key}")
        heights[int(key)] = (height, center)
    inputs["reviewed ball heights"] = path, stamp
    return heights, digest


def _crop_ball_detections(model, frame, bounds, settings):
    left, top, right, bottom = bounds
    crop = frame[top:bottom, left:right]
    limits = (right - left, bottom - top) * 2
    origin = (left, top) * 2
    detections = []
    for item in _raw_detections(model, crop, settings):
        if item["class_id"] != ball_tracking.BALL_CLASS_ID or not settings["conf"] <= item["confidence"] <= 1:
            continue
        if not np.isfinite(item["xyxy"]).all():
            continue
        x1, y1, x2, y2 = np.clip(item["xyxy"], 0, limits) + origin
        if x1 < x2 and y1 < y2:
            detections.append(dict(item, xyxy=[x1, y1, x2, y2]))
    return detections


@contextmanager
def _ball_crop_retry(cfg, identity, image_size, inputs, settings):
    path, stamp = _verified_local_clip(cfg, identity["source_video_sha256"])
    if stamp is not None:
        inputs["ball crop local video cache"] = path, stamp
    weights = _weights_file(cfg.get("weights", DEFAULT_WEIGHTS))
    digest, stamp = _fingerprint(weights, "ball crop detector weights")
    if digest != identity["weights_sha256"]:
        raise ValueError("Ball crop detector weights do not match the saved full-frame cache")
    inputs["ball crop detector weights"] = weights, stamp
    with _open_scheduled_clip(cfg, path) as capture:
        decoded = _decode_schedule(capture, _source_frame_schedule(cfg))
        model = None

        def retry(source_frame, predicted):
            nonlocal model
            bounds = ball_tracking.crop_bounds(predicted, image_size)
            if bounds is None:
                return None
            for index, image in decoded:
                if image is None or index >= source_frame:
                    break
            else:
                raise IncompleteProcessingError(f"Video ended before ball crop at source frame {source_frame}")
            if index != source_frame or image is None:
                raise IncompleteProcessingError(f"Could not decode ball crop at source frame {source_frame}")
            if model is None:
                model = get_model(str(weights))
                if model.names.get(ball_tracking.BALL_CLASS_ID) != "sports ball":
                    raise ValueError("Ball crop retry requires COCO sports ball class 32")
            return _crop_ball_detections(model, image, bounds, settings)

        yield retry


def _analyze_ball(cfg, work, detections, source, inputs, log):
    with _open_video(source) as (capture, _, _):
        image_size = tuple(int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    if min(image_size) <= 0:
        raise ValueError("Invalid video dimensions for ball tracking")
    heights, height_hash = {}, None
    height_path = cfg["ball_tracking"].get("height_annotations")
    if height_path is not None:
        heights, height_hash = _read_ball_heights(
            height_path, detections["source_video_sha256"], _source_frame_schedule(cfg), image_size, inputs,
        )
    log("Loading sports-ball detections.")
    status, cache = run_detection(cfg, work / "ball-detections", log=log, class_id=ball_tracking.BALL_CLASS_ID)
    if status != "complete":
        raise IncompleteProcessingError(f"Ball detection incomplete. Saved chunks are in {cache}. "
                                        "Rerun with the same config and output directory to resume.")
    _, identity, _ = _detection_catalog(cache)
    if any(identity[key] != detections[key] for key in ("source_video_sha256", "weights_sha256", "sampling")):
        raise ValueError("Ball detections and player detections must use the same video, weights, and source frames")
    records = list(iter_cached_detections(cache))
    settings = dict(identity["detector"], imgsz=min(identity["detector"]["imgsz"], ball_tracking.CROP_POLICY["max_imgsz"]))
    enabled = cfg["ball_tracking"].get("crop_retry", False)
    context = _ball_crop_retry(cfg, identity, image_size, inputs, settings) if enabled else nullcontext()
    rows = []
    with context as retry:
        for shot, group in shot_timeline.split_frames(records, cfg.get("shots", ())):
            if shot is None or shot["kind"] == shot_timeline.WIDE:
                rows.extend(ball_tracking.associate(group, image_size, retry=retry))
            else:
                rows.extend(dict(source_frame=row["source_frame"], timestamp_s=row["timestamp_s"],
                                 observation_status="excluded", position=None, detection_confidence=None,
                                 contact_y=None) for row in group)
    provenance = {
        "schema_version": 1, "detection_cache_key": cache.name, "detector": identity["detector"],
        "weights_sha256": identity["weights_sha256"], "image_size_px": list(image_size),
        "association": ball_tracking.POLICY, "height_annotations_sha256": height_hash,
    }
    if enabled:
        attempts = sum(row.get("retry_attempted", False) for row in rows)
        accepted = sum(row.get("detection_source") == "crop_retry" for row in rows)
        provenance["crop_retry"] = dict(policy=ball_tracking.CROP_POLICY, detector=settings,
                                        extra_detector_calls=attempts, accepted_observations=accepted)
        log(f"Ball crop retry accepted {accepted} observations in {attempts} extra detector calls.")
    return rows, heights, provenance


def _write_ball_csv(path, rows, heights, matrices, quality, pitch, *, shots=(), crop_retry=False):
    buffer = io.StringIO(newline="")
    columns = (*ball_tracking.COLUMNS, *shot_timeline.CSV_COLUMNS) if shots else ball_tracking.COLUMNS
    if crop_retry:
        columns = (*columns, *ball_tracking.RETRY_COLUMNS)
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    shot_by_frame = shot_timeline.by_frame(shots, (row["source_frame"] for row in rows))
    for offset, row in enumerate(rows):
        frame = row["source_frame"]
        position = row["position"]
        height, mapped = "unknown", None
        review = heights.get(frame)
        if (review is not None and row["observation_status"] == "observed"
                and np.linalg.norm(position - review[1]) <= ball_tracking.POLICY["height_match_px"]):
            height = review[0]
        if height == "grounded" and quality[str(frame)]["status"] in {"calibrated", "accepted"}:
            matrix = matrices.get(offset)
            if _has_pitch_transform(matrix):
                projected, valid, _ = _warp_points(matrix, [[position[0], row["contact_y"]]])
                if valid[0] and (projected[0] >= 0).all() and (projected[0] <= pitch).all():
                    mapped = projected[0]
        writer.writerow({
            "source_frame": frame, "timestamp_s": row["timestamp_s"],
            "image_x_px": position[0] if position is not None else None,
            "image_y_px": position[1] if position is not None else None,
            "detection_confidence": row["detection_confidence"], "observation_status": row["observation_status"],
            "height_status": height, "pitch_x_m": mapped[0] if mapped is not None else None,
            "pitch_y_m": mapped[1] if mapped is not None else None,
            **(shot_timeline.csv_fields(shot_by_frame[frame]) if shots else {}),
            **(dict(detection_source=row.get("detection_source"), retry_attempted=int(row.get("retry_attempted", False)))
               if crop_retry else {}),
        })
    _atomic_write(str(path), lambda handle: handle.write(buffer.getvalue().encode("utf-8")))


def _remove_previous_ball_export(output):
    path = output / "ball.csv"
    if not path.is_file():
        return
    try:
        saved = load_json(output / "run.json")["files"]["ball.csv"]["sha256"]
        digest, _ = _fingerprint(path, "previous ball export")
    except (KeyError, OSError, TypeError, ValueError):
        return
    if saved == digest:
        path.unlink()


def analyze_clip(config_path, output_dir, *, log=print):
    """Run the shared CLI and Colab workflow and return paths to the saved artifacts."""
    cfg, work, cache_dir, tracker_path = _analyzer_inputs(config_path, output_dir, log)
    _, detection_identity, _ = _detection_catalog(cache_dir)
    source = Path(cfg["drive_clip"]).resolve()
    source_hash, source_stamp = _fingerprint(source, "source video")
    if source_hash != detection_identity["source_video_sha256"]:
        raise IncompleteProcessingError("Source video changed after detection. Rerun with the intended clip.")
    tracker_hash, tracker_stamp = _fingerprint(tracker_path, "tracker YAML")
    inputs = {"source video": (source, source_stamp), "tracker YAML": (tracker_path, tracker_stamp)}
    ball = None if cfg.get("ball_tracking") is None else _analyze_ball(cfg, work, detection_identity, source, inputs, log)

    log("Replaying ByteTrack and mapping players to the pitch.")
    replayed = replay_tracks(cache_dir, tracker_path, shots=cfg.get("shots", ()), video_path=source)
    kmeans, _ = _fit_cached_team_clusters(cfg, cache_dir, log)
    checkpoint = _project_replayed_tracks(cfg, cache_dir, replayed, kmeans)
    identity = _run_identity(cfg, np.asarray(cfg["H0"]), kmeans, cfg["team_map"], source_hash)
    identity.update({
        "detector weights": detection_identity["weights_sha256"],
        "tracker YAML": tracker_hash,
        "processing mode": "cached ByteTrack replay",
        "detection cache key": cache_dir.name,
    })
    checkpoint.update(schema_version=CHECKPOINT_SCHEMA_VERSION, run_identity=identity)
    run_dir = work / "tracking" / _identity_key(identity)
    _verify_input_files(inputs, run_dir)
    checkpoint_dir = run_dir / "checkpoints"
    with _chunk_write_lock(checkpoint_dir):
        save_pickle(checkpoint, str(checkpoint_dir / "ckpt_000000.pkl"))

    output = Path(output_dir)
    with tempfile.TemporaryDirectory(dir=work, prefix="export-") as temporary:
        log("Writing tracks, movement stats, and the synchronized minimap.")
        staging = Path(temporary)
        files = export_run(cfg, run_dir, staging)
        files["minimap"] = render_minimap(cfg, files["tracks"], staging / "minimap.mp4")
        manifest = load_json(files["run"])
        video_hash, _ = _fingerprint(files["minimap"], "minimap video")
        manifest["files"]["minimap.mp4"] = {"sha256": video_hash}
        if ball is not None:
            rows, heights, provenance = ball
            files["ball"] = staging / "ball.csv"
            _write_ball_csv(files["ball"], rows, heights, checkpoint["Hs"], manifest["mapping_quality"],
                            _pitch_dimensions(cfg["pitch"]), shots=cfg.get("shots", ()),
                            crop_retry="crop_retry" in provenance)
            digest, _ = _fingerprint(files["ball"], "ball export")
            manifest["files"]["ball.csv"] = {"sha256": digest, "rows": len(rows)}
            manifest["provenance"]["ball_tracking"] = provenance
        save_json(manifest, str(files["run"]))
        _verify_input_files(inputs, run_dir)

        outputs = {name: output / path.name for name, path in files.items()}
        with _chunk_write_lock(output):
            if ball is None:
                _remove_previous_ball_export(output)
            for name, path in files.items():
                if name != "run":
                    os.replace(path, outputs[name])
            os.replace(files["run"], outputs["run"])
    return outputs

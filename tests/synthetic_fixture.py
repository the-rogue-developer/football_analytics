"""Reusable video and track fixtures that do not load a detector or model weights."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd


CLIP_FPS = 2
# Wide brightness steps keep frame indices distinguishable after MJPEG compression.
FRAME_LEVELS = (32, 80, 128, 176, 224)
FRAME_COUNT = len(FRAME_LEVELS)
FRAME_TIMESTAMPS_S = tuple(index / CLIP_FPS for index in range(FRAME_COUNT))


def write_frame_clip(directory: Path, *, fps=CLIP_FPS) -> Path:
    """Write the numbered frames to an existing temporary directory."""
    path = directory / "five_frames.avi"
    width, height = 64, 48
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
    )
    try:
        if not writer.isOpened():
            raise RuntimeError("Could not open the MJPEG writer for the fixture clip")
        for level in FRAME_LEVELS:
            frame = np.full((height, width, 3), level, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def _track_rows(
    source_frames: tuple[int, ...], pitch_x_m: tuple[float, ...]
) -> pd.DataFrame:
    frames = np.array(source_frames, dtype=np.int64)
    return pd.DataFrame(
        {
            "source_frame": frames,
            "timestamp_s": frames / CLIP_FPS,
            "track_id": np.ones(len(frames), dtype=np.int64),
            "team": pd.array(["barca"] * len(frames), dtype="string"),
            "pitch_x_m": np.array(pitch_x_m, dtype=np.float64),
            "pitch_y_m": np.full(len(frames), 15.0),
        }
    )


def make_track_cases() -> dict[str, pd.DataFrame]:
    """Return fresh pitch-metre rows for each movement case."""
    return {
        # 2 m/s over the five-frame clip, also usable with every other row.
        "constant_speed": _track_rows(tuple(range(FRAME_COUNT)), (10, 11, 12, 13, 14)),
        # Two 2 m segments with a 9-second gap and a 38 m jump between observations.
        # This case extends beyond the short video and is for stats-only tests.
        "long_gap": _track_rows((0, 1, 2, 20, 21, 22), (10, 11, 12, 50, 51, 52)),
        "empty": _track_rows((), ()),
    }

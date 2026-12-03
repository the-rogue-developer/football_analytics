"""Rebuild the local hard-cut review footage from its edit decision list."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2


EDITS = (
    ("SNGS-090/SNGS-090.mp4", 210, 326, "wide", None),
    ("SNGS-045/SNGS-045.mp4", 248, 292, "close_up", (340, 340, 1300, 880)),
    ("ISSIA-CNR-S1-C3/Film Role-0 ID-3 T-2 m00s00-000-m00s00-185.avi", 95, 170, "wide", None),
    ("SNGS-090/SNGS-090.mp4", 210, 239, "replay", None),
)
FPS = 25
SIZE = (960, 540)
PAN = [17, 90]


def fingerprint(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare(inputs, video):
    video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    cuts, shots, digests, written = [], [], {}, 0
    try:
        if not writer.isOpened():
            raise OSError(f"Could not open edited clip for writing: {video}")
        for name, start, stop, kind, crop in EDITS:
            path = inputs / name
            if name not in digests:
                digests[name] = fingerprint(path)
            if written:
                cuts.append(written)
            shots.append(dict(start_source_frame=written, kind=kind, original_video=name,
                              original_start_frame=start, original_stop_exclusive=stop, crop_xyxy=crop))
            cap = cv2.VideoCapture(str(path))
            try:
                if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != FPS:
                    raise ValueError(f"Expected video at 25 FPS: {path}")
                for index in range(stop):
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"Could not decode {path} at frame {index}")
                    if index < start:
                        continue
                    if crop:
                        left, top, right, bottom = crop
                        frame = frame[top:bottom, left:right]
                    writer.write(cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA))
                    written += 1
            finally:
                cap.release()
    finally:
        writer.release()
    return dict(schema_version=1, source_video_sha256=fingerprint(video), source_fps=FPS, frame_count=written,
                match_tolerance_frames=1, cut_source_frames=cuts, pan_source_frames=PAN, shots=shots,
                input_sha256=digests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    labels = prepare(args.inputs, args.video)
    args.labels.write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

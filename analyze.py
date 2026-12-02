"""Command-line entry point for the shared clip analyzer."""

import argparse

import cv2

import pipeline


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze a tactical-camera clip and render a minimap.")
    parser.add_argument("config", help="Path to the clip JSON config")
    parser.add_argument("output_dir", help="Directory for analysis artifacts and resumable detection chunks")
    args = parser.parse_args(argv)
    try:
        files = pipeline.analyze_clip(args.config, args.output_dir)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Rerun with the same config and output directory to resume detection.\n")
    except (ValueError, OSError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"error: {exc}\n")
    for name, path in files.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

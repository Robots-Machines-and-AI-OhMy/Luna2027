"""Watch an MLP checkpoint drive a rover."""

import argparse
from pathlib import Path

from Simulation.runRover import run
from Simulation._support.recording import VIDEO_SIZE, VideoRecorder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="GRU or feed-forward MLP checkpoint.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--record", type=Path, metavar="PATH", help=f"Record the viewer to a {VIDEO_SIZE[1]}p MP4")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if args.record:
        if args.record.suffix.lower() != ".mp4":
            parser.error("--record needs an .mp4 path")
        if args.record.exists():
            parser.error(f"Recording already exists: {args.record}")

    recorder = VideoRecorder(args.record) if args.record else None
    try:
        run(args.device, 1, "newton_gl", load=args.checkpoint, training=False, recorder=recorder)
    except (ValueError, FileExistsError) as error:
        parser.exit(1, f"{error}\n")
    finally:
        if recorder:
            recorder.close()


if __name__ == "__main__":
    main()

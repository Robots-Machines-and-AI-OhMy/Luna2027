"""Train the rover's MLP policy."""

import argparse
from pathlib import Path

from Simulation.runRover import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--model", choices=["mlp"], default="mlp")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--viz", choices=["none"], default="none",
                        help="Training is headless. Use viewRover.py to visualize a checkpoint.")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--gru", action=argparse.BooleanOptionalAction, default=True,
                        help="Use GRU memory for a new model (default).")
    parser.add_argument("--load", type=Path, help="Resume with the architecture saved in the checkpoint.")
    args = parser.parse_args()
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.device == "cpu" and args.num_envs != 1:
        parser.error("CPU mode supports one rover")
    if args.load and not args.load.is_file():
        parser.error(f"Checkpoint not found: {args.load}")

    run(args.device, args.num_envs, args.viz, load=args.load, save=args.save, gru=args.gru)


if __name__ == "__main__":
    main()

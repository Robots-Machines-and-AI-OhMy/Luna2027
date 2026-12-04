"""Launch rover training from the repository root."""

from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    project = Path(__file__).resolve().parent / "RoverSimulationAndTraining"
    try:
        result = subprocess.run(
            ["uv", "run", "trainRover.py", *sys.argv[1:]], cwd=project, check=False
        )
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    raise SystemExit(result.returncode)

"""Launch rover training from the repository root."""

from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    project = Path(__file__).resolve().parent / "RoverSimulationAndTraining"
    try:
        result = subprocess.run(
            ["uv", "run", "--project", str(project), str(project / "trainRover.py"), *sys.argv[1:]],
            check=False,
        )
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    raise SystemExit(result.returncode)

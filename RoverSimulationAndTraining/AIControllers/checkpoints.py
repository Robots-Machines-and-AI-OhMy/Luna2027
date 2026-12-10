"""Checkpoint identification and atomic publishing for rover models."""

from pathlib import Path
from tempfile import NamedTemporaryFile

MODELS = ("mlp", "gru", "transformer")
FORMAT = "rover_navigation_v2"


def checkpoint_model(checkpoint):
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a rover checkpoint dictionary.")
    if checkpoint.get("format") != FORMAT:
        raise ValueError("This checkpoint uses a different rover architecture. Train a new model with this version.")
    backend = checkpoint.get("backend")
    if backend not in MODELS:
        raise ValueError(f"Unknown rover model in checkpoint: {backend}")
    return backend


def load_checkpoint(path, model=None):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    actual = checkpoint_model(checkpoint)
    if model is not None and model != actual:
        raise ValueError(f"{path} was saved for --model {actual}, but --model {model} was selected.")
    return checkpoint


def publish(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(folder, checkpoint):
    import torch

    snapshot = folder / f"{checkpoint['backend']}{checkpoint['updates']}.pt"
    publish(snapshot, lambda path: torch.save(checkpoint, path))
    return snapshot

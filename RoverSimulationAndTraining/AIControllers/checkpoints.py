"""Checkpoint identification and atomic publishing for both rover models."""

import shutil
from tempfile import NamedTemporaryFile

import torch


MODELS = ("mlp", "gru")
FORMAT = "rover_navigation_v1"


def checkpoint_model(checkpoint):
    if checkpoint.get("format") == FORMAT and checkpoint.get("backend") in MODELS:
        return checkpoint["backend"]
    if checkpoint.get("format") == "rgb_depth_mlp" and checkpoint.get("gru") is True:
        return "gru"
    if {"camera", "value_camera", "map", "value_map", "model", "value", "log_std"} <= checkpoint.keys():
        return "mlp"
    raise ValueError("Checkpoint is not a supported local-map MLP or GRU checkpoint.")


def load_checkpoint(path, model=None):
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
    snapshot = folder / f"update-{checkpoint['updates']:08d}.pt"
    publish(snapshot, lambda path: torch.save(checkpoint, path))
    publish(folder / "latest.pt", lambda path: shutil.copyfile(snapshot, path))
    return snapshot

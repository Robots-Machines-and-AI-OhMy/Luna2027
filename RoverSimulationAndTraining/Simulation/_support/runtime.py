"""Configure the process before importing Isaac Lab or initializing Warp."""

import os
import subprocess
import sys


def configure_runtime(device):
    os.environ["LIVESTREAM"] = "0"
    if device == "cpu":
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
            # Windows native libraries can retain the process-start environment.
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", NVIDIA_VISIBLE_DEVICES="void")
            raise SystemExit(subprocess.call([sys.executable, *sys.orig_argv[1:]], env=environment))
        os.environ["NVIDIA_VISIBLE_DEVICES"] = "void"

    import torch
    import warp as wp

    if device == "cuda":
        if torch.version.cuda is None:
            raise RuntimeError(
                "This PyTorch build has no CUDA support. The uv project installs CUDA PyTorch on Windows and Linux."
            )
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot see a CUDA GPU. Check the NVIDIA driver and CUDA_VISIBLE_DEVICES.")
        device = "cuda:0"
    wp.init()
    if device == "cpu":
        verify_cpu_runtime()
    elif not wp.is_cuda_available():
        raise RuntimeError("Warp cannot see a CUDA GPU. Check the NVIDIA driver and CUDA_VISIBLE_DEVICES.")
    wp.set_device(device)
    return device


def verify_cpu_runtime():
    """Check that no CUDA devices are visible to PyTorch or Warp."""
    import torch
    import warp as wp

    if torch.cuda.is_available() or wp.is_cuda_available():
        raise RuntimeError("CUDA is visible during CPU-only execution.")

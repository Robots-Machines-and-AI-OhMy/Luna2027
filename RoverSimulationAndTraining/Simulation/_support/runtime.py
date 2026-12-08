import os
import subprocess
import sys


def configure_runtime(device):
    os.environ["LIVESTREAM"] = "0"
    if device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        # Windows graphics libraries read these settings at process startup.
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", NVIDIA_VISIBLE_DEVICES="void")
        raise SystemExit(subprocess.call([sys.executable, *sys.orig_argv[1:]], env=env))

    import torch
    import warp

    warp.init()
    if device == "cuda":
        if not (torch.cuda.is_available() and warp.is_cuda_available()):
            raise RuntimeError("CUDA is unavailable to PyTorch or Warp")
        device = "cuda:0"
    elif torch.cuda.is_available() or warp.is_cuda_available():
        raise RuntimeError("CUDA is visible during CPU-only execution")
    warp.set_device(device)
    return device

import ctypes
import os
from pathlib import Path
import sys


_mesa_handles = []


def prepare_software_opengl():
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["GALLIUM_DRIVER"] = "llvmpipe"
    if sys.platform == "win32" and not _mesa_handles:
        mesa = Path(sys.prefix) / "mesa" / "x64"
        library = mesa / "opengl32.dll"
        if not library.is_file():
            raise RuntimeError("Run uv run Simulation/setup.py to install the CPU viewer")
        _mesa_handles.append(os.add_dll_directory(str(mesa)))
        _mesa_handles.append(ctypes.WinDLL(str(library)))
        os.environ["PATH"] = str(mesa) + os.pathsep + os.environ.get("PATH", "")

    import pyglet
    pyglet.options["shadow_window"] = False


def close_windows():
    from pyglet import app

    for window in list(app.windows):
        window.close()
    if "imgui_bundle" in sys.modules:
        from imgui_bundle import imgui, implot

        for library in (implot, imgui):
            if library.get_current_context() is not None:
                library.destroy_context()

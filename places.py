"""Where things are on this computer, and the few calls that differ between macOS and Windows."""
import glob
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAC, WINDOWS = sys.platform == "darwin", sys.platform == "win32"


def python(venv):
    return Path(venv) / ("Scripts/python.exe" if WINDOWS else "bin/python")


def blender():
    """MAKE3D_BLENDER wins, then the usual install folder, then the PATH."""
    if os.environ.get("MAKE3D_BLENDER"):
        return os.environ["MAKE3D_BLENDER"]
    if MAC:
        return "/Applications/Blender.app/Contents/MacOS/Blender"
    found = []
    for base in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        if os.environ.get(base):
            found += glob.glob(os.path.join(os.environ[base], "Blender Foundation", "Blender *", "blender.exe"))
            found += glob.glob(os.path.join(os.environ[base], "Steam", "steamapps", "common", "Blender", "blender.exe"))

    def version(path):
        digits = "".join(c if c.isdigit() else " " for c in Path(path).parent.name).split()
        return [int(d) for d in digits]

    return max(found, key=version) if found else shutil.which("blender")


def swap(source, target):
    """os.replace, but patient: Windows refuses while the other program has the file open."""
    for attempt in range(100):
        try:
            return os.replace(source, target)
        except PermissionError:
            if attempt == 99:
                raise
            time.sleep(0.03)

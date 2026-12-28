"""make3d on Windows: the same job as the make3d script on a Mac. Started by make3d.cmd."""
import argparse
import ctypes
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from places import ROOT, blender

HUNYUAN = ROOT / "weights" / "hunyuan3d-2.1-mlx"
CARVER = ROOT / "weights" / "direct3d-v3-1.1-mlx"
DINO = ROOT / "weights" / "dinov3-vith16plus" / "model.safetensors"
SHAPE = ("dit", "vae", "image_encoder")
PAINT = ("paint_unet", "paint_vae", "paint_dino", "paint_clip", "realesrgan_x4plus")


def ready(folder, names):
    return all((folder / f"{name}.safetensors").is_file() for name in names)


def choose():
    import tkinter
    from tkinter import filedialog
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    return filedialog.askopenfilename(title="Choose a picture to turn into 3D", filetypes=[
        ("Pictures", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.avif"), ("All files", "*.*")])


def main():
    parser = argparse.ArgumentParser(prog="make3d", description="One picture in, a 3D object in a live Blender window out.")
    parser.add_argument("picture", nargs="?", help="leave it out to get a file picker")
    parser.add_argument("--fast", action="store_true", help="less detail, quicker")
    parser.add_argument("--ultra", action="store_true", help="the finest detail, much slower")
    parser.add_argument("--no-detail", action="store_true", help="skip the fine detail step")
    parser.add_argument("--no-color", action="store_true", help="shape only")
    parser.add_argument("--best", type=int, metavar="N", help="make N versions and keep the best match")
    parser.add_argument("--seed", type=int, metavar="N", help="another guess at the hidden sides")
    args = parser.parse_args()

    program = blender()
    if not program or not Path(program).is_file():
        sys.exit("Blender was not found. Install it from https://www.blender.org/download/ "
                 "or put the path to blender.exe in MAKE3D_BLENDER.")
    if not ready(HUNYUAN, SHAPE):
        sys.exit("The AI model is not fully downloaded yet. Run setup.cmd again; it continues where it stopped.")
    flags = ["--fast"] if args.fast else []
    if args.no_color or not ready(HUNYUAN, PAINT):
        if not args.no_color:
            print("The colour model is not downloaded, so this makes the shape only.")
        flags.append("--no-color")
    detail = 0 if args.no_detail else 1536 if args.ultra else 512 if args.fast else 1024
    if detail:
        sizes = (1024, 1536) if detail == 1536 else (detail,)
        if ready(CARVER, [f"shape_transformers_{size}" for size in sizes]) and DINO.is_file():
            flags += ["--detail", str(detail)]
        else:
            print("The fine detail model is not downloaded, so this skips that step.")
    for name in ("best", "seed"):
        if getattr(args, name) is not None:
            flags += [f"--{name}", str(getattr(args, name))]

    picture = args.picture or choose()
    if not picture:
        return
    picture = Path(picture).resolve()
    if not picture.is_file():
        sys.exit(f"No such picture: {picture}")
    name = re.sub(r"[^A-Za-z0-9_-]", "_", picture.stem)[:60]
    job = Path(os.environ.get("MAKE3D_OUT") or Path.home() / "make3d") / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    job.mkdir(parents=True)

    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no sleeping halfway through
    with open(job / "worker.log", "w", encoding="utf-8") as log, open(job / "blender.log", "w", encoding="utf-8") as seen:
        worker = subprocess.Popen([sys.executable, "-u", str(ROOT / "worker.py"), str(job), str(picture), *flags],
                                  stdout=log, stderr=subprocess.STDOUT)
        print(f"Working on {picture.name}. Files: {job}")
        try:
            subprocess.run([program, "--factory-startup", "--window-maximized", "--python", str(ROOT / "live.py"),
                            "--", str(job), name, str(worker.pid)], stdout=seen, stderr=subprocess.STDOUT)
        finally:  # closing Blender ends the job, the detail step it started included
            if worker.poll() is None:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(worker.pid)], capture_output=True)
    if (job / f"{name}.blend").exists():
        print(f"Saved: {job / (name + '.blend')} and model.glb")
    else:
        print(f"Not finished. What happened is in {job / 'worker.log'}")


if __name__ == "__main__":
    main()

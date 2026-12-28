"""Resumable model download: each file continues from its last byte and is checked by SHA-256."""
import hashlib, json, subprocess, sys, time, urllib.request
from pathlib import Path

DETAIL = "--detail" in sys.argv  # the Direct3D-V3 refiner instead of Hunyuan3D
REPO = "dgrauet/direct3d-v3-1.1-mlx" if DETAIL else "dgrauet/hunyuan3d-2.1-mlx"
DEST = Path(__file__).resolve().parent / "weights" / REPO.split("/")[1]
# Shape first, so --no-color works before the painter has arrived.
ORDER = ["dit", "vae", "image_encoder", "paint_unet", "paint_dino", "paint_clip", "paint_vae", "realesrgan_x4plus"]
if DETAIL:
    ORDER = ["shape_transformers_512", "shape_transformers_1024", "shape_transformers_1536"]


def listing():
    while True:
        try:
            with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}?blobs=true", timeout=30) as r:
                info = json.load(r)
            return info["sha"], {f["rfilename"]: f for f in info["siblings"]}
        except OSError as error:
            print("waiting for internet:", error, flush=True)
            time.sleep(20)


def cutout():
    """The background remover, for Windows only; Macs have one built in."""
    from cutout import MODEL
    url = f"https://github.com/danielgatis/rembg/releases/download/v0.0.0/{MODEL.name}"
    good = "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333"
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    part = MODEL.with_suffix(".part")
    while not MODEL.exists():
        if subprocess.run(["curl", "-fL", "-sS", "-C", "-", "--connect-timeout", "30", "-o", str(part), url]).returncode:
            time.sleep(10)
            continue
        if hashlib.sha256(part.read_bytes()).hexdigest() == good:
            part.rename(MODEL)
        else:
            part.unlink()
    print("background remover: verified", flush=True)


def main():
    if "--cutout" in sys.argv:
        return cutout()
    DEST.mkdir(parents=True, exist_ok=True)
    revision, files = listing()
    names = [f"{n}.safetensors" for n in ORDER]
    names += [n for n in files if n not in names and not n.startswith(".")]
    if "--shape" in sys.argv:
        names = [f"{n}.safetensors" for n in ORDER[:3]]
    total = sum(files[n]["size"] for n in names)
    for name in names:
        final, part, size = DEST / name, DEST / f"{name}.part", files[name]["size"]
        if final.exists() and final.stat().st_size == size:
            continue
        final.parent.mkdir(parents=True, exist_ok=True)
        while True:
            have = part.stat().st_size if part.exists() else 0
            if have < size:
                print(f"{name}: {have / 1e9:.2f} of {size / 1e9:.2f} GB", flush=True)
                subprocess.run(["curl", "-fL", "-sS", "-C", "-", "--connect-timeout", "30", "--speed-limit", "1000",
                                "--speed-time", "60", "-o", str(part),
                                f"https://huggingface.co/{REPO}/resolve/{revision}/{name}"])
                if not part.exists() or part.stat().st_size < size:
                    time.sleep(10)
                    continue
            expected = (files[name].get("lfs") or {}).get("sha256")
            if expected:
                with part.open("rb") as f:
                    good = hashlib.file_digest(f, "sha256").hexdigest() == expected
            else:
                good = part.stat().st_size == size
            if good:
                part.rename(final)
                print(f"{name}: verified", flush=True)
                break
            print(f"{name}: damaged, starting it again", flush=True)
            part.unlink()
    print(f"DOWNLOAD_COMPLETE {total / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()

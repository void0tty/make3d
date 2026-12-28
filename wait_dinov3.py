"""Waits for the Hugging Face login and Meta's approval, then downloads the DINOv3 encoder."""
import time
from pathlib import Path
from huggingface_hub import auth_check, get_token, hf_hub_download

REPO = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
DEST = Path(__file__).resolve().parent / "weights" / "dinov3-vith16plus"
last = None
while True:
    if not get_token():
        now = "waiting for login"
    else:
        try:
            auth_check(REPO)
            for name in ("LICENSE.md", "config.json", "preprocessor_config.json", "model.safetensors"):
                print("downloading", name, flush=True)
                hf_hub_download(REPO, name, local_dir=DEST)
            print("DINOV3_READY", flush=True)
            break
        except Exception as error:
            now = f"waiting for approval ({type(error).__name__})"
    if now != last:
        print(time.strftime("%H:%M"), now, flush=True)
        last = now
    time.sleep(20 if "login" in now else 120)

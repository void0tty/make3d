"""Foreground mask without Apple Vision, for Windows: BiRefNet (MIT) on the processor."""
import numpy as np
from PIL import Image

from places import ROOT

MODEL = ROOT / "weights" / "birefnet" / "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx"


def mask(image):
    import onnxruntime

    if not MODEL.exists():
        raise RuntimeError("The background remover is not downloaded. Run setup.cmd again")
    session = onnxruntime.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    pixels = np.asarray(image.convert("RGB").resize((1024, 1024), Image.LANCZOS), np.float32) / 255
    pixels = (pixels - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    out = session.run(None, {session.get_inputs()[0].name: pixels.transpose(2, 0, 1)[None]})[0]
    alpha = 1 / (1 + np.exp(-np.clip(np.squeeze(out), -50, 50)))
    if alpha.max() < 0.5:
        return None
    return Image.fromarray((alpha * 255).round().astype(np.uint8)).resize(image.size, Image.LANCZOS)

"""FBCNN compression-artifact removal run at the source resolution, before upscaling.

Upscalers reproduce (and sharpen) JPEG/codec blocking and ringing, so the frame is cleaned first.
Weights live in weights/restore: `fbcnn_color.pth` from the FBCNN v1.0 release, exported by
scripts/export_onnx.py to `fbcnn_color_fp32.onnx` / `fbcnn_color_fp16.onnx`.
"""

import os

import numpy as np
import torch

from core.models.weights import weights_directory

RESTORE_MODES = ("off", "auto", "manual")
STRENGTH_INPUT = "strength"
# FBCNN keeps 64-channel tensors at the input resolution. The generic DirectML limit (weights.py,
# calibrated on RRDBNet) would allow 4K in one tile, but a failure there leaves the process without
# a usable DirectML device, so FBCNN keeps a 2.8x margin: up to 1440p is one tile, 4K is 3 strips.
_MAX_TILE_PIXELS = 2560 * 1440
_TILE = 960
_TILE_PAD = 32
# Three 2x downsamplings.
_SIZE_MULTIPLE = 8


def restore_directory():
    return weights_directory() / "restore"


def restoration_model():
    """FBCNN ONNX file used for artifact removal (FP16 preferred), or None when not exported."""
    folder = restore_directory()
    if not folder.is_dir():
        return None
    candidates = sorted(
        folder.glob("fbcnn*.onnx"),
        key=lambda path: (not path.stem.endswith("_fp16"), path.name),
    )
    return candidates[0] if candidates else None


def export_fbcnn(pth_path):
    """Export an FBCNN checkpoint to FP32 + FP16 ONNX next to it (skips files already present)."""
    from core.models.fbcnn_arch import FBCNN

    base = os.path.splitext(pth_path)[0]
    state = torch.load(pth_path, map_location="cpu", weights_only=True)
    for fp16 in (False, True):
        out_path = base + ("_fp16" if fp16 else "_fp32") + ".onnx"
        if os.path.exists(out_path):
            continue
        model = FBCNN().eval()
        model.load_state_dict(state, strict=True)
        dtype = torch.float16 if fp16 else torch.float32
        model = model.to(dtype)
        image = torch.rand(1, 3, 64, 64, dtype=dtype)
        strength = torch.tensor([[-1.0]], dtype=torch.float32)
        with torch.no_grad():
            torch.onnx.export(
                model,
                (image, strength),
                out_path,
                input_names=["input", STRENGTH_INPUT],
                output_names=["output"],
                dynamic_axes={
                    "input": {2: "height", 3: "width"},
                    "output": {2: "out_height", 3: "out_width"},
                },
                opset_version=17,
                do_constant_folding=True,
            )
        print(f"ONNX export ({'fp16' if fp16 else 'fp32'}): "
              f"{os.path.basename(pth_path)} -> {os.path.basename(out_path)}")


def strength_value(mode, strength):
    """FBCNN strength input: 1 - QF/100 for manual strength 0..100, negative for auto."""
    if mode == "auto":
        return -1.0
    return max(0, min(100, int(strength))) / 100


def create_restorer(mode, strength, frame_size):
    """Build the DirectML FBCNN restorer for frames of `frame_size` (width, height)."""
    from core.models.onnx_realesrganer import OnnxRealESRGANer

    path = restoration_model()
    if path is None:
        raise FileNotFoundError(
            "Artifact removal needs weights/restore/fbcnn_color.pth exported with "
            "scripts/export_onnx.py."
        )
    value = np.array([[strength_value(mode, strength)]], dtype=np.float32)
    return OnnxRealESRGANer(
        scale=1,
        pth_path=str(path),
        tile=_TILE,
        tile_pad=_TILE_PAD,
        frame_size=frame_size,
        max_tensor_pixels=_MAX_TILE_PIXELS,
        extra_inputs={STRENGTH_INPUT: value},
        size_multiple=_SIZE_MULTIPLE,
    )

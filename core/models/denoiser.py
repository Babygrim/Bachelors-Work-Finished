"""FFDNet denoising at the source resolution (Restore tab, and before upscaling a photo).

Weights live in weights/restore: `ffdnet_color.pth` from the KAIR v1.0 release, exported by
scripts/export_onnx.py to `ffdnet_color_fp32.onnx` / `ffdnet_color_fp16.onnx`. Without them the
bilateral filter in core/processing/effects/filters.py is used instead.
"""

import os

import cv2
import numpy as np
import torch

from core.models.weights import weights_directory

DENOISE_MODES = ("off", "auto", "manual")
SIGMA_INPUT = "sigma"
# Manual noise levels (std in 8-bit levels); the network was trained on 0-75.
MAX_SIGMA = 50
# The widest tensor is 96 channels at half resolution, 24 values per input pixel (RRDBNet keeps 64
# at the output resolution): a 4K tile needs 0.4 GB in fp16, 0.8 GB in fp32.
_MAX_TILE_PIXELS = 3840 * 2160
_TILE = 1024
# Twelve 3x3 convolutions at half resolution see 24 px around every pixel.
_TILE_PAD = 32
_SIZE_MULTIPLE = 2


def denoiser_model():
    """FFDNet ONNX file (FP16 preferred), or None when not exported."""
    folder = weights_directory() / "restore"
    if not folder.is_dir():
        return None
    candidates = sorted(
        folder.glob("ffdnet*.onnx"),
        key=lambda path: (not path.stem.endswith("_fp16"), path.name),
    )
    return candidates[0] if candidates else None


def export_ffdnet(pth_path):
    """Export an FFDNet checkpoint to FP32 + FP16 ONNX next to it (skips files already present)."""
    from core.models.ffdnet_arch import FFDNet

    base = os.path.splitext(pth_path)[0]
    state = torch.load(pth_path, map_location="cpu", weights_only=True)
    for fp16 in (False, True):
        out_path = base + ("_fp16" if fp16 else "_fp32") + ".onnx"
        if os.path.exists(out_path):
            continue
        model = FFDNet().eval()
        model.load_state_dict(state, strict=True)
        dtype = torch.float16 if fp16 else torch.float32
        model = model.to(dtype)
        image = torch.rand(1, 3, 64, 64, dtype=dtype)
        sigma = torch.tensor([[15 / 255]], dtype=torch.float32)
        with torch.no_grad():
            torch.onnx.export(
                model,
                (image, sigma),
                out_path,
                input_names=["input", SIGMA_INPUT],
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


def noise_sigma(mode, strength, image):
    """Noise std (8-bit levels) to remove: estimated from `image` (uint8) or the manual value."""
    if mode == "auto":
        from core.processing.noise import estimate_noise_sigma

        return min(float(MAX_SIGMA), estimate_noise_sigma(image))
    return float(max(0, min(MAX_SIGMA, int(strength))))


def create_denoiser(sigma, frame_size):
    """Build the DirectML FFDNet denoiser for images of `frame_size` (width, height)."""
    from core.models.onnx_realesrganer import OnnxRealESRGANer

    path = denoiser_model()
    if path is None:
        raise FileNotFoundError(
            "Neural denoising needs weights/restore/ffdnet_color.pth exported with "
            "scripts/export_onnx.py."
        )
    return OnnxRealESRGANer(
        scale=1,
        pth_path=str(path),
        tile=_TILE,
        tile_pad=_TILE_PAD,
        frame_size=frame_size,
        max_tensor_pixels=_MAX_TILE_PIXELS,
        extra_inputs={SIGMA_INPUT: np.array([[sigma / 255]], dtype=np.float32)},
        size_multiple=_SIZE_MULTIPLE,
        # Replicating the edge column would turn its noise into streaks the network keeps as detail.
        border=cv2.BORDER_REFLECT_101,
    )

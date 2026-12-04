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
# Side of the crops the auto-strength probe looks at.
_PROBE_CROP = 512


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


def _probe_crops(image):
    """Centre crop and the centres of the four quadrants, up to _PROBE_CROP px, multiples of 8."""
    height, width = image.shape[:2]
    crop_w = min(_PROBE_CROP, width) // _SIZE_MULTIPLE * _SIZE_MULTIPLE
    crop_h = min(_PROBE_CROP, height) // _SIZE_MULTIPLE * _SIZE_MULTIPLE
    if crop_w == 0 or crop_h == 0:
        return []
    corners = {
        (
            min(max(0, round(width * fx - crop_w / 2)), width - crop_w),
            min(max(0, round(height * fy - crop_h / 2)), height - crop_h),
        )
        for fx, fy in ((0.5, 0.5), (0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))
    }
    return [image[y:y + crop_h, x:x + crop_w] for x, y in sorted(corners)]


def predict_strength(images):
    """FBCNN's own estimate of how compressed `images` (BGR uint8) are, as 1 - QF/100.

    Only the network's quality-prediction branch runs, on a few crops of every image; the median
    is used for the whole image or video. Letting the full model predict instead would judge
    every tile and frame separately and clean neighbouring tiles or consecutive frames with
    different strengths. Returns -1 (per-tile prediction) when the model has no such branch.
    """
    import onnx
    import onnxruntime as ort

    from core.models.onnx_io import INPUT_NAME, branch_with_image_input
    from core.models.onnx_runtime import INFERENCE_LOCK

    path = restoration_model()
    crops = [crop for image in images for crop in _probe_crops(image)]
    if path is None or not crops:
        return -1.0
    model = onnx.load(str(path))
    # FBCNN.forward feeds torch.where(strength < 0, predicted, strength) to the decoder.
    predicted = next((node.input[1] for node in model.graph.node if node.op_type == "Where"), None)
    if predicted is None:
        return -1.0
    options = ort.SessionOptions()
    crop_h, crop_w = crops[0].shape[:2]
    if all(crop.shape[:2] == (crop_h, crop_w) for crop in crops):
        options.add_free_dimension_override_by_name("height", crop_h)
        options.add_free_dimension_override_by_name("width", crop_w)
    model_bytes = branch_with_image_input(model, predicted)
    values = []
    with INFERENCE_LOCK:
        session = ort.InferenceSession(
            model_bytes,
            sess_options=options,
            providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        )
        for crop in crops:
            output = session.run(None, {INPUT_NAME: np.ascontiguousarray(crop)[None]})[0]
            values.append(float(np.asarray(output).reshape(-1)[0]))
    return float(np.clip(np.median(values), 0.0, 1.0))


def resolve_strength(mode, strength, samples=()):
    """Strength input for a restore pass: the manual slider, or one prediction over `samples`."""
    if mode == "auto":
        return predict_strength(samples)
    return strength_value(mode, strength)


def create_restorer(strength_input, frame_size):
    """Build the DirectML FBCNN restorer for frames of `frame_size` (width, height).

    `strength_input` comes from resolve_strength() (1 - QF/100, or -1 to predict per tile).
    """
    from core.models.onnx_realesrganer import OnnxRealESRGANer

    path = restoration_model()
    if path is None:
        raise FileNotFoundError(
            "Artifact removal needs weights/restore/fbcnn_color.pth exported with "
            "scripts/export_onnx.py."
        )
    value = np.array([[strength_input]], dtype=np.float32)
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

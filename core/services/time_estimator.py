"""Processing-time estimates for video upscaling and image jobs.

The video export (media_exporter.upscale_video_worker) runs three stages in parallel threads:
the reader decodes and temporal-denoises, the main thread runs artifact removal and the upscaler,
the writer resizes and feeds FFmpeg. A frame therefore costs as much as the slowest stage.
The stage costs below were measured on the development machine (i5-11400, RX 6700 XT, ONNX
Runtime DirectML, whole-frame tiles) in milliseconds per megapixel of the frame a stage works on.
"""

_DECODE_MS_PER_MPX = 2.2

# SRVGGNetCompact runs every convolution at the input resolution: a * scale^2 + b * Mparams,
# fitted on the 2x/4x compact models (0.6-1.2M parameters, within 10 %).
_COMPACT_MAX_PARAMS = 3_000_000
_COMPACT_FIT = {"fp16": (3.5, 106.0), "fp32": (2.6, 165.0)}
# RRDBNet with 23 blocks (16.7M parameters). Lighter variants shrink only the trunk, which is
# 91 % of the cost (anime_6B, 4.5M parameters, runs at a third of it).
_RRDB_PARAMS = 16_700_000
_RRDB_TRUNK_SHARE = 0.91
_RRDB_MS_PER_MPX = {
    ("fp16", 2): 377.0, ("fp32", 2): 645.0,
    ("fp16", 4): 1650.0, ("fp32", 4): 2900.0,
    ("fp16", 8): 2300.0, ("fp32", 8): 4600.0,
}
# realesr-general-v3 4x through ncnn/Vulkan, relative to DirectML fp16.
_NCNN_SLOWDOWN = 5.2
# ONNX Runtime's CPU provider (used when DirectML is unavailable), relative to DirectML fp32.
_ORT_CPU_SLOWDOWN = 60.0
# No model selected: resize + edge sharpening, per output Mpx.
_RESIZE_ONLY_MS_PER_OUTPUT_MPX = 24.0
# Restore-tab unsharp mask in the writer, per output Mpx (the sharpening part of the line above).
_SHARPEN_MS_PER_OUTPUT_MPX = 22.0
# FBCNN artifact removal at the source resolution.
_RESTORE_MS_PER_MPX = {"fp16": 215.0, "fp32": 375.0}
# Temporal denoise per frame: (fixed ms, ms per Mpx) on the CPU and through OpenCL.
_TEMPORAL_COST = {
    ("light", False): (7.4, 68.4),
    ("strong", False): (10.7, 114.6),
    ("light", True): (22.0, 13.0),
    ("strong", True): (35.0, 21.2),
}
# The reader shares the CPU with the model and encoder threads (measured 7-17 % slower).
_READER_CONTENTION = 1.15
# Share of the OpenCL temporal-denoise time that delays a model running on the same GPU.
_OPENCL_MODEL_SLOWDOWN = 0.05
# INTER_AREA downscale of the model output in the writer (0.2 ms/Mpx for 2:1, 1.4 for 4:3).
_RESIZE_MS_PER_MPX = 1.0
# FFmpeg throughput including the raw-frame pipe, per output Mpx: hardware H.264 (AMF 4.9 ms at
# 720p, 29.1 ms at 4K) and libx264 -preset slow (12.8 ms at 720p, 115 ms at 4K, 263 ms at 5K).
_HARDWARE_ENCODE_MS = (1.5, 3.4)
_X264_MS_PER_MPX = 15.0
# libx264's lookahead still holds about this many frames when the input ends.
_X264_TAIL_FRAMES = 20
_HARDWARE_TAIL_SECONDS = 0.1
_ENCODER_START_SECONDS = 0.3
from core.config.constants import (
    TIME_ESTIMATE_COMPACT_FIT as _COMPACT_FIT,
    TIME_ESTIMATE_COMPACT_MAX_PARAMS as _COMPACT_MAX_PARAMS,
    TIME_ESTIMATE_DECODE_MS_PER_MPX as _DECODE_MS_PER_MPX,
    TIME_ESTIMATE_ENCODER_START_SECONDS as _ENCODER_START_SECONDS,
    TIME_ESTIMATE_HARDWARE_ENCODE_MS as _HARDWARE_ENCODE_MS,
    TIME_ESTIMATE_HARDWARE_TAIL_SECONDS as _HARDWARE_TAIL_SECONDS,
    TIME_ESTIMATE_NCNN_SLOWDOWN as _NCNN_SLOWDOWN,
    TIME_ESTIMATE_OPENCL_MODEL_SLOWDOWN as _OPENCL_MODEL_SLOWDOWN,
    TIME_ESTIMATE_ORT_CPU_SLOWDOWN as _ORT_CPU_SLOWDOWN,
    TIME_ESTIMATE_READER_CONTENTION as _READER_CONTENTION,
    TIME_ESTIMATE_RESIZE_MS_PER_MPX as _RESIZE_MS_PER_MPX,
    TIME_ESTIMATE_RESIZE_ONLY_MS_PER_OUTPUT_MPX as _RESIZE_ONLY_MS_PER_OUTPUT_MPX,
    TIME_ESTIMATE_RESTORE_MS_PER_MPX as _RESTORE_MS_PER_MPX,
    TIME_ESTIMATE_RRDB_MS_PER_MPX as _RRDB_MS_PER_MPX,
    TIME_ESTIMATE_RRDB_PARAMS as _RRDB_PARAMS,
    TIME_ESTIMATE_RRDB_TRUNK_SHARE as _RRDB_TRUNK_SHARE,
    TIME_ESTIMATE_TEMPORAL_COST as _TEMPORAL_COST,
    TIME_ESTIMATE_X264_MS_PER_MPX as _X264_MS_PER_MPX,
    TIME_ESTIMATE_X264_TAIL_FRAMES as _X264_TAIL_FRAMES,
)


def _mpx(size):
    return size[0] * size[1] / 1e6


def upscale_ms_per_mpx(model_label, scale, device):
    """Upscaler cost per source Mpx; `device` is factory.device_label() of the loaded upscaler."""
    from core.models.model_info import describe_model

    info = describe_model(model_label)
    params = (info or {}).get("parameters") or _RRDB_PARAMS
    precision = (info or {}).get("precision") or "fp32"

    def directml(precision):
        if params < _COMPACT_MAX_PARAMS:
            per_scale, per_mparam = _COMPACT_FIT[precision]
            return per_scale * scale * scale + per_mparam * params / 1e6
        full = _RRDB_MS_PER_MPX.get((precision, scale), _RRDB_MS_PER_MPX[(precision, 4)])
        return full * (1 - _RRDB_TRUNK_SHARE + _RRDB_TRUNK_SHARE * params / _RRDB_PARAMS)

    if "DirectML" in device:
        return directml(precision)
    if "ncnn" in device:
        return directml("fp16") * _NCNN_SLOWDOWN
    return directml("fp32") * _ORT_CPU_SLOWDOWN


def model_stage_ms(source_size, target_size, scale, model_label=None, device=None,
                   restore_precision=None):
    """Main-thread cost of one frame: FBCNN (when `restore_precision` is set) plus upscaling.

    Without `model_label` the frame is resized and sharpened to `target_size`, or passed on as is
    when that is the source size (restoration only).
    """
    source_mpx = _mpx(source_size)
    cost = _RESTORE_MS_PER_MPX[restore_precision] * source_mpx if restore_precision else 0.0
    if model_label is None:
        if tuple(target_size) == tuple(source_size):
            return cost
        return cost + _RESIZE_ONLY_MS_PER_OUTPUT_MPX * _mpx(target_size)
    return cost + upscale_ms_per_mpx(model_label, scale, device) * source_mpx


def temporal_ms(mode, source_size, on_gpu):
    if mode == "off":
        return 0.0
    fixed, per_mpx = _TEMPORAL_COST[(mode, bool(on_gpu))]
    return fixed + per_mpx * _mpx(source_size)


def _reader_ms(source_size, temporal_cost):
    return (_DECODE_MS_PER_MPX * _mpx(source_size) + temporal_cost) * _READER_CONTENTION


def prefer_opencl_temporal(mode, source_size, model_ms, discrete_gpu, model_running):
    """Whether the temporal filter should run through OpenCL instead of on the CPU.

    On a discrete GPU the CPU path is kept while the reader still keeps up with the model, since
    it then costs nothing; past that OpenCL is used where it is faster (frames above ~0.26 Mpx).
    Next to a compact 2x model at 1080p, strong mode ran at 172.9 ms/frame on OpenCL vs 270.7 on
    the CPU; behind an RRDB model both took the model's time. An integrated GPU shares memory and
    power with the CPU, so there OpenCL is used only when no model is running.
    """
    if mode == "off":
        return False
    if not discrete_gpu:
        return not model_running
    if _reader_ms(source_size, temporal_ms(mode, source_size, False)) <= model_ms:
        return False
    return temporal_ms(mode, source_size, True) < temporal_ms(mode, source_size, False)


def estimate_video(total_frames, source_size, output_size, model_output_size, model_ms,
                   temporal_mode="off", temporal_gpu=False, encoder="libx264", sharpen=False):
    """Seconds from the first decoded frame to the finished file, plus the per-stage costs.

    `model_output_size` is what the upscaler returns (source x model factor); the writer resizes
    it when the export size differs. `encoder` is the FFmpeg video codec name.
    """
    temporal_cost = temporal_ms(temporal_mode, source_size, temporal_gpu)
    reader = _reader_ms(source_size, temporal_cost)
    model = model_ms + (_OPENCL_MODEL_SLOWDOWN * temporal_cost if temporal_gpu else 0.0)
    output_mpx = _mpx(output_size)
    hardware = encoder != "libx264"
    if hardware:
        encode = _HARDWARE_ENCODE_MS[0] + _HARDWARE_ENCODE_MS[1] * output_mpx
        tail = _HARDWARE_TAIL_SECONDS
    else:
        encode = _X264_MS_PER_MPX * output_mpx
        tail = _X264_TAIL_FRAMES * encode / 1000
    resize = _RESIZE_MS_PER_MPX * _mpx(model_output_size) if model_output_size != output_size else 0.0
    writer = resize + encode + (_SHARPEN_MS_PER_OUTPUT_MPX * output_mpx if sharpen else 0.0)
    stages = {"reader": reader, "model": model, "writer": writer}
    bottleneck = max(stages, key=stages.get)
    frame_ms = stages[bottleneck]
    # The first frame passes through every stage before the pipeline overlaps them.
    seconds = (
        _ENCODER_START_SECONDS
        + (reader + model + writer + max(0, total_frames - 1) * frame_ms) / 1000
        + tail
    )
    return {
        "total_seconds": seconds,
        "formatted": format_time_estimate(seconds),
        "fps": 1000 / frame_ms if frame_ms > 0 else 0.0,
        "bottleneck": bottleneck,
        "stage_ms": {name: round(value, 1) for name, value in stages.items()},
    }


def estimate_total_time(progress_percent, elapsed_seconds):
    """Total time extrapolated linearly from the progress reached after `elapsed_seconds`.

    None before any progress: there is nothing to extrapolate from yet.
    """
    if progress_percent <= 0:
        return None
    if progress_percent >= 100:
        return max(1, elapsed_seconds)
    return max(elapsed_seconds, elapsed_seconds / (progress_percent / 100.0))


def format_time_estimate(total_seconds):
    """Format seconds as "1h 30m 45s", "2m 5s" or "40s"."""
    total_seconds = int(total_seconds)
    hours, remaining = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remaining, 60)
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes > 0:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"

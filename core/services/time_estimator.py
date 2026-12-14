"""Processing-time estimates for video upscaling and image jobs.

The video export (media_exporter.upscale_video_worker) runs three stages in parallel threads:
the reader decodes and temporal-denoises, the main thread runs artifact removal and the upscaler,
the writer resizes and feeds FFmpeg. A frame therefore costs as much as the slowest stage.
The stage costs below were measured on the development machine (i5-11400, RX 6700 XT, ONNX
Runtime DirectML, whole-frame tiles) in milliseconds per megapixel of the frame a stage works on.
"""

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
    TIME_ESTIMATE_SHARPEN_MS_PER_OUTPUT_MPX as _SHARPEN_MS_PER_OUTPUT_MPX,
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

"""Media export and processing utilities for saving images and videos."""

import queue
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from core.config.constants import IMAGE_TILE_OVERLAP, IMAGE_TILE_SIZE
from core.processing.output_size import is_target, output_plan
from core.processing.sharpening import sharpen_amount, unsharp_mask
from core.services.app_logging import log_event
from core.services.performance import gpu_memory_bytes, process_memory_bytes
from core.services.realtime_video import RealTimeVideoProcessor
from core.services.time_estimator import (
    estimate_video,
    format_time_estimate,
    model_stage_ms,
    prefer_opencl_temporal,
)
from core.services.ffmpeg_utils import find_ffmpeg_path

# Frames buffered between the decode, GPU and encode stages of the video upscale pipeline.
VIDEO_PIPELINE_DEPTH = 2
# Final encode of upscaled/cut video. Upscaled detail is fine texture that a fast preset or a
# higher CRF smears into blocking, undoing what the model added.
_X264_ARGS = ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p"]
# Hardware encoders run on the GPU's media engine, not the compute units the models use. Tried in
# order; the first one this FFmpeg build and driver can open is used.
# - Quick Sync (Intel iGPU, e.g. the i5-11400's UHD 730): on 1080p Real-ESRGAN output 3.6x faster
#   than the x264 settings above, at higher PSNR (40.6 vs 39.1 dB) and ~10 % smaller files.
# - AMF (Radeon): constant QP close to what x264 CRF 16 settles on. On the RX 6700 XT
#   (scripts/benchmark_encoders.py, real 4K video) 40.0 fps vs 6.7 for the x264 settings above,
#   PSNR 41.9 vs 39.1 dB, 1.65x larger files (1080p: 130 vs 23.9 fps, 39.4 vs 37.2 dB, 1.8x).
# Both stop at the H.264 level 5.2 frame limit (36864 macroblocks, e.g. 4096x2304): on the
# RX 6700 XT AMF fails to initialise for 4480x2520 and up, so larger frames go to libx264.
HARDWARE_ENCODERS = (
    ("h264_qsv", ["-c:v", "h264_qsv", "-preset", "veryslow", "-global_quality", "16", "-pix_fmt", "nv12"]),
    ("h264_amf", ["-c:v", "h264_amf", "-usage", "transcoding", "-quality", "quality", "-rc", "cqp",
                  "-qp_i", "16", "-qp_p", "16", "-qp_b", "18", "-pix_fmt", "nv12"]),
)
_selected_encoder = {}


def _encoder_works(ffmpeg, codec_args, frame_size):
    width, height = frame_size
    try:
        probe = subprocess.run(
            [ffmpeg, "-v", "error", "-f", "lavfi", "-i", f"color=size={width}x{height}:rate=1",
             "-frames:v", "1", *codec_args, "-f", "null", "-"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


def _video_encoder(ffmpeg, frame_size):
    """(name, FFmpeg args) of the first hardware H.264 encoder that opens at this size, else libx264.

    Probed with the real output size because the hardware encoders reject frames above their
    level limit; the choice is cached per FFmpeg binary and frame size.
    """
    frame_size = (int(frame_size[0]), int(frame_size[1]))
    key = (ffmpeg, frame_size)
    if key not in _selected_encoder:
        name, args = next(
            (
                (name, args)
                for name, args in HARDWARE_ENCODERS
                if _encoder_works(ffmpeg, args, frame_size)
            ),
            ("libx264", _X264_ARGS),
        )
        _selected_encoder[key] = (name, args)
        log_event("video_encoder_selected", encoder=name, width=frame_size[0], height=frame_size[1])
    return _selected_encoder[key]


def _video_codec_args(ffmpeg, frame_size):
    return _video_encoder(ffmpeg, frame_size)[1]


def _sample_frames(source_path, start_frame, frame_count, samples=4):
    """A few evenly spaced frames of the range, read through a separate capture."""
    capture = cv2.VideoCapture(str(source_path))
    frames = []
    try:
        for index in range(samples):
            capture.set(
                cv2.CAP_PROP_POS_FRAMES, start_frame + (2 * index + 1) * frame_count // (2 * samples)
            )
            success, frame = capture.read()
            if success:
                frames.append(frame)
    finally:
        capture.release()
    return frames


def _video_output_args(ffmpeg, output_path, frame_size):
    return [
        *_video_codec_args(ffmpeg, frame_size),
        "-c:a", "aac",
        "-movflags", "+faststart",
        str(output_path),
    ]


def _start_frame_encoder(ffmpeg, frame_size, fps, source_path, output_path, trim, log_file):
    """FFmpeg process that encodes raw BGR frames from stdin and muxes the source audio in one pass."""
    width, height = frame_size
    args = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-video_size", f"{width}x{height}",
        "-framerate", f"{float(fps):.6f}", "-i", "pipe:0",
    ]
    if trim:
        # Cut the audio to the same in/out range as the trimmed video frames.
        args += ["-ss", f"{trim[0]:.3f}", "-t", f"{max(0.0, trim[1] - trim[0]):.3f}"]
    args += ["-i", str(source_path), "-map", "0:v:0", "-map", "1:a?", "-shortest"]
    return subprocess.Popen(
        args + _video_output_args(ffmpeg, output_path, frame_size),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=log_file,
    )


def _encoder_error(log_file, message):
    log_file.seek(0)
    details = log_file.read()[-2000:].decode("utf-8", errors="replace").strip()
    return RuntimeError(f"{message} {details}".strip())


def save_image_dialog(media_module):
    """
    Open save dialog for exporting an image.
    
    Args:
        media_module: MediaModule instance
        
    Returns:
        bool: True if save dialog completed and job started, False otherwise
    """
    entry = media_module._current()
    window = media_module._get_native_window()
    
    if not entry or entry["image_loading"] or media_module._job["running"] or not window:
        return False
    
    import webview
    extension = entry["extension"] or "png"
    selected = window.create_file_dialog(
        webview.FileDialog.SAVE,
        save_filename=f"{entry['name']}_{entry['id']}.{extension}",
        file_types=("Image files (*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tif;*.tiff)",),
    )
    
    if not selected:
        return False
    
    output_path = Path(selected[0])
    image = entry["image"].copy()
    settings = {
        "effects": dict(entry["settings"]["effects"]),
        "enhancement": dict(entry["settings"]["enhancement"]),
    }
    
    with media_module._lock:
        media_module._job = {
            "running": True,
            "progress": 0,
            "status": "Exporting image",
            "stage": "export",
            "current": 0,
            "total": 0,
            "unit": "",
            "kind": "export",
            "error": None,
            "processing_fps": 0.0,
            "processing_device": None,
            "ram_bytes": None,
            "gpu_memory_bytes": None,
        }
        media_module._touch()
    
    media_module._job_thread = threading.Thread(
        target=export_image_worker,
        args=(media_module, image, settings, output_path),
        daemon=True,
    )
    log_event("export_image_requested", path=output_path.name, extension=extension)
    media_module._job_thread.start()
    
    return True


def save_video_dialog(media_module):
    """
    Open save dialog for exporting a video.
    
    Args:
        media_module: MediaModule instance
        
    Returns:
        bool: True if save dialog completed and job started, False otherwise
    """
    with media_module._lock:
        entry = media_module._current()
        if (
            not entry
            or entry["kind"] != "video"
            or media_module._job["running"]
            or (media_module._job_thread and media_module._job_thread.is_alive())
            or not media_module._get_native_window()
        ):
            return False
        
        source_path = Path(entry["video_path"])
        if not source_path.is_file():
            media_module._set_message("error", f"Video source not found: {source_path}")
            return False
        
        default_name = f"{entry['name']}.mp4"
    
    import webview
    selected = media_module._get_native_window().create_file_dialog(
        webview.FileDialog.SAVE,
        save_filename=default_name,
        file_types=("Video files (*.mp4)",),
    )
    
    if not selected:
        return False
    
    output_path = Path(selected[0])
    
    if output_path.resolve() == source_path.resolve():
        media_module._set_message("error", "Choose a different export path.")
        return False
    
    with media_module._lock:
        media_module._job = {
            "running": True,
            "progress": 0,
            "status": "Exporting video",
            "stage": "export",
            "current": 0,
            "total": 0,
            "unit": "",
            "kind": "export",
            "error": None,
        }
        media_module._cancel_event = threading.Event()
        media_module._touch()
    
    media_module._job_thread = threading.Thread(
        target=export_video_worker,
        args=(media_module, source_path, output_path, media_module._cancel_event),
        daemon=True,
    )
    log_event("export_video_requested", path=output_path.name)
    media_module._job_thread.start()
    
    return True


def start_video_upscale_process(media_module):
    """Upscale the current video (or its trimmed test clip) into a new history entry.

    The Restore-tab steps run before the model while "Apply restoration" is on.

    Returns:
        bool: True if upscaling started, False otherwise
    """
    return _start_video_job(media_module, restore_only=False)


def start_video_restore_process(media_module):
    """Run only the Restore-tab steps over the current video (or its test clip), at its own size.

    Returns:
        bool: True if restoration started, False otherwise
    """
    return _start_video_job(media_module, restore_only=True)


def _start_video_job(media_module, restore_only):
    kind = "video_restore" if restore_only else "video_upscale"
    with media_module._lock:
        entry = media_module._current()
        if (
            not entry
            or entry["kind"] != "video"
            or media_module._job["running"]
            or (media_module._job_thread and media_module._job_thread.is_alive())
        ):
            return False
        
        options = dict(entry["settings"]["enhancement"])
        apply_restoration = restore_only or bool(options.get("apply_restoration", True))
        if restore_only:
            if (
                options["temporal_denoise"] == "off"
                and options["restore_mode"] == "off"
                and not options.get("sharpen_strength")
            ):
                media_module._set_message(
                    "error", "Turn on temporal denoise, artifact removal or sharpening first."
                )
                return False
            # 1x without a model: the worker runs only temporal denoise, FBCNN and sharpening.
            options.update(model=None, factor=1, keep_size=False)
        else:
            models = media_module._video_models_for_factor(options["factor"], entry)
            if not models or options["model"] not in models:
                media_module._set_message(
                    "error",
                    "No upscaling model is available for the selected resolution.",
                )
                return False
            if not apply_restoration:
                options.update(restore_mode="off", temporal_denoise="off", sharpen_strength=0)

        # A trimmed in/out range lets the user test a model on a short fragment
        # before committing to the full video.
        trim_start = entry.get("video_trim_start")
        trim_end = entry.get("video_trim_end")
        trim = (
            (trim_start, trim_end)
            if trim_start is not None and trim_end is not None and trim_end > trim_start
            else None
        )
        fps = entry["video_fps"]
        if trim and fps > 0:
            effective_frame_count = min(
                entry["video_frame_count"],
                max(0, round((trim[1] - trim[0]) * fps)),
            )
        else:
            effective_frame_count = entry["video_frame_count"]
        
        output_path = Path(tempfile.gettempdir()) / (
            f"picture-editor-{uuid.uuid4().hex}.mp4"
        )
        source_path = Path(entry["video_path"])
        
        if not source_path.is_file():
            media_module._set_message("error", f"Video source not found: {source_path}")
            return False
        
        ffmpeg = find_ffmpeg_path()
        if ffmpeg is None:
            message = (
                f"FFmpeg is required for video {'restoration' if restore_only else 'upscaling'}. "
                "Install FFmpeg and add it to PATH."
            )
            media_module._set_message("error", message)
            log_event(f"{kind}_rejected", reason="ffmpeg_not_found")
            return False
        
        # The worker fills in the time estimate once the models are loaded and it knows the frame
        # size, the devices and the encoder.
        media_module._job = {
            "running": True,
            "progress": 0,
            "status": (
                f"{'Restoring' if restore_only else 'Upscaling'} "
                f"{'test clip' if trim else 'video'}"
            ),
            "stage": "frames",
            "current": 0,
            "total": effective_frame_count,
            "unit": "frame",
            "kind": kind,
            "fps": entry["video_fps"],
            "duration": (
                effective_frame_count / entry["video_fps"]
                if entry["video_fps"] > 0 else 0
            ),
            "error": None,
            "processing_fps": 0.0,
            "processing_device": None,
            "ram_bytes": None,
            "gpu_memory_bytes": None,
        }
        media_module._cancel_event = threading.Event()
        media_module._touch()
        source_width, source_height = entry["original_size"]

    media_module._job_thread = threading.Thread(
        target=upscale_video_worker,
        args=(media_module, source_path, output_path, options, media_module._cancel_event),
        kwargs={"trim": trim, "restore_only": restore_only},
        daemon=True,
    )
    log_event(
        f"{kind}_requested",
        model=options["model"],
        factor=options["factor"],
        apply_restoration=apply_restoration,
        restore_mode=options["restore_mode"],
        temporal_denoise=options["temporal_denoise"],
        sharpen_strength=options.get("sharpen_strength", 0),
        source_width=source_width,
        source_height=source_height,
        output=output_path.name,
        trim_start=trim[0] if trim else None,
        trim_end=trim[1] if trim else None,
    )
    media_module._job_thread.start()
    
    return True


def export_video_worker(media_module, source_path, output_path, cancel_event):
    """
    Worker thread for exporting/copying video files.
    
    Args:
        media_module: MediaModule instance
        source_path: Source video path
        output_path: Output video path
        cancel_event: Event to signal cancellation
    """
    try:
        if cancel_event.is_set():
            return
        
        shutil.copy2(source_path, output_path)
    except Exception as error:
        log_event("export_video_failed", error=str(error))
        with media_module._lock:
            media_module._job = {
                "running": False,
                "progress": 0,
                "status": "Failed",
                "kind": "export",
                "error": str(error),
            }
            media_module._message = {
                "type": "error",
                "text": f"Could not export video: {error}"
            }
            media_module._touch()
    else:
        log_event("export_video_completed", output=output_path.name)
        with media_module._lock:
            media_module._job = {
                "running": False,
                "progress": 100,
                "status": "Complete",
                "kind": "export",
                "error": None,
            }
            media_module._message = {
                "type": "success",
                "text": "Video exported successfully."
            }
            media_module._touch()
    finally:
        with media_module._lock:
            media_module._cancel_event = None


def start_video_clip_export(media_module):
    """
    Cut the current trim (in/out) range out of the source video and add the
    result to history, without upscaling it. Lets a fragment be pulled out
    for later use (e.g. sharing or re-importing) without running a model.

    Args:
        media_module: MediaModule instance

    Returns:
        bool: True if the cut started, False otherwise
    """
    with media_module._lock:
        entry = media_module._current()
        if (
            not entry
            or entry["kind"] != "video"
            or media_module._job["running"]
            or (media_module._job_thread and media_module._job_thread.is_alive())
        ):
            return False

        trim_start = entry.get("video_trim_start")
        trim_end = entry.get("video_trim_end")
        if trim_start is None or trim_end is None or trim_end <= trim_start:
            media_module._set_message(
                "error", "Mark a start and end point before cutting a clip."
            )
            return False

        source_path = Path(entry["video_path"])
        if not source_path.is_file():
            media_module._set_message("error", f"Video source not found: {source_path}")
            return False

        ffmpeg = find_ffmpeg_path()
        if ffmpeg is None:
            media_module._set_message(
                "error",
                "FFmpeg is required to cut a clip. Install FFmpeg and add it to PATH.",
            )
            log_event("video_clip_rejected", reason="ffmpeg_not_found")
            return False

        output_path = Path(tempfile.gettempdir()) / (
            f"picture-editor-clip-{uuid.uuid4().hex}.mp4"
        )
        frame_size = tuple(entry["original_size"])

        media_module._job = {
            "running": True,
            "progress": 0,
            "status": "Cutting clip",
            "stage": "export",
            "current": 0,
            "total": 0,
            "unit": "",
            "kind": "export",
            "error": None,
        }
        media_module._cancel_event = threading.Event()
        media_module._touch()

    media_module._job_thread = threading.Thread(
        target=export_video_clip_worker,
        args=(media_module, source_path, output_path, (trim_start, trim_end), media_module._cancel_event),
        kwargs={"frame_size": frame_size},
        daemon=True,
    )
    log_event(
        "video_clip_requested",
        trim_start=round(trim_start, 3),
        trim_end=round(trim_end, 3),
        output=output_path.name,
    )
    media_module._job_thread.start()

    return True


def export_video_clip_worker(media_module, source_path, output_path, trim, cancel_event, frame_size):
    """
    Worker thread that cuts [start, end] out of source_path into output_path
    with FFmpeg (video + audio, re-encoded for an accurate cut) and adds the
    result to history as a new video entry.

    Args:
        media_module: MediaModule instance
        source_path: Source video path
        output_path: Output clip path
        trim: (start_seconds, end_seconds) range to cut
        cancel_event: Event to signal cancellation (checked before starting)
        frame_size: (width, height) of the source, used to pick an encoder that accepts it
    """
    start, end = trim
    duration = max(0.0, end - start)
    try:
        if cancel_event.is_set():
            return

        ffmpeg = find_ffmpeg_path()
        if ffmpeg is None:
            raise RuntimeError("FFmpeg became unavailable while cutting the clip.")

        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-ss",
                f"{start:.3f}",
                "-i",
                str(source_path),
                "-t",
                f"{duration:.3f}",
                *_video_output_args(ffmpeg, output_path, frame_size),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    except Exception as error:
        log_event(
            "video_clip_failed",
            error=str(error),
            trim_start=round(start, 3),
            trim_end=round(end, 3),
        )
        try:
            Path(output_path).unlink(missing_ok=True)
        except OSError:
            pass
        with media_module._lock:
            media_module._job = {
                "running": False,
                "progress": 0,
                "status": "Failed",
                "kind": "export",
                "error": str(error),
            }
            media_module._message = {"type": "error", "text": f"Could not cut clip: {error}"}
            media_module._touch()
    else:
        if cancel_event.is_set():
            Path(output_path).unlink(missing_ok=True)
            with media_module._lock:
                media_module._job = {
                    "running": False,
                    "progress": 0,
                    "status": "Cancelled",
                    "kind": "export",
                    "error": None,
                }
                media_module._touch()
            return

        log_event(
            "video_clip_completed",
            trim_start=round(start, 3),
            trim_end=round(end, 3),
            duration=round(duration, 2),
        )
        try:
            from core.services.media_loader import create_video_entry_from_path

            with media_module._lock:
                create_video_entry_from_path(
                    media_module,
                    output_path,
                    temporary_path=output_path,
                    name=f"{Path(source_path).stem}_cut_{int(start)}s-{int(end)}s",
                )
                media_module._job = {
                    "running": False,
                    "progress": 100,
                    "status": "Complete",
                    "kind": "export",
                    "error": None,
                }
                media_module._message = {
                    "type": "success",
                    "text": "Clip added to history.",
                }
                media_module._touch()
        except Exception as error:
            with media_module._lock:
                media_module._job = {
                    "running": False,
                    "progress": 0,
                    "status": "Failed",
                    "kind": "export",
                    "error": str(error),
                }
                media_module._message = {"type": "error", "text": str(error)}
                media_module._touch()
    finally:
        with media_module._lock:
            media_module._cancel_event = None


def upscale_video_worker(
    media_module, source_path, output_path, options, cancel_event, trim=None, restore_only=False,
):
    """
    Worker thread for video upscaling and restoration.
    
    Args:
        media_module: MediaModule instance
        source_path: Source video path
        output_path: Output video path
        options: Upscaling options (factor, model, keep_size, restore_mode, restore_strength,
            temporal_denoise)
        cancel_event: Event to signal cancellation
        trim: Optional (start_seconds, end_seconds) range; only that fragment is
            processed and the remuxed audio is cut to match, for quickly testing a
            model/factor or restoration settings before running the full video.
        restore_only: Run only temporal denoise and FBCNN at the source size, without a model
            (the Restore tab's "Restore video").
    """
    kind = "video_restore" if restore_only else "video_upscale"
    capture = cv2.VideoCapture(str(source_path))
    encoder = None
    encoder_log = tempfile.TemporaryFile()
    worker_started = time.monotonic()
    processing_started = worker_started
    frame_index = 0
    total = 0
    outcome = None
    processing_device = "CPU"
    restore_mode = options.get("restore_mode", "off")
    restore_strength = None
    temporal_mode = options.get("temporal_denoise", "off")
    temporal = None
    # Restore-tab unsharp mask: last step, on the frames at their final size (writer thread).
    sharpen = sharpen_amount(options.get("sharpen_strength", 0))
    source_size = None
    encoder_name = None
    estimate = None

    def finish_details(**extra):
        elapsed = time.monotonic() - worker_started
        return {
            "model": options["model"],
            "factor": options["factor"],
            "restore_mode": restore_mode,
            "restore_strength": options.get("restore_strength"),
            "restore_strength_used": (
                round(restore_strength, 3) if restore_strength is not None else None
            ),
            "temporal_denoise": temporal_mode,
            "sharpen_strength": options.get("sharpen_strength", 0),
            "temporal_device": (
                ("OpenCL" if temporal.gpu else "CPU") if temporal is not None else None
            ),
            "device": processing_device,
            "encoder": encoder_name,
            "source_width": source_size[0] if source_size else None,
            "source_height": source_size[1] if source_size else None,
            "frames_processed": frame_index,
            "frames_total": total,
            "trim_start": trim[0] if trim else None,
            "trim_end": trim[1] if trim else None,
            "estimated_seconds": round(estimate["total_seconds"], 2) if estimate else None,
            "estimated_bottleneck": estimate["bottleneck"] if estimate else None,
            "total_seconds": round(elapsed, 2),
            "processing_seconds": round(time.monotonic() - processing_started, 2),
            **extra,
        }
    
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {Path(source_path).name}")
        ffmpeg = find_ffmpeg_path()
        if ffmpeg is None:
            raise RuntimeError("FFmpeg became unavailable before encoding the video.")

        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        start_frame = 0
        if trim:
            start_frame = max(0, min(total, int(round(trim[0] * fps))))
            end_frame = max(start_frame, min(total, int(round(trim[1] * fps))))
            total = end_frame - start_frame
            if start_frame > 0:
                capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        with media_module._lock:
            media_module._job.update(
                fps=float(fps),
                duration=total / fps if fps else 0,
                total=total,
            )
            media_module._touch()
        
        source_size = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        
        scale, target_size = output_plan(source_size, options["factor"])
        model_name = str(options["model"]).lower()
        is_cpu_model = "cpu" in model_name or "resize" in model_name or "sharpen" in model_name
        
        upscaler = None
        processing_device = "CPU"
        
        if not restore_only and not is_cpu_model:
            from core.models.factory import create_upscaler, device_label

            # One tile per frame when it fits the DirectML tensor limit, else the fewest equal tiles.
            upscaler = create_upscaler(
                options["model"], scale, IMAGE_TILE_SIZE, IMAGE_TILE_OVERLAP, frame_size=source_size,
            )
            processing_device = device_label(upscaler)

        restorer = None
        if restore_mode != "off":
            from core.models.restorer import create_restorer, resolve_strength

            # One strength for the whole video, so consecutive frames are cleaned alike.
            restore_strength = resolve_strength(
                restore_mode,
                options.get("restore_strength", 50),
                _sample_frames(source_path, start_frame, total) if restore_mode == "auto" else (),
            )
            restorer = create_restorer(restore_strength, source_size)
            if restore_only:
                from core.models.factory import device_label

                processing_device = device_label(restorer)

        model_ms = model_stage_ms(
            source_size,
            target_size,
            scale,
            options["model"] if upscaler is not None else None,
            processing_device,
            restorer.precision if restorer is not None else None,
        )
        if temporal_mode != "off":
            from core.processing.temporal_denoise import TemporalDenoiser
            from core.services.opencl_device import opencl_is_discrete

            # The filter runs in the reader thread, so on the CPU it is free while the reader keeps
            # up with the models; past that a discrete GPU runs it faster. An integrated GPU shares
            # memory and power with the CPU and is used only when no model is running.
            temporal = TemporalDenoiser(
                temporal_mode,
                use_gpu=prefer_opencl_temporal(
                    temporal_mode,
                    source_size,
                    model_ms,
                    opencl_is_discrete(),
                    upscaler is not None or restorer is not None,
                ),
            )

        keep_source_size = options["keep_size"] and not is_target(options["factor"])
        output_size = source_size if keep_source_size else target_size
        encoder_name = _video_encoder(ffmpeg, output_size)[0]
        estimate = estimate_video(
            total,
            source_size,
            output_size,
            (source_size[0] * scale, source_size[1] * scale) if upscaler is not None else target_size,
            model_ms,
            temporal_mode,
            temporal is not None and temporal.gpu,
            encoder_name,
            sharpen > 0,
        )
        log_event(
            f"{kind}_estimate",
            frames=total,
            source_width=source_size[0],
            source_height=source_size[1],
            output_width=output_size[0],
            output_height=output_size[1],
            device=processing_device,
            encoder=encoder_name,
            temporal_device=(
                ("OpenCL" if temporal.gpu else "CPU") if temporal is not None else None
            ),
            restore_strength_used=(
                round(restore_strength, 3) if restore_strength is not None else None
            ),
            estimated_seconds=round(estimate["total_seconds"], 2),
            estimated_fps=round(estimate["fps"], 2),
            bottleneck=estimate["bottleneck"],
            stage_ms=estimate["stage_ms"],
        )
        with media_module._lock:
            media_module._job.update(
                time_estimate_formatted=estimate["formatted"],
                estimated_seconds=round(estimate["total_seconds"], 1),
            )
            media_module._touch()

        processing_started = time.monotonic()
        frame_index = 0
        
        status = "Processing video"
        stop = threading.Event()
        pipeline_errors = []
        source_frames = queue.Queue(maxsize=VIDEO_PIPELINE_DEPTH)
        upscaled_frames = queue.Queue(maxsize=VIDEO_PIPELINE_DEPTH)

        def interrupted():
            return stop.is_set() or cancel_event.is_set()

        def fail(error):
            pipeline_errors.append(error)
            stop.set()

        def put(q, item):
            while not interrupted():
                try:
                    q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    pass
            return False

        def get(q):
            # None means "stop": the end-of-stream sentinel or an interruption.
            while not interrupted():
                try:
                    return q.get(timeout=0.1)
                except queue.Empty:
                    pass
            return None

        def emit(source_frame):
            return put(source_frames, (source_frame.shape[1::-1], source_frame))

        def read_frames():
            # Decode + temporal denoise run here so they overlap the models. The temporal
            # filter holds back `radius` frames of lookahead.
            frames_read = 0
            try:
                while not interrupted():
                    if trim and frames_read >= total:
                        break
                    success, frame = capture.read()
                    if not success:
                        break
                    frames_read += 1
                    ready = temporal.push(frame) if temporal is not None else [frame]
                    for ready_frame in ready:
                        if not emit(ready_frame):
                            return
                if temporal is not None and not interrupted():
                    for ready_frame in temporal.flush():
                        if not emit(ready_frame):
                            return
            except Exception as error:
                fail(error)
            finally:
                put(source_frames, None)

        def write_frames():
            # Resize + encode + progress run here so they overlap GPU inference.
            nonlocal encoder, frame_index
            try:
                while True:
                    item = get(upscaled_frames)
                    if item is None:
                        return
                    output, source_frame_size = item

                    if output.shape[1::-1] != target_size:
                        output = cv2.resize(output, target_size, interpolation=cv2.INTER_AREA)
                    if keep_source_size:
                        output = cv2.resize(output, source_frame_size, interpolation=cv2.INTER_AREA)
                    output = unsharp_mask(output, sharpen)

                    if encoder is None:
                        encoder = _start_frame_encoder(
                            ffmpeg, output.shape[1::-1], fps, source_path, output_path, trim, encoder_log
                        )
                    try:
                        encoder.stdin.write(memoryview(np.ascontiguousarray(output)).cast("B"))
                    except OSError as error:
                        raise _encoder_error(encoder_log, "The FFmpeg encoder stopped.") from error
                    frame_index += 1

                    elapsed_seconds = time.monotonic() - processing_started
                    fps_actual = frame_index / elapsed_seconds if elapsed_seconds > 0 else 0.0
                    time_remaining_seconds = (
                        max(0, total - frame_index) / fps_actual if fps_actual > 0 else 0
                    )

                    with media_module._lock:
                        media_module._job.update(
                            status=status,
                            current=frame_index,
                            total=total,
                            progress=round(frame_index * 100 / total) if total else 0,
                            time_remaining=time_remaining_seconds,
                            time_remaining_formatted=format_time_estimate(time_remaining_seconds),
                            processing_fps=fps_actual,
                            processing_device=processing_device,
                            ram_bytes=process_memory_bytes(),
                            gpu_memory_bytes=gpu_memory_bytes(),
                        )
                        media_module._touch()
            except Exception as error:
                fail(error)

        with media_module._lock:
            media_module._job.update(status=status)
            media_module._touch()

        reader = threading.Thread(target=read_frames, daemon=True)
        frame_writer = threading.Thread(target=write_frames, daemon=True)
        reader.start()
        frame_writer.start()

        try:
            while True:
                item = get(source_frames)
                if item is None:
                    break
                source_frame_size, source_frame = item
                if restorer is not None:
                    # In the main thread with the upscaler: DirectML runs are serialized anyway
                    # (onnx_realesrganer._RUN_LOCK), and in the reader FBCNN also held back the
                    # next decode (compact 2x + strong temporal, 720p: 273 vs 359 ms/frame).
                    source_frame = restorer.enhance(source_frame)
                if upscaler is not None:
                    output = upscaler.enhance(source_frame)
                elif restore_only:
                    output = source_frame
                else:
                    output = RealTimeVideoProcessor._process_frame(source_frame, None, target_size)
                if not put(upscaled_frames, (output, source_frame_size)):
                    break
        except Exception as error:
            fail(error)
        finally:
            # Flush queued frames to the writer unless cancelled/failed, then stop the reader.
            put(upscaled_frames, None)
            frame_writer.join()
            stop.set()
            reader.join()

        if pipeline_errors:
            raise pipeline_errors[0]

        if cancel_event.is_set():
            return
        
        if encoder is None:
            raise RuntimeError("The video contains no readable frames.")

        with media_module._lock:
            media_module._job.update(status="Finalizing video")
            media_module._touch()
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise _encoder_error(encoder_log, f"FFmpeg exited with code {encoder.returncode}.")
    except Exception as error:
        outcome = "failed"
        log_event(f"{kind}_failed", **finish_details(outcome=outcome, error=str(error)))
        try:
            Path(output_path).unlink(missing_ok=True)
        except OSError:
            pass
        
        with media_module._lock:
            media_module._job = {
                "running": False,
                "progress": 0,
                "status": "Failed",
                "kind": kind,
                "error": str(error),
            }
            media_module._message = {"type": "error", "text": str(error)}
            media_module._touch()
    else:
        # Record actual processing time for calibration
        actual_time = time.monotonic() - processing_started
        outcome = "completed"
        log_event(
            f"{kind}_completed",
            **finish_details(
                outcome=outcome,
                actual_time_seconds=round(actual_time, 2),
                frames_processed=frame_index,
                fps_actual=round(frame_index / actual_time, 2) if actual_time > 0 else 0,
            ),
        )
        
        try:
            from core.services.media_loader import create_video_entry_from_path
            
            suffix = (
                "restored"
                if restore_only
                else f"{options['factor']}{'p' if is_target(options['factor']) else 'x'}"
            )
            with media_module._lock:
                create_video_entry_from_path(
                    media_module,
                    output_path,
                    temporary_path=output_path,
                    name=f"{Path(source_path).stem}_{suffix}" + ("_clip" if trim else ""),
                )
                media_module._job = {
                    "running": False,
                    "progress": 100,
                    "status": "Complete",
                    "kind": kind,
                    "error": None,
                    "actual_time_seconds": actual_time,
                }
                media_module._message = {
                    "type": "success",
                    "text": (
                        f"{'Restored' if restore_only else 'Upscaled'} "
                        f"{'test clip' if trim else 'video'} added to history."
                    ),
                }
                media_module._touch()
        except Exception as error:
            with media_module._lock:
                media_module._job = {
                    "running": False,
                    "progress": 0,
                    "status": "Failed",
                    "kind": kind,
                    "error": str(error),
                }
                media_module._message = {"type": "error", "text": str(error)}
                media_module._touch()
    finally:
        capture.release()
        if encoder is not None and encoder.poll() is None:
            # Cancelled or failed mid-stream: the partial output is discarded below.
            encoder.kill()
            encoder.wait()
        if encoder is not None and encoder.stdin and not encoder.stdin.closed:
            try:
                encoder.stdin.close()
            except OSError:
                pass
        encoder_log.close()

        if cancel_event.is_set():
            if outcome is None:
                log_event(f"{kind}_cancelled", **finish_details(outcome="cancelled"))
            try:
                Path(output_path).unlink(missing_ok=True)
            except OSError:
                pass
            
            with media_module._lock:
                if media_module._job.get("status") != "Cancelled":
                    media_module._job = {
                        "running": False,
                        "progress": 0,
                        "status": "Cancelled",
                        "stage": "cancel",
                        "current": media_module._job.get("current", 0),
                        "total": media_module._job.get("total", 0),
                        "unit": "frame",
                        "kind": kind,
                        "fps": media_module._job.get("fps", 0),
                        "duration": media_module._job.get("duration", 0),
                        "error": None,
                    }
                    media_module._touch()
        elif media_module._job.get("status") == "Failed":
            Path(output_path).unlink(missing_ok=True)
        
        with media_module._lock:
            media_module._cancel_event = None


def export_image_worker(media_module, image, settings, path):
    """
    Worker thread for exporting image files.
    
    Args:
        media_module: MediaModule instance
        image: PIL Image object to export
        settings: Image settings (effects, enhancement)
        path: Output path
    """
    try:
        image = media_module._apply_effects(image, settings)
        
        if image.mode == "RGBA" and Path(path).suffix.lower() in (".jpg", ".jpeg"):
            image = image.convert("RGB")
        
        image.save(path)
        message = {"type": "success", "text": "Image exported successfully."}
        status = "Complete"
    except Exception as error:
        message = {"type": "error", "text": f"Could not save image: {error}"}
        status = "Failed"
        log_event("export_image_failed", path=Path(path).name, error=str(error))
    else:
        log_event("export_image_completed", path=Path(path).name)
    
    with media_module._lock:
        media_module._job = {
            "running": False,
            "progress": 100 if status == "Complete" else 0,
            "status": status,
            "stage": "export",
            "current": 0,
            "total": 0,
            "unit": "",
            "kind": "export",
            "error": None if status == "Complete" else message["text"],
        }
        media_module._message = message
        media_module._touch()

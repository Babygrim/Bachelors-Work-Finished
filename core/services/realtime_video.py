import math
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from core.config.constants import ROOT_DIR
from core.processing.sharpening import sharpen_amount, unsharp_mask
from core.services.app_logging import log_event
from core.services.opencl_device import opencl_available
from core.services.performance import gpu_memory_bytes, process_memory_bytes
from core.services.upscalers.constants import AMD_VIDEO_SR_MODEL, AMF_PREVIEW_BUFFER_SECONDS, AMF_PIPELINE_DEPTH
from core.services.upscalers.opencv_upscaler import _RealtimeUpscaler
from core.services.upscalers.amf_upscaler import _AMFRealtimeUpscaler
from core.services.upscalers.chroma import source_chroma_plane
from core.services.upscalers.gpu_realtime import (
    gpu_realtime_model_name,
    gpu_realtime_model_scale,
    is_gpu_realtime_model,
    uses_full_frame,
)
from core.services.upscalers.frame_cache import _shared_cache
from core.services.encoders.h264_encoder import _AMFH264PreviewEncoder

from core.config.constants import (
    DEFAULT_FRAME_FORMAT,
    FRAME_FORMATS,
    REALTIME_VIDEO_ENCODER_THREADS as _ENCODER_THREADS,
    REALTIME_VIDEO_SHARPEN_AMOUNT as _SHARPEN_AMOUNT,
)


__all__ = ["RealTimeVideoProcessor"]

def _sharpen_edges(image):
    """Built-in sharpening of the model-free resize path; numpy arrays and cv2.UMat alike."""
    return unsharp_mask(image, _SHARPEN_AMOUNT)


def _encoder_threads(frame_format):
    return max(1, min(_ENCODER_THREADS[frame_format], (os.cpu_count() or 2) // 2))


class _PreviewRestoration:
    """Restore-tab steps before the model in the frame-by-frame preview.

    The temporal filter lags `radius` frames behind, so frame indices are queued alongside it;
    flush() returns the frames it still holds (at a cache hit or at the end of the video).
    """

    def __init__(self, temporal_mode, restorer, use_gpu):
        self._temporal_mode = temporal_mode
        self._use_gpu = use_gpu
        self._restorer = restorer
        self._pending = deque()
        self._denoiser = self._new_denoiser()

    def _new_denoiser(self):
        if self._temporal_mode == "off":
            return None
        from core.processing.temporal_denoise import TemporalDenoiser

        return TemporalDenoiser(self._temporal_mode, use_gpu=self._use_gpu)

    def push(self, index, frame):
        if self._denoiser is None:
            return [(index, frame)]
        self._pending.append(index)
        return [(self._pending.popleft(), self._host(ready)) for ready in self._denoiser.push(frame)]

    def flush(self):
        if self._denoiser is None:
            return []
        ready = [(self._pending.popleft(), self._host(frame)) for frame in self._denoiser.flush()]
        self._pending.clear()
        return ready

    def reset(self):
        """After a seek: neighbouring frames of the old position must not be averaged in."""
        self._pending.clear()
        self._denoiser = self._new_denoiser()

    def restore(self, frame):
        return self._restorer.enhance(frame) if self._restorer is not None else frame

    @staticmethod
    def _host(frame):
        return frame.get() if isinstance(frame, cv2.UMat) else frame


class RealTimeVideoProcessor:
    def __init__(
        self,
        path,
        model,
        scale,
        mode="fast",
        output_size=None,
        ffmpeg_path=None,
        frame_format=DEFAULT_FRAME_FORMAT,
        sharpen_strength=0,
        temporal_denoise="off",
        restore_mode="off",
        restore_strength=50,
    ):
        self.path = Path(path)
        self.model = model
        self.scale = int(scale)
        self.mode = mode
        self.output_size = output_size
        self.ffmpeg_path = ffmpeg_path
        if frame_format not in FRAME_FORMATS:
            raise ValueError(f"Unknown preview frame format: {frame_format}")
        self.frame_format = frame_format
        # Restore-tab unsharp mask applied to every output frame; can change while running.
        self._sharpen = sharpen_amount(sharpen_strength)
        # Restore-tab steps before the model (frame-by-frame path; AMD VideoSR gets only sharpening).
        self.temporal_denoise = temporal_denoise
        self.restore_mode = restore_mode
        self.restore_strength = restore_strength
        self._condition = threading.Condition()
        self._amf_pipeline_lock = threading.Lock()
        self._amf_pipeline = None
        self._h264_stream = None
        self._latest_encoded = None
        self._latest_nv12 = None
        self._sequence = 0
        self._running = False
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread = None
        self._error = None
        self._cache = self._cache_for(self._sharpen)
        self._seek_position = None
        self._cache_hits = 0
        self._cache_misses = 0
        self._processing_fps = 0.0
        self._publish_times = deque()
        self._loading = False
        self._loading_stage = "Idle"
        self._startup_buffer_frames_required = 1
        self._startup_buffer_frames_sent = 0
        self._position = 0.0
        self._session_started_at = time.monotonic()
        self._session_start_sequence = 0
        self._session_start_position = 0.0
        self._stream_revision = 0
        self._stream_offset = 0.0

    @property
    def running(self):
        return self._running

    @property
    def error(self):
        return self._error

    @property
    def paused(self):
        return self._pause_event.is_set()

    @property
    def loading(self):
        return self._loading

    @property
    def loading_stage(self):
        with self._condition:
            return self._loading_stage

    @property
    def position(self):
        return self._position

    @property
    def latest_frame(self):
        with self._condition:
            encoded = self._latest_encoded
            frame = self._latest_nv12
        if encoded is not None or frame is None:
            return encoded
        return self._encode_frame(cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_NV12))

    @property
    def frame_content_type(self):
        return FRAME_FORMATS[self.frame_format][2]

    @property
    def stream_revision(self):
        with self._condition:
            return self._stream_revision

    @property
    def stream_offset(self):
        with self._condition:
            return self._stream_offset

    def set_paused(self, paused):
        if paused:
            self._pause_event.set()
            with self._condition:
                if self._latest_encoded is not None:
                    self._loading = False
        else:
            self._pause_event.clear()
        with self._condition:
            self._condition.notify_all()

    def _cache_for(self, sharpen):
        restore = (
            self.temporal_denoise,
            self.restore_mode,
            self.restore_strength if self.restore_mode == "manual" else None,
        )
        return _shared_cache(
            self.path, self.model, self.scale, self.output_size, self.frame_format, sharpen, restore
        )

    def set_sharpen_strength(self, strength):
        """Change the unsharp mask for the frames processed from now on.

        Cached frames hold the old sharpening, so the cache is switched (and the old one freed).
        While paused, the current frame is processed again so the change is visible at once.
        """
        amount = sharpen_amount(strength)
        with self._condition:
            if amount == self._sharpen:
                return
            self._sharpen = amount
            previous, self._cache = self._cache, self._cache_for(amount)
            self._cache.configure(previous.max_frames)
            refresh = self._running and self.paused and self.model != AMD_VIDEO_SR_MODEL
            position = self._position
        previous.clear()
        if refresh:
            self.seek(position)

    def seek(self, position):
        with self._condition:
            self._seek_position = max(0.0, float(position))
            if self.model == AMD_VIDEO_SR_MODEL:
                self._startup_buffer_frames_sent = 0
                self._stream_revision += 1
                self._stream_offset = self._seek_position
                stream = self._h264_stream
            else:
                stream = None
            self._loading = True
            self._loading_stage = "Seeking to frame"
            self._condition.notify_all()
        if stream:
            stream.terminate()

    def restart_h264_stream(self):
        with self._condition:
            if not self._running or self.model != AMD_VIDEO_SR_MODEL:
                return
            self._stream_revision += 1
            self._stream_offset = self._position
            self._seek_position = self._position
            self._loading = True
            self._loading_stage = "Restarting H.264 preview"
            stream = self._h264_stream
            self._condition.notify_all()
        if stream:
            stream.terminate()

    def fail_h264_stream(self, error):
        with self._condition:
            self._error = str(error)
            self._condition.notify_all()
        self.stop()

    def wait_for_h264_stream(self, revision, timeout=0.5):
        deadline = time.monotonic() + timeout
        with self._condition:
            while (
                revision == self._stream_revision
                and (
                    self._h264_stream is None
                    or self._h264_stream.revision != revision
                )
                and self._running
                and not self._error
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
            if revision != self._stream_revision:
                return None
            if self._h264_stream and self._h264_stream.revision == revision:
                return self._h264_stream
            return None

    def _set_h264_stream(self, stream):
        with self._condition:
            if stream and stream.revision != self._stream_revision:
                stale = True
            else:
                stale = False
                self._h264_stream = stream
                self._condition.notify_all()
        if stale:
            stream.terminate()

    @property
    def diagnostics(self):
        return {
            "fps": self._processing_fps,
            "device": (
                "GPU (AMD AMF VideoSR + H.264 AMF) + CPU frame readback"
                if self.model == AMD_VIDEO_SR_MODEL
                else "GPU (DirectML Real-ESRGAN)"
                if is_gpu_realtime_model(self.model)
                else "CPU (OpenCV dnn_superres)"
            ),
            "ram_bytes": process_memory_bytes(),
            "gpu_memory_bytes": gpu_memory_bytes(),
            "cache_frames": self._cache.frame_count,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "loading": self._loading,
        }

    def start(self, position=0.0):
        if self._running:
            return False
        self._stop_event.clear()
        self._pause_event.clear()
        self._error = None
        self._processing_fps = 0.0
        self._publish_times.clear()
        self._cache_hits = 0
        self._cache_misses = 0
        self._loading = True
        self._loading_stage = "Opening video"
        self._startup_buffer_frames_sent = 0
        self._position = max(0.0, float(position))
        self._session_started_at = time.monotonic()
        self._session_start_sequence = self._sequence
        self._session_start_position = self._position
        self._stream_revision = 0
        self._stream_offset = self._position
        self._h264_stream = None
        self._latest_encoded = None
        self._latest_nv12 = None
        self._running = True
        self._thread = threading.Thread(
            target=self._run,
            args=(max(0.0, float(position)),),
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self):
        self._stop_event.set()
        with self._condition:
            stream = self._h264_stream
            self._condition.notify_all()
        with self._amf_pipeline_lock:
            pipeline = self._amf_pipeline
        if pipeline:
            pipeline.terminate()
        if stream:
            stream.terminate()
        thread = self._thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout=3)
        self._thread = None
        self._running = False

    def wait_for_frame(self, sequence, timeout=1.0):
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._sequence <= sequence and self._running and not self._error:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(remaining)
            return self._sequence, self._latest_encoded

    def _run(self, position):
        capture = cv2.VideoCapture(str(self.path))
        encoder_pool = None
        try:
            if not capture.isOpened():
                raise RuntimeError(f"Could not open video: {self.path.name}")
            fps = max(capture.get(cv2.CAP_PROP_FPS), 1.0)
            frame_index = max(0, round(position * fps))
            if frame_index:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            self._cache.configure(round(fps * 300))
            if self.model == AMD_VIDEO_SR_MODEL:
                self._run_amf(capture, fps, frame_index)
                return

            self._set_loading_stage("Loading real-time model")
            if is_gpu_realtime_model(self.model):
                upscaler = self._create_gpu_upscaler(capture)
            else:
                realtime_weights = Path(ROOT_DIR, "weights", "realtime")
                model_paths = sorted(
                    (
                        path for path in realtime_weights.iterdir()
                        if path.stem == self.model
                        and path.suffix.lower() in (".pb", ".onnx")
                    )
                ) if realtime_weights.is_dir() else []
                if not model_paths:
                    raise FileNotFoundError(
                        f"Real-time model not found in weights/realtime: {self.model}"
                    )
                upscaler = _RealtimeUpscaler(model_paths[0])
            restoration = self._create_restoration(capture)
            self._set_loading_stage("Upscaling first frame")
            frame_interval = 1.0 / fps
            next_frame_time = time.monotonic()
            # Encoding runs on worker threads while the next frames are upscaled; results are
            # published in frame order, up to `encoder_threads` frames behind.
            encoder_threads = _encoder_threads(self.frame_format)
            encoder_pool = ThreadPoolExecutor(max_workers=encoder_threads)
            inflight = deque()

            def complete(item):
                index, future, sharpen = item
                encoded = future.result()
                if encoded is not None:
                    # A frame sharpened before a strength change must not enter the new cache.
                    if sharpen == self._sharpen:
                        self._cache_frame(index, encoded)
                    self._publish_frame(encoded, index, fps)

            def submit(index, frame):
                output = self._process_frame(
                    restoration.restore(frame), upscaler, self.output_size
                )
                # Sharpening runs on the encoder threads too, overlapping the next model run.
                sharpen = self._sharpen
                inflight.append((
                    index, encoder_pool.submit(self._finish_frame, output, sharpen), sharpen,
                ))
                # Publish as soon as the oldest frame is ready, and block only when every
                # encoder thread is busy.
                while inflight and (len(inflight) > encoder_threads or inflight[0][1].done()):
                    complete(inflight.popleft())

            while not self._stop_event.is_set():
                with self._condition:
                    seek_position = self._seek_position
                    self._seek_position = None
                if seek_position is not None:
                    frame_index = max(0, round(seek_position * fps))
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    inflight.clear()
                    restoration.reset()
                if (
                    self._pause_event.is_set()
                    and seek_position is None
                    and not self._loading
                ):
                    # Event.wait() on an unset event would block every frame for the timeout.
                    self._stop_event.wait(0.05)
                    continue
                success, frame = capture.read()
                if not success:
                    break
                cached = self._get_cached_frame(frame_index)
                if cached is not None:
                    # Frames the temporal filter still holds come before this one.
                    for index, ready in restoration.flush():
                        submit(index, ready)
                    while inflight:
                        complete(inflight.popleft())
                    self._cache_hits += 1
                    self._publish_frame(cached, frame_index, fps)
                else:
                    self._cache_misses += 1
                    for index, ready in restoration.push(frame_index, frame):
                        submit(index, ready)
                frame_index += 1
                next_frame_time += frame_interval
                delay = next_frame_time - time.monotonic()
                if delay > 0:
                    self._stop_event.wait(delay)
                else:
                    next_frame_time = time.monotonic()
            if not self._stop_event.is_set():
                for index, ready in restoration.flush():
                    submit(index, ready)
            while inflight and not self._stop_event.is_set():
                complete(inflight.popleft())
        except Exception as error:
            if not self._stop_event.is_set():
                with self._condition:
                    self._error = str(error)
                    self._condition.notify_all()
        finally:
            if encoder_pool is not None:
                encoder_pool.shutdown(wait=False)
            self._log_session_finished()
            capture.release()
            with self._amf_pipeline_lock:
                pipeline = self._amf_pipeline
                self._amf_pipeline = None
            if pipeline:
                pipeline.terminate()
            with self._condition:
                self._running = False
                self._condition.notify_all()

    def _log_session_finished(self):
        elapsed = time.monotonic() - self._session_started_at
        frames = self._sequence - self._session_start_sequence
        if self._error:
            outcome = "failed"
        elif self._stop_event.is_set():
            outcome = "stopped"
        else:
            outcome = "ended"
        details = {
            "outcome": outcome,
            "model": self.model,
            "factor": self.scale,
            "elapsed_seconds": round(elapsed, 2),
            "frames_published": frames,
            "avg_fps": round(frames / elapsed, 2) if elapsed > 0 else 0,
            "start_position": round(self._session_start_position, 2),
            "end_position": round(self._position, 2),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
        }
        if self._error:
            details["error"] = self._error
        log_event("realtime_session_finished", **details)

    def _finish_frame(self, frame, sharpen):
        return self._encode_frame(unsharp_mask(frame, sharpen))

    def _encode_frame(self, frame):
        extension, parameters, _ = FRAME_FORMATS[self.frame_format]
        success, encoded_image = cv2.imencode(extension, frame, parameters)
        return encoded_image.tobytes() if success else None

    def _publish_frame(self, encoded, frame_index, fps):
        with self._condition:
            self._latest_encoded = encoded
            self._latest_nv12 = None
            if self._loading:
                self._loading_stage = "Preparing first preview frame"
            self._loading = False
            self._position = frame_index / fps
            self._sequence += 1
            self._update_processing_fps()
            self._condition.notify_all()

    def _create_restoration(self, capture):
        frame_size = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        restorer = None
        if self.restore_mode != "off":
            from core.models.restorer import create_restorer, resolve_strength
            from core.services.media_exporter import _sample_frames

            self._set_loading_stage("Loading artifact removal")
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            # One strength for the whole preview, as in the export.
            strength = resolve_strength(
                self.restore_mode,
                self.restore_strength,
                _sample_frames(self.path, 0, frame_count) if self.restore_mode == "auto" else (),
            )
            restorer = create_restorer(strength, frame_size)
        use_gpu = False
        if self.temporal_denoise != "off":
            from core.services.opencl_device import opencl_is_discrete
            from core.services.time_estimator import temporal_ms

            # The filter runs in the preview loop, so it only pays off on OpenCL when that is
            # faster; an integrated GPU shares power with the model, which runs on every frame.
            use_gpu = opencl_is_discrete() and temporal_ms(
                self.temporal_denoise, frame_size, True
            ) < temporal_ms(self.temporal_denoise, frame_size, False)
        return _PreviewRestoration(self.temporal_denoise, restorer, use_gpu)

    def _create_gpu_upscaler(self, capture):
        from core.config.constants import IMAGE_TILE_OVERLAP, IMAGE_TILE_SIZE
        from core.models.factory import create_upscaler
        from core.models.weights import BACKEND_DIRECTML, model_label

        frame_size = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        scale = gpu_realtime_model_scale(self.model)
        return create_upscaler(
            model_label(gpu_realtime_model_name(self.model), BACKEND_DIRECTML),
            scale,
            IMAGE_TILE_SIZE,
            IMAGE_TILE_OVERLAP,
            frame_size=(
                frame_size
                if uses_full_frame(frame_size, scale, gpu_realtime_model_name(self.model))
                else None
            ),
        )

    def _run_amf(self, capture, fps, frame_index):
        if not self.ffmpeg_path:
            raise RuntimeError("FFmpeg is required for AMD VideoSR.")
        self._set_loading_stage("Initializing AMD AMF VideoSR")
        pending_frames = deque()
        pipeline = None
        h264_stream = None
        frame_interval = 1.0 / fps
        with self._condition:
            self._startup_buffer_frames_required = max(
                1, math.ceil(fps * AMF_PREVIEW_BUFFER_SECONDS) + 1
            )
        next_frame_time = time.monotonic()
        completed = False
        try:
            while not self._stop_event.is_set():
                with self._condition:
                    seek_position = self._seek_position
                    self._seek_position = None
                    stream_revision = self._stream_revision
                if seek_position is not None:
                    frame_index = max(0, round(seek_position * fps))
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    if pipeline:
                        pipeline.terminate()
                        pipeline = None
                        with self._amf_pipeline_lock:
                            self._amf_pipeline = None
                    if h264_stream:
                        h264_stream.terminate()
                        h264_stream = None
                        self._set_h264_stream(None)
                    pending_frames.clear()
                    with self._condition:
                        self._startup_buffer_frames_sent = 0
                    next_frame_time = time.monotonic()
                if (
                    self._pause_event.is_set()
                    and seek_position is None
                    and not self._loading
                ):
                    self._pause_event.wait(0.05)
                    continue
                frame_started = time.monotonic()
                success, frame = capture.read()
                if not success:
                    break

                if pipeline is None:
                    self._set_loading_stage("Upscaling first frame")
                    height, width = frame.shape[:2]
                    output_size = self.output_size or (
                        width * self.scale,
                        height * self.scale,
                    )
                    pipeline = _AMFRealtimeUpscaler(
                        self.ffmpeg_path,
                        (width, height),
                        output_size,
                        fps,
                    )
                    with self._amf_pipeline_lock:
                        self._amf_pipeline = pipeline
                pipeline.send_frame(frame)
                # Built while AMF works on the frame, so it costs no extra latency.
                pending_frames.append(
                    (frame_index, frame_started, source_chroma_plane(frame, output_size))
                )
                frame_index += 1
                if len(pending_frames) < AMF_PIPELINE_DEPTH:
                    continue
                output = pipeline.read_frame()
                if output is None:
                    raise RuntimeError("AMD VideoSR ended before returning a frame.")
                output_index, output_started, source_chroma = pending_frames.popleft()
                self._apply_source_chroma(output, source_chroma)
                self._sharpen_nv12(output)
                if h264_stream is None:
                    self._set_loading_stage("Preparing H.264 preview")
                    h264_stream = _AMFH264PreviewEncoder(
                        self.ffmpeg_path,
                        output_size,
                        fps,
                        stream_revision,
                    )
                    self._set_h264_stream(h264_stream)
                try:
                    self._publish_amf_frame(
                        output, output_index, fps, h264_stream, output_started
                    )
                except RuntimeError:
                    with self._condition:
                        stream_reset = self._stream_revision != stream_revision
                    if stream_reset and not self._stop_event.is_set():
                        continue
                    raise
                next_frame_time += frame_interval
                delay = next_frame_time - time.monotonic()
                if delay > 0:
                    self._stop_event.wait(delay)
                else:
                    next_frame_time = time.monotonic()

            if not self._stop_event.is_set():
                if pipeline:
                    pipeline.finish()
                while pipeline and pending_frames:
                    output = pipeline.read_frame()
                    if output is None:
                        raise RuntimeError("AMD VideoSR ended before flushing the last frame.")
                    output_index, output_started, source_chroma = pending_frames.popleft()
                    self._apply_source_chroma(output, source_chroma)
                    self._sharpen_nv12(output)
                    if h264_stream is None:
                        h264_stream = _AMFH264PreviewEncoder(
                            self.ffmpeg_path,
                            output_size,
                            fps,
                            stream_revision,
                        )
                        self._set_h264_stream(h264_stream)
                    self._publish_amf_frame(
                        output, output_index, fps, h264_stream, output_started
                    )
                if pipeline:
                    pipeline._wait_for_exit()
                if h264_stream:
                    h264_stream.finish()
                with self._condition:
                    self._loading = False
                    self._condition.notify_all()
                completed = True
        finally:
            if pipeline:
                pipeline.terminate()
            if h264_stream and not completed:
                h264_stream.terminate()
                self._set_h264_stream(None)
            with self._amf_pipeline_lock:
                self._amf_pipeline = None

    @staticmethod
    def _apply_source_chroma(nv12_frame, source_chroma):
        # AMF SR1.0 only upscales luma well; its UV plane is replaced with the source chroma.
        nv12_frame[nv12_frame.shape[0] * 2 // 3:] = source_chroma

    def _sharpen_nv12(self, nv12_frame):
        # Luma only: the colour plane is the source's, and sharpening it would only add fringes.
        sharpen = self._sharpen
        if sharpen > 0:
            luma = nv12_frame[:nv12_frame.shape[0] * 2 // 3]
            luma[:] = unsharp_mask(luma, sharpen)

    def _publish_amf_frame(self, frame, frame_index, fps, h264_stream, frame_started):
        h264_stream.send_frame(frame)
        with self._condition:
            self._latest_encoded = None
            self._latest_nv12 = frame
            if self._loading:
                self._startup_buffer_frames_sent += 1
                if (
                    h264_stream.has_encoded_frame
                    and self._startup_buffer_frames_sent
                    >= self._startup_buffer_frames_required
                ):
                    self._loading = False
                elif h264_stream.has_encoded_frame:
                    self._loading_stage = "Buffering preview"
                else:
                    self._loading_stage = "Waiting for H.264 encoder output"
            self._position = frame_index / fps
            self._sequence += 1
            self._cache_misses += 1
            self._update_processing_fps()
            self._condition.notify_all()

    def _set_loading_stage(self, stage):
        with self._condition:
            self._loading_stage = stage
            self._condition.notify_all()

    def _update_processing_fps(self):
        # Rate of frames actually delivered over the last second. Per-frame latency (read -> publish)
        # is wrong here: the AMF pipeline keeps several frames in flight, so latency is a multiple
        # of the frame time. Per-frame intervals are too jittery because of the pacing sleeps.
        now = time.monotonic()
        times = self._publish_times
        if times and now - times[-1] > 2.0:
            times.clear()  # pause or seek: not processing speed
        times.append(now)
        while now - times[0] > 1.0:
            times.popleft()
        if len(times) >= 2 and times[-1] > times[0]:
            self._processing_fps = (len(times) - 1) / (times[-1] - times[0])

    def _get_cached_frame(self, frame_index):
        return self._cache.get(frame_index)

    def _cache_frame(self, frame_index, encoded):
        self._cache.put(frame_index, encoded)

    @staticmethod
    def _process_frame(frame, upscaler, output_size=None):
        if upscaler is not None:
            output = upscaler.enhance(frame)
            if output_size and output.shape[1::-1] != output_size:
                output = cv2.resize(output, output_size, interpolation=cv2.INTER_AREA)
            return output
        output_width, output_height = output_size or (frame.shape[1], frame.shape[0])
        source_height, source_width = frame.shape[:2]
        scale = min(
            output_width / source_width,
            output_height / source_height,
        )
        resized_width = round(source_width * scale)
        resized_height = round(source_height * scale)
        # No model occupies the GPU on this path, so OpenCL runs it ~2x faster than the CPU.
        source = cv2.UMat(frame) if opencl_available() else frame
        resized = _sharpen_edges(
            cv2.resize(source, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        )
        output = cv2.copyMakeBorder(
            resized,
            (output_height - resized_height) // 2,
            output_height - resized_height - (output_height - resized_height) // 2,
            (output_width - resized_width) // 2,
            output_width - resized_width - (output_width - resized_width) // 2,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        return output.get() if isinstance(output, cv2.UMat) else output

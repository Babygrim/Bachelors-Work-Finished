"""Frame rate of every video pipeline flow (temporal denoise -> FBCNN -> upscale/unsharp -> output).

Uses the application's own components and reproduces its two thread layouts:
  * export:    reader thread (decode + temporal filter) -> main thread (FBCNN, upscaler or
               resize + unsharp mask) -> writer thread (FFmpeg encoder), queues as in media_exporter;
  * real time: one loop (decode -> stages -> upscale) with the preview encoder pool of
               realtime_video (JPEG/PNG, published in order), without pacing, i.e. the ceiling.
It also runs the unmodified RealTimeVideoProcessor (paced to the source) for the flows the
application offers today. Results: Thesis/experiments/results/pipeline_fps.json.

Usage: .venv/Scripts/python Thesis/experiments/pipeline_fps.py VIDEO_360P.mp4 [--quick]
"""
import argparse
import json
import platform
import queue
import statistics
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.config.constants import IMAGE_TILE_OVERLAP, IMAGE_TILE_SIZE  # noqa: E402
from core.models.factory import create_upscaler  # noqa: E402
from core.models.restorer import create_restorer, strength_value  # noqa: E402
from core.models.weights import BACKEND_DIRECTML, model_label  # noqa: E402
from core.processing.temporal_denoise import TemporalDenoiser  # noqa: E402
from core.services.ffmpeg_utils import find_ffmpeg_path  # noqa: E402
from core.services.media_exporter import VIDEO_PIPELINE_DEPTH, _start_frame_encoder, _video_encoder  # noqa: E402
from core.services.opencl_device import opencl_available, opencl_is_discrete  # noqa: E402
from core.services.realtime_video import (  # noqa: E402
    FRAME_FORMATS,
    RealTimeVideoProcessor,
    _encoder_threads,
    _sharpen_edges,
)
from core.services.upscalers.gpu_realtime import GPU_REALTIME_SUFFIX  # noqa: E402

COMPACT = "2x-NomosUni-compact-multijpg_fp16"
RRDB = "2x-RealESRGAN_x2plus_fp16"
SCALE = 2


def read_frames(path, count):
    capture = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < count:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    return frames, fps


def ms(samples):
    return {"median_ms": round(statistics.median(samples), 2), "mean_ms": round(statistics.mean(samples), 2)}


def time_stage(fn, frames, warmup=3):
    for frame in frames[:warmup]:
        fn(frame)
    samples = []
    for frame in frames:
        started = time.perf_counter()
        fn(frame)
        samples.append((time.perf_counter() - started) * 1000)
    return ms(samples)


class Stages:
    """Lazily built models, shared by all runs (session creation is not part of the frame time)."""

    def __init__(self, frame_size):
        self.frame_size = frame_size
        self._cache = {}

    def get(self, name):
        if name not in self._cache:
            if name == "fbcnn":
                self._cache[name] = create_restorer(strength_value("manual", 50), self.frame_size)
            elif name in ("compact", "rrdb"):
                stem = COMPACT if name == "compact" else RRDB
                self._cache[name] = create_upscaler(
                    model_label(stem, BACKEND_DIRECTML), SCALE, IMAGE_TILE_SIZE, IMAGE_TILE_OVERLAP,
                    frame_size=self.frame_size,
                )
        return self._cache[name]


def unsharp_upscale(frame, target_size, use_opencl):
    """The application's model-free path (resize + edge-aware unsharp mask)."""
    source = cv2.UMat(frame) if use_opencl else frame
    out = _sharpen_edges(cv2.resize(source, target_size, interpolation=cv2.INTER_LINEAR))
    return out.get() if isinstance(out, cv2.UMat) else out


def temporal_gpu(mode, model_running):
    # Same rule as time_estimator.prefer_opencl_temporal for an integrated GPU; on a discrete GPU
    # the app compares estimated stage times, here OpenCL is used whenever it is available.
    if mode == "off" or not opencl_available():
        return False
    return True if opencl_is_discrete() else not model_running


def make_process(stages, restore, upscale, target_size):
    restorer = stages.get("fbcnn") if restore else None
    upscaler = stages.get(upscale) if upscale in ("compact", "rrdb") else None
    sharpen_opencl = opencl_available()

    def process(frame):
        if restorer is not None:
            frame = restorer.enhance(frame)
        if upscaler is not None:
            return upscaler.enhance(frame)
        if upscale == "unsharp":
            return unsharp_upscale(frame, target_size, sharpen_opencl)
        return frame

    return process


def export_run(video, frames_limit, stages, temporal, restore, upscale, ffmpeg):
    """Export layout of media_exporter.upscale_video_worker; returns steady-state fps."""
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    src = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    target = (src[0] * SCALE, src[1] * SCALE) if upscale != "none" else src
    process = make_process(stages, restore, upscale, target)
    model_running = restore or upscale in ("compact", "rrdb")
    denoiser = (
        TemporalDenoiser(temporal, use_gpu=temporal_gpu(temporal, model_running))
        if temporal != "off" else None
    )
    source_q = queue.Queue(maxsize=VIDEO_PIPELINE_DEPTH)
    output_q = queue.Queue(maxsize=VIDEO_PIPELINE_DEPTH)
    written = []
    out_dir = Path(tempfile.mkdtemp(prefix="pipeline_fps_"))
    log = open(out_dir / "ffmpeg.log", "wb")

    def reader():
        read = 0
        while read < frames_limit:
            ok, frame = capture.read()
            if not ok:
                break
            read += 1
            for ready in (denoiser.push(frame) if denoiser else [frame]):
                source_q.put(ready)
        if denoiser:
            for ready in denoiser.flush():
                source_q.put(ready)
        source_q.put(None)

    def writer():
        encoder = None
        while True:
            item = output_q.get()
            if item is None:
                break
            if encoder is None:
                encoder = _start_frame_encoder(
                    ffmpeg, item.shape[1::-1], fps, video, out_dir / "out.mp4",
                    (0.0, frames_limit / fps), log,
                )
            encoder.stdin.write(memoryview(np.ascontiguousarray(item)).cast("B"))
            written.append(time.perf_counter())
        encoder.stdin.close()
        encoder.wait()

    threads = [threading.Thread(target=reader, daemon=True), threading.Thread(target=writer, daemon=True)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    while True:
        frame = source_q.get()
        if frame is None:
            break
        output_q.put(process(frame))
    output_q.put(None)
    for thread in threads:
        thread.join()
    total = time.perf_counter() - started
    capture.release()
    log.close()
    skip = min(8, len(written) // 4)
    steady = (len(written) - 1 - skip) / (written[-1] - written[skip])
    return {"frames": len(written), "steady_fps": round(steady, 2), "wall_fps": round(len(written) / total, 2),
            "encoder": _video_encoder(ffmpeg, target)[0]}


def realtime_run(frames, stages, temporal, restore, upscale, frame_format):
    """Loop of RealTimeVideoProcessor._run with the extra stages inserted, without pacing."""
    target = (frames[0].shape[1] * SCALE, frames[0].shape[0] * SCALE)
    process = make_process(stages, restore, upscale, target)
    model_running = restore or upscale == "compact"
    denoiser = (
        TemporalDenoiser(temporal, use_gpu=temporal_gpu(temporal, model_running))
        if temporal != "off" else None
    )
    extension, params, _ = FRAME_FORMATS[frame_format]
    threads = _encoder_threads(frame_format)
    pool = ThreadPoolExecutor(max_workers=threads)
    inflight = deque()
    published = []

    def encode(image):
        return cv2.imencode(extension, image, params)[1].tobytes()

    def complete(future):
        future.result()
        published.append(time.perf_counter())

    for frame in frames:
        ready = denoiser.push(frame) if denoiser else [frame]
        for item in ready:
            inflight.append(pool.submit(encode, process(item)))
            while inflight and (len(inflight) > threads or inflight[0].done()):
                complete(inflight.popleft())
    while inflight:
        complete(inflight.popleft())
    pool.shutdown()
    skip = min(8, len(published) // 4)
    return round((len(published) - 1 - skip) / (published[-1] - published[skip]), 2)


def app_preview_run(video, model, frame_format, seconds):
    """The unmodified RealTimeVideoProcessor, paced to the source frame rate."""
    processor = RealTimeVideoProcessor(video, model, SCALE, frame_format=frame_format)
    processor._cache.configure(1)  # measure processing, not replay from an earlier run
    processor.start(0.0)
    sequence, stamps = 0, []
    deadline = time.monotonic() + seconds + 15
    while time.monotonic() < deadline and processor.running:
        sequence, encoded = processor.wait_for_frame(sequence, timeout=2.0)
        if encoded is not None:
            stamps.append(time.perf_counter())
        if len(stamps) >= 2 and stamps[-1] - stamps[1] >= seconds:
            break
    processor.stop()
    if processor.error:
        return {"error": processor.error}
    steady = stamps[min(5, len(stamps) // 4):]
    return {"fps": round((len(steady) - 1) / (steady[-1] - steady[0]), 2), "frames": len(stamps)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--quick", action="store_true", help="fewer frames")
    args = parser.parse_args()
    video = Path(args.video).resolve()
    count = 48 if args.quick else 96
    frames, fps = read_frames(video, count)
    src = frames[0].shape[1::-1]
    target = (src[0] * SCALE, src[1] * SCALE)
    stages = Stages(src)
    ffmpeg = find_ffmpeg_path()
    results = {
        "video": video.name, "source": f"{src[0]}x{src[1]}", "source_fps": round(fps, 3),
        "machine": platform.processor(), "opencl": opencl_available(), "opencl_discrete": opencl_is_discrete(),
        "stages_ms": {}, "export": [], "realtime": [], "app_preview": [],
    }

    def log(*items):
        print(*items, flush=True)

    # Per-stage times, one call at a time.
    capture = cv2.VideoCapture(str(video))
    decode = []
    for _ in range(count):
        started = time.perf_counter()
        capture.read()
        decode.append((time.perf_counter() - started) * 1000)
    capture.release()
    st = results["stages_ms"]
    st["decode"] = ms(decode)
    for mode in ("light", "strong"):
        for gpu in ((False, True) if opencl_available() else (False,)):
            denoiser = TemporalDenoiser(mode, use_gpu=gpu)
            st[f"temporal_{mode}_{'opencl' if gpu else 'cpu'}"] = time_stage(denoiser.push, frames)
    st["fbcnn"] = time_stage(stages.get("fbcnn").enhance, frames[:48])
    st["compact"] = time_stage(stages.get("compact").enhance, frames[:48])
    st["rrdb"] = time_stage(stages.get("rrdb").enhance, frames[:12], warmup=2)
    st["unsharp_cpu"] = time_stage(lambda f: unsharp_upscale(f, target, False), frames)
    if opencl_available():
        st["unsharp_opencl"] = time_stage(lambda f: unsharp_upscale(f, target, True), frames)
    big = cv2.resize(frames[0], target)
    for name, (extension, params, _) in FRAME_FORMATS.items():
        st[f"encode_{name}_{target[0]}x{target[1]}"] = time_stage(
            lambda f, e=extension, p=params: cv2.imencode(e, f, p), [big] * 30)
        st[f"encode_{name}_{target[0]}x{target[1]}"]["kb"] = round(
            len(cv2.imencode(extension, big, params)[1]) / 1024)
    log(json.dumps(st, indent=1))

    upscales = ("none", "unsharp", "compact", "rrdb")
    for upscale in upscales:
        for restore in (False, True):
            for temporal in ("off", "light", "strong"):
                if upscale == "none" and not restore and temporal == "off":
                    continue
                limit = 24 if upscale == "rrdb" else count
                row = {"temporal": temporal, "fbcnn": restore, "upscale": upscale,
                       **export_run(video, limit, stages, temporal, restore, upscale, ffmpeg)}
                results["export"].append(row)
                log("export", row)

    for upscale in ("unsharp", "compact"):
        for restore in (False, True):
            for temporal in ("off", "light", "strong"):
                row = {"temporal": temporal, "fbcnn": restore, "upscale": upscale}
                for frame_format in FRAME_FORMATS:
                    row[frame_format] = realtime_run(frames, stages, temporal, restore, upscale, frame_format)
                results["realtime"].append(row)
                log("realtime", row)

    for model in (COMPACT + GPU_REALTIME_SUFFIX, "ESPCN_x2"):
        for frame_format in FRAME_FORMATS:
            row = {"model": model, "format": frame_format, **app_preview_run(video, model, frame_format, 8)}
            results["app_preview"].append(row)
            log("app_preview", row)

    out = ROOT / "Thesis/experiments/results/pipeline_fps.json"
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    log("saved", out)


if __name__ == "__main__":
    main()

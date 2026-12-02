"""Reproduce the thesis measurements using the application, not replacement algorithms.

Run from the repository root with .venv\\Scripts\\python.exe. No downloads.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import onnxruntime as ort
from skimage import data
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "results"
FIG = ROOT / "Thesis" / "images" / "experiments"
COMPACT = "2x-NomosUni-compact-multijpg_fp16"
MODELS = {
    "Compact FP16": COMPACT,
    "Compact FP32": "2x-NomosUni-compact-multijpg_fp32",
    "RRDB FP16": "2x-REAL-General_fp16",
}
SEEDS = (2026, 2027, 2028)


def save(name: str, payload: object) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def references() -> dict[str, np.ndarray]:
    return {
        name: cv2.cvtColor(getattr(data, name)(), cv2.COLOR_RGB2BGR)
        for name in ("astronaut", "coffee", "chelsea")
    }


def quality(reference: np.ndarray, result: np.ndarray) -> dict[str, float]:
    if reference.shape != result.shape or result.dtype != np.uint8:
        raise ValueError(f"Unexpected result: {result.shape}, {result.dtype}")
    return {
        "psnr": float(peak_signal_noise_ratio(reference, result, data_range=255)),
        "ssim": float(structural_similarity(
            reference, result, data_range=255, channel_axis=2,
            gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
        )),
    }


def panel(name: str, images: list[np.ndarray], labels: list[str],
          crop: tuple[int, int, int, int] | None = None) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(images), figsize=(3.3 * len(images), 3.5))
    for ax, image, label in zip(np.atleast_1d(axes), images, labels):
        if crop is not None:
            x, y, w, h = crop
            image = image[y:y + h, x:x + w]
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), interpolation="nearest")
        ax.set_title(label, fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def environment() -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("FFmpeg is required.")
    hardware = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command",
         "$c=Get-CimInstance Win32_Processor; "
         "$g=Get-CimInstance Win32_VideoController; "
         "$m=Get-CimInstance Win32_ComputerSystem; "
         "@{cpu=$c.Name;gpu=$g.Name;driver=$g.DriverVersion;"
         "ram_bytes=$m.TotalPhysicalMemory}|ConvertTo-Json -Compress"],
        text=True,
    )
    weight_paths = [ROOT / "weights" / f"{name}.onnx" for name in MODELS.values()]
    weight_paths += list((ROOT / "weights" / "restore").glob("*_fp16.onnx"))
    save("environment", {
        "utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "opencv": cv2.__version__, "numpy": np.__version__, "ort": ort.__version__,
        "providers": ort.get_available_providers(), "hardware": json.loads(hardware),
        "ffmpeg": subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0],
        "weights_sha256": {str(p.relative_to(ROOT)): digest(p) for p in weight_paths},
        "code_sha256": {
            str(p.relative_to(ROOT)): digest(p) for p in (ROOT / "core").rglob("*.py")
        },
        "benchmark_sha256": digest(Path(__file__)),
        "seeds": SEEDS,
        "ssim": "RGB-channel mean; Gaussian window sigma=1.5; population covariance; data_range=255",
        "psnr": "All BGR channels; data_range=255; no border crop",
    })


def image_noise() -> None:
    from core.models.denoiser import create_denoiser
    from core.processing.effects.filters import bilateral_denoise
    from core.processing.noise import estimate_noise_sigma

    rows = []
    for name, clean in references().items():
        for sigma in (10, 25, 40):
            for seed in SEEDS:
                noise = np.random.default_rng(seed).normal(0, sigma, clean.shape)
                noisy = np.clip(np.rint(clean.astype(np.float32) + noise), 0, 255).astype(np.uint8)
                estimated = estimate_noise_sigma(noisy)
                results = {"Noisy": noisy, "Bilateral Auto": bilateral_denoise(noisy, estimated)}
                for label, level in (("FFDNet Auto", estimated), ("FFDNet Known", sigma)):
                    denoiser = create_denoiser(level, clean.shape[1::-1])
                    if denoiser.device != "DmlExecutionProvider":
                        raise RuntimeError(f"Unexpected provider: {denoiser.device}")
                    results[label] = denoiser.enhance(noisy)
                    del denoiser
                for label, result in results.items():
                    rows.append({
                        "image": name, "sigma": sigma, "seed": seed,
                        "estimated_sigma": estimated, "method": label, **quality(clean, result),
                    })
                if name == "astronaut" and sigma == 25 and seed == SEEDS[0]:
                    panel("noise_comparison", [clean, noisy, results["Bilateral Auto"], results["FFDNet Auto"]],
                          ["Reference", "Noise: sigma=25", "Bilateral Auto", "FFDNet Auto"],
                          (180, 130, 170, 170))
                save("noise", rows)
                print(f"noise {name} sigma={sigma} seed={seed}", flush=True)


def image_jpeg() -> None:
    from core.models.restorer import create_restorer, resolve_strength

    rows = []
    for name, clean in references().items():
        for qf in (10, 30, 50):
            ok, encoded = cv2.imencode(".jpg", clean, [cv2.IMWRITE_JPEG_QUALITY, qf])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            jpeg = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            strength = resolve_strength("auto", 50, [jpeg])
            restorer = create_restorer(strength, clean.shape[1::-1])
            restored = restorer.enhance(jpeg)
            for label, result in (("JPEG", jpeg), ("FBCNN Auto", restored)):
                rows.append({"image": name, "qf": qf, "strength": strength,
                             "method": label, **quality(clean, result)})
            if name == "coffee" and qf == 10:
                panel("jpeg_comparison", [clean, jpeg, restored],
                      ["Reference", "JPEG Q=10", "FBCNN Auto"], (120, 110, 220, 220))
            del restorer
            gc.collect()
            save("jpeg", rows)
            print(f"jpeg {name} q={qf}", flush=True)


def upscaling_quality() -> None:
    from core.models.factory import create_upscaler

    rows = []
    for name, clean in references().items():
        h, w = clean.shape[:2]
        clean = clean[:h // 2 * 2, :w // 2 * 2].copy()
        low = cv2.resize(clean, (clean.shape[1] // 2, clean.shape[0] // 2),
                         interpolation=cv2.INTER_AREA)
        outputs = {
            "Bicubic": cv2.resize(low, clean.shape[1::-1], interpolation=cv2.INTER_CUBIC),
            "Lanczos": cv2.resize(low, clean.shape[1::-1], interpolation=cv2.INTER_LANCZOS4),
        }
        for label in ("Compact FP16", "RRDB FP16"):
            upscaler = create_upscaler(MODELS[label], 2, 384, 32, frame_size=low.shape[1::-1])
            outputs[label] = upscaler.enhance(low)
            del upscaler
            gc.collect()
        for label, output in outputs.items():
            rows.append({"image": name, "method": label, **quality(clean, output)})
        if name == "chelsea":
            panel("sr_comparison", [clean, outputs["Bicubic"], outputs["Compact FP16"], outputs["RRDB FP16"]],
                  ["Reference", "Bicubic x2", "Compact x2", "RRDB x2"], (80, 60, 170, 170))
        save("sr_quality", rows)


def video_speed() -> None:
    from core.models.factory import create_upscaler

    rows = []
    source = references()["coffee"]
    for width, height in ((640, 360), (960, 540), (1280, 720)):
        base = cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)
        frames = [np.roll(base, index * 2, axis=1).copy() for index in range(20)]
        for label in ("Bicubic", *MODELS):
            start = time.perf_counter()
            upscaler = None
            if label == "Bicubic":
                def process(frame: np.ndarray) -> np.ndarray:
                    return cv2.resize(frame, (width * 2, height * 2), interpolation=cv2.INTER_CUBIC)
            else:
                upscaler = create_upscaler(MODELS[label], 2, 384, 32, frame_size=(width, height))
                if upscaler.device != "DmlExecutionProvider":
                    raise RuntimeError("DirectML benchmark fell back to CPU")
                process = upscaler.enhance
            setup = time.perf_counter() - start
            for frame in frames[:3]:
                process(frame)
            for repeat in range(3):
                timings = []
                for frame in frames:
                    start = time.perf_counter()
                    result = process(frame)
                    timings.append((time.perf_counter() - start) * 1000)
                    if result.shape != (height * 2, width * 2, 3):
                        raise ValueError(f"Incorrect output: {result.shape}")
                rows.append({
                    "method": label, "width": width, "height": height,
                    "repeat": repeat, "setup_seconds": setup, "times_ms": timings,
                    "mean_ms": float(np.mean(timings)), "p95_ms": float(np.percentile(timings, 95)),
                    "fps": 1000 / float(np.mean(timings)),
                })
                save("speed", rows)
                print(f"speed {label} {width}x{height} repeat={repeat}: {rows[-1]['fps']:.2f} fps",
                      flush=True)
            del process, upscaler
            gc.collect()


def temporal_noise() -> None:
    from core.models.denoiser import create_denoiser
    from core.processing.temporal_denoise import TemporalDenoiser

    rows = []
    coffee = cv2.resize(references()["coffee"], (320, 192), interpolation=cv2.INTER_AREA)
    astronaut = cv2.resize(references()["astronaut"], (320, 192), interpolation=cv2.INTER_AREA)
    for scenario in ("static", "translation", "scene_cut"):
        clean = []
        for index in range(30):
            source = astronaut if scenario == "scene_cut" and index >= 15 else coffee
            shift = 0 if scenario == "static" else index
            matrix = np.float32([[1, 0, shift], [0, 1, 0]])
            clean.append(cv2.warpAffine(source, matrix, (320, 192), borderMode=cv2.BORDER_REFLECT_101))
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            noisy = [np.clip(np.rint(frame.astype(np.float32) + rng.normal(0, 25, frame.shape)),
                             0, 255).astype(np.uint8) for frame in clean]
            outputs = {"Noisy": noisy}
            ffd = create_denoiser(25, (320, 192))
            outputs["FFDNet Known"] = [ffd.enhance(frame) for frame in noisy]
            del ffd
            for mode in ("light", "strong"):
                temporal = TemporalDenoiser(mode, use_gpu=False)
                result = []
                for frame in noisy:
                    result.extend(temporal.push(frame))
                result.extend(temporal.flush())
                if len(result) != len(clean):
                    raise AssertionError("Temporal filter changed the frame count")
                outputs[mode] = result
            for method, result in outputs.items():
                errors = [frame.astype(np.float32) - ref.astype(np.float32)
                          for frame, ref in zip(result, clean)]
                delta = [float(np.mean(np.abs(errors[i] - errors[i - 1])))
                         for i in range(1, len(errors)) if not (scenario == "scene_cut" and i == 15)]
                rows.append({
                    "scenario": scenario, "seed": seed, "method": method,
                    "frames": len(result),
                    "psnr": float(np.mean([quality(a, b)["psnr"] for a, b in zip(clean, result)])),
                    "ssim": float(np.mean([quality(a, b)["ssim"] for a, b in zip(clean, result)])),
                    "residual_delta": float(np.mean(delta)),
                    "cut_frame_psnr": quality(clean[15], result[15])["psnr"],
                })
            if scenario == "scene_cut" and seed == SEEDS[0]:
                panel("temporal_cut", [clean[15], noisy[15], outputs["light"][15], outputs["strong"][15]],
                      ["Reference: cut", "Noise: sigma=25", "Temporal Light", "Temporal Strong"])
            save("temporal", rows)
            print(f"temporal {scenario} seed={seed}", flush=True)


def make_clip() -> Path:
    path = OUT / "controlled_360p.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 30, (640, 360))
    if not writer.isOpened():
        raise RuntimeError("Cannot open the lossless FFV1 writer")
    base = cv2.resize(references()["coffee"], (640, 360), interpolation=cv2.INTER_AREA)
    try:
        for i in range(90):
            matrix = np.float32([[1, 0, i], [0, 1, 0]])
            writer.write(cv2.warpAffine(base, matrix, (640, 360), borderMode=cv2.BORDER_REFLECT_101))
    finally:
        writer.release()
    return path


def realtime() -> None:
    from core.services.realtime_video import RealTimeVideoProcessor
    from core.services.upscalers.gpu_realtime import GPU_REALTIME_SUFFIX
    from core.services.upscalers.constants import AMD_VIDEO_SR_MODEL

    path = make_clip()
    rows = []
    for label in (COMPACT + GPU_REALTIME_SUFFIX, "ESPCN_x2", AMD_VIDEO_SR_MODEL):
        for repeat in range(2):
            processor = RealTimeVideoProcessor(path, label, 2, output_size=(1280, 720),
                                               ffmpeg_path=shutil.which("ffmpeg"))
            times = []
            started = time.perf_counter()
            sequence = 0
            stream = None
            encoded = bytearray()
            try:
                if not processor.start():
                    raise RuntimeError("Preview did not start")
                while processor.running:
                    if label == AMD_VIDEO_SR_MODEL:
                        if stream is None:
                            stream = processor.wait_for_h264_stream(0, timeout=0.001)
                        if stream is not None:
                            chunk, _ = stream.read_chunk(timeout=0.001)
                            if chunk:
                                encoded.extend(chunk)
                    new_sequence, _ = processor.wait_for_frame(sequence, timeout=0.005)
                    if new_sequence != sequence:
                        times.append((new_sequence, time.perf_counter() - started))
                        sequence = new_sequence
                    if time.perf_counter() - started > 120:
                        raise TimeoutError("Preview exceeded 120 s")
                if processor.error:
                    raise RuntimeError(processor.error)
                if stream is not None:
                    finished = False
                    while not finished:
                        chunk, finished = stream.read_chunk(timeout=0.5)
                        if chunk:
                            encoded.extend(chunk)
                        if time.perf_counter() - started > 120:
                            raise TimeoutError("H.264 output did not finish")
                    (OUT / f"amf_preview_pass{repeat + 1}.mp4").write_bytes(encoded)
                diagnostics = processor.diagnostics
                if sequence != 90 or len(times) < 2:
                    raise AssertionError(f"Preview produced {sequence}/90 frames")
                rows.append({
                    "model": label, "pass": repeat + 1, "seconds": time.perf_counter() - started,
                    "first_frame_seconds": times[0][1], "publication_events": times,
                    "steady_fps": (times[-1][0] - times[0][0]) / (times[-1][1] - times[0][1]),
                    "diagnostics": diagnostics, "input_sha256": digest(path),
                    "scope": "Backend publication only; no browser rendering or audio measurement",
                })
                save("realtime", rows)
                print(f"realtime {label} pass={repeat + 1}: {rows[-1]['steady_fps']:.2f} fps", flush=True)
            finally:
                processor.stop()


def export_video() -> None:
    from core.application import WebApp
    from core.services.media_exporter import upscale_video_worker
    import threading

    path = OUT / "controlled_360p.avi"
    if not path.exists():
        path = make_clip()
    source = ROOT / "TEST_IMAGES" / "Wow Original_2025.05.23-12.57.mp4"
    app = WebApp()
    rows = []
    try:
        cases = [
            ("controlled_compact", path, COMPACT, "off", "off", None),
            ("real_compact", source, COMPACT, "off", "off", (0.0, 2.0)),
            ("real_restore_upscale", source, COMPACT, "auto", "strong", (0.0, 2.0)),
        ]
        for name, input_path, model, restore, temporal, trim in cases:
            output = OUT / f"{name}.mp4"
            options = {"model": model, "factor": 2, "keep_size": False,
                       "restore_mode": restore, "restore_strength": 50, "temporal_denoise": temporal}
            app._job = {"running": True, "status": "Starting"}
            started = time.perf_counter()
            upscale_video_worker(app, input_path, output, options, threading.Event(), trim=trim)
            elapsed = time.perf_counter() - started
            if app._job["status"] != "Complete":
                raise RuntimeError(app._job)
            probe = json.loads(subprocess.check_output(
                ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(output)],
                text=True,
            ))
            video = next(stream for stream in probe["streams"] if stream["codec_type"] == "video")
            rows.append({"case": name, "seconds": elapsed, "options": options, "trim": trim,
                         "input_sha256": digest(input_path), "output": output.name,
                         "decoded_frames": int(video["nb_read_frames"]),
                         "width": video["width"], "height": video["height"],
                         "streams": probe["streams"], "job": app._job.copy()})
            save("exports", rows)
            print(f"export {name}: {elapsed:.3f}s, {video['nb_read_frames']} frames", flush=True)
    finally:
        app._job_manager.worker.stop()
        app._video_stream.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", required=True, choices=(
        "environment", "images", "speed", "temporal", "realtime", "exports"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.part == "environment":
        environment()
    elif args.part == "images":
        image_noise()
        image_jpeg()
        upscaling_quality()
    elif args.part == "speed":
        video_speed()
    elif args.part == "temporal":
        temporal_noise()
    elif args.part == "realtime":
        realtime()
    else:
        export_video()


if __name__ == "__main__":
    main()

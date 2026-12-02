"""Compare the export encoders (hardware H.264 vs libx264) on upscaled frames: speed, PSNR, size.

Uses the exact settings of core/services/media_exporter.py, so the result tells which encoder the
export should prefer on this machine. Frames come from --input (each frame resized to --size, as
an upscaler output would be) or from a synthetic panning test pattern.

Usage:
    python scripts/benchmark_encoders.py
    python scripts/benchmark_encoders.py --input clip.mp4 --frames 120 --size 3840x2160
"""

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from core.services.ffmpeg_utils import find_ffmpeg_path  # noqa: E402
from core.services.media_exporter import _X264_ARGS, HARDWARE_ENCODERS, _encoder_works  # noqa: E402


def load_frames(path, count, size):
    if path:
        capture = cv2.VideoCapture(str(path))
        frames = []
        while len(frames) < count:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC))
        return frames
    width, height = size
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 256, (height + 200, width + 200, 3), dtype=np.uint8), (0, 0), 2.5)
    for _ in range(60):
        center = (int(rng.integers(width)), int(rng.integers(height)))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        cv2.circle(base, center, int(rng.integers(10, height // 5)), color, 2, cv2.LINE_AA)
    return [
        base[int(i * 0.9):int(i * 0.9) + height, int(i * 1.7):int(i * 1.7) + width].copy()
        for i in range(count)
    ]


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def run(ffmpeg, name, codec_args, frames, fps, folder):
    height, width = frames[0].shape[:2]
    output = folder / f"{name}.mp4"
    command = [
        ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
        *codec_args, str(output),
    ]
    started = time.perf_counter()
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for frame in frames:
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    error = process.stderr.read().decode(errors="replace").strip()
    if process.wait() != 0:
        print(f"{name:10} failed: {error[:200]}")
        return
    elapsed = time.perf_counter() - started
    capture = cv2.VideoCapture(str(output))
    scores = []
    for frame in frames:
        ok, decoded = capture.read()
        if not ok:
            break
        scores.append(psnr(decoded, frame))
    print(f"{name:10} {len(frames) / elapsed:6.1f} fps   PSNR {np.mean(scores):5.2f} dB   "
          f"{output.stat().st_size / 1024 / 1024:6.2f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, help="Video to take frames from (default: synthetic).")
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--size", default="1920x1080", help="Encoded frame size, WxH.")
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()

    ffmpeg = find_ffmpeg_path()
    if ffmpeg is None:
        sys.exit("FFmpeg not found.")
    size = tuple(int(v) for v in args.size.lower().split("x"))
    frames = load_frames(args.input, args.frames, size)
    if not frames:
        sys.exit("No frames.")
    print(f"{len(frames)} frames at {size[0]}x{size[1]}; FFmpeg: {ffmpeg}")
    with tempfile.TemporaryDirectory() as folder:
        for name, codec_args in (*HARDWARE_ENCODERS, ("libx264", _X264_ARGS)):
            if name != "libx264" and not _encoder_works(ffmpeg, codec_args, size):
                print(f"{name:10} not available on this machine at {size[0]}x{size[1]}")
                continue
            run(ffmpeg, name, codec_args, frames, args.fps, Path(folder))


if __name__ == "__main__":
    main()

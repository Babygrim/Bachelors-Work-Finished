"""Upscale one frame of a stock clip from 360p and compare it with the clip's own 720p version.

The clip is published in several renditions (Thesis, table 1.1), so the 720p rendition of the
same frame is a real reference: this checks how close client-side upscaling gets to it.

Usage (from the repository root):
    .venv/Scripts/python Thesis/experiments/stock_comparison.py LOW_360P.mp4 HIGH_720P.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_benchmarks import COMPACT, FIG, OUT, ROOT, quality  # noqa: E402

sys.path.insert(0, str(ROOT))
from core.models.factory import create_upscaler  # noqa: E402
from core.models.restorer import create_restorer, resolve_strength  # noqa: E402
from core.processing.temporal_denoise import TemporalDenoiser  # noqa: E402


def read_frames(path: Path, start: int, count: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(count):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Cannot read frame {start + len(frames)} of {path}")
        frames.append(frame)
    capture.release()
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("low", type=Path)
    parser.add_argument("high", type=Path)
    parser.add_argument("--frame", type=int, default=600)
    parser.add_argument("--crop", type=int, nargs=4, default=(470, 150, 320, 180),
                        metavar=("X", "Y", "W", "H"), help="crop of the 720p frame for the figure")
    args = parser.parse_args()

    # Five neighbours, so the strong temporal filter sees its full window around the frame.
    low = read_frames(args.low, args.frame - 2, 5)
    reference = read_frames(args.high, args.frame, 1)[0]
    size = reference.shape[1::-1]
    centre = low[2]

    temporal = TemporalDenoiser("strong", use_gpu=False)
    filtered = []
    for frame in low:
        filtered.extend(temporal.push(frame))
    filtered.extend(temporal.flush())
    restorer = create_restorer(resolve_strength("auto", 50, [filtered[2]]), centre.shape[1::-1])
    restored = restorer.enhance(filtered[2])
    del restorer

    upscaler = create_upscaler(COMPACT, 2, 384, 32, frame_size=centre.shape[1::-1])
    results = {
        "bicubic": cv2.resize(centre, size, interpolation=cv2.INTER_CUBIC),
        "compact": upscaler.enhance(centre),
        "restore": upscaler.enhance(restored),
        "reference": reference,
    }
    metrics = {name: quality(reference, image)
               for name, image in results.items() if name != "reference"}

    x, y, w, h = args.crop
    for name, image in results.items():
        crop = cv2.resize(image[y:y + h, x:x + w], None, fx=2, fy=2,
                          interpolation=cv2.INTER_LANCZOS4)
        # JPEG at quality 95: no visible loss at print size, a fraction of the PNG's weight.
        cv2.imwrite(str(FIG / f"stock_{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    payload = {"low": args.low.name, "high": args.high.name, "frame": args.frame,
               "crop": [x, y, w, h], "model": COMPACT, "metrics": metrics}
    (OUT / "stock_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for name, value in metrics.items():
        print(f"{name:8s} PSNR {value['psnr']:.2f} dB  SSIM {value['ssim']:.4f}")


if __name__ == "__main__":
    main()

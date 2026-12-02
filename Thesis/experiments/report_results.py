"""Build tables from saved measurements and lossless images for vertical comparisons."""

from __future__ import annotations

import argparse
import gc
import json
import re
import statistics
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_benchmarks import FIG, MODELS, OUT, ROOT, SEEDS, digest, quality, references


def load(name: str) -> list[dict]:
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def table(name: str, headers: list[str], rows: list[list[str]], columns: str) -> None:
    specs = re.findall(r"p\{[^}]+\}|[clr]", columns)
    if "".join(specs) != columns or len(specs) != len(headers):
        raise ValueError(f"Invalid columns for {name}: {columns}")
    if any(len(row) != len(headers) for row in rows):
        raise ValueError(f"Inconsistent row width in {name}")
    content = [r"\begin{tabular}{|" + "|".join(specs) + "|}", r"\hline",
               " & ".join(headers) + r" \\ \hline"]
    content += [" & ".join(row) + r" \\ \hline" for row in rows]
    content += [r"\end{tabular}"]
    (OUT / f"{name}_table.tex").write_text("\n".join(content) + "\n", encoding="utf-8")


def number(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", "{,}")


def save_comparison(name: str, images: dict[str, np.ndarray],
                    crop: tuple[int, int, int, int] | None = None) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for label, image in images.items():
        if crop is not None:
            x, y, width, height = crop
            image = image[y:y + height, x:x + width]
            if image.shape[:2] != (height, width):
                raise ValueError(f"Crop exceeds the image: {name}/{label}")
        path = FIG / f"{name}_{label}.png"
        if not cv2.imwrite(str(path), image):
            raise RuntimeError(f"Cannot save {path}")


def regenerate_comparisons() -> None:
    """Replay only the illustrated cases; never overwrite benchmark measurements."""
    from core.models.denoiser import create_denoiser
    from core.models.factory import create_upscaler
    from core.models.restorer import create_restorer, resolve_strength
    from core.processing.effects.filters import bilateral_denoise
    from core.processing.noise import estimate_noise_sigma
    from core.processing.temporal_denoise import TemporalDenoiser

    environment = json.loads((OUT / "environment.json").read_text(encoding="utf-8"))
    for group in ("weights_sha256", "code_sha256"):
        for name, expected in environment[group].items():
            if digest(ROOT / name) != expected:
                raise RuntimeError(f"Benchmark input changed: {name}")

    checked = []

    def check(series: str, selector: dict, reference: np.ndarray,
              output: np.ndarray, cut: bool = False) -> None:
        rows = [row for row in load(series)
                if all(row.get(key) == value for key, value in selector.items())]
        if len(rows) != 1:
            raise ValueError(f"Expected one saved result for {series}: {selector}")
        actual = quality(reference, output)
        expected = ({"psnr": rows[0]["cut_frame_psnr"]} if cut
                    else {key: rows[0][key] for key in actual})
        if any(abs(actual[key] - value) > 0.0001 for key, value in expected.items()):
            raise AssertionError(f"Replayed image differs: {series}, {selector}, {actual}")
        checked.append({"series": series, **selector, "expected": expected,
                        "replayed": {key: actual[key] for key in expected}})

    sources = references()
    clean = sources["astronaut"]
    rng = np.random.default_rng(SEEDS[0])
    noisy = np.clip(np.rint(clean.astype(np.float32) + rng.normal(0, 25, clean.shape)),
                    0, 255).astype(np.uint8)
    sigma = estimate_noise_sigma(noisy)
    denoiser = create_denoiser(sigma, clean.shape[1::-1])
    noise = {"reference": clean, "noisy": noisy,
             "bilateral": bilateral_denoise(noisy, sigma),
             "ffdnet": denoiser.enhance(noisy)}
    del denoiser
    for label, method in (("noisy", "Noisy"), ("bilateral", "Bilateral Auto"),
                          ("ffdnet", "FFDNet Auto")):
        check("noise", {"image": "astronaut", "sigma": 25, "seed": SEEDS[0],
                        "method": method}, clean, noise[label])
    save_comparison("noise", noise, (180, 130, 170, 100))

    clean = sources["coffee"]
    ok, encoded = cv2.imencode(".jpg", clean, [cv2.IMWRITE_JPEG_QUALITY, 10])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    jpeg = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    strength = resolve_strength("auto", 50, [jpeg])
    restorer = create_restorer(strength, clean.shape[1::-1])
    restored = restorer.enhance(jpeg)
    del restorer
    for method, image in (("JPEG", jpeg), ("FBCNN Auto", restored)):
        check("jpeg", {"image": "coffee", "qf": 10, "method": method}, clean, image)
    save_comparison("jpeg", {"reference": clean, "input": jpeg, "fbcnn": restored},
                    (120, 110, 220, 220))

    clean = sources["chelsea"]
    height, width = clean.shape[:2]
    clean = clean[:height // 2 * 2, :width // 2 * 2].copy()
    low = cv2.resize(clean, (clean.shape[1] // 2, clean.shape[0] // 2),
                     interpolation=cv2.INTER_AREA)
    sr = {"reference": clean,
          "bicubic": cv2.resize(low, clean.shape[1::-1], interpolation=cv2.INTER_CUBIC)}
    for label, method in (("compact", "Compact FP16"), ("rrdb", "RRDB FP16")):
        upscaler = create_upscaler(MODELS[method], 2, 384, 32, frame_size=low.shape[1::-1])
        sr[label] = upscaler.enhance(low)
        del upscaler
        gc.collect()
    for label, method in (("bicubic", "Bicubic"), ("compact", "Compact FP16"),
                          ("rrdb", "RRDB FP16")):
        check("sr_quality", {"image": "chelsea", "method": method}, clean, sr[label])
    save_comparison("sr", sr, (80, 60, 170, 100))

    coffee = cv2.resize(sources["coffee"], (320, 192), interpolation=cv2.INTER_AREA)
    astronaut = cv2.resize(sources["astronaut"], (320, 192), interpolation=cv2.INTER_AREA)
    frames = [
        cv2.warpAffine(coffee if index < 15 else astronaut,
                       np.float32([[1, 0, index], [0, 1, 0]]), (320, 192),
                       borderMode=cv2.BORDER_REFLECT_101)
        for index in range(30)
    ]
    rng = np.random.default_rng(SEEDS[0])
    noisy_frames = [
        np.clip(np.rint(frame.astype(np.float32) + rng.normal(0, 25, frame.shape)),
                0, 255).astype(np.uint8) for frame in frames
    ]
    cut = {"reference": frames[15], "noisy": noisy_frames[15]}
    for mode in ("light", "strong"):
        temporal = TemporalDenoiser(mode, use_gpu=False)
        filtered = []
        for frame in noisy_frames:
            filtered.extend(temporal.push(frame))
        filtered.extend(temporal.flush())
        if len(filtered) != len(frames):
            raise AssertionError("Temporal replay changed the frame count")
        cut[mode] = filtered[15]
    for label, method in (("noisy", "Noisy"), ("light", "light"), ("strong", "strong")):
        check("temporal", {"scenario": "scene_cut", "seed": SEEDS[0], "method": method},
              frames[15], cut[label], cut=True)
    save_comparison("cut", cut)
    (OUT / "comparison_validation.json").write_text(
        json.dumps({"absolute_metric_tolerance": 0.0001, "checks": checked},
                   ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Replayed and verified {len(checked)} illustrated results; measurements unchanged.")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
    summary = {}
    noise = load("noise")
    rows = []
    means = {}
    for sigma in (10, 25, 40):
        for method in ("Noisy", "Bilateral Auto", "FFDNet Auto", "FFDNet Known"):
            group = [r for r in noise if r["sigma"] == sigma and r["method"] == method]
            mean = statistics.mean(r["psnr"] for r in group)
            means[sigma, method] = mean
            rows.append([str(sigma), method, number(mean),
                         number(statistics.mean(r["ssim"] for r in group), 4)])
    table("noise", [r"$\sigma$", "Метод", "PSNR, дБ", "SSIM"], rows, "clrr")
    summary["noise_gain_over_bilateral"] = {
        str(sigma): means[sigma, "FFDNet Auto"] - means[sigma, "Bilateral Auto"]
        for sigma in (10, 25, 40)
    }
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for method in ("Noisy", "Bilateral Auto", "FFDNet Auto", "FFDNet Known"):
        ax.plot((10, 25, 40), [means[s, method] for s in (10, 25, 40)], "o-", label=method)
    ax.set(xlabel="Заданий рівень шуму σ, градації", ylabel="Середній PSNR, дБ")
    ax.legend(ncol=2, fontsize=10)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "noise_quality.png", dpi=180)
    plt.close(fig)

    jpeg = load("jpeg")
    rows = []
    for qf in (10, 30, 50):
        for method in ("JPEG", "FBCNN Auto"):
            group = [r for r in jpeg if r["qf"] == qf and r["method"] == method]
            rows.append([str(qf), method, number(statistics.mean(r["psnr"] for r in group)),
                         number(statistics.mean(r["ssim"] for r in group), 4)])
    table("jpeg", ["QF", "Метод", "PSNR, дБ", "SSIM"], rows, "clrr")
    rows = [[r["image"], r["method"], number(r["psnr"]), number(r["ssim"], 4)]
            for r in load("sr_quality")]
    table("sr", ["Зображення", "Метод", "PSNR, дБ", "SSIM"], rows, "llrr")

    speeds = load("speed")
    rows = []
    speed_summary = []
    for size in ((640, 360), (960, 540), (1280, 720)):
        for method in ("Bicubic", "Compact FP16", "Compact FP32", "RRDB FP16"):
            group = [r for r in speeds if (r["width"], r["height"]) == size and r["method"] == method]
            values = np.array([v for r in group for v in r["times_ms"]])
            fps = 1000 / float(np.mean(values))
            speed_summary.append({"size": size, "method": method, "fps": fps,
                                  "mean_ms": float(np.mean(values)),
                                  "p95_ms": float(np.percentile(values, 95))})
            rows.append([rf"${size[0]}\times{size[1]}$", method,
                         number(float(np.mean(values))), number(float(np.percentile(values, 95))),
                         number(fps)])
    table("speed", ["Вхід", "Метод", "Сер., мс", r"$p_{95}$, мс", "Кадрів/с"],
          rows, "llrrr")
    summary["speed"] = speed_summary
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for method in ("Compact FP16", "Compact FP32", "RRDB FP16"):
        values = [r["fps"] for r in speed_summary if r["method"] == method]
        ax.plot(["360p → 720p", "540p → 1080p", "720p → 1440p"], values, "o-", label=method)
    ax.axhline(30, color="black", linestyle="--", label="Бюджет 30 кадрів/с")
    ax.axhline(60, color="gray", linestyle=":", label="Бюджет 60 кадрів/с")
    ax.set(ylabel="Пропускна здатність, кадрів/с", ylim=(0, 65))
    ax.legend(fontsize=10, ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIG / "speed.png", dpi=180)
    plt.close(fig)

    temporal = load("temporal")
    rows = []
    labels = {"static": "Статика", "translation": "Рух", "scene_cut": "Зміна сцени"}
    for scenario in labels:
        for method in ("Noisy", "FFDNet Known", "light", "strong"):
            group = [r for r in temporal if r["scenario"] == scenario and r["method"] == method]
            rows.append([labels[scenario], method,
                         number(statistics.mean(r["psnr"] for r in group)),
                         number(statistics.mean(r["ssim"] for r in group), 4),
                         number(statistics.mean(r["residual_delta"] for r in group))])
    table("temporal", ["Сценарій", "Метод", "PSNR, дБ", "SSIM", r"$D_e$"], rows, "llrrr")
    rows = []
    for method in ("Noisy", "FFDNet Known", "light", "strong"):
        group = [r for r in temporal if r["scenario"] == "scene_cut" and r["method"] == method]
        rows.append([method, number(statistics.mean(r["cut_frame_psnr"] for r in group))])
    table("cut", ["Метод", "PSNR першого кадру після зміни, дБ"], rows, "lr")

    preview = load("realtime")
    rows = []
    for r in preview:
        label = "AMF" if "AMF" in r["model"] else "ESPCN CPU" if "ESPCN" in r["model"] else "Compact GPU"
        rows.append([label, str(r["pass"]), number(r["first_frame_seconds"], 3),
                     number(r["steady_fps"]), str(r["diagnostics"]["cache_hits"])])
    table("preview", ["Режим", "Прохід", "Перший кадр, с", "Кадрів/с", "Кеш-влучання"],
          rows, "lrrrr")
    exports = load("exports")
    table("exports", ["Сценарій", "Кадри", "Час, с", "Кадрів/с", "Звук"], [
        [
            {"controlled_compact": "Контрольний, Compact",
             "real_compact": "Реальний, Compact",
             "real_restore_upscale": "Реальний, Restore + Compact"}[r["case"]],
            str(r["decoded_frames"]), number(r["seconds"], 3),
            number(r["decoded_frames"] / r["seconds"]),
            "так" if any(s["codec_type"] == "audio" for s in r["streams"]) else "немає у джерелі",
        ] for r in exports
    ], "p{5.3cm}rrrp{2.8cm}")
    fig, ax = plt.subplots(figsize=(8, 4))
    for r in preview:
        if r["pass"] != 1:
            continue
        label = "AMF" if "AMF" in r["model"] else "ESPCN CPU" if "ESPCN" in r["model"] else "Compact GPU"
        times = r["publication_events"]
        ax.plot([v[1] for v in times], [v[0] for v in times], label=label)
    ax.set(xlabel="Час від запуску, с", ylabel="Опублікований номер кадру")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "publication.png", dpi=180)
    plt.close(fig)

    images = []
    paths = [ROOT / "TEST_IMAGES" / "Wow Original_2025.05.23-12.57.mp4",
             OUT / "real_compact.mp4", OUT / "real_restore_upscale.mp4"]
    for path in paths:
        capture = cv2.VideoCapture(str(path))
        capture.set(cv2.CAP_PROP_POS_FRAMES, 30)
        ok, image = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError(f"Cannot read comparison frame from {path}")
        images.append(cv2.resize(image, (1280, 720), interpolation=cv2.INTER_CUBIC))
    comparison = dict(zip(("source", "compact", "restore"), images, strict=True))
    save_comparison("real_video", comparison)
    save_comparison("real_crop", comparison, (480, 200, 320, 320))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Generated 8 tables, 3 plots and 2 real-video comparisons from saved JSON.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate-comparisons", action="store_true",
                        help="Replay and verify only the selected illustration cases.")
    if parser.parse_args().regenerate_comparisons:
        regenerate_comparisons()
    main()

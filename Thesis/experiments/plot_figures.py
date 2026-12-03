"""Build the thesis charts from saved JSON results (no models or videos needed)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FIG = HERE.parent / "images" / "experiments"

# Categorical slots 1-3 of the reference palette (validated all-pairs, light mode);
# gray is reserved for baselines and budget lines.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, INK, MUTED, GRID = "#8a8984", "#0b0b0b", "#52514e", "#e4e3df"

# Each series also differs by marker and dash so the figure survives grayscale print.
SERIES = {
    "Noisy": (GRAY, "o", (0, (1, 2)), "Зашумлене зображення"),
    "Bilateral Auto": (ORANGE, "s", (0, (5, 2)), "Білатеральний фільтр"),
    "FFDNet Auto": (BLUE, "o", "-", "FFDNet, автоматична оцінка σ"),
    "FFDNet Known": (AQUA, "D", "none", "FFDNet, відоме σ"),
    "Compact FP16": (BLUE, "o", "-", "Compact, FP16"),
    "Compact FP32": (ORANGE, "s", (0, (5, 2)), "Compact, FP32"),
    "RRDB FP16": (AQUA, "^", (0, (3, 1, 1, 1)), "RRDB, FP16"),
    "Compact GPU": (BLUE, None, "-", "Compact, GPU (DirectML)"),
    "AMF": (ORANGE, None, (0, (5, 2)), "AMF (апаратний масштабувальник)"),
    "ESPCN CPU": (AQUA, None, (0, (3, 1, 1, 1)), "ESPCN, CPU"),
}


def load(name: str) -> list[dict]:
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def style() -> None:
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 12,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.markersize": 7,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    })


# Ukrainian decimal comma on value axes.
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def plot(ax, x, y, key: str) -> None:
    color, marker, dash, label = SERIES[key]
    if dash == "none":  # marker-only series drawn over a near-identical line
        ax.plot(x, y, color=color, marker=marker, linestyle="none", label=label,
                markersize=11, markerfacecolor="none", markeredgewidth=1.8, zorder=3)
        return
    ax.plot(x, y, color=color, marker=marker, linestyle=dash, label=label,
            markeredgecolor="white", markeredgewidth=1.2)


def budget(ax, fps: int, text: str) -> None:
    ax.axhline(fps, color=GRAY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate(text, xy=(1, fps), xycoords=("axes fraction", "data"), xytext=(0, 3),
                textcoords="offset points", ha="right", va="bottom", color=MUTED, fontsize=11)


def noise_quality() -> None:
    noise = load("noise")
    sigmas = (10, 25, 40)
    fig, ax = plt.subplots(figsize=(6.7, 3.9))
    for method in ("Noisy", "Bilateral Auto", "FFDNet Auto", "FFDNet Known"):
        plot(ax, sigmas, [statistics.mean(r["psnr"] for r in noise
                                          if r["sigma"] == s and r["method"] == method)
                          for s in sigmas], method)
    ax.set(xlabel="Рівень гаусівського шуму σ", ylabel="Середній PSNR, дБ", xticks=sigmas,
           ylim=(15, 38))
    ax.yaxis.set_major_formatter(COMMA)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=11)
    fig.savefig(FIG / "noise_quality.png")
    plt.close(fig)


def speed() -> None:
    speeds = load("speed")
    sizes = ((640, 360), (960, 540), (1280, 720))
    labels = ["640×360\n→ 1280×720", "960×540\n→ 1920×1080", "1280×720\n→ 2560×1440"]
    fig, ax = plt.subplots(figsize=(6.7, 3.9))
    for method in ("Compact FP16", "Compact FP32", "RRDB FP16"):
        fps = [1000 / float(np.mean([v for r in speeds
                                     if (r["width"], r["height"]) == size and r["method"] == method
                                     for v in r["times_ms"]]))
               for size in sizes]
        plot(ax, labels, fps, method)
    budget(ax, 30, "30 кадрів/с")
    budget(ax, 60, "60 кадрів/с")
    ax.set(ylabel="Швидкість обробки, кадрів/с", ylim=(0, 66))
    ax.margins(x=0.06)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=11)
    fig.savefig(FIG / "speed.png")
    plt.close(fig)


def publication() -> None:
    fig, ax = plt.subplots(figsize=(6.7, 3.9))
    # Ideal pace of the 30 fps source clip: one new frame every 1/30 s.
    ax.plot((0, 3), (0, 90), color=GRAY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1,
            label="Темп джерела, 30 кадрів/с")
    for r in load("realtime"):
        if r["pass"] != 1:
            continue
        key = "AMF" if "AMF" in r["model"] else "ESPCN CPU" if "ESPCN" in r["model"] else "Compact GPU"
        events = r["publication_events"]
        plot(ax, [t for _, t in events], [n for n, _ in events], key)
    ax.set(xlabel="Час від запуску перегляду, с", ylabel="Номер переданого кадру")
    ax.xaxis.set_major_formatter(COMMA)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right", fontsize=11)
    fig.savefig(FIG / "publication.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    noise_quality()
    speed()
    publication()


if __name__ == "__main__":
    main()

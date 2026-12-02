"""Render borderless, numbered code images at 300 dpi for the thesis appendix."""

from __future__ import annotations

import hashlib
import json
import os
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

THESIS = Path(__file__).resolve().parents[1]
ROOT = THESIS.parent
OUTPUT = THESIS / "images" / "code"
DPI = 300
WIDTH = round(17 / 2.54 * DPI)
PADDING = 16
GUTTER = 100
LINE_HEIGHT = 51
FONT_PATH = Path(os.environ["WINDIR"]) / "Fonts" / "consola.ttf"

COMMANDS = {
    "run-experiments": r'''$python = ".\.venv\Scripts\python.exe"
$benchmark = "Thesis\experiments\run_benchmarks.py"
$parts = "environment", "images", "speed", "temporal", "realtime", "exports"
foreach ($part in $parts) {
    & $python $benchmark --part $part
    if ($LASTEXITCODE -ne 0) { throw "Benchmark failed: $part" }
}
& $python Thesis\experiments\report_results.py --regenerate-comparisons
if ($LASTEXITCODE -ne 0) { throw "Report failed" }''',
    "probe-video": r"ffprobe -v error -count_frames -show_streams -of json Thesis\experiments\results\real_compact.mp4",
    "build-document": r'''..\.venv\Scripts\python.exe experiments\render_code_listings.py
if ($LASTEXITCODE -ne 0) { throw "Code images failed" }
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex''',
}

SOURCES = (
    ("tile-grid", ROOT / "core" / "models" / "onnx_realesrganer.py", 84, 108),
    ("temporal-window", ROOT / "core" / "processing" / "temporal_denoise.py", 48, 74),
    ("encoder-probe", ROOT / "core" / "services" / "media_exporter.py", 50, 84),
    ("quality-metrics", THESIS / "experiments" / "run_benchmarks.py", 62, 71),
    ("warm-inference", THESIS / "experiments" / "run_benchmarks.py", 210, 234),
)


def render(name: str, code: str, first_line: int = 1) -> dict[str, object]:
    font = ImageFont.truetype(str(FONT_PATH), 42)
    number_font = ImageFont.truetype(str(FONT_PATH), 33)
    columns = int((WIDTH - 2 * PADDING - GUTTER) / font.getlength("0"))
    lines = code.splitlines()
    if not lines:
        raise ValueError(f"Empty code listing: {name}")
    rows = []
    for number, line in enumerate(lines, first_line):
        line = line.expandtabs(4)
        indent = " " * (len(line) - len(line.lstrip()) + 4)
        wrapped = textwrap.wrap(
            line, width=columns, subsequent_indent=indent,
            expand_tabs=False, replace_whitespace=False, drop_whitespace=False,
            break_on_hyphens=False,
        ) or [""]
        restored = wrapped[0] + "".join(part[len(indent):] for part in wrapped[1:])
        if restored != line:
            raise AssertionError(f"Wrapping changed {name}:{number}")
        rows.extend((str(number) if index == 0 else "", part)
                    for index, part in enumerate(wrapped))

    image = Image.new("RGB", (WIDTH, 2 * PADDING + len(rows) * LINE_HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    baseline_offset = (LINE_HEIGHT - font.size) // 2 + font.getmetrics()[0]
    for index, (number, line) in enumerate(rows):
        baseline = PADDING + index * LINE_HEIGHT + baseline_offset
        draw.text((PADDING + GUTTER - 24, baseline), number,
                  font=number_font, fill="#666666", anchor="rs")
        x = PADDING + GUTTER
        bounds = draw.textbbox((x, baseline), line, font=font, anchor="ls")
        if bounds[2] > WIDTH - PADDING or bounds[3] > image.height - PADDING:
            raise ValueError(f"Clipped code in {name}, display row {index + 1}")
        draw.text((x, baseline), line, font=font, fill="#181818", anchor="ls")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT / f"{name}.png", dpi=(DPI, DPI))
    print(f"{name}: lines {first_line}-{first_line + len(lines) - 1}, "
          f"{len(rows)} display rows, {image.width}x{image.height} px")
    return {
        "name": name, "first_line": first_line,
        "last_line": first_line + len(lines) - 1,
        "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        "width": image.width, "height": image.height,
    }


def main() -> None:
    listings = [render(name, code) for name, code in COMMANDS.items()]
    for name, source, first, last in SOURCES:
        lines = source.read_text(encoding="utf-8").splitlines()
        if not 1 <= first <= last <= len(lines):
            raise ValueError(f"Invalid source range: {source}:{first}-{last}")
        listing = render(name, "\n".join(lines[first - 1:last]), first)
        listing["source"] = str(source.relative_to(ROOT))
        listings.append(listing)
    (THESIS / "experiments" / "results" / "code_listings.json").write_text(
        json.dumps(listings, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()

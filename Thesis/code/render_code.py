"""Render the appendix code fragments (Thesis/code/*.py) to PNG images for the thesis.

Needs Pygments and Pillow:  python render_code.py
The images are rasterised on purpose: the appendix shows code as pictures, like the bachelor's
thesis did, so it cannot be selected or copied from the PDF.
"""

from pathlib import Path

from PIL import Image, ImageChops
from pygments import highlight
from pygments.formatters import ImageFormatter
from pygments.lexers import PythonLexer

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "images" / "code"
DPI = 300
# 10 pt at 300 dpi; long lines are scaled down to the text width by LaTeX.
FONT_PX = round(10 / 72 * DPI)


def render(source: Path) -> Path:
    formatter = ImageFormatter(
        style="vs", font_name="Consolas", font_size=FONT_PX, line_numbers=False,
        image_pad=8, line_pad=14,
    )
    target = OUT / f"{source.stem}.png"
    target.write_bytes(highlight(source.read_text(encoding="utf-8"), PythonLexer(), formatter))
    image = Image.open(target).convert("RGB")
    # Tight crop around the text, keeping a small white margin.
    box = ImageChops.difference(image, Image.new("RGB", image.size, "white")).getbbox()
    if box:
        margin = 10
        image = image.crop((max(0, box[0] - margin), max(0, box[1] - margin),
                            min(image.width, box[2] + margin), min(image.height, box[3] + margin)))
    # A 64-colour palette is visually lossless for syntax colours and keeps the PDF small.
    image = image.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    image.save(target, dpi=(DPI, DPI), optimize=True)
    return target


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for source in sorted(HERE.glob("*.py")):
        if source.name != Path(__file__).name:
            print(render(source).name)


if __name__ == "__main__":
    main()

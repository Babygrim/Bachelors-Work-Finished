"""Verify the built thesis with system Python, pypdf and Poppler tools."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from pypdf import PdfReader
from pypdf.generic import DictionaryObject, PdfObject

THESIS = Path(__file__).resolve().parents[1]


def check_visual_layout(reader: PdfReader, expected_tables: int) -> tuple[dict[str, bool], dict[str, object]]:
    files = sorted((THESIS / "chapters").glob("*.tex"))
    files += sorted((THESIS / "experiments" / "results").glob("*_table.tex"))
    sources = {path: path.read_text(encoding="utf-8") for path in files}
    code_listings = json.loads(
        (THESIS / "experiments" / "results" / "code_listings.json").read_text(encoding="utf-8")
    )
    code_by_hash = {listing["rgb_sha256"]: listing for listing in code_listings}
    code_sizes = {(listing["width"], listing["height"]) for listing in code_listings}
    expected_code = [name for source in sources.values()
                     for name in re.findall(r"\\codescreenshot\{([^}]+)\}", source)]
    code_images = []
    code_errors = []
    for listing in code_listings:
        if "source" in listing:
            lines = (THESIS.parent / listing["source"]).read_text(encoding="utf-8").splitlines()
            code = "\n".join(lines[listing["first_line"] - 1:listing["last_line"]])
            if hashlib.sha256(code.encode("utf-8")).hexdigest() != listing["code_sha256"]:
                code_errors.append(f"Source changed: {listing['name']}")
    grid_errors = []
    table_count = 0
    expected_panels = []
    for path, source in sources.items():
        for spec, body in re.findall(
            r"\\begin\{tabular\}\{((?:[^{}]|\{[^{}]*\})+)\}(.*?)\\end\{tabular\}",
            source, re.S,
        ):
            table_count += 1
            rows = len(re.findall(r"\\\\", body))
            if (not re.fullmatch(r"\|(?:(?:[lcr]|p\{[^{}]+\})\|)+", spec)
                    or not body.strip().startswith(r"\hline")
                    or not body.strip().endswith(r"\hline")
                    or body.count(r"\hline") != rows + 1
                    or len(re.findall(r"\\\\\s*\\hline", body)) != rows):
                grid_errors.append(str(path.relative_to(THESIS)))
        for figure in re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", source, re.S):
            panels = figure.count(r"\comparisonpanel")
            if panels:
                expected_panels.append(panels)

    caption_count = 0
    caption_errors = []
    comparison_pages = []
    comparison_errors = []
    actual_panels = []
    for page_number, page in enumerate(reader.pages, 1):
        spans: list[tuple[str, str, float]] = []
        images: list[tuple[float, float, float, float]] = []
        xobjects = page["/Resources"].get_object().get("/XObject")

        def visit_text(text: str, cm: list[float], tm: list[float],
                       font: DictionaryObject | None, size: float) -> None:
            if text.strip():
                spans.append((text.strip(), str(font.get("/BaseFont", "")) if font else "", size))

        def visit_operator(op: bytes, args: list[PdfObject],
                           cm: list[float], tm: list[float]) -> None:
            if op == b"Do":
                if xobjects is None:
                    raise ValueError(f"Missing XObject resources on page {page_number}")
                image = xobjects.get_object()[str(args[0])].get_object()
                if image.get("/Subtype") == "/Image":
                    if (image["/Width"], image["/Height"]) in code_sizes:
                        listing = code_by_hash.get(hashlib.sha256(image.get_data()).hexdigest())
                        if listing is not None:
                            code_images.append({"name": listing["name"], "page": page_number})
                            width_cm = cm[0] * 2.54 / 72
                            if (not 16.9 <= width_cm <= 17.1 or cm[4] < 0 or cm[5] < 0
                                    or cm[4] + cm[0] > float(page.mediabox.width)
                                    or cm[5] + cm[3] > float(page.mediabox.height)):
                                code_errors.append(f"Image outside bounds: {listing['name']}")
                            return
                    images.append((cm[4], cm[5], cm[0], cm[3]))

        page.extract_text(visitor_text=visit_text, visitor_operand_before=visit_operator)
        for index, (text, font, size) in enumerate(spans):
            if re.match(r"Таблиця\s+[А-Я\d]+\.\d+", text):
                caption_count += 1
                caption = []
                # Captions use 14 pt; the following table cells use 12 pt.
                for part, part_font, part_size in spans[index:]:
                    if part_size < size - 0.5:
                        break
                    caption.append(part)
                    if (re.search(r"[A-Za-zА-Яа-яІіЇїЄєҐґ]", part)
                            and "Italic" not in part_font):
                        caption_errors.append({"page": page_number, "text": part, "font": part_font})
                title = re.sub(r"^Таблиця\s+[А-Я\d]+\.\d+", "", " ".join(caption)).strip()
                if not title:
                    caption_errors.append({"page": page_number, "text": text, "error": "Missing title"})
        if len(images) > 1:
            actual_panels.append(len(images))
            centers = [x + width / 2 for x, y, width, height in images]
            widths_cm = [width * 2.54 / 72 for x, y, width, height in images]
            vertical = all(upper[1] >= lower[1] + lower[3]
                           for upper, lower in zip(images, images[1:]))
            if (not vertical or max(centers) - min(centers) > 0.1
                    or not all(6 <= width <= 11 for width in widths_cm)):
                comparison_errors.append(page_number)
            comparison_pages.append({
                "page": page_number, "panels": len(images),
                "widths_cm": [round(width, 2) for width in widths_cm],
            })

    checks = {
        "all_table_cells_have_borders": table_count == expected_tables and not grid_errors,
        "all_table_captions_italic": caption_count == expected_tables and not caption_errors,
        "comparisons_vertical_and_moderate_size": bool(expected_panels)
            and actual_panels == expected_panels and not comparison_errors,
        "code_screenshots_match_sources_and_pdf": bool(expected_code)
            and expected_code == [listing["name"] for listing in code_listings]
            and expected_code == [image["name"] for image in code_images] and not code_errors,
        "no_text_code_listings": not any(
            re.search(r"\\lstinputlisting|\\begin\{(?:lstlisting|verbatim|minted)\}", source)
            for source in sources.values()
        ),
    }
    return checks, {
        "table_grid_errors": grid_errors, "table_caption_errors": caption_errors,
        "comparison_errors": comparison_errors, "comparison_pages": comparison_pages,
        "code_screenshot_errors": code_errors, "code_screenshot_pages": code_images,
    }


def main() -> None:
    pdf = THESIS / "main.pdf"
    text = subprocess.check_output(
        ["pdftotext", "-layout", str(pdf), "-"], encoding="utf-8"
    )
    pages = text.split("\f")
    if not pages[-1].strip():
        pages.pop()
    reader = PdfReader(pdf)
    if len(pages) != len(reader.pages):
        raise AssertionError("PDF and text page counts disagree")
    intro = next(i for i, page in enumerate(pages)
                 if re.match(r"\s*\d+\s+ВСТУП\s", page))
    references = next(i for i, page in enumerate(pages)
                      if re.match(r"\s*\d+\s+СПИСОК ВИКОРИСТАНИХ ДЖЕРЕЛ", page))
    body = re.sub(r"\s+", " ", " ".join(pages[intro:references])).strip()
    bbox = ET.fromstring(subprocess.check_output(
        ["pdftotext", "-bbox", str(pdf), "-"], encoding="utf-8"
    ))
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    numbering_errors = []
    out_of_page = []
    for index, page in enumerate(bbox.findall(".//x:page", ns), 1):
        words = page.findall("x:word", ns)
        header = [word.text for word in words
                  if float(word.attrib["yMin"]) < 48
                  and float(word.attrib["xMin"]) > 480]
        expected = [] if index <= intro else [str(index)]
        if header != expected:
            numbering_errors.append({"page": index, "found": header, "expected": expected})
        width, height = float(page.attrib["width"]), float(page.attrib["height"])
        for word in words:
            if (float(word.attrib["xMin"]) < 0 or float(word.attrib["yMin"]) < 0
                    or float(word.attrib["xMax"]) > width + 0.1
                    or float(word.attrib["yMax"]) > height + 0.1):
                out_of_page.append({"page": index, "text": word.text})
    log = (THESIS / "main.log").read_text(encoding="utf-8")
    problems = [line for line in log.splitlines() if
                "Overfull" in line or "Missing character" in line
                or "undefined" in line.lower() or line.startswith("!")]
    aux = (THESIS / "main.aux").read_text(encoding="utf-8")
    totals = {
        key: int(re.search(r"\\setcounter\{" + key + r"@totc\}\{(\d+)\}", aux)[1])
        for key in ("totalfigures", "totaltables", "totalreferences")
    }
    figure_reference_errors = []
    for label, number, page in re.findall(
        r"\\newlabel\{(fig:[^}]+)\}\{\{([^}]+)\}\{(\d+)\}", aux,
    ):
        mention = next((index for index, content in enumerate(pages, 1)
                        if re.search(r"\bрис\.\s*" + re.escape(number) + r"(?!\d)", content)), None)
        if mention is None or int(page) - mention not in (0, 1):
            figure_reference_errors.append({
                "figure": label, "first_mention": mention, "figure_page": int(page),
            })
    layout_checks, layout_details = check_visual_layout(reader, totals["totaltables"])
    source = (THESIS / "chapters" / "10_references.tex").read_text(encoding="utf-8")
    counts_match = totals["totalreferences"] == len(re.findall(r"\\bibitem\{", source))
    a4 = all(abs(float(p.mediabox.width) - 595.28) < 0.1
             and abs(float(p.mediabox.height) - 841.89) < 0.1 for p in reader.pages)
    fonts = sorted({
        str(font.get_object().get("/BaseFont", ""))
        for page in reader.pages
        for font in page["/Resources"].get_object().get("/Font", {}).get_object().values()
    })
    checks = {
        "pages_80_to_90": 80 <= len(pages) <= 90,
        "main_text_130k_to_180k": 130_000 <= len(body) <= 180_000,
        "a4_all_pages": a4,
        "numbering_from_intro_only": not numbering_errors,
        "no_text_outside_page": not out_of_page,
        "no_unresolved_or_overfull_tex": not problems,
        "reference_counter_matches": counts_match,
        "no_placeholder_text": not re.search(r"\?\?|TODO|FIXME|\b00\s+с\.", text),
        "starts_with_ua_then_en_abstract": "АНОТАЦІЯ" in pages[0][:100]
            and "ABSTRACT" in pages[1][:100],
        "contents_on_separate_page": any(
            re.match(r"\s*ЗМІСТ\s", page) for page in pages[:intro]
        ),
        "figures_near_first_reference": not figure_reference_errors,
        **layout_checks,
    }
    result = {
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "pages": len(pages), "intro_physical_page": intro + 1,
        "main_text_characters_with_spaces": len(body),
        "character_count_definition": "pdftotext -layout, intro through conclusions; whitespace normalized",
        "totals": totals, "fonts": fonts, "checks": checks,
        "numbering_errors": numbering_errors, "text_outside_page": out_of_page,
        "tex_problems": problems,
        "figure_reference_errors": figure_reference_errors,
        **layout_details,
        "visual_review": "Separate rendered-page inspection is required; not inferred by this script.",
    }
    (THESIS / "experiments" / "results" / "document_validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("fonts", "visual_review")}, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

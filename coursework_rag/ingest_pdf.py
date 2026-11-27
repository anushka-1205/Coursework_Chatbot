"""Page-addressable PDF extraction; retain the page facsimile with every child."""

import re

from .ingest_common import Source


QUESTION = re.compile(r"^[ \t]*(?:Question|Q)\s*\.?\s*(\d{1,3})(?!\d)(?:\s*\(?([a-h])\))?(?=[\s.:(\-)]|$)", re.I | re.M)
QUIZ_NUM = re.compile(r"^[ \t]*(\d{1,2})(?:[.)]\s+|[ \t]{2,})(?=[A-Za-z‘“])", re.M)


def _exam_units(text, source_name):
    matches = [m for m in QUESTION.finditer(text)
               if not re.match(r"\s+Q\s*\.?\s*\d", text[m.end():], re.I)]
    if not matches and "quiz" in source_name.casefold():
        matches = list(QUIZ_NUM.finditer(text))
    start = 0
    item = ""
    for match in matches:
        before = text[start:match.start()].strip()
        if before:
            yield item, before
        item = "Q" + match[1]
        if match.lastindex == 2:
            item += f"({match[2].lower()})"
        start = match.start()
    if text[start:].strip():
        yield item, text[start:].strip()


def pdf(data: bytes, src: Source, ocr=None) -> None:
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass:
            raise ValueError("Password required")
        outline = {}
        for level, heading, page in doc.get_toc():
            if page > 0:
                outline.setdefault(page, []).append((level, heading))
        sections = []
        active_item = ""
        for number, page in enumerate(doc, 1):
            for level, heading in outline.get(number, []):
                sections = sections[:level - 1] + [heading]
            loc = {"kind": "pdf", "page": number}
            if sections:
                loc["section"] = " / ".join(sections)
            text = page.get_text(sort=True)
            if ocr and len(text.split()) < 12:
                # Render at a bounded size to recover scanned pages without losing native text.
                scale = min(2, 2000 / max(page.rect.width, page.rect.height, 1))
                pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                ocr_text = ocr.recognize(pix.tobytes("png"), src)
                if ocr_text:
                    text = (text.strip() + "\n" + ocr_text).strip() if text.strip() else ocr_text
                    loc["text_method"] = "native+ocr" if page.get_text().strip() else "ocr"
            original = src.asset("original_page", "application/pdf", f"page={number}", page=number)
            assets = [original]
            if src.assets_dir and max(page.rect.width, page.rect.height) > 0:
                try:
                    scale = min(2, 1200 / max(page.rect.width, page.rect.height))
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False, annots=True)
                    preview = src.asset("page_render", "image/png", f"page={number}&render=png", page=number)
                    src.save_asset(preview, pix.tobytes("png"), ".png")
                    assets.append(preview)
                except RuntimeError as exc:
                    src.messages["Page preview unavailable: " + str(exc)[:160]] += 1
            desc = src.metadata.get("visual_descriptions", {}).get(str(number))
            if desc:
                text += "\nVisual description (curated): " + desc
                loc["curated_visual_description"] = True
            group = f"page-{number}"
            if not text.strip() or src.metadata["role"] not in {"pyq", "solution"}:
                src.add(loc, group, _normalize(text), assets)
                continue
            for index, (item, content) in enumerate(_exam_units(text, src.name)):
                unit_loc = dict(loc)
                if item:
                    active_item = unit_loc["item"] = item
                elif active_item:
                    unit_loc["preceding_item"] = active_item
                # Only record a printed mark allocation. Numeric answers and
                # table columns alone are insufficient to infer question weight.
                mark = re.search(r"[\[(](\d+(?:\.\d+)?)\s*marks?[\])]", content[:300], re.I)
                if mark:
                    unit_loc["marks"] = float(mark[1])
                src.add(unit_loc, f"{group}-unit-{index}", _normalize(content), assets, group)


def _normalize(text):
    return "\n".join(re.sub(r"[ \t]{3,}", "  ", line.strip()) for line in text.splitlines())

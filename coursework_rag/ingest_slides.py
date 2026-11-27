"""Read PPTX slide order, shape text, notes and related visuals without Office."""

from __future__ import annotations

from io import BytesIO
import mimetypes
import posixpath
from pathlib import PurePosixPath
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from .ingest_common import Source, safe_member


P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
C = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"


def _xml(z, name):
    if z.getinfo(name).file_size > 20 * 1024**2:
        raise ValueError("Oversized OOXML part")
    return ET.fromstring(z.read(name))


def _relationships(z, part):
    folder, basename = posixpath.split(part)
    relfile = posixpath.join(folder, "_rels", basename + ".rels")
    if relfile not in z.NameToInfo:
        return {}
    rels = {}
    for rel in _xml(z, relfile):
        if rel.get("TargetMode") == "External":
            continue
        target = rel.get("Target", "")
        resolved = posixpath.normpath(posixpath.join(folder, target)).lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join(folder, target))
        if safe_member(resolved) and resolved in z.NameToInfo:
            rels[rel.get("Id")] = (rel.get("Type", "").rsplit("/", 1)[-1], resolved)
    return rels


def _paragraphs(root):
    lines = []
    for paragraph in root.iter(A + "p"):
        text = "".join(
            "\n" if el.tag == A + "br" else (el.text or "")
            for el in paragraph.iter() if el.tag in (A + "t", M + "t", A + "br")
        ).strip()
        if text:
            lines.append(text)
    return lines


def _note_text(z, target):
    rows = []
    for shape in _xml(z, target).iter(P + "sp"):
        placeholder = shape.find(".//" + P + "ph")
        if placeholder is not None and placeholder.get("type") in {"sldNum", "dt", "ftr", "hdr", "sldImg"}:
            continue
        rows.extend(_paragraphs(shape))
    return "\n".join(rows)


def pptx(data: bytes, src: Source, ocr=None, renders=None) -> None:
    with ZipFile(BytesIO(data)) as z:
        if len(z.infolist()) > 10000 or sum(i.file_size for i in z.infolist()) > 512 * 1024**2:
            raise ValueError("PPTX exceeds package limits")
        presentation = "ppt/presentation.xml"
        document = _xml(z, presentation)
        slide_rels = _relationships(z, presentation)
        slide_ids = document.findall("./" + P + "sldIdLst/" + P + "sldId")
        for number, slide_id in enumerate(slide_ids, 1):
            part = slide_rels[slide_id.get(R + "id")][1]
            root = _xml(z, part)
            rels = _relationships(z, part)
            labels = _paragraphs(root)
            loc = {"kind": "slide", "slide": number}
            assets = [src.asset("original_slide", "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                                f"slide={number}", member=part)]
            rendered = renders / f"{number:04d}.png" if renders else None
            if rendered and rendered.is_file() and rendered.stat().st_size <= 16 * 1024**2:
                raster = rendered.read_bytes()
                preview = src.asset("slide_render", "image/png", f"slide={number}&render=png", slide=number)
                src.save_asset(preview, raster, ".png")
                assets.append(preview)
                loc["slide_render"] = True
                if ocr and len(" ".join(labels).split()) < 12:
                    text = ocr.recognize(raster, src)
                    if text and text.strip() not in "\n".join(labels):
                        labels.append("Complete slide text (OCR):\n" + text)
                        loc["slide_render_ocr"] = True
            for table in root.iter(A + "tbl"):
                rows = [" | ".join(" ".join(_paragraphs(cell)) for cell in row.findall(A + "tc")) for row in table.findall(A + "tr")]
                if rows:
                    labels.append("Slide table rows:\n" + "\n".join(rows))
                    loc["table"] = True
            for shape in root.iter(P + "sp"):
                ph = shape.find(".//" + P + "ph")
                if ph is not None and ph.get("type") in ("ctrTitle", "title"):
                    loc["slide_title"] = " ".join(_paragraphs(shape))
                    break
            alt_by_rel = {}
            for pic in root.iter(P + "pic"):
                prop = pic.find(".//" + P + "cNvPr")
                blip = pic.find(".//" + A + "blip")
                if prop is not None and blip is not None:
                    alt = prop.get("descr") or prop.get("title") or ""
                    if alt:
                        alt_by_rel[blip.get(R + "embed")] = alt
                        labels.append("Image alt text: " + alt)
            related_labels = []
            for rel_id, (kind, target) in rels.items():
                if kind in ("image", "hdphoto"):
                    ext = PurePosixPath(target).suffix.lower()
                    mime = mimetypes.guess_type(target)[0] or {".wdp": "image/vnd.ms-photo"}.get(ext, "application/octet-stream")
                    asset = src.asset("embedded_image", mime, target, member=target)
                    if rel_id in alt_by_rel:
                        asset["alt"] = alt_by_rel[rel_id]
                    if src.assets_dir and ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tiff", ".emf", ".wmf", ".wdp") and z.getinfo(target).file_size <= 32 * 1024**2:
                        src.save_asset(asset, z.read(target), ext)
                    assets.append(asset)
                    if ocr and ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp") and z.getinfo(target).file_size <= 16 * 1024**2:
                        recognized = ocr.recognize(z.read(target), src)
                        if recognized:
                            labels.append("Embedded image text (OCR):\n" + recognized)
                            loc["embedded_image_ocr"] = True
                elif kind in ("diagramData", "diagramDrawing", "chart"):
                    diagram = _xml(z, target)
                    related_labels.extend(_paragraphs(diagram))
                    if kind == "chart":
                        related_labels.extend(v.text for v in diagram.iter(C + "v") if v.text)
                    assets.append(src.asset(kind, "application/xml", target, member=target))
                elif kind == "notesSlide":
                    notes = _note_text(z, target)
                    if notes:
                        labels.append("Speaker notes:\n" + notes)
            if related_labels:
                labels.append("Diagram or chart labels:\n" + "\n".join(dict.fromkeys(related_labels)))
            desc = src.metadata.get("visual_descriptions", {}).get(str(number))
            if desc:
                labels.append("Visual description (curated): " + desc)
                loc["curated_visual_description"] = True
            src.add(loc, f"slide-{number}", "\n".join(labels), assets)

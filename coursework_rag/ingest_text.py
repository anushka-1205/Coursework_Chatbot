"""Readers for saved notebooks, subtitle cues and line-addressable data."""

import base64
import csv
import html
from html.parser import HTMLParser
import io
import json
import re

from .ingest_common import Source


def _string(value):
    return "".join(value) if isinstance(value, list) else str(value or "")


class _PlainHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.lines = []
        self.hide = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hide += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.hide = max(0, self.hide - 1)

    def handle_data(self, data):
        if not self.hide and data.strip():
            self.lines.append(data.strip())


def _pictures(bundle, selector, src):
    assets = []
    for mime, encoded in bundle.items():
        if not mime.startswith("image/"):
            continue
        asset = src.asset("notebook_image", mime, selector, selector=selector)
        ext = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp"}.get(mime)
        if src.assets_dir and ext:
            try:
                data = base64.b64decode("".join(_string(encoded).split()), validate=True)
                src.save_asset(asset, data, ext)
            except ValueError:
                src.messages["Invalid base64 image in notebook"] += 1
        assets.append(asset)
    return assets


def notebook(data: bytes, src: Source):
    nb = json.loads(data.decode("utf-8-sig"))
    if "cells" not in nb:
        raise ValueError("Notebook has no cells array (nbformat 4 required)")
    headings = []
    for i, cell in enumerate(nb["cells"]):
        cell_id = str(cell.get("id") or cell.get("metadata", {}).get("id") or f"cell-{i+1}")
        code = _string(cell.get("source"))
        kind = cell.get("cell_type", "raw")
        if kind == "markdown":
            for m in re.finditer(r"^(#{1,6})[ \t]+(.+)", code, re.M):
                level = len(m[1])
                headings = [x for x in headings if x[0] < level] + [(level, m[2].strip())]
        loc = {"kind": "cell", "cell_index": i, "index": i, "cell_id": cell_id, "cell_type": kind}
        if headings:
            loc["section"] = " / ".join(x[1] for x in headings)
        assets = []
        for name, bundle in cell.get("attachments", {}).items():
            assets.extend(_pictures(bundle, f"cells/{i}/attachments/{name}", src))
        group = f"cell-{i}-{cell_id}"
        src.add(loc, group, code, assets, group)
        for j, output in enumerate(cell.get("outputs", [])):
            bundle = output.get("data", {})
            assets = _pictures(bundle, f"cells/{i}/outputs/{j}/data", src)
            text = _string(output.get("text") or bundle.get("text/plain") or bundle.get("text/markdown"))
            if not text and "text/html" in bundle:
                doc = _PlainHTML()
                doc.feed(_string(bundle["text/html"]))
                text = " ".join(doc.lines)
            if output.get("output_type") == "error":
                text = f"{output.get('ename', '')}: {output.get('evalue', '')}"
            text = re.sub(r"\x1b\[[\d;]*[A-Za-z]", "", text)
            src.add({**loc, "output_index": j}, f"{group}-output-{j}",
                    "Saved output:\n" + text if text.strip() else "", assets, group)


CUE = re.compile(r"^(?P<start>(?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*"
                 r"(?P<end>(?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3})(?:[ \t].*)?$")


def _seconds(value):
    seconds = 0.0
    for part in value.replace(",", ".").split(":"):
        seconds = 60 * seconds + float(part)
    return round(seconds, 3)


def captions(data: bytes, src: Source):
    text = data.decode("utf-8-sig").replace("\r", "").strip()
    language = re.search(r"^Language:\s*([a-zA-Z][\w-]*)\s*$", text.partition("\n\n")[0], flags=re.M)
    if language:
        src.metadata.setdefault("languages", [language[1].lower()])
    cues = []
    previous = []
    for block in re.split(r"\n[ \t]*\n", text):
        lines = block.splitlines()
        if not lines or lines[0].startswith(("NOTE", "STYLE", "REGION")):
            continue
        timing = next(((i, CUE.match(line.strip())) for i, line in enumerate(lines[:2]) if CUE.match(line.strip())), None)
        if timing is None:
            if "-->" in block:
                src.messages["Malformed subtitle cue"] += 1
            continue
        idx, match = timing
        start, end = _seconds(match["start"]), _seconds(match["end"])
        words = html.unescape(re.sub(r"<[^>]+>", "", " ".join(lines[idx+1:]))).split()
        if end < start or not words:
            src.messages["Empty or reversed subtitle cue"] += 1
            continue
        # Rolling captions often repeat one complete subtitle line in the next cue.
        overlap = 0
        if cues and start <= cues[-1][1] + 0.1:
            for count in range(min(len(previous), len(words)), 2, -1):
                if previous[-count:] == words[:count]:
                    overlap = count
                    break
        previous = words
        if overlap < len(words):
            cues.append((start, end, " ".join(words[overlap:])))
        elif cues:
            a, b, sentence = cues[-1]
            cues[-1] = (a, max(b, end), sentence)
    group = []
    def emit():
        start, end = group[0][0], max(x[1] for x in group)
        loc = {"kind": "transcript", "start_seconds": start, "end_seconds": end}
        for key in ("video_id", "video_url", "video_path", "origin", "model", "languages"):
            if src.metadata.get(key):
                loc[key] = src.metadata[key]
        src.add(loc, f"cue-{group[0][3]}-{start:g}", " ".join(x[2] for x in group))
    length = 0
    for index, cue in enumerate(cues):
        if group and (cue[1] - group[0][0] > 45 or cue[0] - group[-1][1] > 10 or length + len(cue[2]) > 900):
            emit()
            group, length = [], 0
        group.append((*cue, index))
        length += len(cue[2])
    if group:
        emit()
    if not cues:
        src.messages["No usable timestamped subtitle cues"] += 1


def csv_rows(data: bytes, src: Source):
    rows = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    header = next(rows, None)
    if header is None:
        return
    def as_csv(row):
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerow(row)
        return buf.getvalue()
    first = rows.line_num + 1
    pending, last = [], first
    for row in rows:
        pending.append(as_csv(row))
        last = rows.line_num
        if len(pending) == 40:
            src.add({"kind": "csv", "row_start": first, "row_end": last}, f"rows-{first}-{last}", as_csv(header) + "".join(pending))
            pending, first = [], last + 1
    if pending:
        src.add({"kind": "csv", "row_start": first, "row_end": last}, f"rows-{first}-{last}", as_csv(header) + "".join(pending))


def plain_text(data: bytes, src: Source):
    lines = data.decode("utf-8-sig").splitlines()
    for i in range(0, len(lines), 30):
        end = min(len(lines), i + 30)
        src.add({"kind": "text", "line_start": i + 1, "line_end": end}, f"lines-{i+1}-{end}", "\n".join(lines[i:end]))

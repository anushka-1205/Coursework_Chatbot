"""Ingest one local ZIP, directory, or document into inspectable evidence blocks."""

from __future__ import annotations

from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from .ingest_common import Source, safe_member
from .ingest_pdf import pdf
from .ingest_ocr import OCR
from .ingest_slides import pptx
from .ingest_text import captions, csv_rows, notebook, plain_text
from .schema import Evidence


READERS = {".pptx": pptx, ".ipynb": notebook, ".vtt": captions, ".srt": captions,
           ".csv": csv_rows, ".md": plain_text, ".txt": plain_text}
VIDEOS = {".mp4", ".mkv", ".webm", ".mov"}
WEIGHTS = {".pth", ".pt", ".pkl", ".pickle", ".safetensors"}
DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "data" / "course_manifest.json"
MAX_DOCUMENT_BYTES = 128 * 1024**2


def _metadata(name: str, manifest: dict):
    metadata = dict(manifest.get(name, {}))
    ext = PurePosixPath(name).suffix.lower()
    role = {".srt": "transcript", ".vtt": "transcript", ".ipynb": "lab", ".pptx": "slide"}.get(ext, "other")
    metadata.setdefault("role", role)
    if "llm evals session" in name.casefold() and role == "transcript":
        metadata.setdefault("course_id", "llm-evaluations")
        metadata.setdefault("topic", "LLM evaluations")
    metadata.setdefault("course_id", "unassigned")
    return metadata


def build_evidence(archive: Path, manifest: Path | None = None, assets_dir: Path | None = None,
                   *, ocr: bool = False, slide_renders: Path | None = None,
                   listed_only: bool = False) -> tuple[list[Evidence], list[dict]]:
    """Use exact relative source paths as manifest keys.

    PDFs require PyMuPDF. Optional OCR uses local RapidOCR models when
    requested. Asset paths are relative to assets_dir. With no assets_dir,
    every original visual is still addressed in its supplied source.
    """
    archive = Path(archive).resolve(strict=True)
    manifest_file = Path(manifest) if manifest is not None else DEFAULT_MANIFEST
    metadata = {}
    if manifest is not None or manifest_file.exists():
        spec = json.loads(manifest_file.read_text(encoding="utf-8-sig"))
        for entry in spec.get("sources", []):
            if entry["path"] in metadata:
                raise ValueError(f"Duplicate source path in manifest: {entry['path']}")
            metadata[entry["path"]] = entry
    assets_dir = Path(assets_dir).resolve() if assets_dir is not None else None
    if assets_dir is not None:
        if archive.is_dir() and assets_dir == archive:
            raise ValueError("Use a separate directory for generated assets")
        assets_dir.mkdir(parents=True, exist_ok=True)
    records, diagnostics = [], []
    ocr_engine = OCR(assets_dir) if ocr or any(m.get("ocr") for m in metadata.values()) else None
    slide_catalog = {}
    if slide_renders is not None:
        slide_catalog = json.loads((slide_renders / "catalog.json").read_text(encoding="utf-8"))
    is_zip = archive.is_file() and archive.suffix.lower() == ".zip"
    with ZipFile(archive) if is_zip else nullcontext() as z:
        entries = {}
        duplicates = set()
        if is_zip:
            infos = z.infolist()
            if len(infos) > 50000:
                raise ValueError("ZIP exceeds 50,000 entries")
            for info in infos:
                if info.is_dir():
                    continue
                if not safe_member(info.filename):
                    diagnostics.append({"source": info.filename, "status": "skipped", "reason": "Unsafe archive member name"})
                elif info.filename in entries:
                    duplicates.add(info.filename)
                else:
                    entries[info.filename] = info
        elif archive.is_dir():
            for path in archive.rglob("*"):
                if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(archive):
                    if assets_dir and path.is_relative_to(assets_dir) or path.resolve() == manifest_file.resolve():
                        continue
                    entries[path.relative_to(archive).as_posix()] = path
        else:
            entries[archive.name] = archive
        for name, handle in sorted(entries.items()):
            if listed_only and name not in metadata:
                continue
            ext = PurePosixPath(name).suffix.lower()
            src = Source(name, _metadata(name, metadata), assets_dir)
            report = {"source": name, "course_id": src.metadata["course_id"], "role": src.metadata["role"]}
            if name in duplicates:
                diagnostics.append({**report, "status": "skipped", "reason": "Ambiguous duplicate archive member"})
                continue
            if ext in VIDEOS:
                matches = _sidecars(entries, name, {".vtt", ".srt"})
                diagnostics.append({**report, "status": "referenced", "reason": "Timestamped captions available" if matches
                                    else "No timestamped captions; video content unavailable to retrieval", "captions": matches})
                continue
            if ext == ".pdf":
                reader = pdf
            elif ext in READERS:
                reader = READERS[ext]
            else:
                reason = "Model artifact retained as a reference" if ext in WEIGHTS else "Unsupported format"
                diagnostics.append({**report, "status": "skipped", "reason": reason})
                continue
            if ext in (".srt", ".vtt"):
                matches = _sidecars(entries, name, VIDEOS)
                if len(matches) == 1:
                    src.metadata.setdefault("video_path", matches[0])
                    if name not in metadata and matches[0] in metadata:
                        video = metadata[matches[0]]
                        for key in ("course_id", "topic", "title", "video_url"):
                            if video.get(key):
                                src.metadata[key] = video[key]
                        report["course_id"] = src.metadata["course_id"]
            try:
                size = handle.file_size if is_zip else handle.stat().st_size
                if size > MAX_DOCUMENT_BYTES:
                    raise ValueError("Document exceeds 128 MiB limit")
                if is_zip and (handle.flag_bits & 1 or size > 500 * max(handle.compress_size, 1)):
                    raise ValueError("Encrypted or excessively compressed archive member")
                data = z.read(handle) if is_zip else handle.read_bytes()
                if reader is pdf:
                    reader(data, src, ocr=ocr_engine if ocr or src.metadata.get("ocr") else None)
                elif reader is pptx:
                    render = slide_catalog.get(name, {})
                    signature = render.get("hash", "")
                    rendered = slide_renders / signature if signature and sha256(data).hexdigest() == signature else None
                    reader(data, src, ocr=ocr_engine if ocr or src.metadata.get("ocr") else None, renders=rendered)
                else:
                    reader(data, src)
                if reader is captions:
                    for course_id in dict.fromkeys(src.metadata.get("also_courses", [])):
                        if course_id == src.metadata["course_id"]:
                            continue
                        shared = Source(name, {**src.metadata, "course_id": course_id}, assets_dir)
                        captions(data, shared)
                        src.evidence.extend(shared.evidence)
            except Exception as exc:
                diagnostics.append({**report, "status": "error", "reason": f"{type(exc).__name__}: {exc}"})
                continue
            records.extend(src.evidence)
            diagnostics.append({**report, "status": "indexed" if src.evidence else "empty",
                                "blocks": len(src.evidence), "visual_only": src.visual_only,
                                "messages": dict(src.messages)})
    return records, diagnostics


def _sidecars(entries, name: str, extensions: set[str]):
    stem = PurePosixPath(name).with_suffix("").as_posix().casefold()
    return [n for n in entries if PurePosixPath(n).suffix.lower() in extensions
            and PurePosixPath(n).with_suffix("").as_posix().casefold() == stem]

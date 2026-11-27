import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from .schema import Evidence

if TYPE_CHECKING:
    from .tutor import Tutor


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        os.replace(filename, path)
    finally:
        Path(filename).unlink(missing_ok=True)


def playlist_captions(folder: Path, course_manifest: Path | None, runtime: Path) -> Path:
    """Map supplied caption files named with a YouTube video ID to known sources."""
    if course_manifest is None:
        raise ValueError("A course manifest is needed to label playlist captions")
    data = json.loads(course_manifest.read_text(encoding="utf-8-sig"))
    videos = {video["id"]: (playlist["course_id"], video) for playlist in data.get("playlists", [])
              for video in playlist.get("videos", [])}
    recognised = []
    selected = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".srt", ".vtt"}:
            continue
        match = re.search(r"(?:^|\[)([\w-]{11})(?:\]|\.|$)", path.stem, flags=re.ASCII)
        id_ = match[1] if match else ""
        if id_ not in videos or path.stat().st_size == 0:
            continue
        relative = path.relative_to(folder).as_posix()
        rank = (not path.name.endswith(".en.vtt"), path.suffix.lower() != ".vtt", relative)
        if id_ not in selected or rank < selected[id_][0]:
            selected[id_] = (rank, relative)
    for id_, (_, relative) in sorted(selected.items(), key=lambda item: item[1][1]):
        course_id, video = videos[id_]
        title = video.get("title", id_)
        topic = video.get("topic") or re.sub(r"^\d+\s*-\s*", "", title.split(" | ", 1)[0])
        recognised.append({"path": relative, "course_id": course_id, "also_courses": video.get("also_courses", []),
                           "role": "transcript", "title": title, "topic": topic, "origin": "youtube_captions",
                           "video_id": id_,
                           "video_url": video.get("url") or f"https://www.youtube.com/watch?v={id_}"})
    if not recognised:
        raise ValueError(f"No authorized .srt or .vtt input in {folder} matched a playlist video ID")
    name = hashlib.sha256(str(folder.resolve()).encode()).hexdigest()[:12]
    generated = runtime / f"playlist-captions-{name}.json"
    write_atomic(generated, json.dumps({"sources": recognised}, ensure_ascii=False, indent=2) + "\n")
    return generated


def build(inputs: list[Path], manifest: Path | None, runtime: Path, *, media: bool = True,
          ocr: bool = False, captions: tuple[Path, ...] = (), slide_renders: Path | None = None) -> dict:
    from .ingest import build_evidence

    all_blocks = {}
    diagnostics = []
    asset_dir = runtime / "assets" if media else None
    sources = [(path, manifest) for path in inputs]
    for folder in captions:
        caption_manifest = folder / "manifest.json"
        if not caption_manifest.is_file():
            caption_manifest = playlist_captions(folder, manifest, runtime)
        sources.append((folder, caption_manifest))
    videos_with_captions = set()
    for path, source_manifest in sources:
        blocks, notes = build_evidence(path, manifest=source_manifest, assets_dir=asset_dir, ocr=ocr,
                                       slide_renders=slide_renders if path in inputs and media else None,
                                       listed_only=path in captions)
        all_blocks.update({block.id: block for block in blocks})
        videos_with_captions.update(b.locator.get("video_path") for b in blocks if b.locator.get("kind") == "transcript")
        diagnostics.extend(notes)
    for note in diagnostics:
        if note.get("status") == "referenced" and note.get("source") in videos_with_captions:
            note["reason"] = "Timestamped captions indexed"
    lines = [json.dumps(block.to_dict(), ensure_ascii=False, sort_keys=True) for block in all_blocks.values()]
    content = "\n".join(lines) + ("\n" if lines else "")
    fingerprint = hashlib.sha256(content.encode()).hexdigest()
    courses = {}
    for block in all_blocks.values():
        courses[block.course_id] = courses.get(block.course_id, 0) + 1
    evidence_path = f"snapshots/{fingerprint}.jsonl"
    playlist_coverage = sorted({b.locator["video_id"] for b in all_blocks.values() if b.locator.get("video_id")})
    summary = {"index_id": fingerprint, "evidence_file": evidence_path, "blocks": len(lines), "courses": courses,
               "indexed_playlist_video_ids": playlist_coverage,
               "diagnostics": diagnostics, "inputs": [str(path.resolve()) for path, _ in sources],
               "manifest": str(manifest.resolve()) if manifest else None}
    if not (runtime / evidence_path).is_file():
        write_atomic(runtime / evidence_path, content)
    write_atomic(runtime / "evidence.jsonl", content)
    write_atomic(runtime / "index.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def read_index(runtime: Path) -> dict:
    metadata_path = runtime / "index.json"
    return json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}


def load_evidence(runtime: Path, metadata: dict | None = None) -> list[Evidence]:
    if metadata is None:
        metadata = read_index(runtime)
    relative = metadata.get("evidence_file", "evidence.jsonl")
    path = (runtime / relative).resolve()
    if not path.is_relative_to(runtime.resolve()):
        raise ValueError("Evidence path in the index escapes the runtime directory")
    if not path.is_file():
        raise FileNotFoundError(f"Build the course index first. Missing {path}")
    return [Evidence.from_dict(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def open_tutor(runtime: Path, *, offline: bool = False, corrective: bool = True, metadata: dict | None = None) -> "Tutor":
    from .backend import ChatBackend
    from .index import CrossEncoder, HybridIndex, SentenceEncoder
    from .tutor import Tutor

    evidence = load_evidence(runtime, metadata)
    embedding_name = os.getenv("COURSEWORK_EMBEDDING_MODEL")
    rerank_name = os.getenv("COURSEWORK_RERANK_MODEL")
    if embedding_name == "multilingual-e5-small-onnx":
        from .multilingual import MultilingualEncoder

        embedder = MultilingualEncoder()
    else:
        embedder = SentenceEncoder(embedding_name) if embedding_name else None
    index = HybridIndex(
        evidence,
        embedder=embedder,
        reranker=CrossEncoder(rerank_name) if rerank_name else None,
        cache=runtime / "embeddings",
    )
    return Tutor(index, None if offline else ChatBackend.configured(), assets_dir=runtime / "assets", corrective=corrective)

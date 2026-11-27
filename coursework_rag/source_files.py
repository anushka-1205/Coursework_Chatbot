import hashlib
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from threading import Lock
from zipfile import ZipFile

from .ingest_common import safe_member
from .corpus import read_index


ALLOWED = {".pdf", ".pptx", ".ipynb", ".mp4", ".vtt", ".srt", ".csv"}


class SourceFiles:
    def __init__(self, runtime: Path, metadata: dict | None = None):
        self.cache = runtime / "source_cache"
        inputs = (read_index(runtime) if metadata is None else metadata).get("inputs", [])
        self.inputs = [(runtime / path).resolve() for path in inputs]
        self.lock = Lock()

    def resolve(self, member: str) -> Path | None:
        extension = PurePosixPath(member).suffix.lower()
        if not safe_member(member) or extension not in ALLOWED:
            return None
        for path in self.inputs:
            if path.is_dir():
                media = (path / member).resolve()
                if media.is_relative_to(path) and media.is_file():
                    return media
            elif path.suffix.lower() == ".zip" and path.is_file():
                result = self._extract(path, member, extension)
                if result:
                    return result
            elif path.name == member and path.is_file():
                return path
        return None

    def _extract(self, archive: Path, member: str, extension: str) -> Path | None:
        with ZipFile(archive) as zip_file:
            try:
                info = zip_file.getinfo(member)
            except KeyError:
                return None
            if (info.is_dir() or info.flag_bits & 1 or info.file_size > 700_000_000
                    or info.file_size > 500 * max(info.compress_size, 1)):
                return None
            key = hashlib.sha256(f"{archive}:{member}:{info.CRC}:{info.file_size}".encode()).hexdigest()
            result = self.cache / (key + extension)
            with self.lock:
                if not result.is_file():
                    self.cache.mkdir(parents=True, exist_ok=True)
                    fd, staging = tempfile.mkstemp(dir=self.cache, suffix=".tmp")
                    try:
                        with os.fdopen(fd, "wb") as target, zip_file.open(info) as source:
                            shutil.copyfileobj(source, target, length=1024 * 1024)
                        os.replace(staging, result)
                    finally:
                        Path(staging).unlink(missing_ok=True)
            return result

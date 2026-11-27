"""Shared, source-addressable units for the local document readers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import quote

from .schema import Evidence


def safe_member(name: str) -> bool:
    parts = name.split("/")
    return bool(name) and not any(x in ("", ".", "..") for x in parts) and not re.search(r"[\\:\x00-\x1f]", name)


def digest(value: str | bytes) -> str:
    if isinstance(value, str):
        value = value.encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def chunks(text: str, limit: int = 2600):
    """Prefer lines, then words. Never discard the middle of long source units."""
    rest = text.replace("\x00", "").strip()
    while len(rest) > limit:
        split = rest.rfind("\n", limit // 2, limit)
        if split < 0:
            split = rest.rfind(" ", limit // 2, limit)
        if split < 0:
            split = limit
        yield rest[:split].rstrip()
        rest = rest[split:].lstrip()
    if rest:
        yield rest


@dataclass
class Source:
    name: str
    metadata: dict
    assets_dir: Path | None
    visual_only: int = 0
    messages: Counter = field(default_factory=Counter)
    evidence: list[Evidence] = field(default_factory=list)

    @property
    def title(self):
        return self.metadata.get("title") or PurePosixPath(self.name).stem

    def asset(self, depiction: str, media_type: str, fragment: str, **detail) -> dict:
        return {"source": self.name, "uri": f"source:{quote(self.name)}#{quote(fragment)}",
                "media_type": media_type, "depiction": depiction, **detail}

    def save_asset(self, asset: dict, data: bytes, suffix: str) -> None:
        if self.assets_dir is None:
            return
        filename = digest(data) + suffix
        path = self.assets_dir / filename
        # The name derives from bytes, never an archive-supplied path.
        if not path.exists():
            from tempfile import NamedTemporaryFile
            with NamedTemporaryFile(dir=self.assets_dir, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
        asset["path"] = filename

    def add(self, locator: dict, identity: str, text: str, assets=(), group: str = ""):
        parent = digest(json.dumps([self.metadata["course_id"], self.name, group or identity]))[:24]
        if not text.strip():
            if not assets:
                return
            self.visual_only += 1
            locator = {**locator, "visual_only": True}
            text = "[Visual source; inspect the original at this location.]"
        parts = list(chunks(text))
        for number, part in enumerate(parts, 1):
            child = digest(json.dumps([parent, identity, number]))[:24]
            loc = dict(locator)
            if len(parts) > 1:
                loc.update(part=number, parts=len(parts))
            self.evidence.append(Evidence(id=child, course_id=self.metadata["course_id"],
                source=self.name, role=self.metadata["role"], title=self.title, topic=self.metadata.get("topic", ""),
                parent_id=parent, text=part, locator=loc, assets=tuple(assets)))

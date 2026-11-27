"""Optional local OCR with bounded input and engine-specific cached results."""
from __future__ import annotations

import asyncio
from io import BytesIO
import json
from pathlib import Path
import sys

from .ingest_common import digest

MAX_OCR_PER_SOURCE = 2_048
MAX_IMAGE_BYTES = 16 * 1024 * 1024


class _WindowsOCR:
    def __init__(self):
        from winrt.windows.media.ocr import OcrEngine
        self.engine = OcrEngine.try_create_from_user_profile_languages()
        if self.engine is None:
            raise RuntimeError("No Windows OCR language available")
        language = self.engine.recognizer_language.language_tag
        self.cache_id = "windows-ocr-v1:" + language + ":"

    async def _recognize(self, image):
        from winrt.windows.graphics.imaging import BitmapDecoder
        from winrt.windows.storage.streams import DataWriter, InMemoryRandomAccessStream
        stream = InMemoryRandomAccessStream()
        writer = DataWriter(stream)
        writer.write_bytes(image)
        await writer.store_async()
        stream.seek(0)
        decoder = await BitmapDecoder.create_async(stream)
        bitmap = await decoder.get_software_bitmap_async()
        result = await self.engine.recognize_async(bitmap)
        return "\n".join(line.text for line in result.lines)

    def recognize(self, image):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._recognize(image))
        # A synchronous caller may already be running an event loop.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(self._recognize(image))).result()


class OCR:
    def __init__(self, cache_dir=None):
        self.cache_dir = Path(cache_dir) / "ocr-cache" if cache_dir else None
        self.engine = None
        self.windows = None
        self.initialized = False
        self.error = None
        self.memory = {}

    def _initialize(self):
        if self.initialized:
            return
        self.initialized = True
        if self.engine is not None:  # Allows an injected OCR engine.
            return
        if sys.platform == "win32":
            try:
                self.windows = _WindowsOCR()
                return
            except Exception:
                pass
        self._rapid()

    def _rapid(self):
        if self.engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
                self.engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
            except Exception as exc:
                self.error = str(exc)

    def recognize(self, image: bytes, src):
        if len(image) > MAX_IMAGE_BYTES:
            src.messages["OCR image exceeds 16 MiB limit"] += 1
            return ""
        self._initialize()
        if self.windows is None and self.engine is None:
            src.messages["OCR unavailable: install requirements-ocr.txt (" + (self.error or "no engine")[:120] + ")"] += 1
            return ""
        prefix = self.windows.cache_id if self.windows else "rapidocr-onnxruntime-v1:"
        key = digest(prefix.encode() + image)
        if key in self.memory:
            return self.memory[key]
        path = self.cache_dir / (key + ".json") if self.cache_dir else None
        if path and path.exists():
            try:
                result = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(result, str):
                    self.memory[key] = result
                    return result
            except (OSError, ValueError):
                pass
        if getattr(src, "ocr_count", 0) >= MAX_OCR_PER_SOURCE:
            src.messages[f"OCR limit reached ({MAX_OCR_PER_SOURCE} images per source)"] += 1
            return ""
        src.ocr_count = getattr(src, "ocr_count", 0) + 1
        try:
            from PIL import Image
            with Image.open(BytesIO(image)) as im:
                if im.width * im.height > 25_000_000:
                    src.messages["OCR image exceeds 25 megapixel limit"] += 1
                    return ""
            if self.windows:
                try:
                    text = self.windows.recognize(image)
                except Exception as exc:
                    src.messages["Windows OCR failed; trying RapidOCR: " + str(exc)[:100]] += 1
                    self.windows = None
                    self._rapid()
                    # Re-enter to use the RapidOCR-specific cache and avoid double-counting.
                    src.ocr_count -= 1
                    return self.recognize(image, src)
            else:
                result, _ = self.engine(image)
                text = "\n".join(str(row[1]).strip() for row in (result or []) if len(row) >= 2 and str(row[1]).strip())
        except Exception as exc:
            src.messages["OCR image failed: " + str(exc)[:120]] += 1
            return ""
        self.memory[key] = text
        if path:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                from tempfile import NamedTemporaryFile
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
                    json.dump(text, tmp, ensure_ascii=False)
                Path(tmp.name).replace(path)
            except OSError as exc:
                src.messages["OCR cache unavailable: " + str(exc)[:120]] += 1
        return text

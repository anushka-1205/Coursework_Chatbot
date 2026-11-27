import tempfile
from io import BytesIO
try:
    from PIL import Image
except ImportError:
    Image = None
import unittest
from pathlib import Path
from unittest.mock import patch

from coursework_rag.ingest_ocr import OCR
from coursework_rag.ingest_common import Source

class OCRTests(unittest.TestCase):
    @unittest.skipIf(Image is None, "Pillow is optional")
    def test_recognition_is_cached_and_preserves_text(self):
        calls = []
        class Engine:
            def __call__(self, image):
                calls.append(image)
                return [([[0, 0]], "diagram label", .9)], None
        with tempfile.TemporaryDirectory() as tmp:
            src = Source("slides.pptx", {"course_id": "test", "role": "slide"}, Path(tmp))
            buf = BytesIO()
            Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
            image = buf.getvalue()
            first = OCR(tmp)
            first.engine = Engine()
            self.assertEqual(first.recognize(image, src), "diagram label")
            second = OCR(tmp)
            second.engine = Engine()
            self.assertEqual(second.recognize(image, src), "diagram label")
            self.assertEqual(len(calls), 1)

    @unittest.skipIf(Image is None, "Pillow is optional")
    def test_engines_use_distinct_caches(self):
        class WinEngine:
            cache_id = "windows-ocr-v1:en-GB:"
            def recognize(self, image):
                return "windows text"
        class RapidEngine:
            def __call__(self, image):
                return [([[0, 0]], "rapid text", .9)], None
        with tempfile.TemporaryDirectory() as tmp:
            src = Source("scan.pdf", {"course_id": "test", "role": "other"}, Path(tmp))
            buf = BytesIO()
            Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
            image = buf.getvalue()
            rapid = OCR(tmp)
            rapid.engine = RapidEngine()
            self.assertEqual(rapid.recognize(image, src), "rapid text")
            with patch("coursework_rag.ingest_ocr.sys.platform", "win32"), patch("coursework_rag.ingest_ocr._WindowsOCR", WinEngine):
                self.assertEqual(OCR(tmp).recognize(image, src), "windows text")
            self.assertEqual(len(list((Path(tmp) / "ocr-cache").glob("*.json"))), 2)

    def test_source_limit(self):
        src = Source("scan.pdf", {"course_id": "test", "role": "other"}, None)
        src.ocr_count = 100
        self.assertEqual(OCR().recognize(b"image", src), "")
        self.assertTrue(src.messages)

if __name__ == "__main__":
    unittest.main()

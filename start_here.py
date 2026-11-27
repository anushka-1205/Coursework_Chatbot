"""Install the submission's dependencies. See README.md for run commands."""

import argparse
from pathlib import Path
import subprocess
import sys


OPTIONS = {
    "multilingual": ("onnxruntime>=1.20,<2", "huggingface-hub>=0.27,<3", "tokenizers>=0.20,<1"),
    "neural": ("sentence-transformers>=5,<6",),
    "ocr": (
        'winrt-Windows.Media.Ocr>=4.0; sys_platform == "win32"',
        'winrt-Windows.Graphics.Imaging>=4.0; sys_platform == "win32"',
        'winrt-Windows.Storage.Streams>=4.0; sys_platform == "win32"',
        'winrt-Windows.Globalization>=4.0; sys_platform == "win32"',
        'rapidocr-onnxruntime==1.4.4; python_version < "3.13"',
        'opencv-python<4.12; python_version < "3.13"',
    ),
    "audio": ("faster-whisper>=1.2,<2", "av>=14,<16"),
    "office": ('pywin32>=306; sys_platform == "win32"',),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="Install into this Python environment")
    parser.add_argument("--multilingual", action="store_true", help="Enable multilingual E5 embeddings")
    parser.add_argument("--neural", action="store_true", help="Enable Sentence Transformers and reranking")
    parser.add_argument("--ocr", action="store_true", help="Enable OCR when rebuilding the corpus")
    parser.add_argument("--audio", action="store_true", help="Enable local audio transcription")
    parser.add_argument("--office", action="store_true", help="Enable native slide export with Windows PowerPoint")
    args = parser.parse_args()
    if not args.install:
        parser.print_help()
        return 0
    requirements = Path(__file__).with_name("requirements.txt")
    packages = [pkg for name, values in OPTIONS.items() if getattr(args, name) for pkg in values]
    return subprocess.call([sys.executable, "-m", "pip", "install", "-r", str(requirements), *packages])


if __name__ == "__main__":
    raise SystemExit(main())

"""Export full-slide previews from the supplied PPTX archive using PowerPoint."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from .corpus import write_atomic
from .ingest_common import safe_member


def render_archive(archive: Path, output: Path) -> dict:
    import pywintypes
    import win32com.client

    output.mkdir(parents=True, exist_ok=True)
    catalog_path = output / "catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8")) if catalog_path.is_file() else {}
    try:
        app = win32com.client.GetActiveObject("PowerPoint.Application")
        disposable = False
    except pywintypes.com_error:
        app = win32com.client.DispatchEx("PowerPoint.Application")
        disposable = True
    security = app.AutomationSecurity
    alerts = app.DisplayAlerts
    try:
        app.AutomationSecurity = 3
        app.DisplayAlerts = 1
        with ZipFile(archive) as zipped, tempfile.TemporaryDirectory(prefix="course-slide-render-") as tmp:
            for info in zipped.infolist():
                name = info.filename
                if (not safe_member(name) or PurePosixPath(name).suffix.lower() != ".pptx"
                        or info.file_size > 128 * 1024**2 or info.flag_bits & 1):
                    continue
                raw = zipped.read(info)
                key = hashlib.sha256(raw).hexdigest()
                folder = output / key
                record = catalog.get(name, {})
                if record.get("hash") == key and record.get("count") and all(
                        (folder / f"{i:04d}.png").is_file() for i in range(1, record["count"] + 1)):
                    continue
                duplicate = next((item for item in catalog.values() if item.get("hash") == key and item.get("count")), None)
                if duplicate and all((folder / f"{i:04d}.png").is_file() for i in range(1, duplicate["count"] + 1)):
                    catalog[name] = duplicate.copy()
                    write_atomic(catalog_path, json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
                    continue
                presentation = None
                deck_path = Path(tmp) / f"{key}.pptx"
                deck_path.write_bytes(raw)
                folder.mkdir(exist_ok=True)
                try:
                    presentation = app.Presentations.Open(str(deck_path.resolve()), -1, 0, 0)
                    width = 1520
                    height = round(width * presentation.PageSetup.SlideHeight / presentation.PageSetup.SlideWidth)
                    count = presentation.Slides.Count
                    for i in range(1, count + 1):
                        target = folder / f"{i:04d}.png"
                        if not target.is_file():
                            presentation.Slides(i).Export(str(target.resolve()), "PNG", width, height)
                    catalog[name] = {"hash": key, "count": count}
                    write_atomic(catalog_path, json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
                    print(f"Rendered {count} slides from {name}", flush=True)
                except pywintypes.com_error as error:
                    print(f"Could not render {name}: Windows error {error.hresult}", flush=True)
                finally:
                    if presentation is not None:
                        presentation.Close()
    finally:
        app.AutomationSecurity = security
        app.DisplayAlerts = alerts
        if disposable and app.Presentations.Count == 0:
            app.Quit()
    return catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runtime/slide-renders"))
    args = parser.parse_args()
    result = render_archive(args.archive.resolve(strict=True), args.output)
    print(f"Available previews for {sum(row['count'] for row in result.values())} slide locations", flush=True)


if __name__ == "__main__":
    main()

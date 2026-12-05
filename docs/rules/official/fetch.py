# /// script
# requires-python = ">=3.11"
# dependencies = ["pypdf>=4"]
# ///
"""Download the official rulebooks listed in manifest.json, verify their sha256,
and extract plain text next to them (`<name>.txt`).

    uv run docs/rules/official/fetch.py

PDFs and extracted text are gitignored: they are Repos Production's copyright.
A hash mismatch is an error — the publisher replaced the file, so re-check its
edition and changes before updating the manifest.
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
PDF_DIR = HERE / "pdf"


def main() -> int:
    docs = json.loads((HERE / "manifest.json").read_text())["documents"]
    PDF_DIR.mkdir(exist_ok=True)
    failed = 0
    for doc in docs:
        path = PDF_DIR / doc["file"]
        if not path.exists():
            req = urllib.request.Request(doc["url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                path.write_bytes(resp.read())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != doc["sha256"]:
            print(f"HASH MISMATCH {doc['file']}: {digest}", file=sys.stderr)
            failed += 1
            continue
        text = "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        path.with_suffix(".txt").write_text(text)
        print(f"ok  {doc['file']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

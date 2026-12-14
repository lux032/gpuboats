"""Remote Colab PDF + OCR parser (pinned PyMuPDF + RapidOCR, signal.alarm timeout)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def _on_timeout(_signum: int, _frame: object) -> None:
    print("REMOTE_TIMEOUT_EXCEEDED", flush=True)
    sys.exit(124)


timeout_s = int(os.environ.get("GPUBOATS_TIMEOUT_SECONDS", "600"))
signal.signal(signal.SIGALRM, _on_timeout)
signal.alarm(timeout_s)

dpi = int(os.environ.get("GPUBOATS_DPI", "150"))
ocr_fallback = os.environ.get("GPUBOATS_OCR_FALLBACK", "true").lower() == "true"
max_pages = int(os.environ.get("GPUBOATS_MAX_PAGES", "500"))

t0 = time.time()
pip_timeout = min(180, max(30, timeout_s // 2))
try:
    import fitz  # noqa: F401
    import rapidocr_onnxruntime  # noqa: F401
except ImportError:
    print("Installing pinned pymupdf==1.25.5 rapidocr-onnxruntime==1.4.4 ...", flush=True)
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "pymupdf==1.25.5",
            "rapidocr-onnxruntime==1.4.4",
        ],
        timeout=pip_timeout,
    )

import fitz
from rapidocr_onnxruntime import RapidOCR

ocr_engine = RapidOCR() if ocr_fallback else None
WORKDIR = Path(os.environ.get("GPUBOATS_WORKDIR", "/content"))
doc = fitz.open(str(WORKDIR / "input.pdf"))
total_pages = min(len(doc), max_pages)

jsonl_path = WORKDIR / "parsed.jsonl"
md_path = WORKDIR / "document.md"
ocr_pages = 0

with (
    jsonl_path.open("w", encoding="utf-8") as jf,
    md_path.open("w", encoding="utf-8") as mf,
):
    for page_idx in range(total_pages):
        page = doc[page_idx]
        text = page.get_text("text").strip()
        used_ocr = False
        if not text and ocr_engine is not None:
            pix = page.get_pixmap(dpi=dpi)
            ocr_result, _ = ocr_engine(pix.tobytes("png"))
            if ocr_result:
                text = "\n".join(str(item[1]) for item in ocr_result)
            used_ocr = True
            ocr_pages += 1

        rec = {
            "page": page_idx + 1,
            "used_ocr": used_ocr,
            "char_count": len(text),
            "text": text,
        }
        jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        mf.write(f"## Page {page_idx + 1}\n\n{text}\n\n")

doc.close()
manifest = {
    "status": "ok",
    "total_pages_processed": total_pages,
    "ocr_fallback_pages": ocr_pages,
    "dpi": dpi,
    "elapsed_seconds": round(time.time() - t0, 3),
}
(WORKDIR / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False), flush=True)

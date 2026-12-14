"""Remote Colab embedding-batch runner (pinned dependencies, trust_remote_code=False)."""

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

model_name = os.environ.get("GPUBOATS_MODEL_NAME", "BAAI/bge-small-zh-v1.5")
model_revision = os.environ.get("GPUBOATS_MODEL_REVISION") or None
batch_size = int(os.environ.get("GPUBOATS_BATCH_SIZE", "16"))
normalize = os.environ.get("GPUBOATS_NORMALIZE", "true").lower() == "true"
chunk_size = int(os.environ.get("GPUBOATS_CHUNK_SIZE", "0"))
chunk_overlap = int(os.environ.get("GPUBOATS_CHUNK_OVERLAP", "64"))

t0 = time.time()
try:
    import sentence_transformers  # noqa: F401
except ImportError:
    print("Installing pinned sentence-transformers==3.4.1 ...", flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "sentence-transformers==3.4.1"],
    )

import torch
from sentence_transformers import SentenceTransformer

WORKDIR = Path(os.environ.get("GPUBOATS_WORKDIR", "/content"))
input_path = WORKDIR / "input.jsonl"
raw_text = input_path.read_text(encoding="utf-8")
raw_records: list[dict[str, object]] = []
for idx, line in enumerate(raw_text.splitlines(), start=1):
    s = line.strip()
    if not s:
        continue
    if s.startswith("{"):
        raw_records.append(json.loads(s))
    else:
        raw_records.append({"id": f"line-{idx}", "text": s})

records: list[dict[str, object]] = []
if chunk_size > 0:
    eff_overlap = min(max(0, chunk_overlap), chunk_size // 2)
    step = max(1, chunk_size - eff_overlap)
    for rec in raw_records:
        text = str(rec["text"])
        if len(text) <= chunk_size:
            records.append(rec)
        else:
            for c_idx, start in enumerate(range(0, len(text), step)):
                chunk = text[start : start + chunk_size].strip()
                if chunk:
                    records.append({"id": f"{rec['id']}#c{c_idx}", "text": chunk})
                if start + chunk_size >= len(text):
                    break
else:
    records = raw_records

texts = [str(r["text"]) for r in records]
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading {model_name} (rev={model_revision}) on {device} for {len(texts)} rows...", flush=True)

model = SentenceTransformer(
    model_name,
    revision=model_revision,
    device=device,
    trust_remote_code=False,
)
vectors = model.encode(
    texts,
    batch_size=batch_size,
    normalize_embeddings=normalize,
    show_progress_bar=False,
)

out_path = WORKDIR / "embeddings.jsonl"
with out_path.open("w", encoding="utf-8") as f:
    for rec, vec in zip(records, vectors, strict=True):
        f.write(
            json.dumps({"id": rec["id"], "embedding": vec.tolist()}, ensure_ascii=False)
            + "\n"
        )

dim = int(vectors.shape[1]) if len(vectors) > 0 else 0
manifest = {
    "status": "ok",
    "model_name": model_name,
    "model_revision": model_revision,
    "device": device,
    "count": len(records),
    "dimension": dim,
    "normalize": normalize,
    "elapsed_seconds": round(time.time() - t0, 3),
}
(WORKDIR / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False), flush=True)

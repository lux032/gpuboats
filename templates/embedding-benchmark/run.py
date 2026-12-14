"""Remote Colab embedding throughput & VRAM benchmark (trust_remote_code=False)."""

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
sample_count = int(os.environ.get("GPUBOATS_SAMPLE_COUNT", "128"))
batch_size = int(os.environ.get("GPUBOATS_BATCH_SIZE", "32"))

t_start = time.time()
pip_timeout = min(180, max(30, timeout_s // 2))
try:
    import sentence_transformers  # noqa: F401
except ImportError:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "sentence-transformers==3.4.1"],
        timeout=pip_timeout,
    )

import torch
from sentence_transformers import SentenceTransformer

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    torch.cuda.reset_peak_memory_stats()

t_load = time.time()
model = SentenceTransformer(
    model_name, revision=model_revision, device=device, trust_remote_code=False
)
load_s = round(time.time() - t_load, 3)

corpus = [
    f"GPU.Boats multilingual semantic benchmark sample #{i} for GPU throughput evaluation."
    for i in range(sample_count)
]
# Warmup
model.encode(corpus[:4], batch_size=min(4, batch_size), show_progress_bar=False)
if device == "cuda":
    torch.cuda.synchronize()

t_enc = time.time()
vecs = model.encode(corpus, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
if device == "cuda":
    torch.cuda.synchronize()
enc_s = max(time.time() - t_enc, 1e-6)

peak_vram_mb = (
    round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if device == "cuda" else 0.0
)
result = {
    "status": "ok",
    "model_name": model_name,
    "model_revision": model_revision,
    "device": device,
    "sample_count": sample_count,
    "batch_size": batch_size,
    "dimension": int(vecs.shape[1]),
    "load_seconds": load_s,
    "encode_seconds": round(enc_s, 3),
    "texts_per_second": round(sample_count / enc_s, 2),
    "peak_vram_mb": peak_vram_mb,
    "total_elapsed_seconds": round(time.time() - t_start, 3),
}
WORKDIR = Path(os.environ.get("GPUBOATS_WORKDIR", "/content"))
(WORKDIR / "benchmark.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
)
(WORKDIR / "manifest.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(result, ensure_ascii=False), flush=True)

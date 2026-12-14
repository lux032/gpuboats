"""Remote Colab rerank-batch runner (pinned dependencies, trust_remote_code=False)."""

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

model_name = os.environ.get("GPUBOATS_MODEL_NAME", "BAAI/bge-reranker-v2-m3")
model_revision = os.environ.get("GPUBOATS_MODEL_REVISION") or None
batch_size = int(os.environ.get("GPUBOATS_BATCH_SIZE", "16"))
top_k = int(os.environ.get("GPUBOATS_TOP_K", "10"))

t0 = time.time()
try:
    import sentence_transformers  # noqa: F401
except ImportError:
    print("Installing pinned sentence-transformers==3.4.1 ...", flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "sentence-transformers==3.4.1"],
    )

import torch
from sentence_transformers import CrossEncoder

WORKDIR = Path(os.environ.get("GPUBOATS_WORKDIR", "/content"))
input_path = WORKDIR / "input.jsonl"
queries = [
    json.loads(line)
    for line in input_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading CrossEncoder {model_name} (rev={model_revision}) on {device}...", flush=True)

model = CrossEncoder(
    model_name,
    revision=model_revision,
    device=device,
    trust_remote_code=False,
)

out_path = WORKDIR / "reranked.jsonl"
with out_path.open("w", encoding="utf-8") as f:
    for item in queries:
        query = str(item["query"])
        docs = [str(d) for d in item["documents"]]
        if not docs:
            ranked: list[dict[str, object]] = []
        else:
            pairs = [(query, d) for d in docs]
            scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
            scored = [
                {"index": idx, "score": float(sc), "document": doc}
                for idx, (sc, doc) in enumerate(zip(scores, docs, strict=True))
            ]
            scored.sort(key=lambda x: float(x["score"]), reverse=True)
            ranked = scored[:top_k]
        f.write(
            json.dumps({"id": item["id"], "query": query, "results": ranked}, ensure_ascii=False)
            + "\n"
        )

manifest = {
    "status": "ok",
    "model_name": model_name,
    "model_revision": model_revision,
    "device": device,
    "query_count": len(queries),
    "top_k": top_k,
    "elapsed_seconds": round(time.time() - t0, 3),
}
(WORKDIR / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False), flush=True)

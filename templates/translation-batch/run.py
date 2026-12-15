"""Remote Colab multilingual translation runner (Tencent Hy-MT3 / compatible causal LM)."""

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


timeout_s = int(os.environ.get("GPUBOATS_TIMEOUT_SECONDS", "900"))
signal.signal(signal.SIGALRM, _on_timeout)
signal.alarm(timeout_s)

model_name = os.environ.get("GPUBOATS_MODEL_NAME", "tencent/Hy-MT3-7B")
model_revision = os.environ.get("GPUBOATS_MODEL_REVISION") or None
source_lang = os.environ.get("GPUBOATS_SOURCE_LANG", "en")
target_lang = os.environ.get("GPUBOATS_TARGET_LANG", "zh")
quantization = os.environ.get("GPUBOATS_QUANTIZATION", "auto")
max_tokens = int(os.environ.get("GPUBOATS_MAX_TOKENS", "1024"))

pip_timeout = min(240, max(60, timeout_s // 2))
t0 = time.time()
try:
    import vllm  # noqa: F401
except ImportError:
    print("Installing pinned vllm==0.8.5 for high-throughput batch translation ...", flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "vllm==0.8.5"],
        timeout=pip_timeout,
    )

from vllm import LLM, SamplingParams

WORKDIR = Path(os.environ.get("GPUBOATS_WORKDIR", "/content"))
input_path = WORKDIR / "texts.jsonl"
records: list[dict[str, object]] = []
for idx, line in enumerate(input_path.read_text(encoding="utf-8").splitlines(), start=1):
    s = line.strip()
    if not s:
        continue
    if s.startswith("{"):
        records.append(json.loads(s))
    else:
        records.append({"id": f"line-{idx}", "text": s})

prompts = [
    f"Translate the following text from {source_lang} to {target_lang}. "
    f"Preserve Markdown formatting, code blocks, and technical terms.\n\n{r['text']}\n\nTranslation:"
    for r in records
]

llm_kwargs: dict[str, object] = {"model": model_name, "trust_remote_code": False}
if model_revision:
    llm_kwargs["revision"] = model_revision
if quantization in ("awq", "fp8"):
    llm_kwargs["quantization"] = quantization

llm = LLM(**llm_kwargs)  # type: ignore[arg-type]
outputs = llm.generate(prompts, SamplingParams(max_tokens=max_tokens, temperature=0.1))

out_path = WORKDIR / "translations.jsonl"
with out_path.open("w", encoding="utf-8") as f:
    for rec, out in zip(records, outputs, strict=True):
        translated = out.outputs[0].text.strip() if out.outputs else ""
        f.write(
            json.dumps(
                {
                    "id": rec["id"],
                    "source_lang": source_lang,
                    "target_lang": target_lang,
                    "translation": translated,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

manifest = {
    "status": "ok",
    "model_name": model_name,
    "source_lang": source_lang,
    "target_lang": target_lang,
    "count": len(records),
    "elapsed_seconds": round(time.time() - t0, 3),
}
(WORKDIR / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False), flush=True)

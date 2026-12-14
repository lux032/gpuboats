"""Remote Colab offline batched LLM inference via vLLM (trust_remote_code=False, auto-release)."""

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

model_name = os.environ.get("GPUBOATS_MODEL_NAME", "Qwen/Qwen3-8B-AWQ")
model_revision = os.environ.get("GPUBOATS_MODEL_REVISION") or None
quantization = os.environ.get("GPUBOATS_QUANTIZATION", "auto").strip().lower()
max_model_len = int(os.environ.get("GPUBOATS_MAX_MODEL_LEN", "4096"))
max_tokens = int(os.environ.get("GPUBOATS_MAX_TOKENS", "512"))
temperature = float(os.environ.get("GPUBOATS_TEMPERATURE", "0.3"))
gpu_mem_util = float(os.environ.get("GPUBOATS_GPU_MEMORY_UTILIZATION", "0.85"))
system_prompt = os.environ.get("GPUBOATS_SYSTEM_PROMPT", "").strip()

t0 = time.time()
pip_timeout = min(240, max(60, timeout_s // 2))
try:
    import vllm  # noqa: F401
except ImportError:
    print("Installing pinned vllm==0.8.5 ...", flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "vllm==0.8.5"],
        timeout=pip_timeout,
    )

import torch
from vllm import LLM, SamplingParams

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is required for llm-batch-inference")

cc_major, cc_minor = torch.cuda.get_device_capability(0)
if quantization == "fp8" and (cc_major, cc_minor) < (8, 9):
    raise RuntimeError(
        f"GPU compute capability {cc_major}.{cc_minor} lacks native FP8 Tensor Cores; "
        "use quantization='awq' or switch to L4/G4/H100."
    )

WORKDIR = Path(os.environ.get("GPUBOATS_WORKDIR", "/content"))
input_path = WORKDIR / "prompts.jsonl"
rows = [
    json.loads(line)
    for line in input_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

prompts: list[str] = []
for row in rows:
    user_text = str(row.get("prompt", row.get("text", "")))
    if system_prompt:
        prompts.append(f"{system_prompt}\n\n{user_text}")
    else:
        prompts.append(user_text)

llm_kwargs: dict[str, object] = {
    "model": model_name,
    "revision": model_revision,
    "trust_remote_code": False,
    "max_model_len": max_model_len,
    "gpu_memory_utilization": gpu_mem_util,
}
if quantization in {"awq", "fp8"}:
    llm_kwargs["quantization"] = quantization

print(f"Loading {model_name} (quant={quantization}, max_len={max_model_len})...", flush=True)
llm = LLM(**llm_kwargs)  # type: ignore[arg-type]
sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)
outputs = llm.generate(prompts, sampling)

total_out_tokens = 0
out_path = WORKDIR / "responses.jsonl"
with out_path.open("w", encoding="utf-8") as f:
    for row, out in zip(rows, outputs, strict=True):
        gen = out.outputs[0]
        total_out_tokens += len(gen.token_ids)
        f.write(
            json.dumps(
                {
                    "id": row.get("id"),
                    "prompt": row.get("prompt", row.get("text", "")),
                    "response": gen.text,
                    "output_tokens": len(gen.token_ids),
                    "finish_reason": gen.finish_reason,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

elapsed = max(0.001, time.time() - t0)
peak_vram_gb = round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)
manifest = {
    "status": "ok",
    "model_name": model_name,
    "model_revision": model_revision,
    "quantization": quantization,
    "gpu_name": torch.cuda.get_device_name(0),
    "prompt_count": len(rows),
    "total_output_tokens": total_out_tokens,
    "tokens_per_second": round(total_out_tokens / elapsed, 2),
    "peak_vram_gb": peak_vram_gb,
    "elapsed_seconds": round(elapsed, 3),
}
(WORKDIR / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False), flush=True)

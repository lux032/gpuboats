"""Side-by-side offline evaluation runner for two LLMs via vLLM (sequential VRAM cleanup)."""

from __future__ import annotations

import gc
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


timeout_s = int(os.environ.get("GPUBOATS_TIMEOUT_SECONDS", "1200"))
signal.signal(signal.SIGALRM, _on_timeout)
signal.alarm(timeout_s)

model_a = os.environ.get("GPUBOATS_MODEL_A", "Qwen/Qwen3-8B-AWQ")
model_b = os.environ.get("GPUBOATS_MODEL_B", "Qwen/Qwen2.5-7B-Instruct-AWQ")
quantization = os.environ.get("GPUBOATS_QUANTIZATION", "auto").strip().lower()
max_model_len = int(os.environ.get("GPUBOATS_MAX_MODEL_LEN", "4096"))
max_tokens = int(os.environ.get("GPUBOATS_MAX_TOKENS", "512"))
temperature = float(os.environ.get("GPUBOATS_TEMPERATURE", "0.2"))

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
    raise RuntimeError("CUDA GPU is required for llm-eval-arena")

WORKDIR = Path(os.environ.get("GPUBOATS_WORKDIR", "/content"))
rows = [
    json.loads(line)
    for line in (WORKDIR / "eval_prompts.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
prompts = [str(r.get("prompt", r.get("text", ""))) for r in rows]


def _run_model(name: str) -> tuple[list[str], float, int]:
    t_m = time.time()
    kwargs: dict[str, object] = {
        "model": name,
        "trust_remote_code": False,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": 0.85,
    }
    if quantization in {"awq", "fp8"}:
        kwargs["quantization"] = quantization
    llm = LLM(**kwargs)  # type: ignore[arg-type]
    outs = llm.generate(prompts, SamplingParams(temperature=temperature, max_tokens=max_tokens))
    texts = [o.outputs[0].text for o in outs]
    toks = sum(len(o.outputs[0].token_ids) for o in outs)
    elapsed_m = max(0.001, time.time() - t_m)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return texts, elapsed_m, toks


print(f"Evaluating Model A: {model_a} ...", flush=True)
out_a, elapsed_a, toks_a = _run_model(model_a)
print(f"Evaluating Model B: {model_b} ...", flush=True)
out_b, elapsed_b, toks_b = _run_model(model_b)

md_lines = [
    "# LLM Side-by-Side Evaluation Report",
    "",
    f"- **Model A**: `{model_a}` ({round(toks_a / elapsed_a, 1)} tok/s, {round(elapsed_a, 1)}s)",
    f"- **Model B**: `{model_b}` ({round(toks_b / elapsed_b, 1)} tok/s, {round(elapsed_b, 1)}s)",
    "",
]
with (WORKDIR / "eval_results.jsonl").open("w", encoding="utf-8") as f:
    for idx, (row, ra, rb) in enumerate(zip(rows, out_a, out_b, strict=True), start=1):
        rec = {
            "id": row.get("id", str(idx)),
            "prompt": prompts[idx - 1],
            "model_a": model_a,
            "response_a": ra,
            "model_b": model_b,
            "response_b": rb,
        }
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        md_lines.extend(
            [
                f"## Case {idx} (`{rec['id']}`)",
                f"**Prompt:** {rec['prompt']}",
                "",
                f"### Model A (`{model_a}`)",
                ra.strip(),
                "",
                f"### Model B (`{model_b}`)",
                rb.strip(),
                "",
            ]
        )

(WORKDIR / "eval_report.md").write_text("\n".join(md_lines), encoding="utf-8")
manifest = {
    "status": "ok",
    "model_a": model_a,
    "model_b": model_b,
    "prompt_count": len(rows),
    "model_a_tok_per_sec": round(toks_a / elapsed_a, 2),
    "model_b_tok_per_sec": round(toks_b / elapsed_b, 2),
    "elapsed_seconds": round(time.time() - t0, 3),
}
(WORKDIR / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False), flush=True)

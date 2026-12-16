"""Offline frame-stream & proactive decision evaluation for real-time omni models.

Enforces trust_remote_code=False, CUDA compute-capability checks, and bounded local
base64 image decoding (no outbound SSRF fetches) with auto-release friendly manifest output.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _on_timeout(_signum: int, _frame: object) -> None:
    print("REMOTE_TIMEOUT_EXCEEDED", flush=True)
    sys.exit(124)


timeout_s = int(os.environ.get("GPUBOATS_TIMEOUT_SECONDS", "900"))
signal.signal(signal.SIGALRM, _on_timeout)
signal.alarm(timeout_s)

model_name = os.environ.get("GPUBOATS_MODEL_NAME", "jdopensource/JoyAI-VL-Interaction").strip()
model_revision = os.environ.get("GPUBOATS_MODEL_REVISION") or None
quantization = os.environ.get("GPUBOATS_QUANTIZATION", "auto").strip().lower()
runtime_profile = os.environ.get("GPUBOATS_RUNTIME_PROFILE", "vllm-omni").strip().lower()
decision_mode = os.environ.get("GPUBOATS_DECISION_MODE", "tutor_proactive").strip().lower()
max_frames = int(os.environ.get("GPUBOATS_MAX_FRAMES", "16"))
max_model_len = int(os.environ.get("GPUBOATS_MAX_MODEL_LEN", "16384"))
max_tokens = int(os.environ.get("GPUBOATS_MAX_TOKENS", "512"))
gpu_mem_util = float(os.environ.get("GPUBOATS_GPU_MEMORY_UTILIZATION", "0.85"))

t0 = time.time()
pip_timeout = min(240, max(60, timeout_s // 2))

_EXTERNAL_RUNTIME_HINTS: dict[str, str] = {
    "openmoss-team/moss-vl-realtime": (
        "MOSS-VL-Realtime requires the dedicated SGLang-Omni runtime and the converted "
        "'OpenMOSS-Team/MOSS-VL-Realtime-SGLANG' checkpoint."
    ),
    "inclusionai/realtime-venus": (
        "Realtime-Venus requires its full-duplex Harness runtime (SigLIP2 + Whisper-Medium + "
        "streaming S3 speech decoder) on an A100-class GPU."
    ),
    "gander-omni/gander": (
        "Gander requires the Omni-Interaction-Agent dual-model Thinker/Talker/ASR runtime "
        "paired with openbmb/MiniCPM-o-4_5 and faster-whisper-large-v3 checkpoints."
    ),
}

low_model = model_name.lower()
if runtime_profile != "vllm-omni" and low_model in _EXTERNAL_RUNTIME_HINTS:
    raise RuntimeError(
        f"Runtime profile '{runtime_profile}' is an external streaming server profile. "
        f"{_EXTERNAL_RUNTIME_HINTS[low_model]} "
        "Use GPU.Boats batch mode with vLLM-compatible checkpoints or deploy the upstream "
        "streaming container on an SSH/AutoDL/CompShare host."
    )

try:
    import vllm  # noqa: F401
except ImportError:
    print("Installing pinned vllm==0.8.5 ...", flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "vllm==0.8.5"],
        timeout=pip_timeout,
    )

import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is required for omni-realtime-eval")

cc_major, cc_minor = torch.cuda.get_device_capability(0)
if quantization == "fp8" and (cc_major, cc_minor) < (8, 9):
    raise RuntimeError(
        f"GPU compute capability {cc_major}.{cc_minor} lacks native FP8 Tensor Cores; "
        "use quantization='awq' or switch to L4/G4/H100."
    )

WORKDIR = Path(os.environ.get("GPUBOATS_WORKDIR", "/content"))
input_path = WORKDIR / "frames.jsonl"
raw_rows = [
    json.loads(line)
    for line in input_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
][:max_frames]

_MODE_SYSTEM_PROMPTS: dict[str, str] = {
    "tutor_proactive": (
        "You are a read-only real-time visual Tutor observing a user's screen second by second. "
        "Respond with a JSON object containing keys 'action' (one of SPEAK, SILENCE, DELEGATE) "
        "and 'message' (concise guidance if SPEAK, empty string if SILENCE, or delegated task "
        "summary if DELEGATE)."
    ),
    "qa_summary": (
        "Summarize the observed screen/audio frame accurately and answer the user's question "
        "in concise structured text."
    ),
    "duplex_eval": (
        "Evaluate turn-taking readiness, visual state changes, and response latency suitability "
        "for full-duplex real-time interaction."
    ),
}
system_prefix = _MODE_SYSTEM_PROMPTS.get(decision_mode, _MODE_SYSTEM_PROMPTS["tutor_proactive"])


def _decode_inline_image(b64_payload: str) -> Any:
    if len(b64_payload) > 8 * 1024 * 1024:
        raise ValueError("Inline frame image_b64 exceeds 8 MB safety cap")
    raw_b64 = b64_payload.split(",", 1)[1] if "," in b64_payload else b64_payload
    from PIL import Image

    data = base64.b64decode(raw_b64, validate=True)
    return Image.open(io.BytesIO(data)).convert("RGB")


requests: list[Any] = []
has_multimodal_images = False
for idx, row in enumerate(raw_rows):
    ts = row.get("timestamp_sec", idx)
    transcript = str(row.get("transcript", "")).strip()
    prompt_text = str(row.get("prompt", row.get("text", ""))).strip()
    parts = [system_prefix, f"[t={ts}s]"]
    if transcript:
        parts.append(f"Audio transcript: {transcript}")
    if prompt_text:
        parts.append(prompt_text)
    full_prompt = "\n".join(parts)

    image_b64 = row.get("image_b64")
    if isinstance(image_b64, str) and image_b64.strip():
        img = _decode_inline_image(image_b64.strip())
        has_multimodal_images = True
        requests.append({"prompt": full_prompt, "multi_modal_data": {"image": img}})
    else:
        requests.append(full_prompt)

llm_kwargs: dict[str, object] = {
    "model": model_name,
    "revision": model_revision,
    "trust_remote_code": False,
    "max_model_len": max_model_len,
    "gpu_memory_utilization": gpu_mem_util,
    "enable_prefix_caching": True,
}
if has_multimodal_images:
    llm_kwargs["limit_mm_per_prompt"] = {"image": 1}
if quantization in {"awq", "fp8"}:
    llm_kwargs["quantization"] = quantization

print(
    f"Loading {model_name} (profile={runtime_profile}, quant={quantization}, "
    f"frames={len(requests)}, mm_images={has_multimodal_images})...",
    flush=True,
)
try:
    llm = LLM(**llm_kwargs)  # type: ignore[arg-type]
except Exception as exc:
    hint = _EXTERNAL_RUNTIME_HINTS.get(low_model, "")
    if hint:
        raise RuntimeError(
            f"Failed to load '{model_name}' via vLLM (trust_remote_code=False): {exc}. {hint}"
        ) from exc
    raise

sampling = SamplingParams(temperature=0.2, max_tokens=max_tokens)
outputs = llm.generate(requests, sampling)

_ACTION_RE = re.compile(r"\b(SPEAK|SILENCE|DELEGATE)\b", re.IGNORECASE)
decision_counts: dict[str, int] = {"SPEAK": 0, "SILENCE": 0, "DELEGATE": 0, "OTHER": 0}
total_out_tokens = 0
out_path = WORKDIR / "decisions.jsonl"

with out_path.open("w", encoding="utf-8") as f:
    for idx, (row, out) in enumerate(zip(raw_rows, outputs, strict=True)):
        gen = out.outputs[0]
        text = gen.text.strip()
        total_out_tokens += len(gen.token_ids)
        action = "OTHER"
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and isinstance(parsed.get("action"), str):
                cand = parsed["action"].strip().upper()
                if cand in {"SPEAK", "SILENCE", "DELEGATE"}:
                    action = cand
        except json.JSONDecodeError:
            match = _ACTION_RE.search(text)
            if match:
                action = match.group(1).upper()
        decision_counts[action] = decision_counts.get(action, 0) + 1
        f.write(
            json.dumps(
                {
                    "id": row.get("id", f"frame-{idx + 1}"),
                    "timestamp_sec": row.get("timestamp_sec", idx),
                    "action": action,
                    "response": text,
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
    "runtime_profile": runtime_profile,
    "decision_mode": decision_mode,
    "quantization": quantization,
    "gpu_name": torch.cuda.get_device_name(0),
    "frame_count": len(raw_rows),
    "multimodal_images": has_multimodal_images,
    "decision_counts": decision_counts,
    "total_output_tokens": total_out_tokens,
    "tokens_per_second": round(total_out_tokens / elapsed, 2),
    "peak_vram_gb": peak_vram_gb,
    "elapsed_seconds": round(elapsed, 3),
}
(WORKDIR / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False), flush=True)

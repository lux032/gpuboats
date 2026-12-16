"""Sequential sliding-window multimodal evaluation via vLLM (trust_remote_code=False).

Security & evaluation guarantees:
- Fail-closed rejection of models requiring unsupported external runtimes or AWQ mismatches.
- Streaming JSONL parser bounded by total file bytes, per-line bytes, and max_frames.
- Strict Pillow decompression-bomb, dimension, pixel-count, and cumulative RGB memory caps.
- Model-native chat template + visual placeholder alignment via AutoProcessor.
- Bounded cross-frame sliding window (`history_turns`) with immediate eviction & image close.
- Mode-specific output validation and phase-separated timing / device-wide VRAM telemetry.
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
import warnings
from collections import deque
from pathlib import Path
from typing import Any

MAX_INPUT_FILE_BYTES = 50 * 1024 * 1024  # 50 MiB total JSONL cap
MAX_LINE_BYTES = 12 * 1024 * 1024  # 12 MiB single-line cap (covers <=8 MiB base64 image + JSON)
MAX_IMAGE_B64_CHARS = 8 * 1024 * 1024  # 8M base64 chars (~6 MiB compressed)
MAX_IMAGE_DIM = 2048
MAX_IMAGE_PIXELS = 4_194_304  # 4 MP max per frame
MAX_CUMULATIVE_RGB_BYTES = 128 * 1024 * 1024  # 128 MiB decoded RGB budget across stream
MIN_VLLM_VERSION = (0, 11, 0)

_EXTERNAL_RUNTIME_MODELS: dict[str, str] = {
    "openbmb/minicpm-o-4_5": (
        "openbmb/MiniCPM-o-4_5 requires llama.cpp-omni (GGUF) or custom transformers code "
        "(trust_remote_code=True), which is blocked by GPU.Boats default security policy."
    ),
    "openmoss-team/moss-vl-realtime": (
        "OpenMOSS-Team/MOSS-VL-Realtime requires the dedicated SGLang-Omni runtime and the "
        "converted OpenMOSS-Team/MOSS-VL-Realtime-SGLANG checkpoint."
    ),
    "inclusionai/realtime-venus": (
        "inclusionAI/Realtime-Venus requires its full-duplex Harness runtime (SigLIP2 + "
        "Whisper-Medium + streaming S3 speech decoder) rather than batch vLLM."
    ),
    "gander-omni/gander": (
        "Gander-Omni/Gander requires the Omni-Interaction-Agent dual-model Thinker/Talker/ASR "
        "runtime paired with openbmb/MiniCPM-o-4_5 and faster-whisper-large-v3 checkpoints."
    ),
}

_MODE_SYSTEM_PROMPTS: dict[str, str] = {
    "tutor_proactive": (
        "You are a read-only real-time visual Tutor observing a user's screen second by second. "
        "Respond ONLY with a valid JSON object containing keys 'action' (one of SPEAK, SILENCE, "
        "DELEGATE) and 'message' (concise guidance if SPEAK, empty string if SILENCE, or "
        "delegated task summary if DELEGATE)."
    ),
    "qa_summary": (
        "Summarize the observed screen/audio frame accurately considering prior frames in the "
        "conversation window, and answer the user's question in concise structured text."
    ),
    "duplex_eval": (
        "Compare the current frame against prior frames in the conversation window. Describe "
        "visual state changes, turn-taking readiness, and whether an interruption or correction "
        "is warranted."
    ),
}


def _parse_version_tuple(raw: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", raw)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def _stream_frames_jsonl(path: Path, max_frames: int) -> list[dict[str, Any]]:
    """Stream frames.jsonl safely with hard byte, line, and count caps."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    file_size = path.stat().st_size
    if file_size > MAX_INPUT_FILE_BYTES:
        raise ValueError(
            f"Input frames.jsonl size ({file_size} bytes) exceeds limit "
            f"({MAX_INPUT_FILE_BYTES} bytes)"
        )

    rows: list[dict[str, Any]] = []
    with path.open("rb") as fh:
        line_no = 0
        while len(rows) < max_frames:
            raw_line = fh.readline(MAX_LINE_BYTES + 1)
            if not raw_line:
                break
            line_no += 1
            if len(raw_line) > MAX_LINE_BYTES:
                raise ValueError(
                    f"frames.jsonl line {line_no} exceeds max single-line cap "
                    f"({MAX_LINE_BYTES} bytes)"
                )
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSON at frames.jsonl line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(
                    f"frames.jsonl line {line_no} must be a JSON object, got {type(obj).__name__}"
                )
            rows.append(obj)
    if not rows:
        raise ValueError("frames.jsonl contains no valid frame objects")
    return rows


def _decode_inline_image(b64_payload: str, budget_state: dict[str, int]) -> Any:
    """Decode base64 image with strict decompression-bomb, dimension, and memory caps."""
    if len(b64_payload) > MAX_IMAGE_B64_CHARS:
        raise ValueError(
            f"Inline image_b64 length ({len(b64_payload)}) exceeds {MAX_IMAGE_B64_CHARS} char cap"
        )
    raw_b64 = b64_payload.split(",", 1)[1] if "," in b64_payload else b64_payload

    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    data = base64.b64decode(raw_b64, validate=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as img:
            w, h = img.size
            if w <= 0 or h <= 0 or w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM:
                raise ValueError(
                    f"Frame image dimensions {w}x{h} exceed max allowed "
                    f"{MAX_IMAGE_DIM}x{MAX_IMAGE_DIM}"
                )
            pixels = w * h
            if pixels > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"Frame image pixel count ({pixels}) exceeds max ({MAX_IMAGE_PIXELS})"
                )
            decoded_bytes = pixels * 3
            if budget_state["decoded_rgb_bytes"] + decoded_bytes > MAX_CUMULATIVE_RGB_BYTES:
                raise ValueError(
                    "Cumulative decoded frame RGB memory exceeds "
                    f"{MAX_CUMULATIVE_RGB_BYTES // (1024 * 1024)} MiB budget"
                )
            budget_state["decoded_rgb_bytes"] += decoded_bytes
            return img.convert("RGB")


def _parse_tutor_proactive_output(text: str) -> tuple[str | None, bool, str | None]:
    """Strictly validate tutor_proactive JSON output (never mask failures as OTHER)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, False, f"invalid_json: {exc.msg}"
    if not isinstance(parsed, dict):
        return None, False, "json_not_object"
    raw_action = parsed.get("action")
    if not isinstance(raw_action, str):
        return None, False, "missing_action_field"
    cand = raw_action.strip().upper()
    if cand not in {"SPEAK", "SILENCE", "DELEGATE"}:
        return None, False, f"invalid_action_value:{cand[:32]}"
    return cand, True, None


def _build_conversation_prompt(
    processor: Any,
    system_prefix: str,
    history: deque[tuple[str, Any | None, str]],
    current_text: str,
    current_image: Any | None,
) -> tuple[str, list[Any]]:
    """Build model-native chat prompt with aligned visual placeholder tokens."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prefix}]
    window_images: list[Any] = []

    for prev_text, prev_img, prev_reply in history:
        if prev_img is not None:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prev_text},
                    ],
                }
            )
            window_images.append(prev_img)
        else:
            messages.append({"role": "user", "content": prev_text})
        messages.append({"role": "assistant", "content": prev_reply})

    if current_image is not None:
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": current_text},
                ],
            }
        )
        window_images.append(current_image)
    else:
        messages.append({"role": "user", "content": current_text})

    has_apply = processor is not None and hasattr(processor, "apply_chat_template")
    if window_images and not has_apply:
        raise RuntimeError(
            "Multimodal image frame supplied, but model processor has no apply_chat_template; "
            "refusing to send unaligned text prompt without visual placeholder tokens."
        )

    if has_apply:
        prompt_str = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if isinstance(prompt_str, str) and prompt_str.strip():
            return prompt_str, window_images
        if window_images:
            raise RuntimeError("processor.apply_chat_template returned an empty multimodal prompt")

    # Text-only fallback when tokenizer has no chat_template configured
    rendered_parts = [system_prefix]
    for msg in messages[1:]:
        rendered_parts.append(f"{msg['role']}: {msg['content']}")
    rendered_parts.append("assistant:")
    return "\n\n".join(rendered_parts), []


def main() -> None:
    def _on_timeout(_signum: int, _frame: object) -> None:
        print("REMOTE_TIMEOUT_EXCEEDED", flush=True)
        sys.exit(124)

    timeout_s = int(os.environ.get("GPUBOATS_TIMEOUT_SECONDS", "900"))
    signal.signal(signal.SIGALRM, _on_timeout)
    signal.alarm(timeout_s)

    t_start = time.time()
    model_name = os.environ.get("GPUBOATS_MODEL_NAME", "jdopensource/JoyAI-VL-Interaction").strip()
    model_revision = os.environ.get("GPUBOATS_MODEL_REVISION") or None
    quantization = os.environ.get("GPUBOATS_QUANTIZATION", "auto").strip().lower()
    dtype = os.environ.get("GPUBOATS_DTYPE", "auto").strip().lower()
    decision_mode = os.environ.get("GPUBOATS_DECISION_MODE", "tutor_proactive").strip().lower()
    history_turns = max(0, min(8, int(os.environ.get("GPUBOATS_HISTORY_TURNS", "3"))))
    max_frames = max(1, min(256, int(os.environ.get("GPUBOATS_MAX_FRAMES", "16"))))
    max_model_len = int(os.environ.get("GPUBOATS_MAX_MODEL_LEN", "8192"))
    max_tokens = int(os.environ.get("GPUBOATS_MAX_TOKENS", "512"))
    gpu_mem_util = float(os.environ.get("GPUBOATS_GPU_MEMORY_UTILIZATION", "0.85"))

    low_model = model_name.lower()
    if low_model in _EXTERNAL_RUNTIME_MODELS:
        raise RuntimeError(
            f"Unsupported model for batch vLLM omni-realtime-eval: "
            f"{_EXTERNAL_RUNTIME_MODELS[low_model]}"
        )
    if quantization == "awq" and "awq" not in low_model:
        raise RuntimeError(
            "quantization='awq' requires an AWQ-quantized checkpoint repo; "
            "use 'fp8', 'auto', or 'none' for unquantized checkpoints."
        )

    pip_timeout = min(240, max(60, timeout_s // 2))
    need_install = False
    try:
        import vllm

        if _parse_version_tuple(getattr(vllm, "__version__", "0.0.0")) < MIN_VLLM_VERSION:
            need_install = True
    except ImportError:
        need_install = True

    if need_install:
        print("Installing vllm>=0.11.0,<1.0 ...", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "vllm>=0.11.0,<1.0"],
            timeout=pip_timeout,
        )
        import vllm

    vllm_version = str(getattr(vllm, "__version__", "unknown"))

    import torch
    from transformers import AutoProcessor, AutoTokenizer
    from vllm import LLM, SamplingParams

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for omni-realtime-eval")

    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    if quantization == "fp8" and (cc_major, cc_minor) < (8, 9):
        raise RuntimeError(
            f"GPU compute capability {cc_major}.{cc_minor} lacks native FP8 Tensor Cores; "
            "use quantization='awq' (on AWQ checkpoints) or switch to L4/G4/H100."
        )
    if dtype == "bfloat16" and (cc_major, cc_minor) < (8, 0):
        raise RuntimeError(
            f"GPU compute capability {cc_major}.{cc_minor} lacks native BF16 Tensor Cores; "
            "switch dtype to 'float16' or upgrade to L4/A100/G4."
        )

    workdir = Path(os.environ.get("GPUBOATS_WORKDIR", "/content"))
    raw_rows = _stream_frames_jsonl(workdir / "frames.jsonl", max_frames=max_frames)
    has_any_images = any(
        isinstance(r.get("image_b64"), str) and bool(r["image_b64"].strip()) for r in raw_rows
    )
    setup_seconds = round(max(0.0, time.time() - t_start), 3)

    t_load_start = time.time()
    processor: Any = None
    try:
        processor = AutoProcessor.from_pretrained(
            model_name,
            revision=model_revision,
            trust_remote_code=False,
        )
    except Exception as exc:
        if has_any_images:
            raise RuntimeError(
                f"Failed to load AutoProcessor (trust_remote_code=False) for multimodal input: "
                f"{exc}"
            ) from exc
        processor = AutoTokenizer.from_pretrained(
            model_name,
            revision=model_revision,
            trust_remote_code=False,
        )

    llm_kwargs: dict[str, object] = {
        "model": model_name,
        "revision": model_revision,
        "trust_remote_code": False,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_mem_util,
        "enable_prefix_caching": True,
        "dtype": dtype,
    }
    if has_any_images:
        llm_kwargs["limit_mm_per_prompt"] = {"image": max(1, history_turns + 1)}
    if quantization in {"awq", "fp8"}:
        llm_kwargs["quantization"] = quantization

    print(
        f"Loading {model_name} (runtime=vllm {vllm_version}, dtype={dtype}, "
        f"quant={quantization}, max_len={max_model_len}, frames={len(raw_rows)}, "
        f"history_turns={history_turns}, mm_images={has_any_images})...",
        flush=True,
    )
    llm = LLM(**llm_kwargs)  # type: ignore[arg-type]
    model_load_seconds = round(max(0.0, time.time() - t_load_start), 3)

    system_prefix = _MODE_SYSTEM_PROMPTS.get(decision_mode, _MODE_SYSTEM_PROMPTS["tutor_proactive"])
    sampling = SamplingParams(temperature=0.2, max_tokens=max_tokens)

    history: deque[tuple[str, Any | None, str]] = deque()
    budget_state = {"decoded_rgb_bytes": 0}
    decision_counts: dict[str, int] = {"SPEAK": 0, "SILENCE": 0, "DELEGATE": 0}
    valid_decisions = 0
    invalid_decisions = 0
    total_out_tokens = 0
    generation_seconds = 0.0
    out_path = workdir / "decisions.jsonl"

    try:
        with out_path.open("w", encoding="utf-8") as fh:
            for idx, row in enumerate(raw_rows):
                ts = row.get("timestamp_sec", idx)
                transcript = str(row.get("transcript", "")).strip()
                prompt_text = str(row.get("prompt", row.get("text", ""))).strip()
                parts = [f"[t={ts}s]"]
                if transcript:
                    parts.append(f"Audio transcript: {transcript}")
                if prompt_text:
                    parts.append(prompt_text)
                turn_text = "\n".join(parts)

                current_image: Any | None = None
                image_b64 = row.get("image_b64")
                if isinstance(image_b64, str) and image_b64.strip():
                    current_image = _decode_inline_image(image_b64.strip(), budget_state)

                prompt_str, window_images = _build_conversation_prompt(
                    processor=processor,
                    system_prefix=system_prefix,
                    history=history,
                    current_text=turn_text,
                    current_image=current_image,
                )
                req_item: Any = (
                    {"prompt": prompt_str, "multi_modal_data": {"image": window_images}}
                    if window_images
                    else prompt_str
                )

                t_gen = time.time()
                outputs = llm.generate([req_item], sampling)
                frame_gen_s = max(0.0, time.time() - t_gen)
                generation_seconds += frame_gen_s

                gen = outputs[0].outputs[0]
                text = gen.text.strip()
                total_out_tokens += len(gen.token_ids)

                record: dict[str, Any] = {
                    "id": row.get("id", f"frame-{idx + 1}"),
                    "timestamp_sec": ts,
                    "mode": decision_mode,
                    "history_frames_included": len(window_images),
                    "response": text,
                    "output_tokens": len(gen.token_ids),
                    "latency_ms": round(frame_gen_s * 1000.0, 2),
                    "finish_reason": gen.finish_reason,
                }
                if decision_mode == "tutor_proactive":
                    action, is_valid, val_err = _parse_tutor_proactive_output(text)
                    record["action"] = action
                    record["valid_json"] = is_valid
                    if val_err is not None:
                        record["validation_error"] = val_err
                    if is_valid and action is not None:
                        valid_decisions += 1
                        decision_counts[action] += 1
                    else:
                        invalid_decisions += 1

                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

                if history_turns > 0:
                    history.append((turn_text, current_image, text))
                    while len(history) > history_turns:
                        _, old_img, _ = history.popleft()
                        if old_img is not None:
                            old_img.close()
                elif current_image is not None:
                    current_image.close()
    finally:
        while history:
            _, leftover_img, _ = history.popleft()
            if leftover_img is not None:
                leftover_img.close()

    total_seconds = round(max(0.001, time.time() - t_start), 3)
    gen_seconds_rounded = round(max(0.001, generation_seconds), 3)

    device_vram_used_gb: float | None = None
    device_vram_total_gb: float | None = None
    try:
        free_b, total_b = torch.cuda.mem_get_info(0)
        device_vram_used_gb = round((total_b - free_b) / (1024**3), 2)
        device_vram_total_gb = round(total_b / (1024**3), 2)
    except Exception:
        device_vram_used_gb = None
        device_vram_total_gb = None

    proc_peak_bytes = torch.cuda.max_memory_allocated(0)
    process_peak_vram_gb: float | None = (
        round(proc_peak_bytes / (1024**3), 2) if proc_peak_bytes > 0 else None
    )

    status = "ok"
    if decision_mode == "tutor_proactive" and invalid_decisions > 0:
        status = "partial_validation_error"

    manifest: dict[str, Any] = {
        "status": status,
        "actual_runtime": "vllm",
        "vllm_version": vllm_version,
        "model_name": model_name,
        "model_revision": model_revision,
        "decision_mode": decision_mode,
        "requested_quantization": quantization,
        "requested_dtype": dtype,
        "max_model_len": max_model_len,
        "history_turns": history_turns,
        "gpu_name": torch.cuda.get_device_name(0),
        "frame_count": len(raw_rows),
        "multimodal_images": has_any_images,
        "total_output_tokens": total_out_tokens,
        "setup_seconds": setup_seconds,
        "model_load_seconds": model_load_seconds,
        "generation_seconds": gen_seconds_rounded,
        "elapsed_seconds": total_seconds,
        "generation_tokens_per_second": round(total_out_tokens / gen_seconds_rounded, 2),
        "end_to_end_tokens_per_second": round(total_out_tokens / total_seconds, 2),
        "device_vram_used_gb": device_vram_used_gb,
        "device_vram_total_gb": device_vram_total_gb,
        "process_peak_vram_gb": process_peak_vram_gb,
    }
    if decision_mode == "tutor_proactive":
        manifest["decision_counts"] = decision_counts
        manifest["valid_decisions"] = valid_decisions
        manifest["invalid_decisions"] = invalid_decisions

    (workdir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

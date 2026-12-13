"""Model VRAM & Colab Compute Unit (CU) fit estimator (offline presets + allowlisted HF Hub)."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from colab_casa.models import (
    AcceleratorFit,
    EstimateFitRequest,
    EstimateFitResponse,
    ModelPresetInfo,
)

logger = logging.getLogger(__name__)
_MAX_HF_RESPONSE_BYTES = 512 * 1024

QuantizationType = Literal["fp32", "fp16", "bf16", "fp8", "awq-4bit", "q4"]

_SAFE_HF_REPO_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}/[a-zA-Z0-9._-]{1,128}$")
_HF_API_BASE = "https://huggingface.co"

BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "awq-4bit": 0.55,
    "q4": 0.55,
}

# Approximate GPU specs and Colab CU/hr estimates (explicitly labeled as estimates)
@dataclass(frozen=True, slots=True)
class AcceleratorSpec:
    name: str
    vram_gb: float
    cu_per_hour: float
    supports_fp8: bool
    supports_bf16: bool


ACCELERATOR_SPECS: tuple[AcceleratorSpec, ...] = (
    AcceleratorSpec("T4", 16.0, 1.96, supports_fp8=False, supports_bf16=False),
    AcceleratorSpec("L4", 24.0, 4.82, supports_fp8=True, supports_bf16=True),
    AcceleratorSpec("A100", 40.0, 11.77, supports_fp8=False, supports_bf16=True),
    AcceleratorSpec("G4", 96.0, 10.50, supports_fp8=True, supports_bf16=True),
    AcceleratorSpec("H100", 80.0, 22.00, supports_fp8=True, supports_bf16=True),
)


@dataclass(frozen=True, slots=True)
class _PresetSpec:
    id: str
    display_name: str
    category: Literal["rag", "llm", "audio", "document", "benchmark"]
    params_b: float
    default_quant: QuantizationType
    num_layers: int
    num_kv_heads: int
    head_dim: int
    recommended_template: str
    notes: str


MODEL_PRESETS: tuple[_PresetSpec, ...] = (
    # --- 2026 H2 (Jun-Dec 2026) Curated Small & Mighty TOP 10 ---
    _PresetSpec(
        id="google/embeddinggemma-2",
        display_name="EmbeddingGemma 2 (740M Multimodal)",
        category="rag",
        params_b=0.74,
        default_quant="fp16",
        num_layers=24,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="embedding-batch",
        notes="2026-10 Google DeepMind 740M multimodal unified embedding (768d); T4 #1.",
    ),
    _PresetSpec(
        id="tencent/Hy-MT3-7B",
        display_name="Hy-MT3-7B (Multilingual Translation)",
        category="llm",
        params_b=7.0,
        default_quant="q4",
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="translation-batch",
        notes="2026-11 Tencent Hunyuan MT3 7B; ~4.5 GB Q4, ideal for technical docs translation.",
    ),
    _PresetSpec(
        id="tencent/Hy-MT3-1.8B",
        display_name="Hy-MT3-1.8B (Fast Translation)",
        category="llm",
        params_b=1.8,
        default_quant="fp16",
        num_layers=24,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="translation-batch",
        notes="2026-11 Tencent Hunyuan MT3 1.8B; ~3.6 GB FP16, ultra-fast on T4.",
    ),
    _PresetSpec(
        id="LiquidAI/LFM3-1.7B",
        display_name="LFM3-1.7B (Light Agent & Structured Output)",
        category="llm",
        params_b=1.73,
        default_quant="fp16",
        num_layers=24,
        num_kv_heads=8,
        head_dim=64,
        recommended_template="llm-batch-inference",
        notes="2026-10 Liquid AI 1.73B; ~3.5 GB FP16, T4 first choice for agents & tool calling.",
    ),
    _PresetSpec(
        id="sensenova/SenseNova-Loop-9B",
        display_name="SenseNova-Loop-9B (Looped 14.6B-eq)",
        category="llm",
        params_b=9.0,
        default_quant="awq-4bit",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-11 SenseTime looped-layer 9B (14.6B equiv); ~4.9 GB Q4, vision + bilingual.",
    ),
    _PresetSpec(
        id="Qwen/Qwen3.8-27B",
        display_name="Qwen3.8-27B (Reasoning & Code)",
        category="llm",
        params_b=27.0,
        default_quant="q4",
        num_layers=64,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-08 Alibaba Qwen 27B; ~17 GB Q4, flagship single-L4 reasoning & coding model.",
    ),
    _PresetSpec(
        id="jinaai/jina-reranker-v3.5",
        display_name="Jina Reranker v3.5 (0.6B)",
        category="rag",
        params_b=0.60,
        default_quant="fp16",
        num_layers=24,
        num_kv_heads=8,
        head_dim=64,
        recommended_template="rerank-batch",
        notes="2026-07 Jina 0.6B reranker; ~1.2 GB FP16 on T4. Note: CC BY-NC 4.0 license.",
    ),
    _PresetSpec(
        id="jinaai/jina-ocr-v1",
        display_name="jina-ocr-v1 (3.4B-A0.57B PDF/Markdown)",
        category="document",
        params_b=3.4,
        default_quant="bf16",
        num_layers=28,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="ocr-pdf-parsing",
        notes="2026-09 Jina MoE OCR; up to 185 tok/s on L4 with CUDA Graph + FastMTP.",
    ),
    _PresetSpec(
        id="openbmb/MiniCPM5-2B",
        display_name="MiniCPM5-2B (2.52B Chinese Batch)",
        category="llm",
        params_b=2.52,
        default_quant="fp16",
        num_layers=28,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-09 OpenBMB 2.52B; ~5 GB FP16, great for Chinese summarization & extraction.",
    ),
    _PresetSpec(
        id="inclusionAI/Ming-Image-0.2-Design",
        display_name="Ming-Image-0.2-Design (6B Poster/PPT)",
        category="document",
        params_b=6.0,
        default_quant="bf16",
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes="2026-11 Ant inclusionAI 6B design generator for posters, UI, and PPT graphics (L4).",
    ),
    _PresetSpec(
        id="allenai/Molmo-3-4B",
        display_name="Molmo 3 4B (Vision & Spatial)",
        category="document",
        params_b=4.0,
        default_quant="fp16",
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-12 AI2 Molmo 3 4B; strong vision & spatial reasoning on T4/L4.",
    ),
    _PresetSpec(
        id="google/gemma-4-12B-it",
        display_name="Gemma 4 12B Instruct",
        category="llm",
        params_b=12.0,
        default_quant="q4",
        num_layers=48,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-06 Google Gemma 4 12B; strong all-rounder in Q4/Q8 on T4 & L4.",
    ),
    _PresetSpec(
        id="ibm-granite/granite-4.2-8b",
        display_name="Granite 4.2 8B (Apache 2.0 Agent)",
        category="llm",
        params_b=8.0,
        default_quant="q4",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-08 IBM Granite 4.2 8B; Apache-2.0 enterprise agent & tool calling (~5 GB Q4).",
    ),
    # --- Legacy Offline Fallbacks (not shown in primary 2026 H2 showcase) ---
    _PresetSpec(
        id="BAAI/bge-m3",
        display_name="BGE-M3 (Legacy Multilingual Embedding)",
        category="rag",
        params_b=0.57,
        default_quant="fp16",
        num_layers=24,
        num_kv_heads=16,
        head_dim=64,
        recommended_template="embedding-batch",
        notes="Legacy multilingual dense/sparse retrieval; fits easily on T4.",
    ),
    _PresetSpec(
        id="Qwen/Qwen3-32B-AWQ",
        display_name="Qwen 32B Class (Legacy AWQ 4-bit)",
        category="llm",
        params_b=32.8,
        default_quant="awq-4bit",
        num_layers=64,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="Legacy 32B class model; requires L4 (tight 4-bit) or A100/G4.",
    ),
)

_PRESETS_BY_ID: dict[str, _PresetSpec] = {p.id.lower(): p for p in MODEL_PRESETS}


def list_model_presets() -> list[ModelPresetInfo]:
    """Return built-in popular model presets for zero-network quick selection."""
    return [
        ModelPresetInfo(
            id=p.id,
            display_name=p.display_name,
            category=p.category,
            params_b=p.params_b,
            default_quant=p.default_quant,
            recommended_template=p.recommended_template,
            notes=p.notes,
        )
        for p in MODEL_PRESETS
    ]


def _estimate_params_from_name(model_id: str) -> float | None:
    """Fallback heuristic parsing e.g. '35B', '8B', '0.6B' from repo id when offline."""
    m = re.search(r"(?:^|[-_/])(\d+(?:\.\d+)?)\s*[bB](?:$|[-_/.])", model_id)
    if m:
        val = float(m.group(1))
        if 0.05 <= val <= 1000.0:
            return val
    return None


async def _bounded_get_json(
    client: httpx.AsyncClient, path: str, *, max_bytes: int = _MAX_HF_RESPONSE_BYTES
) -> Any | None:
    async with client.stream("GET", path) as resp:
        if resp.status_code != 200:
            return None
        buf = bytearray()
        async for chunk in resp.aiter_bytes(chunk_size=16_384):
            buf.extend(chunk)
            if len(buf) > max_bytes:
                logger.warning("HF Hub response exceeded %d bytes for %s", max_bytes, path)
                return None
        return json.loads(buf.decode("utf-8"))


async def fetch_hf_model_metadata(
    model_id: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout_seconds: float = 5.0,
) -> dict[str, Any] | None:
    """Fetch bounded model parameter count and config from allowlisted https://huggingface.co."""
    cleaned = model_id.strip()
    if not _SAFE_HF_REPO_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid Hugging Face model_id: {model_id!r}")

    async def _fetch_all() -> dict[str, Any]:
        info: dict[str, Any] = {}
        async with httpx.AsyncClient(
            base_url=_HF_API_BASE,
            verify=True,
            timeout=timeout_seconds,
            follow_redirects=False,
            transport=transport,
        ) as client:
            try:
                data = await _bounded_get_json(client, f"/api/models/{cleaned}")
                if isinstance(data, dict):
                    st = data.get("safetensors") or {}
                    total = st.get("total")
                    if (
                        isinstance(total, (int, float))
                        and not isinstance(total, bool)
                        and math.isfinite(total)
                        and 1e7 <= float(total) <= 2e12
                    ):
                        info["params_b"] = round(float(total) / 1e9, 3)
                    if isinstance(data.get("sha"), str) and len(data["sha"]) <= 64:
                        info["revision"] = data["sha"]
            except Exception:
                logger.debug("HF Hub model API lookup failed for %s", cleaned)

            try:
                cfg = await _bounded_get_json(client, f"/{cleaned}/raw/main/config.json")
                if isinstance(cfg, dict):
                    bounds = {
                        "num_hidden_layers": (1, 512),
                        "num_attention_heads": (1, 512),
                        "num_key_value_heads": (1, 512),
                        "hidden_size": (64, 65_536),
                        "head_dim": (16, 4096),
                    }
                    for key, (lo, hi) in bounds.items():
                        val = cfg.get(key)
                        if (
                            isinstance(val, int)
                            and not isinstance(val, bool)
                            and lo <= val <= hi
                        ):
                            info[key] = val
            except Exception:
                logger.debug("HF Hub config.json lookup failed for %s", cleaned)
        return info

    try:
        result = await asyncio.wait_for(_fetch_all(), timeout=timeout_seconds)
    except TimeoutError:
        logger.debug("HF Hub metadata lookup timed out for %s", cleaned)
        return None
    return result or None


async def estimate_model_fit(
    req: EstimateFitRequest,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> EstimateFitResponse:
    """Estimate VRAM footprint, GPU compatibility, and Colab CU cost for a workload."""
    source: Literal["preset", "hf_hub", "manual", "name_heuristic"] = "manual"
    params_b = req.params_b
    num_layers = 32
    num_kv_heads = 8
    head_dim = 128
    detected_revision: str | None = None
    notes: list[str] = []

    preset = _PRESETS_BY_ID.get(req.model_id.strip().lower()) if req.model_id else None
    if preset is not None:
        source = "preset"
        if params_b is None:
            params_b = preset.params_b
        num_layers = preset.num_layers
        num_kv_heads = preset.num_kv_heads
        head_dim = preset.head_dim
        notes.append(preset.notes)

    if req.model_id and req.fetch_hf and (params_b is None or preset is None):
        hf_meta = await fetch_hf_model_metadata(req.model_id, transport=transport)
        if hf_meta:
            if params_b is None and "params_b" in hf_meta:
                params_b = float(hf_meta["params_b"])
                source = "hf_hub"
            if "num_hidden_layers" in hf_meta:
                num_layers = int(hf_meta["num_hidden_layers"])
            if "num_key_value_heads" in hf_meta:
                num_kv_heads = int(hf_meta["num_key_value_heads"])
            elif "num_attention_heads" in hf_meta:
                num_kv_heads = int(hf_meta["num_attention_heads"])
            if "head_dim" in hf_meta:
                head_dim = int(hf_meta["head_dim"])
            elif "hidden_size" in hf_meta and "num_attention_heads" in hf_meta:
                hidden = int(hf_meta["hidden_size"])
                heads = int(hf_meta["num_attention_heads"])
                head_dim = max(32, hidden // heads)
            if "revision" in hf_meta:
                detected_revision = str(hf_meta["revision"])
        else:
            notes.append("HF Hub metadata unavailable; using offline estimation fallback.")

    if params_b is None and req.model_id:
        heuristic = _estimate_params_from_name(req.model_id)
        if heuristic is not None:
            params_b = heuristic
            source = "name_heuristic"
            notes.append(f"Parameter count (~{params_b}B) inferred from model name.")

    if params_b is None:
        raise ValueError(
            "Unable to determine model parameter count; provide params_b or a valid model_id"
        )

    quant = req.quantization
    bytes_per_param = BYTES_PER_PARAM[quant]
    weights_gb = round(params_b * bytes_per_param, 2)

    # KV cache calculation (2 for K+V, FP16/BF16 KV cache = 2 bytes per element)
    if req.task_type in {"embedding", "rerank", "audio", "ocr"}:
        kv_cache_gb = round(0.15 * req.batch_size * (req.context_length / 2048.0), 2)
    else:
        kv_bytes = (
            2
            * num_layers
            * num_kv_heads
            * head_dim
            * req.context_length
            * 2
            * req.batch_size
        )
        kv_cache_gb = round(kv_bytes / (1024**3), 2)

    cuda_overhead_gb = 1.2
    raw_total = weights_gb + kv_cache_gb + cuda_overhead_gb
    total_vram_gb = round(raw_total * 1.20, 2)  # 20% runtime activation/fragmentation buffer

    duration_hours = req.estimated_minutes / 60.0
    fits: list[AcceleratorFit] = []
    recommended_gpu: str | None = None

    for spec in ACCELERATOR_SPECS:
        est_cu = round(spec.cu_per_hour * duration_hours, 3)
        runs_per_100 = math.floor(100.0 / est_cu) if est_cu > 0 else 999
        if quant == "fp8" and not spec.supports_fp8:
            fits.append(
                AcceleratorFit(
                    accelerator=spec.name,
                    vram_gb=spec.vram_gb,
                    status="incompatible_arch",
                    estimated_cu_per_hour=spec.cu_per_hour,
                    estimated_job_cu=est_cu,
                    runs_per_100_cu=runs_per_100,
                    reason=(
                        f"{spec.name} lacks native FP8 Tensor Cores; "
                        "switch to awq-4bit or upgrade to L4/G4/H100."
                    ),
                )
            )
            continue

        if quant == "bf16" and not spec.supports_bf16:
            fits.append(
                AcceleratorFit(
                    accelerator=spec.name,
                    vram_gb=spec.vram_gb,
                    status="incompatible_arch",
                    estimated_cu_per_hour=spec.cu_per_hour,
                    estimated_job_cu=est_cu,
                    runs_per_100_cu=runs_per_100,
                    reason=(
                        f"{spec.name} lacks native BF16 Tensor Cores; "
                        "switch to fp16/awq-4bit or upgrade to L4/A100+."
                    ),
                )
            )
            continue

        if total_vram_gb > spec.vram_gb:
            fits.append(
                AcceleratorFit(
                    accelerator=spec.name,
                    vram_gb=spec.vram_gb,
                    status="oom",
                    estimated_cu_per_hour=spec.cu_per_hour,
                    estimated_job_cu=est_cu,
                    runs_per_100_cu=runs_per_100,
                    reason=(
                        f"Requires ~{total_vram_gb} GB VRAM, exceeds {spec.name} {spec.vram_gb} GB."
                    ),
                )
            )
            continue

        status: Literal["recommended", "fits"] = "fits"
        if recommended_gpu is None:
            recommended_gpu = spec.name
            status = "recommended"
        fits.append(
            AcceleratorFit(
                accelerator=spec.name,
                vram_gb=spec.vram_gb,
                status=status,
                estimated_cu_per_hour=spec.cu_per_hour,
                estimated_job_cu=est_cu,
                runs_per_100_cu=runs_per_100,
                reason=(
                    f"Best CU value ({est_cu} CU est. for {req.estimated_minutes}m)."
                    if status == "recommended"
                    else f"Compatible ({spec.vram_gb - total_vram_gb:.1f} GB headroom)."
                ),
            )
        )

    suggestion: str | None = None
    if recommended_gpu is None:
        if quant in {"fp32", "fp16", "bf16", "fp8"}:
            suggestion = (
                "Model exceeds available single-GPU VRAM at current precision; "
                "try quantization='awq-4bit' or reduce context_length."
            )
        else:
            suggestion = (
                "Model exceeds single-GPU VRAM even at 4-bit; reduce context_length/batch_size "
                "or choose a smaller parameter variant."
            )
    elif quant == "fp8" and any(
        f.accelerator == "T4" and f.status == "incompatible_arch" for f in fits
    ):
        notes.append("T4 skipped for FP8 (requires Ada/Hopper SM89+); L4+ selected.")

    notes.append("CU figures are estimates; actual consumption is billed live by Google Colab.")

    return EstimateFitResponse(
        model_id=req.model_id,
        source=source,
        params_b=round(params_b, 3),
        quantization=quant,
        weights_gb=weights_gb,
        kv_cache_gb=kv_cache_gb,
        overhead_gb=round(total_vram_gb - weights_gb - kv_cache_gb, 2),
        total_vram_gb=total_vram_gb,
        recommended_accelerator=recommended_gpu,
        detected_revision=detected_revision,
        accelerators=fits,
        suggestion=suggestion,
        notes=notes,
    )

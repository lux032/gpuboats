"""Model VRAM & Colab Compute Unit (CU) fit estimator (offline presets + allowlisted HF Hub)."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urljoin, urlparse

import httpx

from gpu_boats.gguf_probe import (
    KNOWN_LLAMACPP_LLM_ARCHS,
    NON_LLM_GGUF_ARCHS,
    fetch_gguf_header_metadata,
    group_gguf_repository_files,
    quant_quality_rank,
)
from gpu_boats.image_presets import (
    evaluate_preset_accelerator_fit,
    get_image_preset,
    resolve_preset_assets,
)
from gpu_boats.models import (
    MAX_GGUF_SHARDS,
    AcceleratorFit,
    AcceleratorPreflightItem,
    AuxiliaryFileInfo,
    EndpointCapability,
    EndpointHardwarePlanCandidate,
    EndpointPreflightFinding,
    EndpointPreflightRequest,
    EndpointPreflightResponse,
    EndpointQuantization,
    EstimateFitRequest,
    EstimateFitResponse,
    GgufVariantInfo,
    LlamaCppEngineConfig,
    ModelPresetInfo,
    T4RecommendationProfile,
    VerificationStatus,
    VramBreakdown,
    normalize_engine_config,
    strip_server_integrity_keys,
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


# Single Source of Truth CU rate registry shared by estimator, templates, jobs, and endpoints.
ESTIMATED_CU_PER_HOUR: dict[str, float] = {
    "CPU": 0.10,
    "MPS": 0.20,
    "T4": 1.96,
    "L4": 4.82,
    "A10G": 4.50,
    "RTX3090": 4.50,
    "RTX4090": 6.50,
    "A40": 7.50,
    "L40S": 8.50,
    "G4": 10.50,
    "A100": 11.77,
    "PRO6000": 14.00,
    "RTXPRO6000": 14.00,
    "H100": 22.00,
    "H200": 28.00,
    "V5E1": 3.50,
    "V6E1": 6.00,
    "TPU_V5E8": 10.00,
    "TPU_V6E8": 16.00,
}

ACCELERATOR_SPECS: tuple[AcceleratorSpec, ...] = (
    AcceleratorSpec(
        "T4", 16.0, ESTIMATED_CU_PER_HOUR["T4"], supports_fp8=False, supports_bf16=False
    ),
    AcceleratorSpec(
        "L4", 24.0, ESTIMATED_CU_PER_HOUR["L4"], supports_fp8=True, supports_bf16=True
    ),
    AcceleratorSpec(
        "A100", 80.0, ESTIMATED_CU_PER_HOUR["A100"], supports_fp8=False, supports_bf16=True
    ),
    AcceleratorSpec(
        "G4", 96.0, ESTIMATED_CU_PER_HOUR["G4"], supports_fp8=True, supports_bf16=True
    ),
    AcceleratorSpec(
        "H100", 80.0, ESTIMATED_CU_PER_HOUR["H100"], supports_fp8=True, supports_bf16=True
    ),
)

_NO_FP8_ACCELERATORS: frozenset[str] = frozenset(
    {
        "CPU",
        "MPS",
        "T4",
        "A10G",
        "A40",
        "RTX3090",
        "A100",
        "V5E1",
        "V6E1",
        "TPU_V5E8",
        "TPU_V6E8",
    }
)

_NO_BF16_ACCELERATORS: frozenset[str] = frozenset({"T4"})

_USABLE_VRAM_GB: dict[str, float] = {
    "CPU": 12.0,
    "MPS": 16.0,
    "T4": 15.0,
    "L4": 22.5,
    "A10G": 22.5,
    "RTX3090": 22.5,
    "RTX4090": 22.5,
    "A40": 45.0,
    "L40S": 45.0,
    "A100": 79.0,
    "G4": 94.0,
    "PRO6000": 94.0,
    "RTXPRO6000": 94.0,
    "H100": 79.0,
    "H200": 139.0,
}

_SAFETENSORS_DTYPE_BYTES: dict[str, float] = {
    "F64": 8.0,
    "I64": 8.0,
    "U64": 8.0,
    "F32": 4.0,
    "I32": 4.0,
    "U32": 4.0,
    "F16": 2.0,
    "BF16": 2.0,
    "I16": 2.0,
    "U16": 2.0,
    "F8_E4M3": 1.0,
    "F8_E5M2": 1.0,
    "I8": 1.0,
    "U8": 1.0,
    "BOOL": 1.0,
    "U4": 0.5,
}

_NON_LLM_PIPELINE_TAGS: frozenset[str] = frozenset(
    {
        "text-to-image",
        "image-to-image",
        "text-to-video",
        "image-to-video",
        "automatic-speech-recognition",
        "text-to-speech",
        "text-to-audio",
        "audio-classification",
        "image-classification",
        "object-detection",
        "image-segmentation",
    }
)

_EMBEDDING_PIPELINE_TAGS: frozenset[str] = frozenset(
    {"feature-extraction", "sentence-similarity"}
)

_T4_INCOMPATIBLE_QUANT_METHODS: frozenset[str] = frozenset(
    {"fp8", "fbgemm_fp8", "mxfp4", "modelopt", "quark"}
)

_KV_CACHE_BYTES_PER_ELEM: dict[str, float] = {
    "f16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}

# Only models/variants that passed live verification on real Colab T4 may appear here.
# Unverified models/GGUF variants MUST NOT be added until live T4 acceptance passes.
# Keyed by (model_name_lower, model_file_lower_or_None, resolved_engine, pinned_revision_or_None).
LIVE_VERIFIED_T4_MODELS: frozenset[tuple[str, str | None, str, str | None]] = frozenset(
    {
        ("tencent/hy-mt3-1.8b", None, "vllm", None),
        ("qwen/qwen2.5-7b-instruct-awq", None, "vllm", None),
        ("qwen/qwen2.5-3b-instruct", None, "vllm", None),
        ("qwen/qwen3-4b-instruct-2507", None, "vllm", None),
        ("baai/bge-m3", None, "sentence_transformers", None),
        ("qwen/qwen3-embedding-0.6b", None, "sentence_transformers", None),
        ("baai/bge-reranker-v2-m3", None, "sentence_transformers", None),
        # Live T4 verified 2026-12-17 on Tesla T4 16GB (CUDA 13.0 / llama.cpp b13409):
        (
            "tencent/hy-mt3-7b-gguf",
            "hy-mt3-7b-q4_k_m.gguf",
            "llamacpp",
            "4447cb3fa166b0a9b7219fe942a7fa979ac46423",
        ),
        (
            "tencent/hy-mt3-7b-gguf",
            "hy-mt3-7b-q8_0.gguf",
            "llamacpp",
            "4447cb3fa166b0a9b7219fe942a7fa979ac46423",
        ),
    }
)


def is_live_verified_on_accelerator(
    model_name: str,
    *,
    model_file: str | None = None,
    accelerator: str = "T4",
    resolved_engine: str | None = None,
    revision: str | None = None,
) -> bool:
    """Return True strictly when (model, file, engine, revision) is in the live-verified set."""
    if accelerator.strip().upper() != "T4":
        return False
    m_low = model_name.strip().lower()
    f_low = model_file.strip().lower() if model_file and model_file.strip() else None
    e_low = resolved_engine.strip().lower() if resolved_engine else None
    r_low = revision.strip().lower() if revision and revision.strip() else None
    for vm, vf, ve, vr in LIVE_VERIFIED_T4_MODELS:
        if vm != m_low or vf != f_low:
            continue
        if e_low is not None and ve != e_low:
            continue
        if vr is not None and r_low != vr:
            continue
        return True
    return False


def get_cu_rate_per_hour(accelerator: str) -> float:
    """Return authoritative hourly CU rate; refuse unknown accelerators (no silent low fallback)."""
    key = accelerator.strip().upper()
    if key not in ESTIMATED_CU_PER_HOUR:
        raise ValueError(f"No trusted CU rate configured for accelerator '{accelerator}'")
    return ESTIMATED_CU_PER_HOUR[key]


def validate_accelerator_quantization(accelerator: str, quantization: str | None) -> None:
    """Reject deterministic GPU-quantization incompatibilities (e.g. FP8 on T4/A100, BF16 on T4)."""
    if not quantization:
        return
    q = quantization.strip().lower()
    acc = accelerator.strip().upper()
    if q == "fp8" and acc in _NO_FP8_ACCELERATORS:
        raise ValueError(
            f"Accelerator '{acc}' does not support native FP8 quantization; "
            "use L4, G4, L40S, RTX4090, H100, or H200 instead (or choose fp16/awq/auto)."
        )
    if q == "bf16" and acc in _NO_BF16_ACCELERATORS:
        raise ValueError(
            f"Accelerator '{acc}' (SM 7.5 Turing) does not support native BF16; "
            "choose fp16, awq (for pre-quantized AWQ repos), or auto instead."
        )


@dataclass(frozen=True, slots=True)
class _PresetSpec:
    id: str
    display_name: str
    category: Literal["rag", "llm", "audio", "document", "benchmark", "realtime_omni"]
    params_b: float
    default_quant: QuantizationType
    num_layers: int
    num_kv_heads: int
    head_dim: int
    recommended_template: str
    notes: str
    tiered_vram_gb: tuple[tuple[str, float], ...] = ()


MODEL_PRESETS: tuple[_PresetSpec, ...] = (
    # --- 1. Embedding & Rerank (6 models) ---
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
        id="mistralai/Mistral-Multimodal-Embed-1B",
        display_name="Mistral Multimodal Embed 1B (Apache 2.0)",
        category="rag",
        params_b=1.24,
        default_quant="fp16",
        num_layers=24,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="embedding-batch",
        notes="2026-11 Mistral 1.24B Apache-2.0 multimodal embedding; HF trending #2 on T4.",
    ),
    _PresetSpec(
        id="perplexity-ai/pplx-embed-v2-late-0.6b",
        display_name="pplx-embed-v2-late-0.6b (Late-Interaction)",
        category="rag",
        params_b=0.60,
        default_quant="fp16",
        num_layers=24,
        num_kv_heads=8,
        head_dim=64,
        recommended_template="embedding-batch",
        notes="2026-10 Perplexity 0.6B late-interaction retrieval embedding; fast on T4.",
    ),
    _PresetSpec(
        id="Qwen/Qwen3-Embedding-4B",
        display_name="Qwen3-Embedding-4B (32K High-Accuracy)",
        category="rag",
        params_b=4.0,
        default_quant="fp16",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="embedding-batch",
        notes="Alibaba Qwen 4B 32K multilingual embedding; top MTEB accuracy on T4/L4.",
    ),
    _PresetSpec(
        id="BAAI/bge-m3",
        display_name="BGE-M3 (MIT 100+ Languages Baseline)",
        category="rag",
        params_b=0.57,
        default_quant="fp16",
        num_layers=24,
        num_kv_heads=16,
        head_dim=64,
        recommended_template="embedding-batch",
        notes="Commercial-friendly MIT multilingual dense/sparse retrieval baseline on T4.",
    ),
    _PresetSpec(
        id="jinaai/jina-reranker-v3.5",
        display_name="Jina Reranker v3.5 (0.6B Listwise)",
        category="rag",
        params_b=0.60,
        default_quant="fp16",
        num_layers=24,
        num_kv_heads=8,
        head_dim=64,
        recommended_template="rerank-batch",
        notes="2026-07 Jina 0.6B listwise reranker; ~1.2 GB FP16 on T4. Note: CC BY-NC 4.0.",
    ),
    _PresetSpec(
        id="BAAI/bge-reranker-v2-m3",
        display_name="BGE Reranker v2 M3 (Apache 2.0)",
        category="rag",
        params_b=0.57,
        default_quant="fp16",
        num_layers=24,
        num_kv_heads=16,
        head_dim=64,
        recommended_template="rerank-batch",
        notes="Apache-2.0 commercial-safe multilingual cross-encoder reranker; fast on T4.",
    ),
    # --- 2. General LLMs, Light Agents & Reasoning (14 models) ---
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
        notes="2026-10 Liquid AI 1.73B (256K ctx); ~3.5 GB FP16, T4 #1 for light agents.",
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
        notes="2026-09 OpenBMB 2.52B; ~5 GB FP16, strong Chinese summary & extraction.",
    ),
    _PresetSpec(
        id="ibm-granite/granite-4.2-3b",
        display_name="Granite 4.2 3B (Apache 2.0 Fast Tools)",
        category="llm",
        params_b=3.0,
        default_quant="fp16",
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-08 IBM Granite 4.2 3B; Apache-2.0 compact tool-calling model on T4.",
    ),
    _PresetSpec(
        id="HuggingFaceTB/SmolLM3-3B",
        display_name="SmolLM3-3B (128K Dual-Mode Think)",
        category="llm",
        params_b=3.0,
        default_quant="fp16",
        num_layers=36,
        num_kv_heads=4,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="HuggingFaceTB 3B 128K Apache-2.0 model with toggleable think/no-think mode.",
    ),
    _PresetSpec(
        id="microsoft/Phi-4-mini-instruct",
        display_name="Phi-4-mini-instruct (3.8B MIT Math/Code)",
        category="llm",
        params_b=3.8,
        default_quant="fp16",
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="Microsoft 3.8B MIT 128K model; punches above weight in math, logic & code.",
    ),
    _PresetSpec(
        id="Qwen/Qwen3.5-4B",
        display_name="Qwen3.5-4B (200+ Lang Multimodal)",
        category="llm",
        params_b=4.0,
        default_quant="fp16",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="Alibaba Qwen3.5 4B hybrid linear-attention multimodal; ~8 GB FP16 on T4.",
    ),
    _PresetSpec(
        id="google/gemma-4-E4B-it",
        display_name="Gemma 4 E4B Instruct (Edge Multimodal)",
        category="llm",
        params_b=4.5,
        default_quant="fp16",
        num_layers=34,
        num_kv_heads=4,
        head_dim=256,
        recommended_template="llm-batch-inference",
        notes="Google Gemma 4 E4B Apache-2.0; native text, vision & audio on T4.",
    ),
    _PresetSpec(
        id="ibm-granite/granite-4.2-8b",
        display_name="Granite 4.2 8B (Apache 2.0 Agent)",
        category="llm",
        params_b=8.0,
        default_quant="awq-4bit",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-08 IBM Granite 4.2 8B; Apache-2.0 enterprise agent & <think> (~5 GB Q4).",
    ),
    _PresetSpec(
        id="mistralai/Ministral-3-8B-Instruct-2512",
        display_name="Ministral 3 8B (Apache 2.0 Vision)",
        category="llm",
        params_b=8.0,
        default_quant="awq-4bit",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="Mistral AI 8B Apache-2.0 native vision & low-latency agent on T4/L4.",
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
        id="Qwen/Qwen3.5-9B",
        display_name="Qwen3.5-9B (200+ Lang Multimodal)",
        category="llm",
        params_b=9.0,
        default_quant="awq-4bit",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="Alibaba Qwen3.5 9B multimodal workhorse; ~5.5 GB Q4 on T4/L4.",
    ),
    _PresetSpec(
        id="google/gemma-4-12B-it",
        display_name="Gemma 4 12B Instruct (Apache 2.0)",
        category="llm",
        params_b=12.0,
        default_quant="awq-4bit",
        num_layers=48,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-06 Google Gemma 4 12B; strong all-rounder in Q4/Q8 on T4 & L4.",
    ),
    _PresetSpec(
        id="mistralai/Ministral-3-14B-Instruct",
        display_name="Ministral 3 14B (Apache 2.0 Reasoning)",
        category="llm",
        params_b=14.0,
        default_quant="awq-4bit",
        num_layers=40,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="Mistral AI 14B Apache-2.0; high-capability reasoning & vision on L4 (~8.5 GB Q4).",
    ),
    _PresetSpec(
        id="Qwen/Qwen3.8-27B",
        display_name="Qwen3.8-27B (Flagship Single-L4)",
        category="llm",
        params_b=27.0,
        default_quant="awq-4bit",
        num_layers=64,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-08 Alibaba Qwen 27B; ~17 GB Q4, flagship single-L4 reasoning & coding.",
    ),
    _PresetSpec(
        id="strata-engine/Qwen4-35B-A3B-Strata",
        display_name="Qwen4-35B-A3B (Strata / Magnitude Tiered MoE)",
        category="llm",
        params_b=35.0,
        default_quant="awq-4bit",
        num_layers=48,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="moe-tiered-inference",
        notes=(
            "2026-12 Qwen4 35B-A3B tiered MoE (3B active + 11.52GB Engram RAM table, 0 VRAM). "
            "Compact ~11.5GB fits T4 (--high-mem); Balanced ~22.6GB fits L4 (96.8% match)."
        ),
        tiered_vram_gb=(
            ("awq-4bit", 11.49),
            ("q4", 11.49),
            ("fp8", 22.64),
            ("bf16", 22.64),
            ("fp16", 22.64),
            ("fp32", 28.08),
        ),
    ),
    _PresetSpec(
        id="Nanbeige/Nanbeige4.3-3B",
        display_name="Nanbeige4.3-3B (4.17B Apache 2.0 Reasoning)",
        category="llm",
        params_b=4.17,
        default_quant="fp16",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-12 HF text-gen trending #1; 4.17B Apache-2.0 compact reasoning on T4.",
    ),
    _PresetSpec(
        id="openbmb/MiniCPM5-15B-A2.5B",
        display_name="MiniCPM5-15B-A2.5B (Sparse MoE 2.5B Active)",
        category="llm",
        params_b=15.0,
        default_quant="awq-4bit",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-11 OpenBMB 15B MoE (2.5B active); Apache-2.0, ~8.5 GB Q4 on T4/L4.",
    ),
    _PresetSpec(
        id="thinkingmachines/Inkling-2-Mini",
        display_name="Inkling-2-Mini (26.4B Apache 2.0 Multimodal)",
        category="llm",
        params_b=26.39,
        default_quant="awq-4bit",
        num_layers=48,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-11 Thinking Machines 26.4B Apache-2.0 vision-reasoning flagship on L4.",
    ),
    # --- Burst Flagship LLMs (A100 40GB / G4 96GB / H100 80GB) ---
    _PresetSpec(
        id="google/gemma-4-31B-it",
        display_name="Gemma 4 31B Instruct (Apache 2.0 Burst)",
        category="llm",
        params_b=31.27,
        default_quant="awq-4bit",
        num_layers=64,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-03 Google 31.3B Apache-2.0 multimodal flagship; ~2.9 CU/15m on A100 40GB.",
    ),
    _PresetSpec(
        id="google/gemma-4-26B-A4B-it",
        display_name="Gemma 4 26B-A4B MoE (Apache 2.0)",
        category="llm",
        params_b=25.81,
        default_quant="awq-4bit",
        num_layers=48,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-03 Google 25.8B MoE (4B active); Q4 on L4 (~1.2 CU/15m) or BF16 on G4 96GB.",
    ),
    _PresetSpec(
        id="zai-org/GLM-4.7-Flash",
        display_name="GLM-4.7-Flash (31.2B MIT Reasoning Burst)",
        category="llm",
        params_b=31.22,
        default_quant="awq-4bit",
        num_layers=60,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-01 Zhipu 31.2B MIT reasoning & Chinese long-context burst on A100/G4.",
    ),
    _PresetSpec(
        id="openai/gpt-oss-20b",
        display_name="gpt-oss-20b (Apache 2.0 OpenAI Open)",
        category="llm",
        params_b=20.91,
        default_quant="awq-4bit",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="OpenAI 20.9B Apache-2.0 open model; 4-bit on L4 or full BF16 on A100 40GB.",
    ),
    _PresetSpec(
        id="openai/gpt-oss-120b",
        display_name="gpt-oss-120b (116.8B MoE G4 96GB Burst)",
        category="llm",
        params_b=116.83,
        default_quant="awq-4bit",
        num_layers=48,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="OpenAI 116.8B Apache-2.0 MoE; MXFP4 ~62GB runs on single G4 96GB (~2.6 CU/15m).",
        tiered_vram_gb=(
            ("awq-4bit", 62.0),
            ("q4", 62.0),
            ("fp8", 78.0),
        ),
    ),
    # --- 3. Specialized Translation (2 models) ---
    _PresetSpec(
        id="tencent/Hy-MT3-7B",
        display_name="Hy-MT3-7B (Multilingual Translation)",
        category="llm",
        params_b=7.0,
        default_quant="awq-4bit",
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
    # --- 4. OCR, Vision, Design Image & Audio (6 models) ---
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
        id="zai-org/GLM-OCR",
        display_name="GLM-OCR (1.33B MIT Ultra-Fast OCR)",
        category="document",
        params_b=1.33,
        default_quant="fp16",
        num_layers=24,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="ocr-pdf-parsing",
        notes="2026-01 Zhipu 1.33B MIT OCR; ultra-compact and fast document parsing on T4.",
    ),
    _PresetSpec(
        id="deepseek-ai/DeepSeek-OCR-2",
        display_name="DeepSeek-OCR-2 (3.39B Apache 2.0 Docs/Tables)",
        category="document",
        params_b=3.39,
        default_quant="fp16",
        num_layers=28,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="ocr-pdf-parsing",
        notes="2026-01 DeepSeek 3.39B Apache-2.0 OCR for tables, formulas & dense layouts.",
    ),
    _PresetSpec(
        id="LiquidAI/LFM3-VL-2B",
        display_name="LFM3-VL-2B (Compact Vision Understanding)",
        category="document",
        params_b=2.0,
        default_quant="fp16",
        num_layers=24,
        num_kv_heads=8,
        head_dim=64,
        recommended_template="llm-batch-inference",
        notes="2026-10 Liquid AI 2B vision-language model; ~4 GB FP16, fast image parsing on T4.",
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
        id="allenai/Molmo-3-8B",
        display_name="Molmo 3 8B (High-Precision Vision)",
        category="document",
        params_b=8.0,
        default_quant="awq-4bit",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="llm-batch-inference",
        notes="2026-12 AI2 Molmo 3 8B; high-accuracy visual grounding & OCR on L4.",
    ),
    _PresetSpec(
        id="Qwen/Qwen-Image-2.1",
        display_name="Qwen-Image-2.1 (7.12B Text/Edit/RGBA)",
        category="document",
        params_b=7.12,
        default_quant="bf16",
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes="2026-09 Qwen 7.12B unified T2I + multi-image edit + native RGBA (Qwen Research).",
    ),
    _PresetSpec(
        id="Qwen/Qwen-Image-2.1-Turbo",
        display_name="Qwen-Image-2.1-Turbo (7.12B 8-Step Fast)",
        category="document",
        params_b=7.12,
        default_quant="fp16",
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes="2026-10 Qwen 8-step distilled T2I + editing; fast batch output (Qwen Research).",
    ),
    _PresetSpec(
        id="Tongyi-MAI/Z-Image-Turbo",
        display_name="Z-Image-Turbo (6.15B Apache 2.0 8-Step)",
        category="document",
        params_b=6.15,
        default_quant="fp16",
        num_layers=30,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes="Tongyi-MAI 6.15B Apache-2.0 8-step S3-DiT; commercial-safe under 16GB on T4/L4.",
    ),
    _PresetSpec(
        id="black-forest-labs/FLUX.2-klein-4B",
        display_name="FLUX.2-klein-4B (3.88B Apache 2.0 4-Step)",
        category="document",
        params_b=3.88,
        default_quant="fp16",
        num_layers=24,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes="2026-01 Black Forest Labs 3.88B Apache-2.0 ungated 4-step FLUX on T4.",
    ),
    _PresetSpec(
        id="black-forest-labs/flux-3-image-klein",
        display_name="FLUX.3 Image Klein (5.55B Multi-Ref/Layout)",
        category="document",
        params_b=5.55,
        default_quant="bf16",
        num_layers=28,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes="2026-10 FLUX.3 5.55B Klein with multi-ref & bbox layout (FLUX Kommunity, gated).",
    ),
    _PresetSpec(
        id="HiDream-ai/HiDream-O1-Image",
        display_name="HiDream-O1-Image (8.8B MIT Unified Edit)",
        category="document",
        params_b=8.80,
        default_quant="bf16",
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes="2026-05 HiDream 8.8B MIT unified T2I, instruction editing & subject consistency.",
    ),
    _PresetSpec(
        id="zai-org/GLM-Image",
        display_name="GLM-Image (6.93B MIT Chinese-Strong T2I)",
        category="document",
        params_b=6.93,
        default_quant="bf16",
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes="2026-01 Zhipu 6.93B MIT image generator with strong bilingual semantics on L4.",
    ),
    _PresetSpec(
        id="inclusionAI/Ming-Image-0.2-Design",
        display_name="Ming-Image-0.2-Design (6B MIT Poster/PPT)",
        category="document",
        params_b=6.0,
        default_quant="bf16",
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes="2026-11 Ant inclusionAI 6B MIT design generator for posters, UI & PPT graphics.",
    ),
    _PresetSpec(
        id="inclusionAI/Ming-Image-0.2-Design-Layer",
        display_name="Ming-Image-0.2-Design-Layer (6B MIT RGBA Layers)",
        category="document",
        params_b=6.0,
        default_quant="bf16",
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes="2026-11 Ant inclusionAI 6B MIT editable RGBA layer & 2D character decomposition.",
    ),
    _PresetSpec(
        id="baidu/Unlimited-SVG",
        display_name="Unlimited-SVG (3.34B MIT Vector Graphics)",
        category="document",
        params_b=3.34,
        default_quant="fp16",
        num_layers=28,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes="2026-11 Baidu 3.34B MIT native editable SVG generator for icons, UI & slides.",
    ),
    # --- Burst Flagship Image, Music & Video (A100 / G4 96GB / H100) ---
    _PresetSpec(
        id="MiniMaxAI/MiniMax-H3-Image",
        display_name="MiniMax-H3-Image (6-Step 4K Burst)",
        category="document",
        params_b=33.1,
        default_quant="bf16",
        num_layers=48,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes="2026-11 MiniMax 6-step 4K T2I & edit (~62GB BF16 on G4 96GB, ~2.6 CU/15m).",
        tiered_vram_gb=(
            ("bf16", 62.0),
            ("fp16", 62.0),
            ("fp8", 34.0),
            ("awq-4bit", 24.0),
            ("q4", 24.0),
        ),
    ),
    _PresetSpec(
        id="black-forest-labs/FLUX.2-dev",
        display_name="FLUX.2 [dev] (32.2B Photorealism Burst)",
        category="document",
        params_b=32.22,
        default_quant="fp8",
        num_layers=48,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes=(
            "Black Forest Labs 32.2B FLUX.2 dev; native FP8 ~34GB on G4/H100, "
            "BF16 ~62GB on G4 96GB (use 4-bit on A100)."
        ),
        tiered_vram_gb=(
            ("fp8", 34.0),
            ("bf16", 62.0),
            ("fp16", 62.0),
            ("awq-4bit", 22.0),
            ("q4", 22.0),
        ),
    ),
    _PresetSpec(
        id="ideogram-ai/Ideogram-4.6-dev",
        display_name="Ideogram 4.6 dev (Typography & Poster Burst)",
        category="document",
        params_b=9.28,
        default_quant="bf16",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes="2026-12 Ideogram 4.6 dev (~33GB full / ~20GB offload); A100 40GB (~2.9 CU/15m).",
        tiered_vram_gb=(
            ("bf16", 33.0),
            ("fp16", 33.0),
            ("fp8", 20.0),
            ("awq-4bit", 18.0),
            ("q4", 18.0),
        ),
    ),
    _PresetSpec(
        id="krea/Krea-2-Turbo",
        display_name="Krea 2 Turbo (12.8B Aesthetic Fast Burst)",
        category="document",
        params_b=12.82,
        default_quant="bf16",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="image-design-gen",
        notes="2026-06 Krea 2 Turbo (~33GB BF16); ultra-fast aesthetic gen on A100 (~2.9 CU/15m).",
        tiered_vram_gb=(
            ("bf16", 33.0),
            ("fp16", 33.0),
            ("fp8", 20.0),
            ("awq-4bit", 18.0),
            ("q4", 18.0),
        ),
    ),
    _PresetSpec(
        id="MiniMaxAI/MiniMax-Music3",
        display_name="MiniMax-Music3 (Full Song & Vocal Burst)",
        category="audio",
        params_b=16.0,
        default_quant="bf16",
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="music-gen-batch",
        notes="2026-08 MiniMax full song & vocal generator (~35GB total); A100 40GB / G4 96GB.",
        tiered_vram_gb=(
            ("bf16", 35.0),
            ("fp16", 35.0),
            ("fp8", 24.0),
        ),
    ),
    _PresetSpec(
        id="ACE-Music/Ace-Step1.5",
        display_name="ACE-Step 1.5 (MIT Fast Music Generation)",
        category="audio",
        params_b=3.5,
        default_quant="fp16",
        num_layers=24,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="music-gen-batch",
        notes="2026-01 ACE-Music MIT commercial-safe music generator (~9.3GB); T4/L4 friendly.",
        tiered_vram_gb=(
            ("fp16", 10.5),
            ("bf16", 10.5),
            ("fp8", 8.0),
        ),
    ),
    _PresetSpec(
        id="Wan-AI/Wan2.2-TI2V-5B",
        display_name="Wan2.2-TI2V-5B (Apache 2.0 Text/Image-to-Video)",
        category="document",
        params_b=5.0,
        default_quant="bf16",
        num_layers=30,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="video-gen-batch",
        notes="Wan2.2 5B Apache-2.0 TI2V (~18.6GB); L4 (~1.2 CU/15m) or A100 (~2.9 CU/15m).",
        tiered_vram_gb=(
            ("bf16", 20.0),
            ("fp16", 20.0),
            ("fp8", 15.0),
        ),
    ),
    _PresetSpec(
        id="Systran/faster-whisper-large-v3",
        display_name="faster-whisper-large-v3 (1.55B Audio/SRT)",
        category="audio",
        params_b=1.55,
        default_quant="fp16",
        num_layers=32,
        num_kv_heads=20,
        head_dim=64,
        recommended_template="whisper-transcription",
        notes="Industrial-grade CTranslate2 Whisper large-v3; ~3.5 GB FP16 on T4 for SRT/JSONL.",
    ),
    _PresetSpec(
        id="CohereLabs/cohere-transcribe-2.0",
        display_name="Cohere Transcribe 2.0 (2.15B Apache 2.0 ASR)",
        category="audio",
        params_b=2.15,
        default_quant="fp16",
        num_layers=28,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="whisper-transcription",
        notes="2026-12 Cohere 2.15B Apache-2.0 ASR with 10ms word timestamps & vLLM speed.",
    ),
    _PresetSpec(
        id="Qwen/Qwen3-ASR-1.7B",
        display_name="Qwen3-ASR-1.7B (2.35B Apache 2.0 Multilingual)",
        category="audio",
        params_b=2.35,
        default_quant="fp16",
        num_layers=28,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="whisper-transcription",
        notes="2026-01 Qwen 2.35B Apache-2.0 leaderboard-top multilingual & dialect ASR on T4.",
    ),
    _PresetSpec(
        id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        display_name="Qwen3-TTS 1.7B (Apache 2.0 Voice Cloning)",
        category="audio",
        params_b=1.92,
        default_quant="fp16",
        num_layers=28,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="tts-batch",
        notes="2026-01 Qwen 1.92B Apache-2.0 3-sec voice cloning & 10-language TTS on T4.",
    ),
    _PresetSpec(
        id="hexgrad/Kokoro-82M",
        display_name="Kokoro-82M (Apache 2.0 Ultra-Light TTS)",
        category="audio",
        params_b=0.082,
        default_quant="fp16",
        num_layers=12,
        num_kv_heads=4,
        head_dim=64,
        recommended_template="tts-batch",
        notes="82M Apache-2.0 ultra-fast natural TTS; runs in milliseconds on T4 or CPU.",
    ),
    # --- 8. Real-Time Interactive & Omni-Modal (6 models) ---
    _PresetSpec(
        id="jdopensource/JoyAI-VL-Interaction",
        display_name="JoyAI-VL-Interaction (8B Proactive Vision)",
        category="realtime_omni",
        params_b=8.0,
        default_quant="fp8",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="omni-realtime-eval",
        notes=(
            "2026-06 JD Open Source 8B Apache-2.0 streaming vision interaction "
            "(Speak/Silence/Delegate per second) on vLLM-Omni; L4 FP8 recommended, "
            "T4 INT4 tight (external ASR/TTS)."
        ),
    ),
    _PresetSpec(
        id="openbmb/MiniCPM-o-4_5",
        display_name="MiniCPM-o 4.5 (9B Full-Duplex Omni)",
        category="realtime_omni",
        params_b=9.5,
        default_quant="bf16",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="omni-realtime-eval",
        notes=(
            "2026-02 OpenBMB 9B Apache-2.0 native full-duplex audio/video omni model "
            "(SigLIP2 + Whisper-medium + CosyVoice2 + Qwen3-8B). Base BF16 repo requires ~25-28GB "
            "(A100); quantized GGUF (openbmb/MiniCPM-o-4_5-gguf via llama.cpp-omni) fits "
            "12GB/T4/L4. Requires external llama.cpp-omni or custom runtime (not batch vLLM)."
        ),
    ),
    _PresetSpec(
        id="OpenMOSS-Team/MOSS-VL-Realtime",
        display_name="MOSS-VL-Realtime (11B Multi-Session)",
        category="realtime_omni",
        params_b=11.3,
        default_quant="fp8",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="omni-realtime-eval",
        notes=(
            "2026-07 OpenMOSS 11.3B Apache-2.0 streaming VLM with autonomous silence, "
            "dynamic self-correction, and SGLang-Omni multi-session scheduling on single L4 24GB "
            "(use -SGLANG checkpoint for SGLang-Omni)."
        ),
    ),
    _PresetSpec(
        id="inclusionAI/Realtime-Venus",
        display_name="Realtime-Venus (9B Duplex + Async Harness)",
        category="realtime_omni",
        params_b=9.6,
        default_quant="bf16",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="omni-realtime-eval",
        notes=(
            "2026-09 Ant inclusionAI x Tsinghua 9B Apache-2.0 full-duplex omni model with "
            "long-video memory and async Harness task delegation; A100 40GB recommended."
        ),
    ),
    _PresetSpec(
        id="Gander-Omni/Gander",
        display_name="Gander (9B-Class Thinker/Talker Duplex)",
        category="realtime_omni",
        params_b=12.5,
        default_quant="bf16",
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        recommended_template="omni-realtime-eval",
        notes=(
            "2026-09 Gander streaming Thinker+Talker+ASR dual-model architecture built on "
            "MiniCPM-o 4.5 for full-duplex dialogue & async agent orchestration; "
            "official default uses 3 GPUs, single-card consolidation needs A100/G4."
        ),
    ),
    _PresetSpec(
        id="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        display_name="Qwen3-Omni-30B-A3B (MoE Video + Speech)",
        category="realtime_omni",
        params_b=35.0,
        default_quant="fp8",
        num_layers=48,
        num_kv_heads=4,
        head_dim=128,
        recommended_template="omni-realtime-eval",
        notes=(
            "2025-09 Alibaba Qwen 30B-A3B MoE (~35B incl. vision/audio towers) Apache-2.0 "
            "omni-modal model with native speech output; unquantized base repo runs FP8 on G4/H100 "
            "(vLLM >= 0.11) or BF16 on G4 96GB."
        ),
    ),
    # --- Legacy Offline Fallback (compatibility) ---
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
if "strata-engine/qwen4-35b-a3b-strata" in _PRESETS_BY_ID:
    _PRESETS_BY_ID["qwen/qwen4-35b-a3b"] = _PRESETS_BY_ID["strata-engine/qwen4-35b-a3b-strata"]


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


async def _bounded_get_json_with_status(
    client: httpx.AsyncClient,
    path: str,
    *,
    max_bytes: int = _MAX_HF_RESPONSE_BYTES,
    max_redirects: int = 3,
) -> tuple[int, Any | None]:
    """Fetch bounded JSON strictly from https://huggingface.co, following <=3 same-origin hops."""
    current = path
    for _ in range(max_redirects + 1):
        async with client.stream("GET", current) as resp:
            status = resp.status_code
            if status in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location")
                if not loc:
                    return (status, None)
                base_cur = f"{_HF_API_BASE}{current}" if current.startswith("/") else current
                resolved = urljoin(base_cur, loc)
                parsed = urlparse(resolved)
                if parsed.scheme != "https" or parsed.netloc.lower() != "huggingface.co":
                    logger.warning("Blocked cross-origin HF redirect to %s", parsed.netloc)
                    return (status, None)
                current = parsed.path + (f"?{parsed.query}" if parsed.query else "")
                if (
                    "?blobs=true" in path
                    and "blobs=" not in current
                    and current.startswith("/api/models/")
                ):
                    sep = "&" if "?" in current else "?"
                    current = f"{current}{sep}blobs=true"
                continue
            if status != 200:
                return (status, None)
            buf = bytearray()
            async for chunk in resp.aiter_bytes(chunk_size=16_384):
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    logger.warning("HF Hub response exceeded %d bytes for %s", max_bytes, current)
                    return (status, None)
            return (status, json.loads(buf.decode("utf-8")))
    return (310, None)


async def _bounded_get_json(
    client: httpx.AsyncClient, path: str, *, max_bytes: int = _MAX_HF_RESPONSE_BYTES
) -> Any | None:
    status, data = await _bounded_get_json_with_status(client, path, max_bytes=max_bytes)
    return data if status == 200 else None


async def fetch_hf_model_metadata(
    model_id: str,
    *,
    revision: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout_seconds: float = 6.0,
) -> dict[str, Any] | None:
    """Fetch bounded model metadata and config from allowlisted https://huggingface.co."""
    cleaned = model_id.strip()
    if not _SAFE_HF_REPO_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid Hugging Face model_id: {model_id!r}")
    rev_clean: str | None = None
    if revision is not None and revision.strip():
        rev_clean = revision.strip()
        if ".." in rev_clean or not re.match(r"^[a-zA-Z0-9._-]{1,128}$", rev_clean):
            raise ValueError(f"Invalid Hugging Face revision: {revision!r}")

    async def _fetch_all() -> dict[str, Any]:
        info: dict[str, Any] = {}
        async with httpx.AsyncClient(
            base_url=_HF_API_BASE,
            verify=True,
            timeout=timeout_seconds,
            follow_redirects=False,
            transport=transport,
        ) as client:

            async def _get_model_api() -> tuple[int, Any | None]:
                api_path = (
                    f"/api/models/{cleaned}/revision/{rev_clean}?blobs=true"
                    if rev_clean
                    else f"/api/models/{cleaned}?blobs=true"
                )
                try:
                    return await _bounded_get_json_with_status(client, api_path)
                except Exception:
                    logger.debug("HF Hub model API lookup failed for %s", cleaned)
                    return (0, None)

            async def _get_config_json() -> tuple[int, Any | None]:
                cfg_rev = rev_clean or "main"
                try:
                    return await _bounded_get_json_with_status(
                        client, f"/{cleaned}/raw/{cfg_rev}/config.json"
                    )
                except Exception:
                    logger.debug("HF Hub config.json lookup failed for %s", cleaned)
                    return (0, None)

            (api_status, data), (cfg_status, cfg) = await asyncio.gather(
                _get_model_api(), _get_config_json()
            )
            api_ok = api_status == 200 and isinstance(data, dict)
            config_ok = cfg_status == 200 and isinstance(cfg, dict)
            if api_status:
                info["api_status"] = api_status
            if cfg_status:
                info["config_status"] = cfg_status
            info["api_ok"] = api_ok
            info["config_ok"] = config_ok

            if api_ok and isinstance(data, dict):
                if isinstance(data.get("id"), str) and data["id"].strip():
                    info["canonical_id"] = data["id"].strip()
                info["gated"] = bool(data.get("gated"))
                if isinstance(data.get("pipeline_tag"), str):
                    info["pipeline_tag"] = data["pipeline_tag"]
                if isinstance(data.get("tags"), list):
                    info["tags"] = [str(t) for t in data["tags"][:64] if isinstance(t, str)]
                raw_gguf = data.get("gguf")
                if isinstance(raw_gguf, dict):
                    info["hf_gguf"] = raw_gguf
                    gguf_total = raw_gguf.get("total")
                    if (
                        isinstance(gguf_total, (int, float))
                        and not isinstance(gguf_total, bool)
                        and math.isfinite(gguf_total)
                        and 1e7 <= float(gguf_total) <= 2e12
                    ):
                        info["params_b"] = round(float(gguf_total) / 1e9, 3)
                    gguf_arch = raw_gguf.get("architecture")
                    if isinstance(gguf_arch, str) and gguf_arch.strip():
                        info["gguf_architecture"] = gguf_arch.strip().lower()
                    gguf_ctx = raw_gguf.get("context_length")
                    if isinstance(gguf_ctx, int) and 128 <= gguf_ctx <= 4_194_304:
                        info["max_position_embeddings"] = gguf_ctx
                    if isinstance(raw_gguf.get("chat_template"), str) and raw_gguf["chat_template"]:
                        info["has_chat_template"] = True

                siblings = data.get("siblings")
                raw_files: list[dict[str, Any]] = []
                siblings_truncated = False
                if isinstance(siblings, list):
                    siblings_truncated = len(siblings) > 2000
                    raw_files = [s for s in siblings[:2000] if isinstance(s, dict)]
                rfiles = [
                    str(s.get("rfilename"))
                    for s in raw_files
                    if isinstance(s.get("rfilename"), str)
                ]
                has_gguf = any(f.lower().endswith(".gguf") for f in rfiles)

                # Probe tree API when GGUF files lack size/LFS OID or repo listing is large
                need_tree = siblings_truncated or len(raw_files) >= 512 or (
                    has_gguf
                    and any(
                        str(s.get("rfilename", "")).lower().endswith(".gguf")
                        and (
                            (
                                not isinstance(s.get("size"), int)
                                and not (
                                    isinstance(s.get("lfs"), dict)
                                    and isinstance(s["lfs"].get("size"), int)
                                )
                            )
                            or not (
                                isinstance(s.get("lfs"), dict)
                                and isinstance(s["lfs"].get("oid"), str)
                            )
                        )
                        for s in raw_files
                    )
                )
                if need_tree:
                    tree_rev = str(data.get("sha") or rev_clean or "main")
                    canon_or_clean = str(info.get("canonical_id") or cleaned)
                    try:
                        t_status, t_data = await _bounded_get_json_with_status(
                            client,
                            f"/api/models/{canon_or_clean}/tree/{tree_rev}?recursive=true",
                        )
                        if t_status == 200 and isinstance(t_data, list):
                            if len(t_data) > 2000:
                                info["files_truncated"] = True
                            by_path: dict[str, dict[str, Any]] = {}
                            for item in t_data[:2000]:
                                if isinstance(item, dict) and isinstance(item.get("path"), str):
                                    by_path[item["path"]] = item
                            seen_paths: set[str] = set()
                            merged_files: list[dict[str, Any]] = []
                            for s in raw_files:
                                rf = str(s.get("rfilename") or "")
                                if rf:
                                    seen_paths.add(rf)
                                if rf in by_path:
                                    merged = dict(s)
                                    t_item = by_path[rf]
                                    if isinstance(t_item.get("size"), int):
                                        merged["size"] = t_item["size"]
                                    if isinstance(t_item.get("lfs"), dict):
                                        merged["lfs"] = t_item["lfs"]
                                    merged_files.append(merged)
                                else:
                                    merged_files.append(s)
                            # Merge newly discovered paths absent from truncated siblings
                            for tp, t_item in by_path.items():
                                if tp not in seen_paths:
                                    merged_files.append(
                                        {
                                            "rfilename": tp,
                                            "size": t_item.get("size"),
                                            "lfs": t_item.get("lfs"),
                                        }
                                    )
                            raw_files = merged_files
                    except Exception:
                        logger.debug("HF Hub tree lookup skipped for %s", cleaned)

                rfiles = [
                    str(s.get("rfilename"))
                    for s in raw_files
                    if isinstance(s.get("rfilename"), str)
                ]
                has_gguf = any(f.lower().endswith(".gguf") for f in rfiles)
                info["has_gguf"] = has_gguf
                info["has_model_index"] = any(f.lower() == "model_index.json" for f in rfiles)
                info["has_modules_json"] = any(f.lower() == "modules.json" for f in rfiles)
                info["has_safetensors"] = any(f.lower().endswith(".safetensors") for f in rfiles)
                info["has_bin_weights"] = any(
                    f.lower().endswith((".bin", ".pt", ".pth")) for f in rfiles
                )

                if has_gguf:
                    variants, aux = group_gguf_repository_files(raw_files)
                    info["gguf_variants"] = variants
                    info["auxiliary_files"] = aux
                st = data.get("safetensors") or {}
                if isinstance(st, dict):
                    total = st.get("total")
                    if (
                        isinstance(total, (int, float))
                        and not isinstance(total, bool)
                        and math.isfinite(total)
                        and 1e7 <= float(total) <= 2e12
                    ):
                        info["params_b"] = round(float(total) / 1e9, 3)
                    raw_params = st.get("parameters")
                    if isinstance(raw_params, dict):
                        st_params: dict[str, int] = {}
                        for dt_key, dt_cnt in raw_params.items():
                            if (
                                isinstance(dt_key, str)
                                and isinstance(dt_cnt, int)
                                and not isinstance(dt_cnt, bool)
                                and dt_cnt > 0
                            ):
                                st_params[dt_key.upper()] = dt_cnt
                        if st_params:
                            info["safetensors_parameters"] = st_params
                if isinstance(data.get("sha"), str) and len(data["sha"]) <= 64:
                    info["revision"] = data["sha"]

            if isinstance(cfg, dict):
                text_cfg = cfg.get("text_config")
                cfg_sources: list[dict[str, Any]] = [cfg]
                if isinstance(text_cfg, dict):
                    cfg_sources.append(text_cfg)

                bounds = {
                    "num_hidden_layers": (1, 512),
                    "num_attention_heads": (1, 512),
                    "num_key_value_heads": (1, 512),
                    "hidden_size": (64, 65_536),
                    "head_dim": (16, 4096),
                    "max_position_embeddings": (128, 2_097_152),
                }
                for key, (lo, hi) in bounds.items():
                    for src in cfg_sources:
                        val = src.get(key)
                        if (
                            isinstance(val, int)
                            and not isinstance(val, bool)
                            and lo <= val <= hi
                        ):
                            info[key] = val
                            break

                archs = cfg.get("architectures") or (
                    text_cfg.get("architectures") if isinstance(text_cfg, dict) else None
                )
                if isinstance(archs, list):
                    info["architectures"] = [str(a) for a in archs[:16] if isinstance(a, str)]
                model_type = cfg.get("model_type") or (
                    text_cfg.get("model_type") if isinstance(text_cfg, dict) else None
                )
                if isinstance(model_type, str):
                    info["model_type"] = model_type
                info["auto_map"] = bool(cfg.get("auto_map")) or (
                    isinstance(text_cfg, dict) and bool(text_cfg.get("auto_map"))
                )
                for src in cfg_sources:
                    dt = src.get("torch_dtype") or src.get("dtype")
                    if isinstance(dt, str) and dt.strip():
                        info["dtype"] = dt.strip().lower()
                        break
                for src in cfg_sources:
                    qcfg = src.get("quantization_config")
                    if isinstance(qcfg, dict):
                        qm = qcfg.get("quant_method")
                        qbits = qcfg.get("bits")
                        info["quantization_config"] = {
                            "quant_method": (
                                str(qm).strip().lower() if isinstance(qm, str) else None
                            ),
                            "bits": int(qbits)
                            if isinstance(qbits, int) and not isinstance(qbits, bool)
                            else None,
                        }
                        break
        return info

    try:
        result = await asyncio.wait_for(_fetch_all(), timeout=timeout_seconds)
    except TimeoutError:
        logger.debug("HF Hub metadata lookup timed out for %s", cleaned)
        return None
    return result or None


def _compute_safetensors_weight_gb(
    st_params: dict[str, int],
    *,
    detected_quant_method: str | None,
    target_fp16: bool,
) -> float | None:
    """Estimate in-VRAM weight footprint (GiB) directly from safetensors dtype tensor counts."""
    if not st_params:
        return None
    total_bytes = 0.0
    for dtype_name, count in st_params.items():
        bpe = _SAFETENSORS_DTYPE_BYTES.get(dtype_name)
        if bpe is None:
            bpe = 2.0
        # Unquantized F32 weights loaded with dtype=half/float16 shrink from 4B -> 2B in VRAM.
        if target_fp16 and detected_quant_method is None and dtype_name == "F32":
            bpe = 2.0
        total_bytes += float(count) * bpe
    return round(total_bytes / (1024**3), 2)


def _bucket_max_model_len(raw_tokens: int, *, native_max: int | None, cap: int) -> int:
    limit = min(raw_tokens, cap)
    if native_max is not None:
        limit = min(limit, native_max)
    for bucket in (131072, 65536, 32768, 16384, 8192, 4096, 2048, 1024):
        if limit >= bucket:
            return bucket
    return max(512, (limit // 512) * 512)


def _approx_gguf_bytes_per_param(quant_type: str) -> float:
    q = quant_type.upper()
    if q.startswith(("IQ1", "TQ1")):
        return 0.25
    if q.startswith(("IQ2", "TQ2", "Q2")):
        return 0.42
    if q.startswith(("IQ3", "Q3")):
        return 0.52
    if q.startswith(("IQ4", "Q4", "MXFP4")):
        return 0.65
    if q.startswith("Q5"):
        return 0.76
    if q.startswith("Q6"):
        return 0.85
    if q.startswith("Q8"):
        return 1.10
    if q in ("F16", "FP16", "BF16"):
        return 2.0
    if q in ("F32", "FP32"):
        return 4.0
    return 0.70


def _infer_default_layers(params_b: float | None) -> int:
    if params_b is None:
        return 32
    if params_b <= 1.2:
        return 24
    if params_b <= 3.5:
        return 28
    if params_b <= 9.0:
        return 32
    if params_b <= 16.0:
        return 40
    if params_b <= 35.0:
        return 60
    return 80


def compute_llamacpp_vram_breakdown(
    *,
    weights_total_gb: float,
    usable_vram_gb: float,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    value_head_dim: int | None = None,
    hidden_size: int,
    ctx_len: int,
    engine_cfg: LlamaCppEngineConfig,
    safety_margin_gb: float | None = None,
    weights_ram_gb: float = 0.0,
    kv_cache_layers: int | None = None,
) -> tuple[VramBreakdown, int]:
    """Compute realistic llama.cpp CUDA VRAM ledger and max safe context per slot."""
    total_layers = max(1, num_layers)
    offload_layers = (
        total_layers
        if engine_cfg.n_gpu_layers < 0 or engine_cfg.n_gpu_layers >= total_layers
        else max(0, engine_cfg.n_gpu_layers)
    )
    offload_ratio = round(offload_layers / total_layers, 3)
    ram_gb = round(max(0.0, min(weights_total_gb, weights_ram_gb)), 2)
    gpu_trunk_gb = max(0.0, weights_total_gb - ram_gb)
    weights_gpu_gb = round(gpu_trunk_gb * (offload_layers / total_layers), 2)

    kv_bpe = _KV_CACHE_BYTES_PER_ELEM.get(engine_cfg.kv_cache_type, 2.0)
    k_dim = max(32, head_dim)
    v_dim = max(32, value_head_dim if value_head_dim is not None else head_dim)
    is_hybrid_kv = kv_cache_layers is not None and 1 <= kv_cache_layers < total_layers
    eff_kv_total = kv_cache_layers if is_hybrid_kv and kv_cache_layers is not None else total_layers
    kv_offload_layers = (
        max(1, round(eff_kv_total * (offload_layers / total_layers))) if offload_layers > 0 else 0
    )
    kv_bytes_per_token = max(
        1, int((k_dim + v_dim) * kv_offload_layers * max(1, num_kv_heads) * kv_bpe)
    )
    total_kv_bytes = kv_bytes_per_token * max(512, ctx_len) * max(1, engine_cfg.parallel_slots)
    kv_cache_gb = round(total_kv_bytes / (1024**3), 2)

    cuda_runtime_gb = 0.55 if offload_layers > 0 else 0.15
    ssm_state_gb = 0.15 if (is_hybrid_kv and offload_layers > 0) else 0.0
    compute_buffer_gb = round(
        min(
            1.40,
            max(
                0.35,
                0.22
                + ssm_state_gb
                + (max(1024, hidden_size) / 4096.0) * 0.18
                + (engine_cfg.batch_size / 512.0) * 0.14
                + (min(ctx_len, 16384) / 8192.0) * 0.08,
            ),
        ),
        2,
    )
    margin = (
        safety_margin_gb
        if safety_margin_gb is not None
        else (0.50 if usable_vram_gb <= 16.0 else 0.75)
    )
    total_vram_gb = round(weights_gpu_gb + kv_cache_gb + cuda_runtime_gb + compute_buffer_gb, 2)
    headroom_gb = round(usable_vram_gb - total_vram_gb, 2)

    avail_kv_gb = (
        usable_vram_gb - margin - weights_gpu_gb - cuda_runtime_gb - compute_buffer_gb
    )
    if offload_layers == 0:
        max_fit_tokens = 8192
    elif avail_kv_gb <= 0:
        max_fit_tokens = 0
    else:
        denom = max(1, kv_bytes_per_token * max(1, engine_cfg.parallel_slots))
        max_fit_tokens = int((avail_kv_gb * (1024**3)) / denom)

    return (
        VramBreakdown(
            weights_total_gb=round(weights_total_gb, 2),
            weights_gpu_gb=weights_gpu_gb,
            weights_ram_gb=ram_gb,
            kv_cache_gb=kv_cache_gb,
            cuda_runtime_gb=cuda_runtime_gb,
            compute_buffer_gb=compute_buffer_gb,
            safety_margin_gb=round(margin, 2),
            total_vram_gb=total_vram_gb,
            usable_vram_gb=round(usable_vram_gb, 2),
            headroom_gb=headroom_gb,
            offload_ratio=offload_ratio,
        ),
        max_fit_tokens,
    )


def resolve_backend_routing(
    *,
    capability: str,
    requested_engine: str,
    model_name: str,
    accelerator: str,
    has_gguf: bool,
    has_safetensors: bool,
    has_bin_weights: bool,
    model_file: str | None,
    quant_method: str | None,
    vllm_estimated_weights_gb: float | None,
    usable_vram_gb: float,
) -> tuple[str, str]:
    """Deterministically select inference engine and return explainable routing rationale."""
    acc = accelerator.strip().upper()
    if capability in ("embedding", "rerank"):
        return (
            "sentence_transformers",
            f"Capability '{capability}' uses the SentenceTransformers FP16 worker backend.",
        )

    if requested_engine != "auto":
        if requested_engine == "llamacpp":
            return (
                "llamacpp",
                "User explicitly selected CUDA llama.cpp (llama-server) backend for GGUF serving.",
            )
        if requested_engine == "vllm":
            return (
                "vllm",
                "User explicitly selected vLLM backend for SafeTensors/AWQ/GPTQ serving.",
            )
        return (
            requested_engine,
            f"User explicitly selected tiered '{requested_engine}' inference engine.",
        )

    low = model_name.lower()
    has_st_or_bin = has_safetensors or has_bin_weights
    if has_gguf and model_file and model_file.lower().endswith(".gguf"):
        return (
            "llamacpp",
            f"Selected GGUF weight file '{model_file}'; automatically routed to CUDA llama.cpp.",
        )
    if has_gguf and not has_st_or_bin:
        return (
            "llamacpp",
            "Repository provides GGUF quantized weights; automatically routed to CUDA llama.cpp.",
        )
    if not has_st_or_bin and "gguf" in low:
        return (
            "llamacpp",
            "Detected GGUF repository identifier; routed to CUDA llama.cpp.",
        )

    if "strata" in low or ("qwen4-35b-a3b" in low and not has_gguf):
        return ("strata", "Detected tiered MoE Strata checkpoint; routed to Strata engine.")
    if "magnitude" in low and not has_gguf:
        return ("magnitude", "Detected Magnitude tiered checkpoint; routed to Magnitude engine.")
    if has_gguf and has_st_or_bin:
        t4_vllm_blocked = acc == "T4" and quant_method in _T4_INCOMPATIBLE_QUANT_METHODS
        vllm_tight_oom = (
            vllm_estimated_weights_gb is not None
            and (vllm_estimated_weights_gb + 1.8) > usable_vram_gb * 0.88
        )
        if t4_vllm_blocked or vllm_tight_oom:
            return (
                "llamacpp",
                f"Multi-format repo: SafeTensors exceeds/conflicts with {acc} limits; "
                "recommended CUDA llama.cpp for GGUF (you may still switch to vLLM manually).",
            )
        return (
            "vllm",
            f"Multi-format repo: SafeTensors/AWQ/GPTQ fits {acc}; recommended vLLM "
            "(you may manually switch to llama.cpp and select a GGUF file).",
        )
    if quant_method in ("awq", "gptq"):
        return (
            "vllm",
            f"Detected pre-quantized {quant_method.upper()} SafeTensors weights; "
            f"routed to vLLM on {acc}.",
        )
    if quant_method == "fp8":
        return (
            "vllm",
            f"Detected FP8 weights; routed to vLLM (requires SM 8.9+ GPU such as L4/H100; "
            f"target is {acc}).",
        )
    return (
        "vllm",
        f"Detected standard SafeTensors/PyTorch LLM weights; routed to vLLM on {acc}.",
    )


def _variant_weight_gb(variant: GgufVariantInfo, params_b: float | None) -> float:
    if variant.total_size_bytes > 0:
        return round(variant.total_size_bytes / (1024**3), 2)
    if params_b is not None:
        return round(params_b * _approx_gguf_bytes_per_param(variant.quant_type), 2)
    return 4.5


_QWEN4EXP_DEFAULT_PLE_PARAMS: int = 20_480_369_408


def _split_gguf_gpu_ram_weights_gb(
    variant: GgufVariantInfo,
    params_b: float | None,
    *,
    ple_table_params: int | None = None,
    gguf_arch: str | None = None,
) -> tuple[float, float]:
    """Return (gpu_trunk_gb, host_ram_table_gb) for a GGUF variant.

    Architectures with host-RAM-resident Per-Layer Embedding (PLE / Engram n-gram) tables
    such as ``qwen4exp`` keep those lookup tensors in system RAM (0 VRAM) in llama.cpp.
    Standard architectures return ``(total_gb, 0.0)`` unchanged.
    """
    total_gb = _variant_weight_gb(variant, params_b)
    arch_low = (gguf_arch or "").strip().lower()
    ple_params = (
        ple_table_params
        if (ple_table_params is not None and ple_table_params > 0)
        else (_QWEN4EXP_DEFAULT_PLE_PARAMS if arch_low == "qwen4exp" else None)
    )
    if ple_params is None:
        return total_gb, 0.0

    # Exact 2-shard trunk + PLE table layout (e.g. GSQ-RCO IQ2_S/IQ3_XXS or Q4_K_M PLE split)
    if (
        variant.shard_count == 2
        and variant.sizes_complete
        and len(variant.shard_files) == 2
        and variant.shard_sizes
    ):
        s1 = variant.shard_sizes.get(variant.shard_files[0], 0)
        s2 = variant.shard_sizes.get(variant.shard_files[1], 0)
        if s1 > 0 and s2 > 0:
            s1_gb = s1 / (1024**3)
            s2_gb = s2 / (1024**3)
            # Exclude arbitrary ~42-50 GiB HF file-size splits (e.g. Q8_0 41.9 + 13.3 GiB)
            if s1_gb < 40.0:
                ple_candidates = (
                    ple_params * (18.0 / 32.0) / (1024**3),  # IQ4_NL / Q4_0
                    ple_params * (22.0 / 32.0) / (1024**3),  # Q5_0
                    ple_params * (34.0 / 32.0) / (1024**3),  # Q8_0
                    ple_params * 2.0 / (1024**3),  # BF16 / F16
                )
                if any(abs(s2_gb - c) / max(1.0, c) <= 0.08 for c in ple_candidates):
                    return round(s1_gb, 2), round(s2_gb, 2)

    q = variant.quant_type.upper()
    if q in ("F16", "FP16", "BF16", "F32", "FP32"):
        bpp = 2.0
    elif q.startswith("Q8"):
        bpp = 34.0 / 32.0
    elif q.startswith(("Q5", "Q6")):
        bpp = 22.0 / 32.0
    else:
        bpp = 18.0 / 32.0
    est_ram_gb = ple_params * bpp / (1024**3)
    if total_gb <= est_ram_gb + 3.0:
        return total_gb, 0.0
    ram_gb = round(min(est_ram_gb, total_gb * 0.72), 2)
    gpu_gb = round(max(1.0, total_gb - ram_gb), 2)
    return gpu_gb, ram_gb


def _build_gpu_recommendations(
    *,
    variants: list[GgufVariantInfo],
    params_b: float | None,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    value_head_dim: int | None = None,
    hidden_size: int,
    native_max_pos: int | None,
    accelerator: str = "T4",
    ple_table_params: int | None = None,
    gguf_arch: str | None = None,
    kv_cache_layers: int | None = None,
) -> list[T4RecommendationProfile]:
    """Dynamically compute Speed / Balanced / Quality / Extreme GGUF profiles for a target GPU."""
    acc = accelerator.strip().upper()
    usable_vram = _USABLE_VRAM_GB.get(acc, 15.0 if acc == "T4" else 16.0)
    ctx_cap = 8192 if acc == "T4" else 32768
    complete = [v for v in variants if v.shards_complete and v.shard_count <= MAX_GGUF_SHARDS]
    if not complete:
        return []

    default_cfg = LlamaCppEngineConfig()
    evaluated: list[tuple[GgufVariantInfo, VramBreakdown, int, int, float, float]] = []
    for var in complete:
        w_tot = _variant_weight_gb(var, params_b)
        w_gpu, w_ram = _split_gguf_gpu_ram_weights_gb(
            var, params_b, ple_table_params=ple_table_params, gguf_arch=gguf_arch
        )
        bd_4k, max_tok = compute_llamacpp_vram_breakdown(
            weights_total_gb=w_tot,
            weights_ram_gb=w_ram,
            usable_vram_gb=usable_vram,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            hidden_size=hidden_size,
            ctx_len=4096,
            engine_cfg=default_cfg,
            kv_cache_layers=kv_cache_layers,
        )
        safe_ctx = (
            _bucket_max_model_len(max_tok, native_max=native_max_pos, cap=ctx_cap)
            if max_tok >= 2048
            else 0
        )
        evaluated.append((var, bd_4k, max_tok, safe_ctx, w_gpu, w_ram))

    fitting = [e for e in evaluated if e[3] >= 4096 and e[1].headroom_gb >= 0.5]
    recs: list[T4RecommendationProfile] = []
    used_files: set[str] = set()

    # 1) Speed tier: smallest viable full-GPU quant (by GPU weight, not RAM lookup table)
    if fitting:
        speed_cand = min(fitting, key=lambda x: (x[4], x[0].model_file))
        var, _bd, _mt, safe_ctx, _w_gpu, w_ram = speed_cand
        ctx = min(safe_ctx, 4096 if acc == "T4" else 8192)
        bd_final, _ = compute_llamacpp_vram_breakdown(
            weights_total_gb=_variant_weight_gb(var, params_b),
            weights_ram_gb=w_ram,
            usable_vram_gb=usable_vram,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            hidden_size=hidden_size,
            ctx_len=ctx,
            engine_cfg=default_cfg,
            kv_cache_layers=kv_cache_layers,
        )
        ram_note = f" (+{w_ram:.1f} GiB host RAM table)" if w_ram > 0 else ""
        recs.append(
            T4RecommendationProfile(
                tier="speed",
                label="Speed",
                model_file=var.model_file,
                quant_type=var.quant_type,
                max_model_len=ctx,
                engine_config=default_cfg.model_dump(),
                estimated_total_vram_gb=bd_final.total_vram_gb,
                headroom_gb=bd_final.headroom_gb,
                performance_note=(
                    f"Lowest VRAM (~{bd_final.total_vram_gb:.1f} GiB{ram_note}), "
                    f"fastest decode speed on {acc}."
                ),
            )
        )
        used_files.add(var.model_file)

    # 2) Balanced tier: prefer Q4_K_M / Q5_K_M / IQ4_XS with comfortable headroom
    balanced_preferred = {"Q4_K_M", "Q5_K_M", "Q4_K_S", "IQ4_XS", "Q4_K", "Q5_K_S", "Q4_0"}
    bal_pool = [e for e in fitting if e[0].quant_type.upper() in balanced_preferred] or fitting
    if bal_pool:
        bal_cand = sorted(
            bal_pool,
            key=lambda x: (
                0 if x[0].quant_type.upper() == "Q4_K_M" else (
                    1 if x[0].quant_type.upper() == "Q5_K_M" else 2
                ),
                -x[3],
                abs(quant_quality_rank(x[0].quant_type) - 72),
                x[0].shard_count,
            ),
        )[0]
        var, _bd, _mt, safe_ctx, _w_gpu, w_ram = bal_cand
        ctx = min(safe_ctx, 8192 if acc == "T4" else 16384)
        bd_final, _ = compute_llamacpp_vram_breakdown(
            weights_total_gb=_variant_weight_gb(var, params_b),
            weights_ram_gb=w_ram,
            usable_vram_gb=usable_vram,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            hidden_size=hidden_size,
            ctx_len=ctx,
            engine_cfg=default_cfg,
            kv_cache_layers=kv_cache_layers,
        )
        ram_note = f"; ~{w_ram:.1f} GiB table in host RAM" if w_ram > 0 else ""
        recs.append(
            T4RecommendationProfile(
                tier="balanced",
                label="Balanced",
                model_file=var.model_file,
                quant_type=var.quant_type,
                max_model_len=ctx,
                engine_config=default_cfg.model_dump(),
                estimated_total_vram_gb=bd_final.total_vram_gb,
                headroom_gb=bd_final.headroom_gb,
                performance_note=(
                    f"Best speed/quality balance on {acc} with {ctx} ctx and "
                    f"{bd_final.headroom_gb:.1f} GiB VRAM headroom{ram_note}."
                ),
            )
        )
        used_files.add(var.model_file)

    # 3) Quality tier: highest-quality quant fitting full GPU offload (>= 4096 ctx)
    if fitting:
        qual_cand = max(
            fitting,
            key=lambda x: (
                quant_quality_rank(x[0].quant_type),
                x[3],
                x[4],
            ),
        )
        var, _bd, _mt, safe_ctx, _w_gpu, w_ram = qual_cand
        ctx = min(safe_ctx, 8192 if acc == "T4" else 16384)
        bd_final, _ = compute_llamacpp_vram_breakdown(
            weights_total_gb=_variant_weight_gb(var, params_b),
            weights_ram_gb=w_ram,
            usable_vram_gb=usable_vram,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            hidden_size=hidden_size,
            ctx_len=ctx,
            engine_cfg=default_cfg,
            kv_cache_layers=kv_cache_layers,
        )
        recs.append(
            T4RecommendationProfile(
                tier="quality",
                label="Quality",
                model_file=var.model_file,
                quant_type=var.quant_type,
                max_model_len=ctx,
                engine_config=default_cfg.model_dump(),
                estimated_total_vram_gb=bd_final.total_vram_gb,
                headroom_gb=bd_final.headroom_gb,
                performance_note=(
                    f"Highest precision ({var.quant_type}) with full {acc} GPU offload "
                    f"and {ctx} ctx budget."
                ),
            )
        )
        used_files.add(var.model_file)

    # 4) Extreme tier: larger quant requiring reduced ctx/slots/KV quant or partial CPU offload
    overflow_cands = [e for e in evaluated if e[0].model_file not in used_files and e[3] < 4096]
    if overflow_cands:
        ext_entry = min(overflow_cands, key=lambda x: (x[4], x[0].model_file))
        ext_var, _eb, _em, _ec, ext_gpu_gb, ext_ram_gb = ext_entry
        w_tot = _variant_weight_gb(ext_var, params_b)
        ext_ctx = 2048
        ext_cfg = LlamaCppEngineConfig(
            n_gpu_layers=-1,
            parallel_slots=1,
            batch_size=256,
            ubatch_size=128,
            kv_cache_type="q8_0",
            flash_attn=True,
        )
        ext_bd, _ = compute_llamacpp_vram_breakdown(
            weights_total_gb=w_tot,
            weights_ram_gb=ext_ram_gb,
            usable_vram_gb=usable_vram,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            hidden_size=hidden_size,
            ctx_len=ext_ctx,
            engine_cfg=ext_cfg,
            kv_cache_layers=kv_cache_layers,
        )
        if ext_bd.headroom_gb < 0.5 and ext_gpu_gb > 0:
            target_w_gb = max(1.0, usable_vram - 2.2)
            ratio = min(0.95, max(0.25, target_w_gb / ext_gpu_gb))
            partial_layers = max(1, int(num_layers * ratio))
            ext_cfg = ext_cfg.model_copy(update={"n_gpu_layers": partial_layers})
            ext_bd, _ = compute_llamacpp_vram_breakdown(
                weights_total_gb=w_tot,
                weights_ram_gb=ext_ram_gb,
                usable_vram_gb=usable_vram,
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                value_head_dim=value_head_dim,
                hidden_size=hidden_size,
                ctx_len=ext_ctx,
                engine_cfg=ext_cfg,
                kv_cache_layers=kv_cache_layers,
            )
            perf_note = (
                f"Extreme trial: partial CPU offload ({partial_layers}/{num_layers} GPU layers), "
                "1 slot, Q8_0 KV, 2048 ctx; decode speed will drop significantly."
            )
        else:
            perf_note = (
                f"Extreme trial: reduced to 1 slot, Q8_0 KV cache, and 2048 ctx to fit {acc} VRAM."
            )
        if ext_bd.headroom_gb >= 0.2:
            recs.append(
                T4RecommendationProfile(
                    tier="extreme",
                    label="Extreme",
                    model_file=ext_var.model_file,
                    quant_type=ext_var.quant_type,
                    max_model_len=ext_ctx,
                    engine_config=ext_cfg.model_dump(),
                    estimated_total_vram_gb=ext_bd.total_vram_gb,
                    headroom_gb=ext_bd.headroom_gb,
                    performance_note=perf_note,
                    requires_risky_override=True,
                )
            )
    return recs


def _build_t4_recommendations(
    *,
    variants: list[GgufVariantInfo],
    params_b: float | None,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    value_head_dim: int | None = None,
    hidden_size: int,
    native_max_pos: int | None,
    ple_table_params: int | None = None,
    gguf_arch: str | None = None,
    kv_cache_layers: int | None = None,
) -> list[T4RecommendationProfile]:
    """Dynamically compute Speed / Balanced / Quality / Extreme T4 16GB GGUF recommendations."""
    return _build_gpu_recommendations(
        variants=variants,
        params_b=params_b,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        value_head_dim=value_head_dim,
        hidden_size=hidden_size,
        native_max_pos=native_max_pos,
        accelerator="T4",
        ple_table_params=ple_table_params,
        gguf_arch=gguf_arch,
        kv_cache_layers=kv_cache_layers,
    )


_DEFAULT_MATRIX_GPUS: tuple[str, ...] = ("G4", "H100", "A100", "L4", "T4")
_GPU_SPECIFIC_BLOCKER_CODES: frozenset[str] = frozenset({"OOM", "UNSUPPORTED_QUANTIZATION"})


def _evaluate_accelerator_matrix(
    *,
    req: EndpointPreflightRequest,
    primary_acc: str,
    resolved_engine: str,
    repo_blockers: list[EndpointPreflightFinding],
    repo_risks: list[EndpointPreflightFinding],
    quant_method: str | None,
    st_params: dict[str, int],
    params_b: float | None,
    estimated_weights_gb: float | None,
    hf_reachable: bool,
    preset: _PresetSpec | None,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    value_head_dim: int | None,
    hidden_size: int,
    native_max_pos: int | None,
    llama_cfg: LlamaCppEngineConfig | None,
    selected_gguf_weights_gb: float | None,
    selected_gguf_ram_gb: float = 0.0,
    kv_cache_layers: int | None = None,
    primary_usable_vram_gb: float | None = None,
) -> list[AcceleratorPreflightItem]:
    """Evaluate all candidate accelerators in memory after a single HF/GGUF fetch."""
    candidates: list[str] = []
    if req.candidate_accelerators:
        for item in req.candidate_accelerators:
            norm = item.strip().upper()
            if norm and norm not in candidates:
                candidates.append(norm)
        if primary_acc not in candidates:
            candidates.insert(0, primary_acc)
    else:
        for item in _DEFAULT_MATRIX_GPUS:
            candidates.append(item)
        if primary_acc not in candidates:
            candidates.insert(0, primary_acc)

    matrix: list[AcceleratorPreflightItem] = []
    for cand_acc in candidates:
        cand_vram = (
            primary_usable_vram_gb
            if cand_acc == primary_acc and primary_usable_vram_gb is not None
            else _USABLE_VRAM_GB.get(cand_acc, 15.0 if cand_acc == "T4" else 16.0)
        )
        try:
            cu_rate: float | None = get_cu_rate_per_hour(cand_acc)
            est_daily: float | None = round(cu_rate * 24.0, 1)
        except ValueError:
            cu_rate = None
            est_daily = None

        if repo_blockers:
            first_b = repo_blockers[0]
            matrix.append(
                AcceleratorPreflightItem(
                    accelerator=cand_acc,
                    usable_vram_gb=cand_vram,
                    status="incompatible",
                    primary_issue_code=first_b.code,
                    primary_issue_message=first_b.message,
                    cu_per_hour=cu_rate,
                    estimated_daily_cu=est_daily,
                )
            )
            continue

        # GPU-specific quantization & architecture checks (non-GGUF backends)
        if resolved_engine != "llamacpp":
            quant_err: str | None = None
            try:
                validate_accelerator_quantization(cand_acc, req.quantization)
                if quant_method == "fp8":
                    validate_accelerator_quantization(cand_acc, "fp8")
            except ValueError as exc:
                quant_err = str(exc)
            if (
                quant_err is None
                and cand_acc == "T4"
                and quant_method in _T4_INCOMPATIBLE_QUANT_METHODS
            ):
                quant_err = (
                    f"Repository '{req.model_name}' uses '{quant_method}' weights, "
                    "which are not supported on NVIDIA T4 (SM 7.5 Turing)."
                )
            if quant_err is not None:
                matrix.append(
                    AcceleratorPreflightItem(
                        accelerator=cand_acc,
                        usable_vram_gb=cand_vram,
                        status="incompatible",
                        primary_issue_code="UNSUPPORTED_QUANTIZATION",
                        primary_issue_message=quant_err,
                        cu_per_hour=cu_rate,
                        estimated_daily_cu=est_daily,
                    )
                )
                continue

        # Per-GPU VRAM & safe max_model_len calculation
        if resolved_engine == "llamacpp" and req.capability == "llm":
            if selected_gguf_weights_gb is None or llama_cfg is None:
                matrix.append(
                    AcceleratorPreflightItem(
                        accelerator=cand_acc,
                        usable_vram_gb=cand_vram,
                        status="risky" if repo_risks else "compatible",
                        primary_issue_code=repo_risks[0].code if repo_risks else None,
                        primary_issue_message=repo_risks[0].message if repo_risks else None,
                        cu_per_hour=cu_rate,
                        estimated_daily_cu=est_daily,
                    )
                )
                continue
            cand_ctx_cap = 8192 if cand_acc == "T4" else 32768
            min_ctx = min(req.max_model_len or 2048, 2048)
            min_bd, cand_max_tok = compute_llamacpp_vram_breakdown(
                weights_total_gb=selected_gguf_weights_gb,
                weights_ram_gb=selected_gguf_ram_gb,
                usable_vram_gb=cand_vram,
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                value_head_dim=value_head_dim,
                hidden_size=hidden_size,
                ctx_len=min_ctx,
                engine_cfg=llama_cfg,
                kv_cache_layers=kv_cache_layers,
            )
            if min_bd.headroom_gb < 0.0 or cand_max_tok < min_ctx:
                matrix.append(
                    AcceleratorPreflightItem(
                        accelerator=cand_acc,
                        usable_vram_gb=cand_vram,
                        status="incompatible",
                        primary_issue_code="OOM",
                        primary_issue_message=(
                            f"Estimated VRAM ({min_bd.total_vram_gb:.2f} GiB at ctx={min_ctx}) "
                            f"exceeds safe budget on {cand_acc} ({cand_vram:.1f} GiB usable)."
                        ),
                        estimated_total_vram_gb=min_bd.total_vram_gb,
                        headroom_gb=min_bd.headroom_gb,
                        recommended_max_model_len=None,
                        cu_per_hour=cu_rate,
                        estimated_daily_cu=est_daily,
                    )
                )
                continue
            safe_fit_ctx = min(cand_max_tok, native_max_pos or 131_072, 131_072)
            if req.max_model_len is not None:
                if req.max_model_len <= safe_fit_ctx:
                    clamped = False
                    cand_rec_ctx = req.max_model_len
                else:
                    clamped = True
                    cand_rec_ctx = max(
                        min_ctx,
                        _bucket_max_model_len(
                            safe_fit_ctx, native_max=native_max_pos, cap=131_072
                        ),
                    )
                eval_ctx = min(req.max_model_len, cand_rec_ctx)
            else:
                clamped = False
                cand_rec_ctx = _bucket_max_model_len(
                    safe_fit_ctx, native_max=native_max_pos, cap=cand_ctx_cap
                )
                eval_ctx = cand_rec_ctx
            eval_bd, _ = compute_llamacpp_vram_breakdown(
                weights_total_gb=selected_gguf_weights_gb,
                weights_ram_gb=selected_gguf_ram_gb,
                usable_vram_gb=cand_vram,
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                value_head_dim=value_head_dim,
                hidden_size=hidden_size,
                ctx_len=eval_ctx,
                engine_cfg=llama_cfg,
                kv_cache_layers=kv_cache_layers,
            )
            issue_code: str | None = None
            issue_msg: str | None = None
            cand_status: Literal["compatible", "risky", "incompatible"] = "compatible"
            if eval_bd.offload_ratio < 1.0:
                cand_status = "risky"
                issue_code = "PARTIAL_CPU_OFFLOAD"
                issue_msg = (
                    f"Partial GPU offload ({int(eval_bd.offload_ratio * 100)}% layers) "
                    f"on {cand_acc}."
                )
            elif cand_acc == "T4" and selected_gguf_ram_gb >= 10.0:
                cand_status = "risky"
                issue_code = "HOST_RAM_HIGH_MEM_REQUIRED"
                issue_msg = (
                    f"Host RAM table (~{selected_gguf_ram_gb:.1f} GiB) exceeds T4 Standard "
                    "12.7 GiB RAM; enable High-RAM (51 GiB) on T4."
                )
            elif eval_bd.headroom_gb < 0.8:
                cand_status = "risky"
                issue_code = "TIGHT_VRAM_MARGIN"
                issue_msg = f"Tight VRAM headroom on {cand_acc} ({eval_bd.headroom_gb:.2f} GiB)."
            elif repo_risks:
                cand_status = "risky"
                issue_code = repo_risks[0].code
                issue_msg = repo_risks[0].message
            elif clamped:
                issue_code = "CONTEXT_ADAPTIVE_CLAMP"
                issue_msg = (
                    f"Context auto-clamped from {req.max_model_len} to "
                    f"{cand_rec_ctx} on {cand_acc}."
                )
            matrix.append(
                AcceleratorPreflightItem(
                    accelerator=cand_acc,
                    usable_vram_gb=cand_vram,
                    status=cand_status,
                    primary_issue_code=issue_code,
                    primary_issue_message=issue_msg,
                    estimated_total_vram_gb=eval_bd.total_vram_gb,
                    headroom_gb=eval_bd.headroom_gb,
                    recommended_max_model_len=cand_rec_ctx,
                    cu_per_hour=cu_rate,
                    estimated_daily_cu=est_daily,
                )
            )
            continue

        # Non-GGUF backends: compute cand_weights_gb per GPU dtype
        cand_weights_gb = estimated_weights_gb
        if st_params:
            cand_weights_gb = _compute_safetensors_weight_gb(
                st_params,
                detected_quant_method=quant_method,
                target_fp16=(cand_acc == "T4" or req.quantization == "fp16"),
            )
        elif params_b is not None and cand_weights_gb is None:
            if quant_method in ("awq", "gptq") or (
                not hf_reachable and req.quantization in ("awq", "gptq")
            ):
                cand_weights_gb = round(params_b * 0.68, 2)
            elif quant_method == "fp8" or req.quantization == "fp8":
                cand_weights_gb = round(params_b * 1.05, 2)
            else:
                cand_weights_gb = round(params_b * 2.0, 2)

        if cand_weights_gb is None:
            matrix.append(
                AcceleratorPreflightItem(
                    accelerator=cand_acc,
                    usable_vram_gb=cand_vram,
                    status="risky" if repo_risks else "compatible",
                    primary_issue_code=repo_risks[0].code if repo_risks else None,
                    primary_issue_message=repo_risks[0].message if repo_risks else None,
                    cu_per_hour=cu_rate,
                    estimated_daily_cu=est_daily,
                )
            )
            continue

        if req.capability == "llm" and resolved_engine in ("strata", "magnitude"):
            tiered_map = dict(preset.tiered_vram_gb) if preset and preset.tiered_vram_gb else {}
            tiered_key = (
                "awq-4bit"
                if req.quantization in ("awq", "gptq")
                else ("fp8" if req.quantization == "fp8" else "fp16")
            )
            est_tot = (
                round(tiered_map[tiered_key], 2)
                if tiered_map and tiered_key in tiered_map
                else round(min(cand_weights_gb, cand_vram * 0.85), 2)
            )
            hd = round(cand_vram - est_tot, 2)
            matrix.append(
                AcceleratorPreflightItem(
                    accelerator=cand_acc,
                    usable_vram_gb=cand_vram,
                    status="incompatible" if est_tot > cand_vram else "compatible",
                    primary_issue_code="OOM" if est_tot > cand_vram else None,
                    primary_issue_message=(
                        f"Tiered engine '{resolved_engine}' requires ~{est_tot} GiB VRAM, "
                        f"exceeding {cand_acc} ({cand_vram:.1f} GiB)."
                        if est_tot > cand_vram
                        else None
                    ),
                    estimated_total_vram_gb=est_tot,
                    headroom_gb=hd,
                    cu_per_hour=cu_rate,
                    estimated_daily_cu=est_daily,
                )
            )
            continue

        if req.capability == "llm":
            gpu_util = 0.88
            effective_vram = cand_vram * gpu_util
            eager_overhead_gb = 1.5
            remaining_kv_gb = effective_vram - cand_weights_gb - eager_overhead_gb
            kv_bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * 2
            max_fit_tokens = (
                int((remaining_kv_gb * (1024**3)) / max(1, kv_bytes_per_token * 2))
                if remaining_kv_gb > 0
                else 0
            )
            min_ctx = min(req.max_model_len or 2048, 2048)
            if remaining_kv_gb <= 0.3 or max_fit_tokens < min_ctx:
                min_needed = round((cand_weights_gb + eager_overhead_gb + 0.8) / gpu_util, 1)
                matrix.append(
                    AcceleratorPreflightItem(
                        accelerator=cand_acc,
                        usable_vram_gb=cand_vram,
                        status="incompatible",
                        primary_issue_code="OOM",
                        primary_issue_message=(
                            f"Estimated weights ({cand_weights_gb:.1f} GiB) + vLLM overhead "
                            f"exceed {cand_acc} usable VRAM ({cand_vram:.1f} GiB)."
                        ),
                        estimated_total_vram_gb=min_needed,
                        headroom_gb=round(cand_vram - min_needed, 2),
                        recommended_max_model_len=None,
                        cu_per_hour=cu_rate,
                        estimated_daily_cu=est_daily,
                    )
                )
                continue
            cand_ctx_cap = 8192 if cand_acc == "T4" else 32768
            safe_fit_ctx = min(max_fit_tokens, native_max_pos or 131_072, 131_072)
            if req.max_model_len is not None:
                if req.max_model_len <= safe_fit_ctx:
                    clamped = False
                    cand_rec_ctx = req.max_model_len
                else:
                    clamped = True
                    cand_rec_ctx = max(
                        min_ctx,
                        _bucket_max_model_len(
                            safe_fit_ctx, native_max=native_max_pos, cap=131_072
                        ),
                    )
                eval_ctx = min(req.max_model_len, cand_rec_ctx)
            else:
                clamped = False
                cand_rec_ctx = _bucket_max_model_len(
                    safe_fit_ctx, native_max=native_max_pos, cap=cand_ctx_cap
                )
                eval_ctx = cand_rec_ctx
            kv_gb = round((kv_bytes_per_token * eval_ctx * 2) / (1024**3), 2)
            est_tot = round(cand_weights_gb + eager_overhead_gb + kv_gb, 2)
            hd = round(cand_vram - est_tot, 2)
            cand_status = "risky" if (hd < 0.8 or repo_risks) else "compatible"
            issue_code = None
            issue_msg = None
            if hd < 0.8:
                issue_code = "TIGHT_VRAM_MARGIN"
                issue_msg = f"Tight VRAM headroom on {cand_acc} ({hd:.2f} GiB)."
            elif repo_risks:
                issue_code = repo_risks[0].code
                issue_msg = repo_risks[0].message
            elif clamped:
                issue_code = "CONTEXT_ADAPTIVE_CLAMP"
                issue_msg = (
                    f"Context auto-clamped from {req.max_model_len} to "
                    f"{cand_rec_ctx} on {cand_acc}."
                )
            matrix.append(
                AcceleratorPreflightItem(
                    accelerator=cand_acc,
                    usable_vram_gb=cand_vram,
                    status=cand_status,
                    primary_issue_code=issue_code,
                    primary_issue_message=issue_msg,
                    estimated_total_vram_gb=est_tot,
                    headroom_gb=hd,
                    recommended_max_model_len=cand_rec_ctx,
                    cu_per_hour=cu_rate,
                    estimated_daily_cu=est_daily,
                )
            )
            continue

        # Embedding / Rerank
        est_tot = round(cand_weights_gb + 1.8, 2)
        hd = round(cand_vram - est_tot, 2)
        if est_tot > cand_vram:
            matrix.append(
                AcceleratorPreflightItem(
                    accelerator=cand_acc,
                    usable_vram_gb=cand_vram,
                    status="incompatible",
                    primary_issue_code="OOM",
                    primary_issue_message=(
                        f"Estimated footprint ({est_tot:.1f} GiB) exceeds {cand_acc} "
                        f"usable VRAM ({cand_vram:.1f} GiB)."
                    ),
                    estimated_total_vram_gb=est_tot,
                    headroom_gb=hd,
                    cu_per_hour=cu_rate,
                    estimated_daily_cu=est_daily,
                )
            )
        else:
            matrix.append(
                AcceleratorPreflightItem(
                    accelerator=cand_acc,
                    usable_vram_gb=cand_vram,
                    status="risky" if hd < 0.8 else "compatible",
                    primary_issue_code="TIGHT_VRAM_MARGIN" if hd < 0.8 else None,
                    primary_issue_message=(
                        f"Tight VRAM headroom on {cand_acc} ({hd:.2f} GiB)." if hd < 0.8 else None
                    ),
                    estimated_total_vram_gb=est_tot,
                    headroom_gb=hd,
                    cu_per_hour=cu_rate,
                    estimated_daily_cu=est_daily,
                )
            )
    return matrix


def _build_image_accelerator_matrix(
    req: EndpointPreflightRequest,
    *,
    primary_acc: str,
    img_preset: Any | None = None,
    studio_agnostic: bool = False,
    repo_blockers: list[EndpointPreflightFinding] | None = None,
    repo_risks: list[EndpointPreflightFinding] | None = None,
) -> list[AcceleratorPreflightItem]:
    """Evaluate candidate accelerators in memory for `capability="image"` preflight."""
    raw_cands = list(req.candidate_accelerators or [primary_acc])
    if primary_acc not in [c.strip().upper() for c in raw_cands]:
        raw_cands.insert(0, primary_acc)
    candidates: list[str] = []
    for raw in raw_cands:
        norm = raw.strip().upper()
        if norm and norm not in candidates:
            candidates.append(norm)

    matrix: list[AcceleratorPreflightItem] = []
    r_blockers = repo_blockers or []
    r_risks = repo_risks or []
    for cand_acc in candidates:
        cand_vram = _USABLE_VRAM_GB.get(cand_acc, 15.0)
        cu_rate = ESTIMATED_CU_PER_HOUR.get(cand_acc)
        est_daily = round(cu_rate * 24.0, 1) if cu_rate is not None else None
        if r_blockers:
            matrix.append(
                AcceleratorPreflightItem(
                    accelerator=cand_acc,
                    usable_vram_gb=cand_vram,
                    status="incompatible",
                    primary_issue_code=r_blockers[0].code,
                    primary_issue_message=r_blockers[0].message,
                    cu_per_hour=cu_rate,
                    estimated_daily_cu=est_daily,
                )
            )
            continue
        if cand_acc == "CPU":
            matrix.append(
                AcceleratorPreflightItem(
                    accelerator=cand_acc,
                    usable_vram_gb=cand_vram,
                    status="incompatible",
                    primary_issue_code="UNSUPPORTED_ACCELERATOR",
                    primary_issue_message="Image Studio endpoints require a CUDA GPU, not CPU.",
                    cu_per_hour=cu_rate,
                    estimated_daily_cu=est_daily,
                )
            )
            continue
        if studio_agnostic:
            matrix.append(
                AcceleratorPreflightItem(
                    accelerator=cand_acc,
                    usable_vram_gb=cand_vram,
                    status="compatible",
                    estimated_total_vram_gb=2.0,
                    headroom_gb=round(cand_vram - 2.0, 2),
                    cu_per_hour=cu_rate,
                    estimated_daily_cu=est_daily,
                )
            )
            continue
        if img_preset is not None:
            resolved_assets = resolve_preset_assets(img_preset, cand_acc)
            w_gb = round(sum(a.size_gib for a in resolved_assets), 2)
            fit, fit_note = evaluate_preset_accelerator_fit(img_preset, cand_acc)
            overhead_gb = 1.4 + (1.8 if cand_acc == "T4" else 2.4) + 0.8
            if fit == "incompatible":
                tot = round(w_gb + overhead_gb, 2)
                matrix.append(
                    AcceleratorPreflightItem(
                        accelerator=cand_acc,
                        usable_vram_gb=cand_vram,
                        status="incompatible",
                        primary_issue_code="OOM",
                        primary_issue_message=(
                            f"'{img_preset.display_name}' ({w_gb:.1f} GiB) is not "
                            f"compatible with {cand_acc} ({cand_vram:.1f} GiB). {fit_note}"
                        ),
                        estimated_total_vram_gb=tot,
                        headroom_gb=round(cand_vram - tot, 2),
                        cu_per_hour=cu_rate,
                        estimated_daily_cu=est_daily,
                    )
                )
            elif cand_acc == "T4" and img_preset.t4_risky:
                tot = round(w_gb * 0.65 + overhead_gb, 2)
                matrix.append(
                    AcceleratorPreflightItem(
                        accelerator=cand_acc,
                        usable_vram_gb=cand_vram,
                        status="risky",
                        primary_issue_code="IMAGE_T4_LOWVRAM_RISK",
                        primary_issue_message=(
                            f"'{img_preset.display_name}' ({w_gb:.1f} GiB) requires "
                            "ComfyUI --lowvram CPU offloading on T4."
                        ),
                        estimated_total_vram_gb=tot,
                        headroom_gb=round(cand_vram - tot, 2),
                        cu_per_hour=cu_rate,
                        estimated_daily_cu=est_daily,
                    )
                )
            else:
                if w_gb + overhead_gb <= cand_vram:
                    tot = round(w_gb + overhead_gb, 2)
                else:
                    stage_peak = max((a.size_gib for a in resolved_assets), default=w_gb)
                    eff_stage = min(stage_peak, max(1.0, cand_vram - overhead_gb - 0.5))
                    tot = round(eff_stage + overhead_gb, 2)
                matrix.append(
                    AcceleratorPreflightItem(
                        accelerator=cand_acc,
                        usable_vram_gb=cand_vram,
                        status="compatible",
                        estimated_total_vram_gb=tot,
                        headroom_gb=round(cand_vram - tot, 2),
                        cu_per_hour=cu_rate,
                        estimated_daily_cu=est_daily,
                    )
                )
            continue
        matrix.append(
            AcceleratorPreflightItem(
                accelerator=cand_acc,
                usable_vram_gb=cand_vram,
                status="risky" if r_risks else "compatible",
                primary_issue_code=r_risks[0].code if r_risks else None,
                primary_issue_message=r_risks[0].message if r_risks else None,
                cu_per_hour=cu_rate,
                estimated_daily_cu=est_daily,
            )
        )
    return matrix


async def _preflight_image_endpoint(
    req: EndpointPreflightRequest,
    *,
    acc: str,
    usable_vram_gb: float,
    transport: httpx.AsyncBaseTransport | None = None,
) -> EndpointPreflightResponse:
    """Preflight compatibility & VRAM estimation for `capability="image"` endpoints."""
    blockers: list[EndpointPreflightFinding] = []
    risks: list[EndpointPreflightFinding] = []
    warnings: list[EndpointPreflightFinding] = []
    oom_suggestions: list[str] = []

    if req.engine not in ("auto", "comfyui"):
        blockers.append(
            EndpointPreflightFinding(
                code="CAPABILITY_MODEL_MISMATCH",
                message=(
                    f"Image endpoints require engine 'comfyui' or 'auto' (got '{req.engine}')."
                ),
                suggestion="Set engine to 'auto' or 'comfyui'.",
            )
        )
    if acc == "CPU":
        blockers.append(
            EndpointPreflightFinding(
                code="UNSUPPORTED_ACCELERATOR",
                message="Image Studio endpoints require a CUDA GPU (T4, L4, or A100), not CPU.",
                suggestion="Select L4, A100, or T4 with fallback.",
            )
        )

    if req.model_name.strip().lower() == "studio/comfyui":
        status_s: Literal["compatible", "warning", "incompatible"] = (
            "incompatible" if blockers else "compatible"
        )
        return EndpointPreflightResponse(
            status=status_s,
            verification_status="incompatible" if blockers else "theoretical",
            model_name=req.model_name,
            canonical_model_name="studio/comfyui",
            capability="image",
            accelerator=acc,
            requested_engine=req.engine,
            resolved_engine="comfyui",
            routing_reason=(
                "Model-agnostic ComfyUI Media Studio runtime (weights hot-loaded per task)."
            ),
            requested_quantization=req.quantization,
            detected_quantization="auto",
            recommended_quantization="auto",
            detected_formats=["safetensors", "comfyui:dynamic"],
            estimated_weights_gb=0.0,
            estimated_total_vram_gb=2.0,
            usable_vram_gb=usable_vram_gb,
            hf_reachable=True,
            can_trial_deploy=False,
            accelerator_matrix=_build_image_accelerator_matrix(
                req,
                primary_acc=acc,
                studio_agnostic=True,
                repo_blockers=[b for b in blockers if b.code != "UNSUPPORTED_ACCELERATOR"],
            ),
            blockers=blockers,
            risks=risks,
            warnings=warnings,
            oom_suggestions=oom_suggestions,
        )

    img_preset = get_image_preset(req.model_name)
    if img_preset is not None:
        resolved_assets = resolve_preset_assets(img_preset, acc)
        weights_total_gb = round(sum(a.size_gib for a in resolved_assets), 2)
        fit, fit_note = evaluate_preset_accelerator_fit(img_preset, acc)
        cuda_runtime_gb = 1.4
        compute_buffer_gb = 1.8 if acc == "T4" else 2.4
        safety_margin_gb = 0.8
        overhead_gb = cuda_runtime_gb + compute_buffer_gb + safety_margin_gb

        if fit == "incompatible":
            offload_ratio = 1.0
            weights_gpu_gb = weights_total_gb
            total_vram_gb = round(weights_gpu_gb + overhead_gb, 2)
            headroom_gb = round(usable_vram_gb - total_vram_gb, 2)
            blockers.append(
                EndpointPreflightFinding(
                    code="OOM",
                    message=(
                        f"'{img_preset.display_name}' ({weights_total_gb:.1f} GiB) is not "
                        f"compatible with {acc} ({usable_vram_gb:.1f} GiB). {fit_note}"
                    ),
                    suggestion=(
                        "Use G4 (96 GiB NVFP4), H100 (80 GiB), A100 (High-RAM), or L4 (High-RAM)."
                    ),
                )
            )
        elif acc == "T4" and img_preset.t4_risky:
            offload_ratio = 0.65
            weights_gpu_gb = round(weights_total_gb * offload_ratio, 2)
            total_vram_gb = round(weights_gpu_gb + overhead_gb, 2)
            headroom_gb = round(usable_vram_gb - total_vram_gb, 2)
            risks.append(
                EndpointPreflightFinding(
                    code="IMAGE_T4_LOWVRAM_RISK",
                    message=(
                        f"'{img_preset.display_name}' ({weights_total_gb:.1f} GiB) "
                        "requires ComfyUI --lowvram CPU offloading on T4 (15.0 GiB) and may be "
                        "slow or tight on VRAM."
                    ),
                    suggestion="Prefer L4/A100 in accelerator_fallback or pass allow_risky_deploy.",
                )
            )
            oom_suggestions.append("Configure fallback ladder L4 -> A100 (high_mem) -> T4.")
        elif weights_total_gb + overhead_gb <= usable_vram_gb:
            # Fits co-resident in VRAM without offloading (e.g. G4 96GB NVFP4, H100 80GB, L4 Anima)
            offload_ratio = 1.0
            weights_gpu_gb = weights_total_gb
            total_vram_gb = round(weights_gpu_gb + overhead_gb, 2)
            headroom_gb = round(usable_vram_gb - total_vram_gb, 2)
        else:
            # ComfyUI executes stages sequentially (TE -> DiT -> VAE) and streams layers via
            # Dynamic VRAM + High-RAM offload, so peak VRAM is bounded by active stage rather than
            # the static sum of all assets.
            stage_peak_gb = max((a.size_gib for a in resolved_assets), default=weights_total_gb)
            effective_stage_gb = min(stage_peak_gb, max(1.0, usable_vram_gb - overhead_gb - 0.5))
            offload_ratio = round(effective_stage_gb / max(weights_total_gb, 0.1), 2)
            weights_gpu_gb = round(effective_stage_gb, 2)
            total_vram_gb = round(weights_gpu_gb + overhead_gb, 2)
            headroom_gb = round(usable_vram_gb - total_vram_gb, 2)
            warnings.append(
                EndpointPreflightFinding(
                    code="COMFYUI_DYNAMIC_VRAM_OFFLOAD",
                    message=(
                        f"'{img_preset.display_name}' ({weights_total_gb:.1f} GiB total) runs on "
                        f"{acc} ({usable_vram_gb:.1f} GiB) via ComfyUI Dynamic VRAM + High-RAM "
                        f"sequential offload. {fit_note}"
                    ),
                    suggestion="Enable --high-mem (High-RAM) on this tier for smooth offloading.",
                )
            )

        status: Literal["compatible", "warning", "incompatible"] = (
            "incompatible" if blockers else ("warning" if risks or warnings else "compatible")
        )
        v_status: VerificationStatus = (
            "incompatible" if blockers else ("risky" if risks else "theoretical")
        )
        last_fname = resolved_assets[-1].filename if resolved_assets else ""
        detected_q = (
            "nvfp4"
            if "nvfp4" in last_fname
            else ("int8" if "int8" in last_fname else ("fp8" if "fp8" in last_fname else "fp16"))
        )
        return EndpointPreflightResponse(
            status=status,
            verification_status=v_status,
            model_name=req.model_name,
            canonical_model_name=img_preset.primary_repo_id,
            capability="image",
            accelerator=acc,
            requested_engine=req.engine,
            resolved_engine="comfyui",
            routing_reason=(
                f"Curated image preset '{img_preset.display_name}' routes to headless ComfyUI "
                f"({', '.join(img_preset.supported_modes)})."
            ),
            requested_quantization=req.quantization,
            detected_quantization=detected_q,
            recommended_quantization="auto",
            detected_formats=["safetensors", f"comfyui:{img_preset.family}"],
            estimated_weights_gb=weights_total_gb,
            estimated_total_vram_gb=total_vram_gb,
            usable_vram_gb=usable_vram_gb,
            vram_breakdown=VramBreakdown(
                weights_total_gb=weights_total_gb,
                weights_gpu_gb=weights_gpu_gb,
                kv_cache_gb=0.0,
                cuda_runtime_gb=cuda_runtime_gb,
                compute_buffer_gb=compute_buffer_gb,
                safety_margin_gb=safety_margin_gb,
                total_vram_gb=total_vram_gb,
                usable_vram_gb=usable_vram_gb,
                headroom_gb=headroom_gb,
                offload_ratio=offload_ratio,
            ),
            hf_reachable=True,
            can_trial_deploy=not blockers and bool(risks),
            accelerator_matrix=_build_image_accelerator_matrix(
                req,
                primary_acc=acc,
                img_preset=img_preset,
                repo_blockers=[
                    b for b in blockers if b.code not in {"UNSUPPORTED_ACCELERATOR", "OOM"}
                ],
            ),
            blockers=blockers,
            risks=risks,
            warnings=warnings,
            oom_suggestions=oom_suggestions,
        )

    # Custom non-curated Hugging Face repo submitted with capability="image"
    hf_meta: dict[str, Any] | None = None
    hf_reachable = True
    canonical_name: str | None = None
    gated = False
    if req.fetch_hf:
        hf_meta = await fetch_hf_model_metadata(
            req.model_name, revision=req.model_revision, transport=transport
        )
        if hf_meta is None:
            hf_reachable = False
            warnings.append(
                EndpointPreflightFinding(
                    code="HF_UNREACHABLE",
                    message="Could not reach Hugging Face Hub; falling back to local checks.",
                )
            )
        else:
            api_status = int(hf_meta.get("api_status") or 0)
            canonical_name = str(hf_meta.get("canonical_id") or "") or None
            gated = bool(hf_meta.get("gated"))
            if api_status == 404:
                blockers.append(
                    EndpointPreflightFinding(
                        code="MODEL_NOT_FOUND",
                        message=f"Hugging Face repository '{req.model_name}' was not found (404).",
                    )
                )
            elif gated:
                blockers.append(
                    EndpointPreflightFinding(
                        code="GATED_REPO",
                        message=(
                            f"Repository '{req.model_name}' requires gated Hugging Face access."
                        ),
                    )
                )
            pipeline_tag = str(hf_meta.get("pipeline_tag") or "").lower()
            cfg_raw = hf_meta.get("config")
            cfg: dict[str, Any] = cfg_raw if isinstance(cfg_raw, dict) else {}
            archs = [str(a) for a in (cfg.get("architectures") or []) if isinstance(a, str)]
            has_model_index = bool(hf_meta.get("has_model_index"))
            is_non_image_pipeline = pipeline_tag in {
                "text-generation",
                "text2text-generation",
                "feature-extraction",
                "sentence-similarity",
                "automatic-speech-recognition",
                "text-classification",
            }
            is_llm_arch = any(
                "CausalLM" in a or "SequenceClassification" in a or "ForMaskedLM" in a
                for a in archs
            )
            if (is_non_image_pipeline or is_llm_arch) and not has_model_index:
                blockers.append(
                    EndpointPreflightFinding(
                        code="CAPABILITY_MODEL_MISMATCH",
                        message=(
                            f"Repository '{req.model_name}' is not an image generation model "
                            f"(pipeline={pipeline_tag or 'unknown'}, archs={archs})."
                        ),
                        suggestion=(
                            "Select one of the curated image presets (wai-anima, anima-turbo, "
                            "wai-illustrious, qwen-image-2.1) or use capability='llm'."
                        ),
                    )
                )

    if not blockers:
        risks.append(
            EndpointPreflightFinding(
                code="UNCURATED_IMAGE_REPO",
                message=(
                    f"'{req.model_name}' is not in the 4 curated Image Studio presets; "
                    "runtime generation will require selecting a curated preset."
                ),
                suggestion="Use wai-anima, anima-turbo, wai-illustrious, or qwen-image-2.1.",
            )
        )
    status = "incompatible" if blockers else ("warning" if risks or warnings else "compatible")
    v_status = "incompatible" if blockers else ("risky" if risks else "theoretical")
    return EndpointPreflightResponse(
        status=status,
        verification_status=v_status,
        model_name=req.model_name,
        canonical_model_name=canonical_name,
        capability="image",
        accelerator=acc,
        requested_engine=req.engine,
        resolved_engine="comfyui",
        routing_reason="Image endpoints route to headless ComfyUI serving.",
        accelerator_matrix=_build_image_accelerator_matrix(
            req,
            primary_acc=acc,
            repo_blockers=[b for b in blockers if b.code != "UNSUPPORTED_ACCELERATOR"],
            repo_risks=risks,
        ),
        requested_quantization=req.quantization,
        recommended_quantization="auto",
        detected_formats=["safetensors"],
        usable_vram_gb=usable_vram_gb,
        gated=gated,
        hf_reachable=hf_reachable,
        can_trial_deploy=not blockers and bool(risks),
        blockers=blockers,
        risks=risks,
        warnings=warnings,
    )


async def preflight_endpoint_model(
    req: EndpointPreflightRequest,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> EndpointPreflightResponse:
    """Run live Hugging Face + hardware compatibility pre-flight for a model endpoint."""
    acc = req.accelerator.strip().upper()
    usable_vram_gb = (
        float(req.usable_vram_gb)
        if req.usable_vram_gb is not None
        else _USABLE_VRAM_GB.get(acc, 15.0 if acc == "T4" else 16.0)
    )
    if req.capability == "audio":
        supported = (
            req.model_name == "facebook/stem-fission"
            and req.engine == "auto"
            and req.quantization == "auto"
            and not (req.model_file or req.model_revision)
            and acc in {"L4", "G4", "A100", "H100"}
            and usable_vram_gb >= 12
        )
        return EndpointPreflightResponse(
            status="compatible" if supported else "incompatible",
            capability=req.capability, model_name=req.model_name, accelerator=acc,
            requested_engine=req.engine, resolved_engine="audio",
            requested_quantization=req.quantization, recommended_quantization="auto",
            usable_vram_gb=usable_vram_gb, estimated_total_vram_gb=12,
            blockers=[] if supported else [EndpointPreflightFinding(
                code="AUDIO_UNSUPPORTED",
                message="Use facebook/stem-fission + CleanInvert, auto settings, "
                "and a BF16 CUDA GPU with 12 GiB available.",
            )],
        )
    if req.capability == "image":
        return await _preflight_image_endpoint(
            req, acc=acc, usable_vram_gb=usable_vram_gb, transport=transport
        )
    blockers: list[EndpointPreflightFinding] = []
    risks: list[EndpointPreflightFinding] = []
    warnings: list[EndpointPreflightFinding] = []
    oom_suggestions: list[str] = []

    hf_meta: dict[str, Any] | None = None
    hf_reachable = True
    api_ok = False
    config_ok = False
    if req.fetch_hf:
        hf_meta = await fetch_hf_model_metadata(
            req.model_name, revision=req.model_revision, transport=transport
        )
        if hf_meta is not None:
            api_ok = bool(hf_meta.get("api_ok"))
            config_ok = bool(hf_meta.get("config_ok"))
            api_status_pre = int(hf_meta.get("api_status") or 0)
            cfg_status_pre = int(hf_meta.get("config_status") or 0)
            if (
                not api_ok
                and not config_ok
                and api_status_pre not in (401, 403, 404)
                and cfg_status_pre not in (401, 403, 404)
            ):
                hf_meta = None
        if hf_meta is None:
            hf_reachable = False
            warnings.append(
                EndpointPreflightFinding(
                    code="HF_UNREACHABLE",
                    message=(
                        "Could not reach Hugging Face Hub to inspect model config; "
                        "falling back to local offline checks."
                    ),
                    suggestion="Verify the repository ID manually before warming a paid GPU.",
                )
            )
        elif (
            api_ok
            and not config_ok
            and not bool(hf_meta.get("has_gguf"))
            and int(hf_meta.get("config_status") or 0) not in (404,)
        ):
            warnings.append(
                EndpointPreflightFinding(
                    code="HF_CONFIG_UNAVAILABLE",
                    message=(
                        "Hugging Face config.json could not be fetched (transient Hub error); "
                        "quantization and context checks are incomplete."
                    ),
                    suggestion="Retry pre-flight before warming a paid GPU.",
                )
            )

    preset = _PRESETS_BY_ID.get(req.model_name.strip().lower())
    canonical_name: str | None = None
    detected_revision: str | None = None
    gated = False
    requires_trust_remote_code = False
    detected_quant: str | None = None
    quant_method: str | None = None
    params_b: float | None = None
    st_params: dict[str, int] = {}
    num_layers = preset.num_layers if preset else 32
    num_kv_heads = preset.num_kv_heads if preset else 8
    head_dim = preset.head_dim if preset else 128
    hidden_size = 4096
    native_max_pos: int | None = None
    gguf_arch: str | None = None
    has_chat_template: bool | None = None

    has_gguf = False
    has_safetensors = False
    has_bin_weights = False
    has_model_index = False
    has_modules_json = False
    pipeline_tag = ""
    archs: list[str] = []
    model_type = ""
    gguf_variants: list[GgufVariantInfo] = []
    auxiliary_files: list[AuxiliaryFileInfo] = []
    detected_formats: list[str] = []

    if hf_meta is not None:
        api_status = int(hf_meta.get("api_status") or 0)
        if api_status == 404:
            blockers.append(
                EndpointPreflightFinding(
                    code="MODEL_NOT_FOUND",
                    message=f"Hugging Face repository '{req.model_name}' was not found (HTTP 404).",
                    suggestion="Check the exact 'org/model' slug on huggingface.co.",
                )
            )
        elif api_status in (401, 403) or bool(hf_meta.get("gated")):
            gated = True
            if api_status == 401 and not bool(hf_meta.get("gated")):
                gated_msg = (
                    f"Repository '{req.model_name}' returned HTTP 401 from Hugging Face "
                    "(gated/private requiring HF_TOKEN, or repository ID does not exist on "
                    "huggingface.co)."
                )
                gated_hint = (
                    "Verify the exact public 'org/model' slug on huggingface.co "
                    "(Ollama names may differ), or use an ungated public repository."
                )
            else:
                gated_msg = (
                    f"Repository '{req.model_name}' requires Hugging Face authentication "
                    "(gated or private), which is not supported without HF_TOKEN."
                )
                gated_hint = "Use an ungated public repository (e.g. Qwen2.5, Hy-MT3, BGE-M3)."
            blockers.append(
                EndpointPreflightFinding(
                    code="MODEL_GATED",
                    message=gated_msg,
                    suggestion=gated_hint,
                )
            )

        if isinstance(hf_meta.get("canonical_id"), str):
            canonical_name = str(hf_meta["canonical_id"])
        if isinstance(hf_meta.get("revision"), str):
            detected_revision = str(hf_meta["revision"])

        pipeline_tag = str(hf_meta.get("pipeline_tag") or "").lower()
        archs = [str(a) for a in (hf_meta.get("architectures") or [])]
        model_type = str(hf_meta.get("model_type") or "").lower()
        has_gguf = bool(hf_meta.get("has_gguf"))
        has_safetensors = bool(hf_meta.get("has_safetensors"))
        has_bin_weights = bool(hf_meta.get("has_bin_weights"))
        has_model_index = bool(hf_meta.get("has_model_index"))
        has_modules_json = bool(hf_meta.get("has_modules_json"))
        if isinstance(hf_meta.get("gguf_variants"), list):
            gguf_variants = list(hf_meta["gguf_variants"])
        if isinstance(hf_meta.get("auxiliary_files"), list):
            auxiliary_files = list(hf_meta["auxiliary_files"])
        if isinstance(hf_meta.get("gguf_architecture"), str):
            gguf_arch = str(hf_meta["gguf_architecture"])
        if isinstance(hf_meta.get("has_chat_template"), bool):
            has_chat_template = bool(hf_meta["has_chat_template"])

        qcfg = hf_meta.get("quantization_config")
        if isinstance(qcfg, dict) and qcfg.get("quant_method"):
            quant_method = str(qcfg["quant_method"]).lower()
            detected_quant = quant_method
        elif isinstance(hf_meta.get("dtype"), str):
            raw_dt = str(hf_meta["dtype"]).lower()
            if "bfloat16" in raw_dt or raw_dt == "bf16":
                detected_quant = "bf16"
            elif "float16" in raw_dt or raw_dt == "fp16":
                detected_quant = "fp16"
            elif "float32" in raw_dt or raw_dt == "fp32":
                detected_quant = "fp32"
            else:
                detected_quant = raw_dt

        if has_gguf:
            detected_formats.append("gguf")
        if has_safetensors:
            detected_formats.append("safetensors")
        if has_bin_weights:
            detected_formats.append("pytorch_bin")
        if quant_method in ("awq", "gptq", "fp8"):
            detected_formats.append(quant_method)
        if has_model_index:
            detected_formats.append("diffusers")

        if "params_b" in hf_meta:
            params_b = float(hf_meta["params_b"])
        if isinstance(hf_meta.get("safetensors_parameters"), dict):
            st_params = dict(hf_meta["safetensors_parameters"])
        if "num_hidden_layers" in hf_meta:
            num_layers = int(hf_meta["num_hidden_layers"])
        if "hidden_size" in hf_meta:
            hidden_size = int(hf_meta["hidden_size"])
        if "num_key_value_heads" in hf_meta:
            num_kv_heads = int(hf_meta["num_key_value_heads"])
        elif "num_attention_heads" in hf_meta:
            num_kv_heads = int(hf_meta["num_attention_heads"])
        if "head_dim" in hf_meta:
            head_dim = int(hf_meta["head_dim"])
        elif "hidden_size" in hf_meta and "num_attention_heads" in hf_meta:
            head_dim = max(32, int(hf_meta["hidden_size"]) // int(hf_meta["num_attention_heads"]))
        if "max_position_embeddings" in hf_meta:
            native_max_pos = int(hf_meta["max_position_embeddings"])

    if params_b is None:
        params_b = (
            preset.params_b if preset is not None else _estimate_params_from_name(req.model_name)
        )

    # Pre-estimate SafeTensors weight footprint to inform multi-format auto routing
    st_weights_gb: float | None = None
    if st_params:
        st_weights_gb = _compute_safetensors_weight_gb(
            st_params,
            detected_quant_method=quant_method,
            target_fp16=(acc == "T4" or req.quantization == "fp16"),
        )
    elif params_b is not None and (has_safetensors or has_bin_weights):
        if quant_method in ("awq", "gptq"):
            st_weights_gb = round(params_b * 0.68, 2)
        elif quant_method == "fp8":
            st_weights_gb = round(params_b * 1.05, 2)
        else:
            st_weights_gb = round(params_b * 2.0, 2)

    resolved_engine, routing_reason = resolve_backend_routing(
        capability=req.capability,
        requested_engine=req.engine,
        model_name=req.model_name,
        accelerator=acc,
        has_gguf=has_gguf,
        has_safetensors=has_safetensors,
        has_bin_weights=has_bin_weights,
        model_file=req.model_file,
        quant_method=quant_method,
        vllm_estimated_weights_gb=st_weights_gb,
        usable_vram_gb=usable_vram_gb,
    )

    # Explicit capability / engine / model_file incompatibility guardrails (online & offline)
    if req.capability in ("embedding", "rerank") and req.engine != "auto":
        blockers.append(
            EndpointPreflightFinding(
                code="CAPABILITY_MODEL_MISMATCH",
                message=(
                    f"Capability '{req.capability}' uses SentenceTransformers and cannot use "
                    f"explicit engine '{req.engine}'."
                ),
                suggestion="Set engine='auto' for embedding and rerank endpoints.",
            )
        )
    if (
        resolved_engine != "llamacpp"
        and req.model_file
        and req.model_file.strip().lower().endswith(".gguf")
    ):
        blockers.append(
            EndpointPreflightFinding(
                code="CAPABILITY_MODEL_MISMATCH",
                message=(
                    f"Selected GGUF file '{req.model_file}' cannot be served by "
                    f"'{resolved_engine}'."
                ),
                suggestion="Switch engine to 'auto' or 'llamacpp', or clear model_file.",
            )
        )

    # Accelerator-quantization guardrail applies to non-GGUF backends
    if resolved_engine != "llamacpp":
        try:
            validate_accelerator_quantization(acc, req.quantization)
        except ValueError as exc:
            blockers.append(
                EndpointPreflightFinding(
                    code="UNSUPPORTED_QUANTIZATION",
                    message=str(exc),
                    suggestion="Choose 'auto' or 'fp16' on T4, or switch accelerator to L4+.",
                )
            )

    # Repository format & capability checks
    if hf_meta is not None:
        if has_model_index or pipeline_tag in _NON_LLM_PIPELINE_TAGS:
            blockers.append(
                EndpointPreflightFinding(
                    code="CAPABILITY_MODEL_MISMATCH",
                    message=(
                        f"Repository '{req.model_name}' (pipeline '{pipeline_tag or 'diffusers'}') "
                        f"is not compatible with '{req.capability}' endpoints."
                    ),
                    suggestion="Use a batch template for image/video/audio models.",
                )
            )
        elif req.capability == "llm":
            if (
                resolved_engine == "vllm"
                and has_gguf
                and not has_safetensors
                and not has_bin_weights
            ):
                blockers.append(
                    EndpointPreflightFinding(
                        code="CAPABILITY_MODEL_MISMATCH",
                        message=(
                            f"Repository '{req.model_name}' only contains GGUF weights and cannot "
                            "be served by vLLM."
                        ),
                        suggestion="Set engine='auto' or engine='llamacpp' to serve GGUF models.",
                    )
                )
            elif resolved_engine == "llamacpp" and api_ok and not has_gguf:
                blockers.append(
                    EndpointPreflightFinding(
                        code="CAPABILITY_MODEL_MISMATCH",
                        message=(
                            f"Repository '{req.model_name}' does not contain any GGUF weight files "
                            "for llama.cpp."
                        ),
                        suggestion="Switch engine to 'auto' or 'vllm', or select a *-GGUF repo.",
                    )
                )
            if resolved_engine != "llamacpp" and bool(hf_meta.get("auto_map")):
                requires_trust_remote_code = True
                blockers.append(
                    EndpointPreflightFinding(
                        code="TRUST_REMOTE_CODE_REQUIRED",
                        message=(
                            f"Repository '{req.model_name}' defines custom Python code "
                            "(auto_map) and requires trust_remote_code=True, which GPU.Boats "
                            "disables for safety."
                        ),
                        suggestion="Choose a natively supported model or a GGUF equivalent.",
                    )
                )
            non_chat_arch = any(
                (
                    "SequenceClassification" in a
                    or "TokenClassification" in a
                    or "AudioClassification" in a
                    or "ImageClassification" in a
                    or "JinaForRanking" in a
                    or a.startswith(("Whisper", "Wav2Vec2", "Hubert"))
                )
                for a in archs
            ) or model_type in {
                "whisper",
                "wav2vec2",
                "hubert",
                "bert",
                "roberta",
                "xlm-roberta",
                "mpnet",
                "electra",
            }
            is_embed_only = (
                pipeline_tag in _EMBEDDING_PIPELINE_TAGS
                or non_chat_arch
                or (
                    has_modules_json
                    and not any(
                        a.endswith(("ForCausalLM", "ForConditionalGeneration"))
                        and not a.startswith("Whisper")
                        for a in archs
                    )
                )
            )
            if is_embed_only:
                blockers.append(
                    EndpointPreflightFinding(
                        code="CAPABILITY_MODEL_MISMATCH",
                        message=(
                            f"Repository '{req.model_name}' "
                            f"(architectures={archs or 'unknown'}) "
                            "is not a generative chat/translation LLM."
                        ),
                        suggestion=(
                            "Switch protocol to 'embedding'/'rerank' or pick a chat LLM."
                        ),
                    )
                )
        elif req.capability == "rerank":
            if has_gguf and not has_safetensors and not has_bin_weights:
                blockers.append(
                    EndpointPreflightFinding(
                        code="CAPABILITY_MODEL_MISMATCH",
                        message=(
                            f"Repository '{req.model_name}' only contains GGUF weights and cannot "
                            "be served by the SentenceTransformers reranker worker."
                        ),
                        suggestion=(
                            "Select a SafeTensors CrossEncoder reranker "
                            "(e.g. BAAI/bge-reranker-v2-m3)."
                        ),
                    )
                )
            elif bool(hf_meta.get("auto_map")):
                requires_trust_remote_code = True
                blockers.append(
                    EndpointPreflightFinding(
                        code="TRUST_REMOTE_CODE_REQUIRED",
                        message=(
                            f"Repository '{req.model_name}' defines custom Python code (auto_map) "
                            "and requires trust_remote_code=True, which GPU.Boats disables."
                        ),
                        suggestion=(
                            "Use a natively supported CrossEncoder like BAAI/bge-reranker-v2-m3."
                        ),
                    )
                )
            elif archs and not any(
                "SequenceClassification" in a or "Rerank" in a for a in archs
            ):
                blockers.append(
                    EndpointPreflightFinding(
                        code="CAPABILITY_MODEL_MISMATCH",
                        message=(
                            f"Repository '{req.model_name}' (architectures={archs}) is not a "
                            "CrossEncoder sequence-classification reranker."
                        ),
                        suggestion="Use a CrossEncoder reranker such as 'BAAI/bge-reranker-v2-m3'.",
                    )
                )
            elif any("JinaForRanking" in a for a in archs):
                blockers.append(
                    EndpointPreflightFinding(
                        code="CAPABILITY_MODEL_MISMATCH",
                        message=(
                            f"Repository '{req.model_name}' uses custom listwise JinaForRanking "
                            "which is incompatible with SentenceTransformers CrossEncoder."
                        ),
                        suggestion="Use 'BAAI/bge-reranker-v2-m3'.",
                    )
                )
        elif req.capability == "embedding":
            if has_gguf and not has_safetensors and not has_bin_weights:
                blockers.append(
                    EndpointPreflightFinding(
                        code="CAPABILITY_MODEL_MISMATCH",
                        message=(
                            f"Repository '{req.model_name}' only contains GGUF weights and cannot "
                            "be served by the SentenceTransformers embedding worker."
                        ),
                        suggestion="Select a SafeTensors embedding repo such as 'BAAI/bge-m3'.",
                    )
                )
            elif bool(hf_meta.get("auto_map")):
                requires_trust_remote_code = True
                blockers.append(
                    EndpointPreflightFinding(
                        code="TRUST_REMOTE_CODE_REQUIRED",
                        message=(
                            f"Repository '{req.model_name}' defines custom Python code (auto_map) "
                            "and requires trust_remote_code=True, which GPU.Boats disables."
                        ),
                        suggestion="Use a natively supported embedding model like BAAI/bge-m3.",
                    )
                )
            elif (
                archs
                and any(a.endswith("ForCausalLM") for a in archs)
                and not has_modules_json
                and pipeline_tag not in _EMBEDDING_PIPELINE_TAGS
            ):
                blockers.append(
                    EndpointPreflightFinding(
                        code="CAPABILITY_MODEL_MISMATCH",
                        message=(
                            f"Repository '{req.model_name}' looks like a generative CausalLM, "
                            "not an embedding model."
                        ),
                        suggestion=(
                            "Switch protocol to 'llm' or use an embedding model like BAAI/bge-m3."
                        ),
                    )
                )

        # vLLM quantization checks (not applicable when serving GGUF via llamacpp)
        if resolved_engine != "llamacpp":
            if config_ok and req.quantization == "awq" and quant_method != "awq":
                blockers.append(
                    EndpointPreflightFinding(
                        code="FAKE_QUANTIZATION",
                        message=(
                            f"Repository '{req.model_name}' is not pre-quantized for AWQ "
                            f"(detected: {detected_quant or 'unquantized'}); "
                            "passing quantization='awq' to vLLM will crash at startup."
                        ),
                        suggestion=(
                            "Use a pre-quantized '*-AWQ' repo, a GGUF repo with llama.cpp, "
                            "or select quantization='auto'/'fp16'."
                        ),
                    )
                )
            elif config_ok and req.quantization == "gptq" and quant_method != "gptq":
                blockers.append(
                    EndpointPreflightFinding(
                        code="FAKE_QUANTIZATION",
                        message=(
                            f"Repository '{req.model_name}' is not pre-quantized for GPTQ "
                            f"(detected: {detected_quant or 'unquantized'})."
                        ),
                        suggestion="Use a pre-quantized '*-GPTQ' repo or choose 'auto'/'fp16'.",
                    )
                )

            if acc == "T4" and quant_method in _T4_INCOMPATIBLE_QUANT_METHODS:
                blockers.append(
                    EndpointPreflightFinding(
                        code="UNSUPPORTED_QUANTIZATION",
                        message=(
                            f"Repository '{req.model_name}' uses '{quant_method}' weights, "
                            "which are not supported on NVIDIA T4 (SM 7.5 Turing)."
                        ),
                        suggestion="Choose an FP16/AWQ/GPTQ repo, a GGUF repo, or switch to L4/G4.",
                    )
                )

    # --- Backend-specific VRAM & Metadata Evaluation ---
    recommended_quant: EndpointQuantization = "auto"
    estimated_weights_gb: float | None = None
    estimated_total_vram_gb: float | None = None
    recommended_max_model_len: int | None = None
    vram_breakdown: VramBreakdown | None = None
    selected_model_file: str | None = req.model_file
    recommended_model_file: str | None = None
    recommended_engine_config: dict[str, Any] | None = None
    t4_recommendations: list[T4RecommendationProfile] = []
    target_recommendations: list[T4RecommendationProfile] = []
    llama_cfg_for_matrix: LlamaCppEngineConfig | None = None
    selected_gguf_weights_gb: float | None = None
    selected_gguf_ram_gb: float = 0.0
    ple_table_params: int | None = None
    kv_cache_layers: int | None = None
    value_head_dim: int | None = None

    if resolved_engine == "llamacpp" and req.capability == "llm":
        recommended_quant = "auto"
        llama_cfg_dict = normalize_engine_config(req.engine_config, engine="llamacpp")
        llama_cfg = LlamaCppEngineConfig.model_validate(
            {
                k: v
                for k, v in llama_cfg_dict.items()
                if k
                in {
                    "n_gpu_layers",
                    "parallel_slots",
                    "batch_size",
                    "ubatch_size",
                    "kv_cache_type",
                    "flash_attn",
                }
            }
        )
        llama_cfg_for_matrix = llama_cfg

        # Match or auto-select GGUF variant
        selected_variant: GgufVariantInfo | None = None
        if gguf_variants:
            if req.model_file:
                req_f_low = req.model_file.strip().lower()
                exact_matches = [
                    v
                    for v in gguf_variants
                    if v.model_file.lower() == req_f_low
                    or any(s.lower() == req_f_low for s in v.shard_files)
                ]
                if exact_matches:
                    selected_variant = exact_matches[0]
                else:
                    base_matches = [
                        v
                        for v in gguf_variants
                        if v.model_file.rsplit("/", 1)[-1].lower() == req_f_low
                    ]
                    if len(base_matches) == 1:
                        selected_variant = base_matches[0]
                    elif len(base_matches) > 1:
                        blockers.append(
                            EndpointPreflightFinding(
                                code="MODEL_FILE_AMBIGUOUS",
                                message=(
                                    f"Basename '{req.model_file}' matches multiple GGUF files: "
                                    f"{[v.model_file for v in base_matches[:5]]}."
                                ),
                                suggestion="Specify the full repository-relative GGUF path.",
                            )
                        )
                if selected_variant is None and not any(
                    b.code == "MODEL_FILE_AMBIGUOUS" for b in blockers
                ):
                    blockers.append(
                        EndpointPreflightFinding(
                            code="MODEL_FILE_NOT_FOUND",
                            message=(
                                f"GGUF file '{req.model_file}' was not found among primary "
                                f"weights in '{req.model_name}'."
                            ),
                            suggestion="Select one of the discovered primary GGUF variants.",
                        )
                    )
            else:
                # Choose best balanced complete variant for target GPU
                complete_vars = [
                    v
                    for v in gguf_variants
                    if v.shards_complete and v.shard_count <= MAX_GGUF_SHARDS
                ]
                pool = complete_vars or gguf_variants
                preferred = [
                    v
                    for v in pool
                    if v.quant_type.upper() in ("Q4_K_M", "Q5_K_M", "IQ4_XS", "Q4_K_S", "Q8_0")
                    and _split_gguf_gpu_ram_weights_gb(v, params_b, gguf_arch=gguf_arch)[0]
                    <= usable_vram_gb * 0.72
                ]
                if preferred:
                    selected_variant = sorted(
                        preferred,
                        key=lambda v: (
                            0
                            if v.quant_type.upper() == "Q4_K_M"
                            else (1 if v.quant_type.upper() == "Q5_K_M" else 2),
                            abs(quant_quality_rank(v.quant_type) - 72),
                            v.shard_count,
                        ),
                    )[0]
                else:
                    fitting_any = [
                        v
                        for v in pool
                        if _split_gguf_gpu_ram_weights_gb(v, params_b, gguf_arch=gguf_arch)[0]
                        <= usable_vram_gb * 0.80
                    ]
                    selected_variant = fitting_any[-1] if fitting_any else pool[0]
        elif api_ok and has_gguf:
            blockers.append(
                EndpointPreflightFinding(
                    code="NO_PRIMARY_GGUF_WEIGHTS",
                    message=(
                        f"Repository '{req.model_name}' contains only auxiliary GGUF files "
                        "(e.g. mmproj/imatrix) and no primary model weights."
                    ),
                    suggestion="Select a GGUF repository containing primary model weights.",
                )
            )
        elif not hf_reachable or not api_ok:
            if not req.model_file or not req.model_file.strip().lower().endswith(".gguf"):
                blockers.append(
                    EndpointPreflightFinding(
                        code="MODEL_FILE_REQUIRED",
                        message=(
                            "Offline/unreachable Hugging Face GGUF deployment requires an "
                            "explicit '.gguf' model_file path."
                        ),
                        suggestion="Specify model_file='<path/to/model.gguf>' and retry.",
                    )
                )
            else:
                risks.append(
                    EndpointPreflightFinding(
                        code="OFFLINE_GGUF_UNVERIFIED",
                        message=(
                            "Hugging Face metadata was unreachable; GGUF file existence, "
                            "size, SHA256, and VRAM fit could not be verified."
                        ),
                        suggestion=(
                            "Verify model_file on Hugging Face or opt in via "
                            "allow_risky_deploy=true."
                        ),
                    )
                )

        if selected_variant is not None:
            selected_model_file = selected_variant.model_file
            recommended_model_file = selected_variant.model_file
            detected_quant = f"gguf:{selected_variant.quant_type}"
            if not selected_variant.shards_complete:
                blockers.append(
                    EndpointPreflightFinding(
                        code="INCOMPLETE_GGUF_SHARDS",
                        message=(
                            f"Sharded GGUF '{selected_variant.model_file}' is incomplete "
                            f"(missing {selected_variant.missing_shard_count} shard(s); "
                            f"sample: {selected_variant.missing_shards})."
                        ),
                        suggestion="Select another complete GGUF quantization variant.",
                    )
                )
            if selected_variant.shard_count > MAX_GGUF_SHARDS:
                blockers.append(
                    EndpointPreflightFinding(
                        code="UNSUPPORTED_SHARD_COUNT",
                        message=(
                            f"GGUF '{selected_variant.model_file}' has "
                            f"{selected_variant.shard_count} shards, exceeding the supported "
                            f"limit of {MAX_GGUF_SHARDS}."
                        ),
                        suggestion="Choose a variant with at most 64 shards.",
                    )
                )

            # Pick target-GPU balanced variant BEFORE probing the GGUF header so automatic
            # selection performs strictly one /resolve/ header probe per preflight.
            if not req.model_file and gguf_variants:
                pre_recs = _build_gpu_recommendations(
                    variants=gguf_variants,
                    params_b=params_b,
                    num_layers=num_layers,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    value_head_dim=value_head_dim,
                    hidden_size=hidden_size,
                    native_max_pos=native_max_pos,
                    accelerator=acc,
                    gguf_arch=gguf_arch,
                )
                if pre_recs:
                    pre_bal = next((r for r in pre_recs if r.tier == "balanced"), pre_recs[0])
                    pre_match = next(
                        (v for v in gguf_variants if v.model_file == pre_bal.model_file), None
                    )
                    if pre_match is not None and pre_match.shards_complete:
                        selected_variant = pre_match
                        selected_model_file = pre_match.model_file
                        recommended_model_file = pre_match.model_file
                        detected_quant = f"gguf:{pre_match.quant_type}"

            probe_rev = detected_revision or req.model_revision

            async def _probe_variant_header(var_file: str) -> dict[str, Any]:
                if req.fetch_hf and hf_reachable and api_ok and not blockers:
                    return await fetch_gguf_header_metadata(
                        canonical_name or req.model_name,
                        var_file,
                        revision=probe_rev,
                        transport=transport,
                    )
                return {}

            header_meta = await _probe_variant_header(selected_variant.model_file)

            def _apply_header_meta(
                hm: dict[str, Any],
                cur_var: GgufVariantInfo,
            ) -> tuple[bool, bool, bool, GgufVariantInfo]:
                nonlocal gguf_arch, num_layers, hidden_size, num_kv_heads
                nonlocal head_dim, value_head_dim, native_max_pos, has_chat_template
                nonlocal detected_quant, ple_table_params, kv_cache_layers
                got_layers = isinstance(hm.get("num_hidden_layers"), int)
                got_kv = isinstance(hm.get("num_key_value_heads"), int) or isinstance(
                    hm.get("num_attention_heads"), int
                )
                got_hd = isinstance(hm.get("head_dim"), int)
                if isinstance(hm.get("architecture"), str):
                    gguf_arch = str(hm["architecture"])
                if isinstance(hm.get("ple_table_params"), int) and int(hm["ple_table_params"]) > 0:
                    ple_table_params = int(hm["ple_table_params"])
                if got_layers:
                    num_layers = int(hm["num_hidden_layers"])
                else:
                    eff_params = (
                        max(1.0, params_b - (ple_table_params / 1e9))
                        if (params_b is not None and ple_table_params)
                        else params_b
                    )
                    num_layers = _infer_default_layers(eff_params)
                if isinstance(hm.get("kv_cache_layers"), int) and int(hm["kv_cache_layers"]) > 0:
                    kv_cache_layers = int(hm["kv_cache_layers"])
                elif (
                    isinstance(hm.get("full_attention_interval"), int)
                    and int(hm["full_attention_interval"]) > 1
                ):
                    kv_cache_layers = max(1, num_layers // int(hm["full_attention_interval"]))
                if isinstance(hm.get("hidden_size"), int):
                    hidden_size = int(hm["hidden_size"])
                if isinstance(hm.get("num_key_value_heads"), int):
                    num_kv_heads = int(hm["num_key_value_heads"])
                elif isinstance(hm.get("num_attention_heads"), int):
                    num_kv_heads = int(hm["num_attention_heads"])
                if got_hd:
                    head_dim = int(hm["head_dim"])
                if isinstance(hm.get("value_head_dim"), int):
                    value_head_dim = int(hm["value_head_dim"])
                if isinstance(hm.get("max_position_embeddings"), int):
                    native_max_pos = int(hm["max_position_embeddings"])
                if hm.get("has_chat_template") is True:
                    has_chat_template = True
                if (
                    cur_var.quant_type == "UNKNOWN"
                    and isinstance(hm.get("header_quant_type"), str)
                ):
                    cur_var = cur_var.model_copy(
                        update={"quant_type": str(hm["header_quant_type"])}
                    )
                    detected_quant = f"gguf:{cur_var.quant_type}"
                return got_layers, got_kv, got_hd, cur_var

            got_layers, got_kv, got_hd, selected_variant = _apply_header_meta(
                header_meta, selected_variant
            )

            # Evaluate target-GPU & T4 4-tier recommendations (architecture metadata from the
            # single probed GGUF header applies across all quantization variants in the repo).
            target_recommendations = _build_gpu_recommendations(
                variants=gguf_variants,
                params_b=params_b,
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                value_head_dim=value_head_dim,
                hidden_size=hidden_size,
                native_max_pos=native_max_pos,
                accelerator=acc,
                ple_table_params=ple_table_params,
                gguf_arch=gguf_arch,
                kv_cache_layers=kv_cache_layers,
            )
            t4_recommendations = (
                target_recommendations
                if acc == "T4"
                else _build_t4_recommendations(
                    variants=gguf_variants,
                    params_b=params_b,
                    num_layers=num_layers,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    value_head_dim=value_head_dim,
                    hidden_size=hidden_size,
                    native_max_pos=native_max_pos,
                    ple_table_params=ple_table_params,
                    gguf_arch=gguf_arch,
                    kv_cache_layers=kv_cache_layers,
                )
            )
            if not req.model_file and target_recommendations:
                bal_rec = next(
                    (r for r in target_recommendations if r.tier == "balanced"),
                    target_recommendations[0],
                )
                recommended_model_file = bal_rec.model_file
                matched_bal = next(
                    (v for v in gguf_variants if v.model_file == bal_rec.model_file), None
                )
                if (
                    matched_bal is not None
                    and matched_bal.model_file != selected_variant.model_file
                ):
                    selected_variant = matched_bal
                    selected_model_file = matched_bal.model_file
                    detected_quant = f"gguf:{matched_bal.quant_type}"

            # Require explicit trial confirmation whenever required GGUF metadata or size is missing
            if (
                not selected_variant.sizes_complete
                or selected_variant.total_size_bytes <= 0
                or not (got_layers and got_kv and got_hd)
            ):
                missing_parts: list[str] = []
                if not selected_variant.sizes_complete or selected_variant.total_size_bytes <= 0:
                    missing_parts.append("file size")
                if not (got_layers and got_kv and got_hd):
                    missing_parts.append("GGUF binary header KV dimensions")
                risks.append(
                    EndpointPreflightFinding(
                        code="INCOMPLETE_GGUF_METADATA",
                        message=(
                            f"Missing {', '.join(missing_parts)} for "
                            f"'{selected_variant.model_file}'; VRAM projection uses fallback "
                            "estimates."
                        ),
                        suggestion=(
                            "Retry pre-flight or opt in with allow_risky_deploy=true for trial "
                            "deployment."
                        ),
                    )
                )

            # GGUF architecture check (after final variant selection & header probe)
            if gguf_arch:
                if gguf_arch in NON_LLM_GGUF_ARCHS:
                    blockers.append(
                        EndpointPreflightFinding(
                            code="CAPABILITY_MODEL_MISMATCH",
                            message=(
                                f"GGUF architecture '{gguf_arch}' is not a generative chat LLM."
                            ),
                            suggestion="Choose a generative LLM GGUF repository.",
                        )
                    )
                elif gguf_arch not in KNOWN_LLAMACPP_LLM_ARCHS:
                    risks.append(
                        EndpointPreflightFinding(
                            code="UNVERIFIED_GGUF_ARCH",
                            message=(
                                f"GGUF architecture '{gguf_arch}' is not in the known-verified "
                                "llama.cpp list; runtime support depends on llama-server version."
                            ),
                            suggestion=(
                                "Proceed with trial deploy if llama.cpp supports this arch."
                            ),
                        )
                    )

            enriched_variants: list[GgufVariantInfo] = []
            for var in gguf_variants:
                vw_gb = _variant_weight_gb(var, params_b)
                _vw_gpu, vw_ram = _split_gguf_gpu_ram_weights_gb(
                    var, params_b, ple_table_params=ple_table_params, gguf_arch=gguf_arch
                )
                v_bd, v_max_tok = compute_llamacpp_vram_breakdown(
                    weights_total_gb=vw_gb,
                    weights_ram_gb=vw_ram,
                    usable_vram_gb=usable_vram_gb,
                    num_layers=num_layers,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    value_head_dim=value_head_dim,
                    hidden_size=hidden_size,
                    ctx_len=req.max_model_len or 4096,
                    engine_cfg=llama_cfg,
                    kv_cache_layers=kv_cache_layers,
                )
                v_ctx = (
                    _bucket_max_model_len(
                        v_max_tok,
                        native_max=native_max_pos,
                        cap=max(8192 if acc == "T4" else 32768, req.max_model_len or 0),
                    )
                    if v_max_tok >= 2048
                    else None
                )
                v_compat = (
                    var.shards_complete
                    and var.shard_count <= MAX_GGUF_SHARDS
                    and v_bd.headroom_gb >= 0.0
                    and v_ctx is not None
                )
                if not var.shards_complete:
                    v_ver: VerificationStatus = "incompatible"
                    v_note: str | None = f"Missing shards: {var.missing_shards}"
                elif var.shard_count > MAX_GGUF_SHARDS:
                    v_ver = "incompatible"
                    v_note = f"Exceeds {MAX_GGUF_SHARDS}-shard limit ({var.shard_count} shards)"
                elif not v_compat:
                    v_ver = "incompatible"
                    v_note = (
                        f"Full GPU est. {v_bd.total_vram_gb:.1f} GiB exceeds {acc} "
                        f"({usable_vram_gb:.1f} GiB); lower ctx/slots or use partial CPU offload."
                    )
                elif is_live_verified_on_accelerator(
                    canonical_name or req.model_name,
                    model_file=var.model_file,
                    accelerator=acc,
                    resolved_engine="llamacpp",
                    revision=detected_revision or req.model_revision,
                ):
                    v_ver = "verified"
                    v_note = "Verified live on real T4"
                elif v_bd.headroom_gb < 0.8 or not var.sizes_complete:
                    v_ver = "risky"
                    v_note = f"Tight/approx VRAM headroom ({v_bd.headroom_gb:.1f} GiB)"
                else:
                    v_ver = "theoretical"
                    v_note = f"Theoretical fit (~{v_bd.headroom_gb:.1f} GiB headroom)"
                enriched_variants.append(
                    var.model_copy(
                        update={
                            "estimated_total_vram_gb": v_bd.total_vram_gb,
                            "estimated_ram_gb": vw_ram if vw_ram > 0 else None,
                            "headroom_gb": v_bd.headroom_gb,
                            "recommended_max_model_len": v_ctx,
                            "verification_status": v_ver,
                            "compatible": v_compat,
                            "note": v_note,
                        }
                    )
                )
            gguf_variants = enriched_variants

            # Compute breakdown for the selected variant & requested config
            sel_weights_gb = _variant_weight_gb(selected_variant, params_b)
            sel_gpu_gb, sel_ram_gb = _split_gguf_gpu_ram_weights_gb(
                selected_variant,
                params_b,
                ple_table_params=ple_table_params,
                gguf_arch=gguf_arch,
            )
            selected_gguf_weights_gb = sel_weights_gb
            selected_gguf_ram_gb = sel_ram_gb
            estimated_weights_gb = sel_gpu_gb
            probe_ctx = req.max_model_len or 4096
            vram_breakdown, max_fit_tokens = compute_llamacpp_vram_breakdown(
                weights_total_gb=sel_weights_gb,
                weights_ram_gb=sel_ram_gb,
                usable_vram_gb=usable_vram_gb,
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                value_head_dim=value_head_dim,
                hidden_size=hidden_size,
                ctx_len=probe_ctx,
                engine_cfg=llama_cfg,
                kv_cache_layers=kv_cache_layers,
            )
            ctx_cap = 8192 if acc == "T4" else 32768
            if max_fit_tokens >= 1024:
                if (
                    req.max_model_len is not None
                    and req.max_model_len <= max_fit_tokens
                    and (native_max_pos is None or req.max_model_len <= native_max_pos)
                ):
                    recommended_max_model_len = req.max_model_len
                else:
                    recommended_max_model_len = _bucket_max_model_len(
                        max_fit_tokens,
                        native_max=native_max_pos,
                        cap=max(ctx_cap, req.max_model_len or ctx_cap),
                    )
            target_ctx = req.max_model_len or recommended_max_model_len or 4096
            vram_breakdown, max_fit_tokens = compute_llamacpp_vram_breakdown(
                weights_total_gb=sel_weights_gb,
                weights_ram_gb=sel_ram_gb,
                usable_vram_gb=usable_vram_gb,
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                value_head_dim=value_head_dim,
                hidden_size=hidden_size,
                ctx_len=target_ctx,
                engine_cfg=llama_cfg,
                kv_cache_layers=kv_cache_layers,
            )
            estimated_total_vram_gb = vram_breakdown.total_vram_gb
            recommended_engine_config = {
                **llama_cfg.model_dump(),
                **(
                    {"shard_files": selected_variant.shard_files}
                    if len(selected_variant.shard_files) <= MAX_GGUF_SHARDS
                    else {}
                ),
                **(
                    {"shard_sizes": selected_variant.shard_sizes}
                    if selected_variant.shard_sizes
                    else {}
                ),
                **(
                    {"shard_sha256s": selected_variant.shard_sha256s}
                    if selected_variant.shard_sha256s
                    else {}
                ),
                **(
                    {"expected_size_bytes": selected_variant.total_size_bytes}
                    if selected_variant.sizes_complete and selected_variant.total_size_bytes > 0
                    else {}
                ),
                **({"expected_sha256": selected_variant.sha256} if selected_variant.sha256 else {}),
            }

            if native_max_pos is not None and native_max_pos < 512:
                blockers.append(
                    EndpointPreflightFinding(
                        code="CONTEXT_TOO_SMALL",
                        message=(
                            f"GGUF native context length ({native_max_pos}) is below minimum 512."
                        ),
                        suggestion="Select a model with >= 2048 context length.",
                    )
                )
            elif (
                req.max_model_len is not None
                and native_max_pos is not None
                and req.max_model_len > native_max_pos
            ):
                blockers.append(
                    EndpointPreflightFinding(
                        code="CONTEXT_EXCEEDS_NATIVE",
                        message=(
                            f"Requested max_model_len={req.max_model_len} exceeds model's "
                            f"native context_length ({native_max_pos})."
                        ),
                        suggestion=f"Lower max_model_len to at most {native_max_pos}.",
                    )
                )

            if vram_breakdown.headroom_gb < 0.0:
                smaller_fit = next(
                    (
                        v
                        for v in gguf_variants
                        if v.compatible and v.model_file != selected_variant.model_file
                    ),
                    None,
                )
                if smaller_fit is not None:
                    oom_suggestions.append(
                        f"Switch to smaller quant file: {smaller_fit.model_file} "
                        f"({smaller_fit.quant_type}, {smaller_fit.size_gb:.2f} GiB)"
                    )
                if target_ctx > 2048:
                    oom_suggestions.append(
                        f"Lower context length to {max(2048, recommended_max_model_len or 2048)}"
                    )
                if llama_cfg.parallel_slots > 1:
                    oom_suggestions.append("Reduce parallel_slots to 1")
                if llama_cfg.kv_cache_type == "f16":
                    oom_suggestions.append("Switch kv_cache_type to q8_0 or q4_0 to reduce KV VRAM")
                if llama_cfg.n_gpu_layers < 0 or llama_cfg.n_gpu_layers >= num_layers:
                    ratio_est = min(0.85, (usable_vram_gb - 2.2) / max(0.5, sel_gpu_gb))
                    partial = max(1, int(num_layers * ratio_est))
                    oom_suggestions.append(
                        f"Enable partial CPU offload (n_gpu_layers={partial}/{num_layers}; "
                        "slower decode)"
                    )
                blockers.append(
                    EndpointPreflightFinding(
                        code="OOM",
                        message=(
                            f"GGUF '{selected_variant.model_file}' ({sel_gpu_gb:.2f} GiB GPU) "
                            f"estimated total VRAM ({vram_breakdown.total_vram_gb:.2f} GiB) "
                            f"exceeds {acc} usable VRAM ({usable_vram_gb:.1f} GiB)."
                        ),
                        suggestion="; ".join(oom_suggestions[:3]) or "Upgrade accelerator to L4+.",
                    )
                )
            else:
                if sel_ram_gb > 0:
                    min_sys_ram = math.ceil(sel_ram_gb + 10.0)
                    warnings.append(
                        EndpointPreflightFinding(
                            code="HOST_RAM_TABLE_OFFLOAD",
                            message=(
                                f"Architecture '{gguf_arch or 'ple'}' keeps ~{sel_ram_gb:.1f} GiB "
                                f"PLE/n-gram lookup table in host system RAM (0 VRAM; GPU weights "
                                f"~{sel_gpu_gb:.1f} GiB). Ensure >= {min_sys_ram} GiB system RAM "
                                "(Colab L4 Standard provides 53 GiB; T4 requires High-RAM)."
                            ),
                        )
                    )
                    if req.host_ram_gb is not None:
                        if sel_ram_gb + 8.0 > req.host_ram_gb:
                            risks.append(
                                EndpointPreflightFinding(
                                    code="HOST_RAM_HIGH_MEM_REQUIRED",
                                    message=(
                                        f"Host RAM table (~{sel_ram_gb:.1f} GiB) + OS headroom "
                                        f"exceeds measured host RAM ({req.host_ram_gb:.1f} GiB)."
                                    ),
                                    suggestion="Enable High-RAM or choose a smaller model.",
                                )
                            )
                    elif acc == "T4" and sel_ram_gb >= 10.0 and not req.high_mem:
                        risks.append(
                            EndpointPreflightFinding(
                                code="HOST_RAM_HIGH_MEM_REQUIRED",
                                message=(
                                    f"Host RAM table (~{sel_ram_gb:.1f} GiB) exceeds T4 Standard "
                                    "12.7 GiB system RAM; enable High-RAM (51 GiB) on T4."
                                ),
                                suggestion="Enable High-RAM on the T4 tier or use L4+.",
                            )
                        )
                if vram_breakdown.offload_ratio < 1.0:
                    offload_pct = int(vram_breakdown.offload_ratio * 100)
                    risks.append(
                        EndpointPreflightFinding(
                            code="PARTIAL_CPU_OFFLOAD",
                            message=(
                                f"Partial GPU offload active ({offload_pct}% layers on GPU); "
                                "token generation speed will be noticeably slower."
                            ),
                            suggestion="Pick a smaller quant variant for 100% GPU offload.",
                        )
                    )
                if vram_breakdown.headroom_gb < 0.8:
                    risks.append(
                        EndpointPreflightFinding(
                            code="TIGHT_VRAM_MARGIN",
                            message=(
                                f"Remaining VRAM headroom on {acc} is tight "
                                f"({vram_breakdown.headroom_gb:.2f} GiB); peak bursts may OOM."
                            ),
                            suggestion="Lower max_model_len, reduce slots, or use q8_0 KV.",
                        )
                    )
                if native_max_pos is not None and native_max_pos > target_ctx:
                    warnings.append(
                        EndpointPreflightFinding(
                            code="CONTEXT_CAPPED",
                            message=(
                                f"Native context ({native_max_pos}) will be capped to "
                                f"max_model_len={target_ctx} per slot on {acc} for safe KV budget."
                            ),
                        )
                    )
    else:
        # Non-GGUF backends: vLLM, tiered engines (Strata/Magnitude), or SentenceTransformers
        if quant_method in ("awq", "gptq"):
            recommended_quant = "auto"
        elif acc == "T4":
            recommended_quant = "fp16"
        elif req.quantization != "auto":
            recommended_quant = req.quantization

        if st_params:
            estimated_weights_gb = _compute_safetensors_weight_gb(
                st_params,
                detected_quant_method=quant_method,
                target_fp16=(acc == "T4" or req.quantization == "fp16"),
            )
        elif params_b is not None:
            if quant_method in ("awq", "gptq") or (
                not hf_reachable and req.quantization in ("awq", "gptq")
            ):
                estimated_weights_gb = round(params_b * 0.68, 2)
            elif quant_method == "fp8" or req.quantization == "fp8":
                estimated_weights_gb = round(params_b * 1.05, 2)
            else:
                estimated_weights_gb = round(params_b * 2.0, 2)

        if estimated_weights_gb is not None:
            if req.capability == "llm" and resolved_engine in ("strata", "magnitude"):
                tiered_map = (
                    dict(preset.tiered_vram_gb) if preset and preset.tiered_vram_gb else {}
                )
                tiered_key = (
                    "awq-4bit"
                    if req.quantization in ("awq", "gptq")
                    else ("fp8" if req.quantization == "fp8" else "fp16")
                )
                if tiered_map and tiered_key in tiered_map:
                    estimated_total_vram_gb = round(tiered_map[tiered_key], 2)
                    if estimated_total_vram_gb > usable_vram_gb:
                        blockers.append(
                            EndpointPreflightFinding(
                                code="OOM",
                                message=(
                                    f"Tiered engine '{resolved_engine}' requires "
                                    f"~{estimated_total_vram_gb} GiB VRAM, exceeding {acc} "
                                    f"({usable_vram_gb:.1f} GiB)."
                                ),
                                suggestion="Upgrade accelerator or use a smaller tiered pack.",
                            )
                        )
                else:
                    estimated_total_vram_gb = round(
                        min(estimated_weights_gb, usable_vram_gb * 0.85), 2
                    )
                    warnings.append(
                        EndpointPreflightFinding(
                            code="TIERED_ENGINE_OFFLOAD",
                            message=(
                                f"Engine '{resolved_engine}' offloads cold weights to system RAM; "
                                "full-residency vLLM VRAM checks are skipped."
                            ),
                        )
                    )
            elif req.capability == "llm":
                gpu_util = 0.88
                effective_vram = usable_vram_gb * gpu_util
                eager_overhead_gb = 1.5
                remaining_kv_gb = effective_vram - estimated_weights_gb - eager_overhead_gb
                kv_bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * 2
                max_fit_tokens = (
                    int((remaining_kv_gb * (1024**3)) / max(1, kv_bytes_per_token * 2))
                    if remaining_kv_gb > 0
                    else 0
                )
                min_vllm_ctx = min(req.max_model_len or 2048, 2048)
                if native_max_pos is not None and native_max_pos < 2048:
                    blockers.append(
                        EndpointPreflightFinding(
                            code="CONTEXT_TOO_SMALL",
                            message=(
                                f"Repository '{req.model_name}' native context length "
                                f"({native_max_pos}) is below the 2048-token minimum for LLM."
                            ),
                            suggestion="Choose a model supporting at least 2048 tokens of context.",
                        )
                    )
                elif remaining_kv_gb <= 0.3 or max_fit_tokens < min_vllm_ctx:
                    min_needed = round(
                        (estimated_weights_gb + eager_overhead_gb + 0.8) / gpu_util, 1
                    )
                    estimated_total_vram_gb = min_needed
                    if usable_vram_gb < 22.5:
                        upgrade_hint = "Or upgrade accelerator to L4 (24GB) or higher"
                        upgrade_clause = "or upgrade accelerator to L4."
                    elif usable_vram_gb < 79.0:
                        upgrade_hint = "Or upgrade accelerator to A100/H100 (80GB) or G4 (96GB)"
                        upgrade_clause = "or upgrade accelerator to A100/H100 (80GB) or G4 (96GB)."
                    elif usable_vram_gb < 94.0:
                        upgrade_hint = (
                            "Or upgrade accelerator to G4 (96GB) or use a smaller quantization"
                        )
                        upgrade_clause = "or upgrade accelerator to G4 (96GB)."
                    else:
                        upgrade_hint = "Use a smaller quantization or reduce context length"
                        upgrade_clause = "or choose a smaller quantization."
                    oom_suggestions.extend(
                        [
                            "Use a <=4B FP16 model, a pre-quantized AWQ/GPTQ repo, "
                            "or a GGUF repo (auto-routed to llama.cpp)",
                            upgrade_hint,
                        ]
                    )
                    vram_breakdown = VramBreakdown(
                        weights_total_gb=estimated_weights_gb,
                        weights_gpu_gb=estimated_weights_gb,
                        kv_cache_gb=0.8,
                        cuda_runtime_gb=1.0,
                        compute_buffer_gb=0.5,
                        safety_margin_gb=round(usable_vram_gb * (1.0 - gpu_util), 2),
                        total_vram_gb=min_needed,
                        usable_vram_gb=usable_vram_gb,
                        headroom_gb=round(usable_vram_gb - min_needed, 2),
                    )
                    blockers.append(
                        EndpointPreflightFinding(
                            code="OOM",
                            message=(
                                f"Estimated weights ({estimated_weights_gb:.1f} GiB) + vLLM "
                                f"overhead exceed {acc} usable VRAM ({usable_vram_gb:.1f} GiB; "
                                f"~{effective_vram:.1f} GiB at 0.88 utilization)."
                            ),
                            suggestion=(
                                "Use a <=4B FP16 model, a pre-quantized '*-AWQ'/'*-GPTQ' repo, "
                                f"a '*-GGUF' repo with llama.cpp, {upgrade_clause}"
                            ),
                        )
                    )
                else:
                    ctx_cap = 8192 if acc == "T4" else 32768
                    if (
                        req.max_model_len is not None
                        and req.max_model_len <= max_fit_tokens
                        and (native_max_pos is None or req.max_model_len <= native_max_pos)
                    ):
                        recommended_max_model_len = req.max_model_len
                    else:
                        recommended_max_model_len = _bucket_max_model_len(
                            max_fit_tokens,
                            native_max=native_max_pos,
                            cap=max(ctx_cap, req.max_model_len or ctx_cap),
                        )
                    target_ctx = req.max_model_len or recommended_max_model_len
                    if (
                        req.max_model_len is not None
                        and native_max_pos is not None
                        and req.max_model_len > native_max_pos
                    ):
                        blockers.append(
                            EndpointPreflightFinding(
                                code="CONTEXT_EXCEEDS_NATIVE",
                                message=(
                                    f"Requested max_model_len={req.max_model_len} exceeds model's "
                                    f"native max_position_embeddings ({native_max_pos})."
                                ),
                                suggestion=(
                                    f"Lower max_model_len to at most {recommended_max_model_len}."
                                ),
                            )
                        )
                    elif req.max_model_len is not None and req.max_model_len > max_fit_tokens:
                        oom_suggestions.append(
                            f"将 max_model_len 降至 {recommended_max_model_len}"
                        )
                        blockers.append(
                            EndpointPreflightFinding(
                                code="OOM",
                                message=(
                                    f"Requested max_model_len={req.max_model_len} exceeds safe KV "
                                    f"budget on {acc} (max safe ~{max_fit_tokens} tokens)."
                                ),
                                suggestion=f"Lower max_model_len to {recommended_max_model_len}.",
                            )
                        )
                    elif native_max_pos is not None and native_max_pos > target_ctx:
                        warnings.append(
                            EndpointPreflightFinding(
                                code="CONTEXT_CAPPED",
                                message=(
                                    f"Native context ({native_max_pos}) will be capped to "
                                    f"max_model_len={target_ctx} on {acc} to avoid KV-cache OOM."
                                ),
                            )
                        )
                    kv_gb_at_target = round(
                        (kv_bytes_per_token * target_ctx * 2) / (1024**3), 2
                    )
                    estimated_total_vram_gb = round(
                        estimated_weights_gb + eager_overhead_gb + kv_gb_at_target, 2
                    )
                    vram_breakdown = VramBreakdown(
                        weights_total_gb=estimated_weights_gb,
                        weights_gpu_gb=estimated_weights_gb,
                        kv_cache_gb=kv_gb_at_target,
                        cuda_runtime_gb=1.0,
                        compute_buffer_gb=0.5,
                        safety_margin_gb=round(usable_vram_gb * (1.0 - gpu_util), 2),
                        total_vram_gb=estimated_total_vram_gb,
                        usable_vram_gb=usable_vram_gb,
                        headroom_gb=round(usable_vram_gb - estimated_total_vram_gb, 2),
                    )
            else:
                overhead_gb = 1.8
                estimated_total_vram_gb = round(estimated_weights_gb + overhead_gb, 2)
                vram_breakdown = VramBreakdown(
                    weights_total_gb=estimated_weights_gb,
                    weights_gpu_gb=estimated_weights_gb,
                    kv_cache_gb=0.0,
                    cuda_runtime_gb=1.0,
                    compute_buffer_gb=0.8,
                    safety_margin_gb=0.5,
                    total_vram_gb=estimated_total_vram_gb,
                    usable_vram_gb=usable_vram_gb,
                    headroom_gb=round(usable_vram_gb - estimated_total_vram_gb, 2),
                )
                if estimated_total_vram_gb > usable_vram_gb:
                    blockers.append(
                        EndpointPreflightFinding(
                            code="OOM",
                            message=(
                                f"Estimated footprint ({estimated_total_vram_gb:.1f} GiB) exceeds "
                                f"{acc} usable VRAM ({usable_vram_gb:.1f} GiB)."
                            ),
                            suggestion="Use a compact embedding/rerank model (e.g. BAAI/bge-m3).",
                        )
                    )

    if blockers:
        status: Literal["compatible", "warning", "incompatible"] = "incompatible"
        verification_status: VerificationStatus = "incompatible"
    elif risks:
        status = "warning"
        verification_status = "risky"
    else:
        status = "warning" if warnings else "compatible"
        verification_status = (
            "verified"
            if is_live_verified_on_accelerator(
                canonical_name or req.model_name,
                model_file=selected_model_file,
                accelerator=acc,
                resolved_engine=resolved_engine,
                revision=detected_revision or req.model_revision,
            )
            else "theoretical"
        )

    repo_blockers = [b for b in blockers if b.code not in _GPU_SPECIFIC_BLOCKER_CODES]
    repo_risks = [
        r
        for r in risks
        if r.code not in {"TIGHT_VRAM_MARGIN", "PARTIAL_CPU_OFFLOAD", "HOST_RAM_HIGH_MEM_REQUIRED"}
    ]
    accelerator_matrix = _evaluate_accelerator_matrix(
        req=req,
        primary_acc=acc,
        resolved_engine=resolved_engine,
        repo_blockers=repo_blockers,
        repo_risks=repo_risks,
        quant_method=quant_method,
        st_params=st_params,
        params_b=params_b,
        estimated_weights_gb=estimated_weights_gb,
        hf_reachable=hf_reachable,
        preset=preset,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        value_head_dim=value_head_dim,
        hidden_size=hidden_size,
        native_max_pos=native_max_pos,
        llama_cfg=llama_cfg_for_matrix,
        selected_gguf_weights_gb=selected_gguf_weights_gb,
        selected_gguf_ram_gb=selected_gguf_ram_gb,
        kv_cache_layers=kv_cache_layers,
        primary_usable_vram_gb=usable_vram_gb if req.usable_vram_gb is not None else None,
    )

    return EndpointPreflightResponse(
        status=status,
        verification_status=verification_status,
        model_name=req.model_name,
        canonical_model_name=canonical_name,
        capability=req.capability,
        accelerator=acc,
        requested_engine=req.engine,
        resolved_engine=resolved_engine,
        routing_reason=routing_reason,
        requested_quantization=req.quantization,
        detected_quantization=detected_quant,
        recommended_quantization=recommended_quant,
        detected_formats=detected_formats,
        selected_model_file=selected_model_file,
        recommended_model_file=recommended_model_file,
        gguf_variants=gguf_variants,
        auxiliary_files=auxiliary_files,
        gguf_architecture=gguf_arch,
        has_chat_template=has_chat_template,
        params_b=round(params_b, 3) if params_b is not None else None,
        estimated_weights_gb=estimated_weights_gb,
        estimated_total_vram_gb=estimated_total_vram_gb,
        usable_vram_gb=usable_vram_gb,
        vram_breakdown=vram_breakdown,
        native_max_position_embeddings=native_max_pos,
        recommended_max_model_len=recommended_max_model_len,
        recommended_engine_config=recommended_engine_config,
        t4_recommendations=t4_recommendations,
        target_recommendations=target_recommendations,
        accelerator_matrix=accelerator_matrix,
        gated=gated,
        requires_trust_remote_code=requires_trust_remote_code,
        detected_revision=detected_revision,
        hf_reachable=hf_reachable,
        can_trial_deploy=(not blockers and bool(risks)),
        blockers=blockers,
        risks=risks,
        warnings=warnings,
        oom_suggestions=oom_suggestions,
    )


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
    tiered_map = dict(preset.tiered_vram_gb) if preset and preset.tiered_vram_gb else {}
    if tiered_map and quant in tiered_map:
        # Tiered MoE engine (Strata / Magnitude) keeps Engram lookup table & cold experts in RAM
        total_vram_gb = tiered_map[quant]
        weights_gb = round(max(0.5, total_vram_gb - 1.2), 2)
        kv_cache_gb = 0.6
        notes.append(
            "Tiered VRAM+RAM offload active (Strata/Magnitude): Engram lookup table uses "
            "system RAM (0 VRAM); enable Colab High-RAM for best speed."
        )
    else:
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


def _practical_gguf_rank(quant_type: str) -> int:
    """Rank GGUF quantizations favoring Q8_0 over F16/BF16/F32 for speed & download size."""
    q = quant_type.upper()
    if q in ("F16", "BF16", "F32"):
        return 92
    return quant_quality_rank(q)


def _derive_slug_and_name(model_name: str) -> tuple[str, str]:
    tail = model_name.rsplit("/", 1)[-1].strip()
    display = tail[:64] or "Model Endpoint"
    raw_slug = re.sub(r"[^a-z0-9]+", "-", tail.lower()).strip("-")
    slug = f"ep-{raw_slug}"[:56].rstrip("-")
    if len(slug) < 4:
        slug = "ep-model"
    return slug, display


def default_planner_models(capability: EndpointCapability) -> list[str]:
    """Return curated default candidate model IDs when caller omits candidate_models."""
    out: list[str] = []
    for preset in MODEL_PRESETS:
        matches = (
            (capability == "llm" and preset.category == "llm")
            or (
                capability == "embedding"
                and preset.category == "rag"
                and preset.recommended_template == "embedding-batch"
            )
            or (
                capability == "rerank"
                and preset.category == "rag"
                and preset.recommended_template == "rerank-batch"
            )
        )
        if matches and "/" in preset.id and preset.id not in out:
            out.append(preset.id)
        if len(out) >= 6:
            break
    return out


async def plan_models_for_hardware(
    *,
    candidate_models: list[str],
    accelerator: str,
    usable_vram_gb: float,
    high_mem: bool = False,
    host_ram_gb: float | None = None,
    free_disk_gb: float | None = None,
    capability: EndpointCapability = "llm",
    target_context_length: int = 131_072,
    parallel_slots: int = 1,
    kv_cache_type: Literal["f16", "q8_0", "q4_0"] = "q8_0",
    account_id: str | None = None,
    idle_ttl_seconds: int = 7200,
    max_daily_cu: float = 120.0,
    fetch_hf: bool = True,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[EndpointHardwarePlanCandidate]:
    """Evaluate and rank candidate models against measured/target GPU hardware."""
    models_to_eval = list(candidate_models) or default_planner_models(capability)
    acc = accelerator.strip().upper()
    sem = asyncio.Semaphore(4)
    base_llama_cfg: dict[str, Any] = {
        "n_gpu_layers": -1,
        "parallel_slots": parallel_slots,
        "batch_size": 2048 if usable_vram_gb >= 45.0 else 512,
        "ubatch_size": 512 if usable_vram_gb >= 45.0 else 256,
        "kv_cache_type": kv_cache_type,
        "flash_attn": True,
    }

    def _disk_ok(size_gb: float | None) -> bool | None:
        if free_disk_gb is None or size_gb is None:
            return None
        return (size_gb * 1.12 + 4.0) <= free_disk_gb

    async def _eval_one(model_name: str) -> EndpointHardwarePlanCandidate:
        async with sem:
            pf = await preflight_endpoint_model(
                EndpointPreflightRequest(
                    model_name=model_name,
                    capability=capability,
                    accelerator=acc,
                    high_mem=high_mem,
                    max_model_len=target_context_length if capability == "llm" else None,
                    usable_vram_gb=usable_vram_gb,
                    host_ram_gb=host_ram_gb,
                    engine_config=base_llama_cfg if capability == "llm" else None,
                    fetch_hf=fetch_hf,
                ),
                transport=transport,
            )

            chosen_variant: GgufVariantInfo | None = None
            if pf.resolved_engine == "llamacpp" and pf.gguf_variants:
                complete_vars = [
                    v
                    for v in pf.gguf_variants
                    if v.shards_complete and v.shard_count <= MAX_GGUF_SHARDS
                ]
                disk_ok_vars = [v for v in complete_vars if _disk_ok(v.size_gb) is not False]
                pool = disk_ok_vars or complete_vars
                target_fit_vars = [
                    v
                    for v in pool
                    if v.compatible
                    and (v.recommended_max_model_len or 0) >= target_context_length
                ]
                if target_fit_vars:
                    chosen_variant = max(
                        target_fit_vars,
                        key=lambda v: (
                            _practical_gguf_rank(v.quant_type),
                            v.headroom_gb if v.headroom_gb is not None else -999.0,
                        ),
                    )
                else:
                    compat_vars = [v for v in pool if v.compatible]
                    if compat_vars:
                        chosen_variant = max(
                            compat_vars,
                            key=lambda v: (
                                (v.recommended_max_model_len or 0) >= 32_768,
                                min(target_context_length, v.recommended_max_model_len or 0),
                                _practical_gguf_rank(v.quant_type),
                            ),
                        )
                    elif pool:
                        chosen_variant = min(pool, key=lambda v: v.size_gb)

                if chosen_variant is not None:
                    desired_ctx = (
                        min(target_context_length, chosen_variant.recommended_max_model_len)
                        if chosen_variant.recommended_max_model_len
                        else target_context_length
                    )
                    if (
                        chosen_variant.model_file != pf.selected_model_file
                        or (pf.blockers and desired_ctx < target_context_length)
                    ):
                        pf = await preflight_endpoint_model(
                            EndpointPreflightRequest(
                                model_name=model_name,
                                model_file=chosen_variant.model_file,
                                capability=capability,
                                accelerator=acc,
                                high_mem=high_mem,
                                max_model_len=desired_ctx,
                                usable_vram_gb=usable_vram_gb,
                                host_ram_gb=host_ram_gb,
                                engine_config=base_llama_cfg,
                                fetch_hf=fetch_hf,
                            ),
                            transport=transport,
                        )
            elif (
                capability == "llm"
                and pf.blockers
                and pf.recommended_max_model_len is not None
                and 2048 <= pf.recommended_max_model_len < target_context_length
            ):
                pf = await preflight_endpoint_model(
                    EndpointPreflightRequest(
                        model_name=model_name,
                        capability=capability,
                        accelerator=acc,
                        high_mem=high_mem,
                        max_model_len=pf.recommended_max_model_len,
                        usable_vram_gb=usable_vram_gb,
                        host_ram_gb=host_ram_gb,
                        fetch_hf=fetch_hf,
                    ),
                    transport=transport,
                )

            blockers = list(pf.blockers)
            risks = list(pf.risks)
            warnings = list(pf.warnings)

            sel_var = chosen_variant
            if sel_var is None and pf.selected_model_file and pf.gguf_variants:
                sel_var = next(
                    (v for v in pf.gguf_variants if v.model_file == pf.selected_model_file), None
                )
            est_dl_gb = sel_var.size_gb if sel_var is not None else pf.estimated_weights_gb
            d_fit = _disk_ok(est_dl_gb)
            if d_fit is False and free_disk_gb is not None and est_dl_gb is not None:
                blockers.append(
                    EndpointPreflightFinding(
                        code="DISK_INSUFFICIENT",
                        message=(
                            f"Model download (~{est_dl_gb:.1f} GiB) exceeds safe free disk "
                            f"space ({free_disk_gb:.1f} GiB available)."
                        ),
                        suggestion="Choose a smaller quantization or free disk space on the VM.",
                    )
                )

            if blockers:
                fit_status: Literal["compatible", "warning", "risky", "incompatible"] = (
                    "incompatible"
                )
            elif risks:
                fit_status = "risky"
            elif warnings:
                fit_status = "warning"
            else:
                fit_status = "compatible"

            rec_ctx = pf.recommended_max_model_len
            meets_target = (
                fit_status != "incompatible"
                and rec_ctx is not None
                and rec_ctx >= target_context_length
            )
            rec_quant = sel_var.quant_type if sel_var is not None else pf.detected_quantization
            rec_file = pf.selected_model_file
            clean_eng_cfg = strip_server_integrity_keys(pf.recommended_engine_config)
            if pf.resolved_engine == "llamacpp":
                clean_eng_cfg = {**base_llama_cfg, **clean_eng_cfg}

            ready_payload: dict[str, Any] | None = None
            if fit_status != "incompatible":
                slug, display_name = _derive_slug_and_name(model_name)
                ready_payload = {
                    "id": slug,
                    "name": display_name,
                    "capability": capability,
                    "engine": pf.resolved_engine,
                    "account_id": account_id or "<account_id>",
                    "model_name": model_name,
                    "model_file": rec_file,
                    "quantization": "auto",
                    "accelerator": acc,
                    "accelerator_fallback": [{"accelerator": acc, "high_mem": high_mem}],
                    "max_model_len": rec_ctx,
                    "engine_config": clean_eng_cfg or None,
                    "idle_ttl_seconds": idle_ttl_seconds,
                    "max_session_seconds": 43_200,
                    "max_daily_cu": max_daily_cu,
                    "allow_risky_deploy": fit_status == "risky",
                }

            bd = pf.vram_breakdown
            if fit_status == "incompatible":
                reason = blockers[0].message if blockers else "Incompatible with target hardware"
                summary = f"INCOMPATIBLE: {reason}"
            else:
                q_lbl = rec_quant or pf.resolved_engine
                dl_lbl = f" ({est_dl_gb:.1f} GiB)" if est_dl_gb is not None else ""
                ctx_lbl = f"{rec_ctx // 1024}K ctx" if rec_ctx else "default ctx"
                vram_lbl = (
                    f"{bd.total_vram_gb:.1f}/{bd.usable_vram_gb:.1f} GiB VRAM "
                    f"(+{bd.headroom_gb:.1f} GiB free)"
                    if bd is not None
                    else f"fits {acc}"
                )
                summary = f"{q_lbl}{dl_lbl} · {ctx_lbl} · {vram_lbl}"

            return EndpointHardwarePlanCandidate(
                model_name=model_name,
                canonical_model_name=pf.canonical_model_name,
                fit_status=fit_status,
                resolved_engine=pf.resolved_engine,
                recommended_model_file=rec_file,
                recommended_quant=rec_quant,
                recommended_max_model_len=rec_ctx,
                meets_target_context=meets_target,
                estimated_download_gb=round(est_dl_gb, 2) if est_dl_gb is not None else None,
                disk_fit=d_fit,
                vram_breakdown=bd,
                recommended_engine_config=clean_eng_cfg,
                blockers=blockers,
                risks=risks,
                warnings=warnings,
                ready_create_payload=ready_payload,
                summary=summary,
            )

    evaluated = list(await asyncio.gather(*(_eval_one(m) for m in models_to_eval)))
    status_order = {"compatible": 0, "warning": 1, "risky": 2, "incompatible": 3}
    evaluated.sort(
        key=lambda c: (
            status_order[c.fit_status],
            0 if c.meets_target_context else 1,
            -_practical_gguf_rank(c.recommended_quant or ""),
            -(c.recommended_max_model_len or 0),
        )
    )
    return evaluated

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

from gpu_boats.models import (
    AcceleratorFit,
    EndpointPreflightFinding,
    EndpointPreflightRequest,
    EndpointPreflightResponse,
    EndpointQuantization,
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
        "A100", 40.0, ESTIMATED_CU_PER_HOUR["A100"], supports_fp8=False, supports_bf16=True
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
    "A100": 39.5,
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
                    f"/api/models/{cleaned}/revision/{rev_clean}"
                    if rev_clean
                    else f"/api/models/{cleaned}"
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
                siblings = data.get("siblings")
                if isinstance(siblings, list):
                    rfiles = [
                        str(s.get("rfilename"))
                        for s in siblings[:512]
                        if isinstance(s, dict) and isinstance(s.get("rfilename"), str)
                    ]
                    info["has_gguf"] = any(f.lower().endswith(".gguf") for f in rfiles)
                    info["has_model_index"] = any(
                        f.lower() == "model_index.json" for f in rfiles
                    )
                    info["has_modules_json"] = any(
                        f.lower() == "modules.json" for f in rfiles
                    )
                    info["has_safetensors"] = any(
                        f.lower().endswith(".safetensors") for f in rfiles
                    )
                    info["has_bin_weights"] = any(
                        f.lower().endswith((".bin", ".pt", ".pth")) for f in rfiles
                    )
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
    for bucket in (32768, 16384, 8192, 4096, 2048):
        if limit >= bucket:
            return bucket
    return max(512, (limit // 512) * 512)


async def preflight_endpoint_model(
    req: EndpointPreflightRequest,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> EndpointPreflightResponse:
    """Run live Hugging Face + hardware compatibility pre-flight for a model endpoint."""
    acc = req.accelerator.strip().upper()
    usable_vram_gb = _USABLE_VRAM_GB.get(acc, 15.0 if acc == "T4" else 16.0)
    blockers: list[EndpointPreflightFinding] = []
    warnings: list[EndpointPreflightFinding] = []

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
            # Treat transient 429/5xx/0 on both endpoints as unreachable rather than verified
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
        elif api_ok and not config_ok and int(hf_meta.get("config_status") or 0) not in (404,):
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
    native_max_pos: int | None = None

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
            blockers.append(
                EndpointPreflightFinding(
                    code="MODEL_GATED",
                    message=(
                        f"Repository '{req.model_name}' requires Hugging Face authentication "
                        "(gated or private), which is not supported without HF_TOKEN."
                    ),
                    suggestion="Use an ungated public repository (e.g. Qwen2.5, Hy-MT3, BGE-M3).",
                )
            )

        if isinstance(hf_meta.get("canonical_id"), str):
            canonical_name = str(hf_meta["canonical_id"])
        if isinstance(hf_meta.get("revision"), str):
            detected_revision = str(hf_meta["revision"])
        if bool(hf_meta.get("auto_map")):
            requires_trust_remote_code = True
            blockers.append(
                EndpointPreflightFinding(
                    code="TRUST_REMOTE_CODE_REQUIRED",
                    message=(
                        f"Repository '{req.model_name}' defines custom Python code (auto_map) "
                        "and requires trust_remote_code=True, which GPU.Boats disables for safety."
                    ),
                    suggestion="Choose a model natively supported by vLLM / Transformers.",
                )
            )

        # Capability / format checks
        pipeline_tag = str(hf_meta.get("pipeline_tag") or "").lower()
        archs = [str(a) for a in (hf_meta.get("architectures") or [])]
        model_type = str(hf_meta.get("model_type") or "").lower()
        has_gguf = bool(hf_meta.get("has_gguf"))
        has_safetensors = bool(hf_meta.get("has_safetensors"))
        has_bin_weights = bool(hf_meta.get("has_bin_weights"))
        has_model_index = bool(hf_meta.get("has_model_index"))
        has_modules_json = bool(hf_meta.get("has_modules_json"))

        if has_gguf and not has_safetensors and not has_bin_weights:
            blockers.append(
                EndpointPreflightFinding(
                    code="CAPABILITY_MODEL_MISMATCH",
                    message=(
                        f"Repository '{req.model_name}' only contains GGUF weights and cannot "
                        "be served by the vLLM / SentenceTransformers worker."
                    ),
                    suggestion="Select a SafeTensors / AWQ / GPTQ repository instead.",
                )
            )
        elif has_model_index or pipeline_tag in _NON_LLM_PIPELINE_TAGS:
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
                            f"Repository '{req.model_name}' (architectures={archs or 'unknown'}) "
                            "is not a generative chat/translation LLM."
                        ),
                        suggestion=(
                            "Switch endpoint protocol to 'embedding'/'rerank' or pick a chat LLM."
                        ),
                    )
                )
        elif req.capability == "rerank":
            if archs and not any(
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
        elif (
            req.capability == "embedding"
            and archs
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
                    suggestion="Switch protocol to 'llm' or use an embedding model like BGE-M3.",
                )
            )

        # Quantization inspection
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
                        "Use a pre-quantized '*-AWQ' repository (e.g. "
                        "'Qwen/Qwen2.5-7B-Instruct-AWQ') or select quantization='auto'/'fp16'."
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
                    suggestion="Use a pre-quantized '*-GPTQ' repository or choose 'auto'/'fp16'.",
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
                    suggestion="Choose an FP16 or AWQ/GPTQ repository on T4, or switch to L4/G4.",
                )
            )

        # Extract architecture dims for KV cache
        if "params_b" in hf_meta:
            params_b = float(hf_meta["params_b"])
        if isinstance(hf_meta.get("safetensors_parameters"), dict):
            st_params = dict(hf_meta["safetensors_parameters"])
        if "num_hidden_layers" in hf_meta:
            num_layers = int(hf_meta["num_hidden_layers"])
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
        if preset is not None:
            params_b = preset.params_b
        else:
            params_b = _estimate_params_from_name(req.model_name)

    # Recommended quantization
    recommended_quant: EndpointQuantization = "auto"
    if quant_method in ("awq", "gptq"):
        recommended_quant = "auto"
    elif acc == "T4":
        recommended_quant = "fp16"
    elif req.quantization != "auto":
        recommended_quant = req.quantization

    # Realistic VRAM calculation
    estimated_weights_gb: float | None = None
    estimated_total_vram_gb: float | None = None
    recommended_max_model_len: int | None = None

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
            # Include unquantized embed/lm_head overhead (~0.68 GB per B)
            estimated_weights_gb = round(params_b * 0.68, 2)
        elif quant_method == "fp8" or req.quantization == "fp8":
            estimated_weights_gb = round(params_b * 1.05, 2)
        else:
            estimated_weights_gb = round(params_b * 2.0, 2)

    if estimated_weights_gb is not None:
        if req.capability == "llm" and req.engine in ("strata", "magnitude"):
            tiered_map = dict(preset.tiered_vram_gb) if preset and preset.tiered_vram_gb else {}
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
                                f"Tiered engine '{req.engine}' requires ~{estimated_total_vram_gb} "
                                f"GiB VRAM, exceeding {acc} ({usable_vram_gb:.1f} GiB)."
                            ),
                            suggestion="Upgrade accelerator or use a smaller tiered pack.",
                        )
                    )
            else:
                estimated_total_vram_gb = round(min(estimated_weights_gb, usable_vram_gb * 0.85), 2)
                warnings.append(
                    EndpointPreflightFinding(
                        code="TIERED_ENGINE_OFFLOAD",
                        message=(
                            f"Engine '{req.engine}' offloads cold weights to system RAM; "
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
            # Budget KV cache for 2 concurrent sequences so translation traffic won't OOM
            max_fit_tokens = (
                int((remaining_kv_gb * (1024**3)) / max(1, kv_bytes_per_token * 2))
                if remaining_kv_gb > 0
                else 0
            )
            if native_max_pos is not None and native_max_pos < 2048:
                blockers.append(
                    EndpointPreflightFinding(
                        code="CONTEXT_TOO_SMALL",
                        message=(
                            f"Repository '{req.model_name}' native context length "
                            f"({native_max_pos}) is below the 2048-token minimum for LLM serving."
                        ),
                        suggestion="Choose a model supporting at least 2048 tokens of context.",
                    )
                )
            elif remaining_kv_gb <= 0.3 or max_fit_tokens < 2048:
                min_needed = round((estimated_weights_gb + eager_overhead_gb + 0.8) / gpu_util, 1)
                estimated_total_vram_gb = min_needed
                blockers.append(
                    EndpointPreflightFinding(
                        code="OOM",
                        message=(
                            f"Estimated weights ({estimated_weights_gb:.1f} GiB) + vLLM overhead "
                            f"exceed {acc} usable VRAM ({usable_vram_gb:.1f} GiB; "
                            f"~{effective_vram:.1f} GiB at 0.88 utilization)."
                        ),
                        suggestion=(
                            "Use a <=4B FP16 model, a pre-quantized '*-AWQ'/'*-GPTQ' repo "
                            "(e.g. 'Qwen/Qwen2.5-7B-Instruct-AWQ'), or upgrade accelerator to L4."
                        ),
                    )
                )
            else:
                ctx_cap = 8192 if acc == "T4" else 32768
                recommended_max_model_len = _bucket_max_model_len(
                    max_fit_tokens, native_max=native_max_pos, cap=ctx_cap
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
        else:
            overhead_gb = 1.8
            estimated_total_vram_gb = round(estimated_weights_gb + overhead_gb, 2)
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

    status: Literal["compatible", "warning", "incompatible"] = (
        "incompatible" if blockers else ("warning" if warnings else "compatible")
    )
    return EndpointPreflightResponse(
        status=status,
        model_name=req.model_name,
        canonical_model_name=canonical_name,
        capability=req.capability,
        accelerator=acc,
        requested_quantization=req.quantization,
        detected_quantization=detected_quant,
        recommended_quantization=recommended_quant,
        params_b=round(params_b, 3) if params_b is not None else None,
        estimated_weights_gb=estimated_weights_gb,
        estimated_total_vram_gb=estimated_total_vram_gb,
        usable_vram_gb=usable_vram_gb,
        native_max_position_embeddings=native_max_pos,
        recommended_max_model_len=recommended_max_model_len,
        gated=gated,
        requires_trust_remote_code=requires_trust_remote_code,
        detected_revision=detected_revision,
        hf_reachable=hf_reachable,
        blockers=blockers,
        warnings=warnings,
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

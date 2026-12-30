"""v0.2.0 tests: VRAM/CU estimator, new LLM recipes, zero-Docker CLI doctor & key bootstrap."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from gpu_boats.app import create_app
from gpu_boats.cli import _collect_doctor_report, _ensure_local_bootstrap_key
from gpu_boats.config import Settings
from gpu_boats.estimator import estimate_model_fit, fetch_hf_model_metadata, list_model_presets
from gpu_boats.models import EstimateFitRequest
from gpu_boats.providers.mock import MockProvider
from gpu_boats.templates import TemplateRegistry, TemplateValidationError

REPO_TEMPLATES = Path(__file__).resolve().parent.parent / "templates"


@pytest.mark.asyncio
async def test_estimator_presets_t4_fp8_block_and_hf_mock_transport() -> None:
    presets = list_model_presets()
    assert len(presets) >= 66
    preset_ids = {p.id for p in presets}
    for required_id in (
        "BAAI/bge-m3",
        "google/embeddinggemma-2",
        "mistralai/Mistral-Multimodal-Embed-1B",
        "LiquidAI/LFM3-1.7B",
        "microsoft/Phi-4-mini-instruct",
        "HuggingFaceTB/SmolLM3-3B",
        "mistralai/Ministral-3-8B-Instruct-2512",
        "strata-engine/Qwen4-35B-A3B-Strata",
        "Nanbeige/Nanbeige4.3-3B",
        "openbmb/MiniCPM5-15B-A2.5B",
        "thinkingmachines/Inkling-2-Mini",
        "google/gemma-4-31B-it",
        "openai/gpt-oss-120b",
        "tencent/Hy-MT3-7B",
        "Qwen/Qwen-Image-2.1",
        "Qwen/Qwen-Image-2.1-Turbo",
        "Tongyi-MAI/Z-Image-Turbo",
        "black-forest-labs/FLUX.2-klein-4B",
        "black-forest-labs/flux-3-image-klein",
        "black-forest-labs/FLUX.2-dev",
        "MiniMaxAI/MiniMax-H3-Image",
        "ideogram-ai/Ideogram-4.6-dev",
        "krea/Krea-2-Turbo",
        "HiDream-ai/HiDream-O1-Image",
        "zai-org/GLM-Image",
        "inclusionAI/Ming-Image-0.2-Design",
        "inclusionAI/Ming-Image-0.2-Design-Layer",
        "baidu/Unlimited-SVG",
        "zai-org/GLM-OCR",
        "deepseek-ai/DeepSeek-OCR-2",
        "CohereLabs/cohere-transcribe-2.0",
        "Qwen/Qwen3-ASR-1.7B",
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "hexgrad/Kokoro-82M",
        "MiniMaxAI/MiniMax-Music3",
        "ACE-Music/Ace-Step1.5",
        "Wan-AI/Wan2.2-TI2V-5B",
        "Systran/faster-whisper-large-v3",
        "jdopensource/JoyAI-VL-Interaction",
        "openbmb/MiniCPM-o-4_5",
        "OpenMOSS-Team/MOSS-VL-Realtime",
        "inclusionAI/Realtime-Venus",
        "Gander-Omni/Gander",
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    ):
        assert required_id in preset_ids

    # Real-Time Interactive & Omni-Modal presets check
    res_joyai = await estimate_model_fit(
        EstimateFitRequest(
            model_id="jdopensource/JoyAI-VL-Interaction",
            quantization="fp8",
            task_type="llm",
            estimated_minutes=15,
            fetch_hf=False,
        )
    )
    assert res_joyai.source == "preset"
    assert res_joyai.recommended_accelerator == "L4"

    res_minicpm_q4 = await estimate_model_fit(
        EstimateFitRequest(
            model_id="openbmb/MiniCPM-o-4_5",
            quantization="awq-4bit",
            task_type="llm",
            estimated_minutes=15,
            fetch_hf=False,
        )
    )
    assert res_minicpm_q4.recommended_accelerator == "T4"

    res_minicpm_bf16 = await estimate_model_fit(
        EstimateFitRequest(
            model_id="openbmb/MiniCPM-o-4_5",
            quantization="bf16",
            task_type="llm",
            estimated_minutes=15,
            fetch_hf=False,
        )
    )
    assert res_minicpm_bf16.recommended_accelerator == "A100"

    res_moss = await estimate_model_fit(
        EstimateFitRequest(
            model_id="OpenMOSS-Team/MOSS-VL-Realtime",
            quantization="fp8",
            task_type="llm",
            estimated_minutes=15,
            fetch_hf=False,
        )
    )
    assert res_moss.recommended_accelerator == "L4"

    for a100_omni_id, omni_quant in (
        ("inclusionAI/Realtime-Venus", "bf16"),
        ("Gander-Omni/Gander", "bf16"),
    ):
        res_omni = await estimate_model_fit(
            EstimateFitRequest(
                model_id=a100_omni_id,
                quantization=omni_quant,
                task_type="llm",
                estimated_minutes=15,
                fetch_hf=False,
            )
        )
        assert res_omni.source == "preset"
        assert res_omni.recommended_accelerator == "A100"

    res_q3_omni = await estimate_model_fit(
        EstimateFitRequest(
            model_id="Qwen/Qwen3-Omni-30B-A3B-Instruct",
            quantization="fp8",
            task_type="llm",
            estimated_minutes=15,
            fetch_hf=False,
        )
    )
    assert res_q3_omni.source == "preset"
    assert res_q3_omni.recommended_accelerator == "G4"

    # Burst A100 (80GB) / G4 (96GB) recommendations
    res_g4_img = await estimate_model_fit(
        EstimateFitRequest(
            model_id="MiniMaxAI/MiniMax-H3-Image",
            quantization="bf16",
            task_type="ocr",
            estimated_minutes=15,
            fetch_hf=False,
        )
    )
    assert res_g4_img.recommended_accelerator in ("A100", "G4")
    assert any(
        a.accelerator == "G4" and a.status in ("fits", "recommended")
        for a in res_g4_img.accelerators
    )

    res_g4_120b = await estimate_model_fit(
        EstimateFitRequest(
            model_id="openai/gpt-oss-120b",
            quantization="awq-4bit",
            task_type="llm",
            estimated_minutes=15,
            fetch_hf=False,
        )
    )
    assert res_g4_120b.recommended_accelerator in ("A100", "G4")
    assert any(
        a.accelerator == "G4" and a.status in ("fits", "recommended")
        for a in res_g4_120b.accelerators
    )

    # Strata/Magnitude tiered offload check: Qwen4-35B-A3B fits T4 (Compact) and L4 (Balanced)
    res_q4_compact = await estimate_model_fit(
        EstimateFitRequest(
            model_id="strata-engine/Qwen4-35B-A3B-Strata",
            quantization="awq-4bit",
            task_type="llm",
            estimated_minutes=30,
            fetch_hf=False,
        )
    )
    assert res_q4_compact.total_vram_gb == 11.49
    assert res_q4_compact.recommended_accelerator == "T4"

    res_q4_balanced = await estimate_model_fit(
        EstimateFitRequest(
            model_id="Qwen/Qwen4-35B-A3B",
            quantization="bf16",
            task_type="llm",
            estimated_minutes=30,
            fetch_hf=False,
        )
    )
    assert res_q4_balanced.total_vram_gb == 22.64
    assert res_q4_balanced.recommended_accelerator == "L4"

    # 1. Preset embedding model fits T4 easily
    res_emb = await estimate_model_fit(
        EstimateFitRequest(
            model_id="BAAI/bge-m3",
            quantization="fp16",
            task_type="embedding",
            estimated_minutes=30,
            fetch_hf=False,
        )
    )
    assert res_emb.source == "preset"
    assert res_emb.recommended_accelerator == "T4"
    assert res_emb.total_vram_gb < 16.0

    # 2. T4 lacks native FP8 & BF16 Tensor Cores -> incompatible_arch, recommends L4
    res_fp8 = await estimate_model_fit(
        EstimateFitRequest(
            model_id="Qwen/Qwen3-8B-AWQ",
            params_b=8.0,
            quantization="fp8",
            task_type="llm",
            context_length=4096,
            estimated_minutes=60,
            fetch_hf=False,
        )
    )
    t4_fit = next(a for a in res_fp8.accelerators if a.accelerator == "T4")
    assert t4_fit.status == "incompatible_arch"
    assert res_fp8.recommended_accelerator == "L4"

    res_bf16 = await estimate_model_fit(
        EstimateFitRequest(
            model_id="Qwen/Qwen3-8B-AWQ",
            params_b=8.0,
            quantization="bf16",
            task_type="llm",
            context_length=4096,
            estimated_minutes=60,
            fetch_hf=False,
        )
    )
    t4_bf16 = next(a for a in res_bf16.accelerators if a.accelerator == "T4")
    assert t4_bf16.status == "incompatible_arch"
    assert res_bf16.recommended_accelerator == "L4"

    # 3. 35B class model via mocked HF Hub API (zero network)
    def _hf_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "huggingface.co"
        if request.url.path == "/api/models/Qwen/Qwen4-35B-Instruct":
            return httpx.Response(
                200,
                json={"sha": "abcdef123456", "safetensors": {"total": 35_000_000_000}},
            )
        if request.url.path == "/Qwen/Qwen4-35B-Instruct/raw/main/config.json":
            return httpx.Response(
                200,
                json={
                    "num_hidden_layers": 64,
                    "num_attention_heads": 64,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                },
            )
        return httpx.Response(404)

    res_35b = await estimate_model_fit(
        EstimateFitRequest(
            model_id="Qwen/Qwen4-35B-Instruct",
            quantization="awq-4bit",
            task_type="llm",
            context_length=4096,
            estimated_minutes=30,
            fetch_hf=True,
        ),
        transport=httpx.MockTransport(_hf_handler),
    )
    assert res_35b.source == "hf_hub"
    assert res_35b.params_b == 35.0
    assert res_35b.detected_revision == "abcdef123456"
    assert res_35b.recommended_accelerator in {"A100", "G4", "H100"}

    # 4. Invalid repo_id blocked before any HTTP call
    with pytest.raises(ValueError, match="Invalid Hugging Face model_id"):
        await fetch_hf_model_metadata("http://127.0.0.1/evil")


def test_v0_2_llm_recipes_and_rest_estimator_endpoints(tmp_path: Path) -> None:
    reg = TemplateRegistry(REPO_TEMPLATES)
    assert reg.reload() == 15
    assert reg.get("translation-batch") is not None
    assert reg.get("image-design-gen") is not None
    assert reg.get("omni-realtime-eval") is not None

    llm_batch = reg.get("llm-batch-inference")
    assert llm_batch is not None
    validated = llm_batch.validate_params(
        {"model_name": "Qwen/Qwen3-8B-AWQ", "quantization": "awq"}
    )
    assert validated["quantization"] == "awq"
    with pytest.raises(TemplateValidationError):
        llm_batch.validate_params({"model_name": "Qwen/Qwen3-8B-AWQ", "trust_remote_code": True})

    arena = reg.get("llm-eval-arena")
    assert arena is not None
    arena.validate_params(
        {"model_a": "Qwen/Qwen3-8B-AWQ", "model_b": "Qwen/Qwen2.5-7B-Instruct-AWQ"}
    )

    admin_key = "gb_v02admin_supersecretbootstrapkey020202"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "shm",
        provider_mode="mock",
        templates_dir=REPO_TEMPLATES,
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    with TestClient(app) as client:
        hdr = {"Authorization": f"Bearer {admin_key}"}
        r_pre = client.get("/api/v1/estimator/presets", headers=hdr)
        assert r_pre.status_code == 200
        assert len(r_pre.json()) >= 5

        r_chk = client.post(
            "/api/v1/estimator/check",
            headers=hdr,
            json={
                "model_id": "Qwen/Qwen3-32B-AWQ",
                "quantization": "awq-4bit",
                "task_type": "llm",
                "context_length": 4096,
                "estimated_minutes": 30,
                "fetch_hf": False,
            },
        )
        assert r_chk.status_code == 200
        body = r_chk.json()
        assert body["source"] == "preset"
        assert body["recommended_accelerator"] is not None


def test_zero_docker_doctor_and_bootstrap_key(tmp_path: Path) -> None:
    data_dir = tmp_path / "local-casa"
    k1, created1 = _ensure_local_bootstrap_key(data_dir)
    assert created1 is True
    assert k1.startswith("gb_local000_")
    key_file = data_dir / ".bootstrap_api_key"
    assert (os.stat(key_file).st_mode & 0o777) == 0o600

    k2, created2 = _ensure_local_bootstrap_key(data_dir)
    assert created2 is False
    assert k2 == k1

    report = _collect_doctor_report(data_dir)
    assert "python_version" in report
    assert "colab_cli" in report
    assert isinstance(json.dumps(report), str)

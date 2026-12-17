"""Unit tests for `capability="image"` endpoint preflight and routing."""

from __future__ import annotations

import httpx
import pytest

from gpu_boats.estimator import preflight_endpoint_model
from gpu_boats.models import EndpointPreflightRequest


@pytest.mark.asyncio
async def test_preflight_curated_image_presets_across_t4_l4_a100() -> None:
    # WAI-ANIMA on T4 and L4 -> compatible, routes to comfyui
    pf_anima = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="wai-anima",
            capability="image",
            accelerator="T4",
            engine="auto",
        )
    )
    assert pf_anima.status == "compatible"
    assert pf_anima.resolved_engine == "comfyui"
    assert pf_anima.blockers == []
    assert pf_anima.vram_breakdown is not None

    # Qwen-Image 2.1 on T4 -> risky lowvram warning (can_trial_deploy=True)
    pf_qwen_t4 = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="qwen-image-2.1",
            capability="image",
            accelerator="T4",
            engine="auto",
        )
    )
    assert pf_qwen_t4.status == "warning"
    assert pf_qwen_t4.verification_status == "risky"
    assert pf_qwen_t4.can_trial_deploy is True
    assert any(r.code == "IMAGE_T4_LOWVRAM_RISK" for r in pf_qwen_t4.risks)

    # Qwen-Image 2.1 on L4 -> compatible
    pf_qwen_l4 = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="Qwen/Qwen-Image-2.1",
            capability="image",
            accelerator="L4",
            engine="auto",
        )
    )
    assert pf_qwen_l4.status == "compatible"
    assert pf_qwen_l4.resolved_engine == "comfyui"
    assert pf_qwen_l4.risks == []


@pytest.mark.asyncio
async def test_preflight_image_rejects_llm_repo_and_wrong_engine() -> None:
    def _mock_hf(request: httpx.Request) -> httpx.Response:
        if "/api/models/" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "id": "Qwen/Qwen2.5-7B-Instruct",
                    "pipeline_tag": "text-generation",
                    "siblings": [{"rfilename": "config.json"}],
                },
            )
        if "config.json" in str(request.url):
            return httpx.Response(200, json={"architectures": ["Qwen2ForCausalLM"]})
        return httpx.Response(404)

    pf_mismatch = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="Qwen/Qwen2.5-7B-Instruct",
            capability="image",
            accelerator="L4",
            engine="auto",
        ),
        transport=httpx.MockTransport(_mock_hf),
    )
    assert pf_mismatch.status == "incompatible"
    assert any(b.code == "CAPABILITY_MODEL_MISMATCH" for b in pf_mismatch.blockers)

    pf_wrong_engine = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="wai-anima",
            capability="image",
            accelerator="L4",
            engine="vllm",
        )
    )
    assert pf_wrong_engine.status == "incompatible"
    assert any(b.code == "CAPABILITY_MODEL_MISMATCH" for b in pf_wrong_engine.blockers)

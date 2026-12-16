"""Phase 2 tests: declarative templates, artifact upload/download/SHA256, and account unfreeze."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.providers.mock import MockProvider
from gpu_boats.templates import (
    TemplateBudgetError,
    TemplateRegistry,
    TemplateValidationError,
)

REPO_TEMPLATES = Path(__file__).resolve().parent.parent / "templates"


def test_template_registry_and_security_guards() -> None:
    reg = TemplateRegistry(REPO_TEMPLATES)
    count = reg.reload()
    assert count == 15
    names = {t.name for t in reg.list_templates()}
    assert names == {
        "gpu-smoke-test",
        "embedding-batch",
        "rerank-batch",
        "whisper-transcription",
        "ocr-pdf-parsing",
        "embedding-benchmark",
        "llm-batch-inference",
        "llm-eval-arena",
        "translation-batch",
        "image-design-gen",
        "moe-tiered-inference",
        "tts-batch",
        "music-gen-batch",
        "video-gen-batch",
        "omni-realtime-eval",
    }

    emb = reg.get("embedding-batch")
    assert emb is not None
    assert len(emb.info.content_sha256) == 64

    # Reject trust_remote_code=True
    with pytest.raises(TemplateValidationError):
        emb.validate_params({"model_name": "BAAI/bge-m3", "trust_remote_code": True})

    # Reject missing required model_name
    with pytest.raises(TemplateValidationError):
        emb.validate_params({"batch_size": 16})

    # Reject CU budget overflow
    with pytest.raises(TemplateBudgetError):
        emb.estimate_cu("A100", 3600, max_cu_budget=1.0)

    # Reject unconfigured accelerator rate (fail-closed)
    with pytest.raises(TemplateValidationError):
        emb.estimate_cu("H100", 60, max_cu_budget=10.0)

    # Rerank template validation
    rerank = reg.get("rerank-batch")
    assert rerank is not None
    rerank.validate_params({"model_name": "BAAI/bge-reranker-v2-m3", "top_k": 5})

    # Tiered MoE (Strata / Magnitude) & TTS templates validation
    moe = reg.get("moe-tiered-inference")
    assert moe is not None
    moe.validate_params(
        {
            "model_name": "strata-engine/Qwen4-35B-A3B-Strata",
            "engine": "strata",
            "pack": "balanced",
        }
    )
    tts = reg.get("tts-batch")
    assert tts is not None
    tts.validate_params({"model_name": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "voice": "default"})

    music = reg.get("music-gen-batch")
    assert music is not None
    music.validate_params({"model_name": "ACE-Music/Ace-Step1.5", "duration_seconds": 30})
    video = reg.get("video-gen-batch")
    assert video is not None
    video.validate_params({"model_name": "Wan-AI/Wan2.2-TI2V-5B", "num_frames": 49})
    omni = reg.get("omni-realtime-eval")
    assert omni is not None
    omni.validate_params(
        {
            "model_name": "jdopensource/JoyAI-VL-Interaction",
            "quantization": "fp8",
            "dtype": "bfloat16",
            "decision_mode": "tutor_proactive",
            "history_turns": 3,
            "max_frames": 16,
            "max_model_len": 8192,
        }
    )
    with pytest.raises(TemplateValidationError):
        omni.validate_params(
            {"model_name": "jdopensource/JoyAI-VL-Interaction", "trust_remote_code": True}
        )
    # P1-2: external-runtime models rejected fail-closed BEFORE GPU boot
    for ext_model in (
        "openbmb/MiniCPM-o-4_5",
        "OpenMOSS-Team/MOSS-VL-Realtime",
        "inclusionAI/Realtime-Venus",
        "Gander-Omni/Gander",
    ):
        with pytest.raises(TemplateValidationError, match="cannot run in omni-realtime-eval"):
            omni.validate_params({"model_name": ext_model})
    # P2-2: AWQ quantization requires AWQ checkpoint repo
    with pytest.raises(TemplateValidationError, match="AWQ-quantized"):
        omni.validate_params(
            {"model_name": "Qwen/Qwen3-Omni-30B-A3B-Instruct", "quantization": "awq"}
        )
    # Unimplemented runtime_profile field rejected by additionalProperties=false
    with pytest.raises(TemplateValidationError):
        omni.validate_params(
            {"model_name": "jdopensource/JoyAI-VL-Interaction", "runtime_profile": "sglang-omni"}
        )


def test_template_run_downloads_output_artifacts_and_unfreeze(tmp_path: Path) -> None:
    admin_key = "gb_p2admin0_supersecretbootstrapkey999999"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "shm",
        provider_mode="mock",
        templates_dir=REPO_TEMPLATES,
        bootstrap_api_key=admin_key,
        poll_interval_seconds=0.05,
        max_artifact_bytes=1024,
    )
    provider = MockProvider(cfg.log_dir, create_delay=0.01, exec_delay=0.02)
    app = create_app(cfg, provider=provider, start_scheduler=True)

    with TestClient(app) as client:
        hdr = {"Authorization": f"Bearer {admin_key}"}

        # 1. List templates via REST
        r_tpls = client.get("/api/v1/templates", headers=hdr)
        assert r_tpls.status_code == 200
        assert len(r_tpls.json()) == 15

        # 2. Create account
        assert (
            client.post(
                "/api/v1/accounts",
                headers=hdr,
                json={"id": "acc-1", "label": "Primary"},
            ).status_code
            == 201
        )

        # 3. Upload staged input file & run embedding-batch template via REST
        r_stage = client.post(
            "/api/v1/uploads",
            headers=hdr,
            files={"file": ("input.jsonl", b'{"id":"1","text":"hello"}\n', "application/jsonl")},
        )
        assert r_stage.status_code == 201
        staged_id = r_stage.json()["id"]

        r_run = client.post(
            "/api/v1/templates/embedding-batch/run",
            headers=hdr,
            json={
                "account_id": "acc-1",
                "idempotency_key": "tpl-emb-001",
                "accelerator": "T4",
                "params": {"model_name": "BAAI/bge-small-zh-v1.5", "batch_size": 8},
                "timeout_seconds": 300,
                "max_cu_budget": 1.0,
                "input_artifact_ids": [staged_id],
            },
        )
        assert r_run.status_code == 202
        job_id = r_run.json()["id"]

        # Wait for job completion + automatic output artifact download
        status = ""
        for _ in range(50):
            status = client.get(f"/api/v1/jobs/{job_id}", headers=hdr).json()["status"]
            if status == "succeeded":
                break
            asyncio.run(asyncio.sleep(0.05))
        assert status == "succeeded"

        # 4. Verify output artifacts downloaded, hashed, and downloadable
        r_arts = client.get(f"/api/v1/jobs/{job_id}/artifacts", headers=hdr)
        assert r_arts.status_code == 200
        arts = r_arts.json()
        assert {a["filename"] for a in arts} == {"manifest.json", "embeddings.jsonl"}
        for art in arts:
            assert art["direction"] == "output"
            r_dl = client.get(f"/api/v1/artifacts/{art['id']}/download", headers=hdr)
            assert r_dl.status_code == 200
            assert hashlib.sha256(r_dl.content).hexdigest() == art["sha256"]

        # 5. Upload input artifact + reject oversized (413)
        r_up = client.post(
            f"/api/v1/jobs/{job_id}/artifacts",
            headers=hdr,
            files={"file": ("input.jsonl", b'{"id":"1","text":"hi"}\n', "application/jsonl")},
        )
        assert r_up.status_code == 201
        assert r_up.json()["direction"] == "input"

        r_big = client.post(
            f"/api/v1/jobs/{job_id}/artifacts",
            headers=hdr,
            files={"file": ("big.bin", b"x" * 2048, "application/octet-stream")},
        )
        assert r_big.status_code == 413

        # 6. Admin unfreeze rejected if active remote session exists (409), succeeds when clean
        provider.inject_external_session("acc-1", "m-s-still-running-1")
        r_blocked = client.post("/api/v1/accounts/acc-1/unfreeze", headers=hdr)
        assert r_blocked.status_code == 409
        assert r_blocked.json()["error_code"] == "ACCOUNT_HAS_ACTIVE_SESSIONS"
        asyncio.run(provider.stop_runtime("acc-1", "m-s-still-running-1"))

        r_unfreeze = client.post("/api/v1/accounts/acc-1/unfreeze", headers=hdr)
        assert r_unfreeze.status_code == 200
        assert r_unfreeze.json()["status"] == "active"

"""Unit & integration tests for GGUF probing, multi-backend routing, VRAM ledger, and llama.cpp."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import aiosqlite
import httpx
import pytest
from pydantic import ValidationError

from gpu_boats.config import Settings
from gpu_boats.endpoints import EndpointManager
from gpu_boats.estimator import preflight_endpoint_model
from gpu_boats.gguf_probe import (
    extract_gguf_quant_type,
    group_gguf_repository_files,
    parse_gguf_header_bytes,
)
from gpu_boats.models import (
    CreateAccountRequest,
    CreateEndpointRequest,
    EndpointPreflightRequest,
    LlamaCppEngineConfig,
    UpdateEndpointRequest,
)
from gpu_boats.providers import MockProvider, ProviderRegistry
from gpu_boats.scheduler import Scheduler
from gpu_boats.security import CredentialVault
from gpu_boats.services import ControlPlaneServices, ServiceError
from gpu_boats.storage import Storage
from gpu_boats.templates import TemplateRegistry


def _build_synthetic_gguf_header(
    *,
    architecture: str = "hunyuan-dense",
    layers: int = 32,
    ctx_len: int = 262144,
    hidden_size: int = 4096,
    heads: int = 32,
    kv_heads: int = 8,
    key_len: int = 128,
    chat_template: str | None = "{% for m in messages %}{{ m.content }}{% endfor %}",
    file_type: int = 15,
) -> bytes:
    """Build a valid minimal GGUF v3 binary header for deterministic parser testing."""
    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, architecture),
        ("general.type", 8, "model"),
        ("general.file_type", 4, file_type),
        (f"{architecture}.block_count", 4, layers),
        (f"{architecture}.context_length", 4, ctx_len),
        (f"{architecture}.embedding_length", 4, hidden_size),
        (f"{architecture}.attention.head_count", 4, heads),
        (f"{architecture}.attention.head_count_kv", 4, kv_heads),
        (f"{architecture}.attention.key_length", 4, key_len),
        (f"{architecture}.attention.value_length", 4, key_len),
    ]
    if chat_template is not None:
        kvs.append(("tokenizer.chat_template", 8, chat_template))

    out = bytearray()
    out.extend(b"GGUF")
    out.extend(struct.pack("<IQQ", 3, 354, len(kvs)))
    for k, vt, val in kvs:
        kb = k.encode("utf-8")
        out.extend(struct.pack("<Q", len(kb)))
        out.extend(kb)
        out.extend(struct.pack("<I", vt))
        if vt == 8:
            vb = str(val).encode("utf-8")
            out.extend(struct.pack("<Q", len(vb)))
            out.extend(vb)
        elif vt == 4:
            out.extend(struct.pack("<I", int(val)))
    return bytes(out)


def test_models_llamacpp_config_and_safe_model_file() -> None:
    cfg = LlamaCppEngineConfig(
        n_gpu_layers=-1,
        parallel_slots=2,
        batch_size=512,
        ubatch_size=1024,  # clamped to batch_size
        kv_cache_type="q8_0",
        flash_attn=True,
    )
    assert cfg.ubatch_size == 512

    req = CreateEndpointRequest(
        id="ep-hymt-gguf",
        name="Hy-MT3 7B GGUF",
        capability="llm",
        engine="llamacpp",
        account_id="acc1",
        model_name="tencent/Hy-MT3-7B-GGUF",
        model_file="Hy-MT3-7B-Q4_K_M.gguf",
        engine_config={"n_gpu_layers": -1, "parallel_slots": 2, "kv_cache_type": "f16"},
    )
    assert req.engine == "llamacpp"
    assert req.model_file == "Hy-MT3-7B-Q4_K_M.gguf"
    assert req.engine_config is not None
    assert req.engine_config["parallel_slots"] == 2

    with pytest.raises(ValidationError):
        CreateEndpointRequest(
            id="ep-bad",
            name="Bad",
            capability="llm",
            account_id="acc1",
            model_name="tencent/Hy-MT3-7B-GGUF",
            model_file="../etc/passwd",
        )

    with pytest.raises(ValidationError):
        CreateEndpointRequest(
            id="ep-bad2",
            name="Bad2",
            capability="llm",
            account_id="acc1",
            model_name="tencent/Hy-MT3-7B-GGUF",
            model_file="/abs/path.gguf",
        )


def test_gguf_probe_quant_shards_aux_and_header_parser() -> None:
    assert extract_gguf_quant_type("Hy-MT3-7B-Q4_K_M.gguf") == "Q4_K_M"
    assert extract_gguf_quant_type("Hy-MT3-7B-Q8_0.gguf") == "Q8_0"
    assert extract_gguf_quant_type("Hy-MT3-7B-IQ2.gguf") == "IQ2"
    assert extract_gguf_quant_type("Q5_K_M/model-00001-of-00002.gguf") == "Q5_K_M"

    siblings = [
        {"rfilename": "Hy-MT3-7B-Q4_K_M.gguf", "size": 5_145_531_232, "lfs": {"oid": "a" * 64}},
        {"rfilename": "mmproj-model-f16.gguf", "size": 600_000_000},
        {"rfilename": "imatrix.gguf", "size": 12_000_000},
        {"rfilename": "Model-Q6_K-00001-of-00002.gguf", "size": 3_000_000_000},
        {"rfilename": "Model-Q6_K-00002-of-00002.gguf", "size": 3_200_000_000},
        {"rfilename": "Broken-Q8_0-00001-of-00003.gguf", "size": 2_500_000_000},
        {"rfilename": "Broken-Q8_0-00003-of-00003.gguf", "size": 2_500_000_000},
    ]
    variants, aux = group_gguf_repository_files(siblings)
    assert len(aux) == 2
    assert {a.kind for a in aux} == {"mmproj", "imatrix"}

    by_file = {v.model_file: v for v in variants}
    assert by_file["Hy-MT3-7B-Q4_K_M.gguf"].shard_count == 1
    assert by_file["Hy-MT3-7B-Q4_K_M.gguf"].sha256 == "a" * 64

    sharded = by_file["Model-Q6_K-00001-of-00002.gguf"]
    assert sharded.shard_count == 2
    assert sharded.shards_complete is True
    assert sharded.total_size_bytes == 6_200_000_000
    assert len(sharded.shard_files) == 2

    broken = by_file["Broken-Q8_0-00001-of-00003.gguf"]
    assert broken.shards_complete is False
    assert broken.missing_shards == [2]

    header_bytes = _build_synthetic_gguf_header()
    parsed = parse_gguf_header_bytes(header_bytes)
    assert parsed["architecture"] == "hunyuan-dense"
    assert parsed["num_hidden_layers"] == 32
    assert parsed["num_key_value_heads"] == 8
    assert parsed["head_dim"] == 128
    assert parsed["max_position_embeddings"] == 262144
    assert parsed["has_chat_template"] is True


@pytest.mark.asyncio
async def test_storage_v3_to_v4_migration_preserves_existing_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v3.db"
    # Seed a v3 schema database lacking 'llamacpp', model_file, and engine_config_json
    async with aiosqlite.connect(str(db_path)) as conn:
        await conn.executescript(
            """
            CREATE TABLE accounts (
                id TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                label TEXT NOT NULL,
                email TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                frozen_provider_mode TEXT,
                freeze_epoch INTEGER NOT NULL DEFAULT 0,
                cu_balance REAL,
                billing_unit TEXT,
                voucher_balance REAL,
                max_monthly_cu REAL,
                created_at INTEGER NOT NULL
            );
            INSERT INTO accounts (id, provider, label, status, created_at)
            VALUES ('acc-v3', 'mock', 'Legacy', 'active', 1000);
            CREATE TABLE model_endpoints (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                capability TEXT NOT NULL CHECK(capability IN ('embedding','rerank','llm')),
                engine TEXT NOT NULL DEFAULT 'auto'
                    CHECK(engine IN ('auto','vllm','strata','magnitude')),
                account_id TEXT NOT NULL REFERENCES accounts(id),
                model_name TEXT NOT NULL,
                model_revision TEXT,
                quantization TEXT NOT NULL DEFAULT 'auto',
                accelerator TEXT NOT NULL DEFAULT 'T4',
                idle_ttl_seconds INTEGER NOT NULL DEFAULT 300
                    CHECK(idle_ttl_seconds BETWEEN 60 AND 7200),
                max_session_seconds INTEGER NOT NULL DEFAULT 3600
                    CHECK(max_session_seconds BETWEEN 300 AND 7200),
                max_daily_cu REAL NOT NULL DEFAULT 5.0,
                lifecycle_mode TEXT NOT NULL DEFAULT 'scale_to_zero'
                    CHECK(lifecycle_mode IN ('scale_to_zero','always_on')),
                keep_warm_active INTEGER NOT NULL DEFAULT 0,
                pause_reason TEXT,
                max_model_len INTEGER,
                daily_estimated_cu REAL NOT NULL DEFAULT 0.0,
                daily_cu_date TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL DEFAULT 'sleeping' CHECK(state IN (
                    'sleeping','warming','warm','draining','stopping','error'
                )),
                lease_epoch INTEGER NOT NULL DEFAULT 0,
                provider_runtime_id TEXT,
                session_name TEXT,
                provider_mode TEXT NOT NULL DEFAULT 'live',
                worker_port INTEGER NOT NULL DEFAULT 18491,
                warmed_at INTEGER,
                last_invoked_at INTEGER,
                last_health_at INTEGER,
                last_keepalive_at INTEGER,
                health_failures INTEGER NOT NULL DEFAULT 0,
                rewake_attempts INTEGER NOT NULL DEFAULT 0,
                next_rewake_at INTEGER,
                last_error TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                UNIQUE(account_id, name)
            );
            INSERT INTO model_endpoints (
                id, name, capability, engine, account_id, model_name, quantization,
                accelerator, created_at, updated_at
            ) VALUES (
                'ep-legacy', 'Legacy vLLM', 'llm', 'vllm', 'acc-v3',
                'tencent/Hy-MT3-1.8B', 'fp16', 'T4', 1000, 1000
            );
            """
        )
        await conn.commit()

    storage = Storage(db_path)
    await storage.open()
    try:
        legacy = await storage.get_endpoint("ep-legacy")
        assert legacy is not None
        assert legacy.engine == "vllm"
        assert legacy.model_file is None
        assert legacy.engine_config == {}

        created = await storage.create_endpoint(
            endpoint_id="ep-gguf-new",
            name="Hy-MT3 GGUF",
            capability="llm",
            engine="llamacpp",
            account_id="acc-v3",
            model_name="tencent/Hy-MT3-7B-GGUF",
            model_revision="4447cb3fa166b0a9b7219fe942a7fa979ac46423",
            model_file="Hy-MT3-7B-Q4_K_M.gguf",
            quantization="auto",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
            lifecycle_mode="always_on",
            max_model_len=8192,
            engine_config={"n_gpu_layers": -1, "parallel_slots": 2, "kv_cache_type": "f16"},
        )
        assert created.engine == "llamacpp"
        assert created.model_file == "Hy-MT3-7B-Q4_K_M.gguf"
        assert created.engine_config["parallel_slots"] == 2
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_preflight_hy_mt3_7b_gguf_and_multi_format_and_risk_guardrails(
    tmp_path: Path,
) -> None:
    header_hunyuan = _build_synthetic_gguf_header(
        architecture="hunyuan-dense",
        layers=32,
        ctx_len=262144,
        hidden_size=4096,
        heads=32,
        kv_heads=8,
        key_len=128,
    )
    header_unknown = _build_synthetic_gguf_header(architecture="brandnew-arch-2027", layers=32)

    def _hf_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in (
            "/api/models/tencent/Hy-MT3-7B-GGUF",
            "/api/models/tencent/Hy-MT3-7B-GGUF/revision/4447cb3fa166b0a9b7219fe942a7fa979ac46423",
        ):
            return httpx.Response(
                200,
                json={
                    "id": "tencent/Hy-MT3-7B-GGUF",
                    "sha": "4447cb3fa166b0a9b7219fe942a7fa979ac46423",
                    "gated": False,
                    "gguf": {
                        "total": 7_504_568_320,
                        "architecture": "hunyuan-dense",
                        "context_length": 262144,
                        "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
                    },
                    "siblings": [
                        {"rfilename": "Hy-MT3-7B-IQ2.gguf", "size": 3_868_365_664},
                        {"rfilename": "Hy-MT3-7B-Q4_K_M.gguf", "size": 5_145_531_232},
                        {"rfilename": "Hy-MT3-7B-Q8_0.gguf", "size": 8_725_748_608},
                        {"rfilename": "imatrix.gguf", "size": 12_000_000},
                    ],
                },
            )
        if path.startswith("/tencent/Hy-MT3-7B-GGUF/resolve/") and path.endswith(".gguf"):
            return httpx.Response(206, content=header_hunyuan)
        if path == "/api/models/org/small-st-3b":
            return httpx.Response(
                200,
                json={
                    "id": "org/small-st-3b",
                    "sha": "bead5678",
                    "gated": False,
                    "siblings": [{"rfilename": "model.safetensors", "size": 3_200_000_000}],
                    "safetensors": {"total": 1_600_000_000, "parameters": {"F16": 1_600_000_000}},
                },
            )
        if path == "/org/small-st-3b/raw/main/config.json":
            return httpx.Response(
                200,
                json={
                    "architectures": ["Qwen2ForCausalLM"],
                    "num_hidden_layers": 24,
                    "num_key_value_heads": 4,
                    "hidden_size": 2048,
                    "max_position_embeddings": 32768,
                },
            )
        if path == "/api/models/org/multi-format-7b":
            return httpx.Response(
                200,
                json={
                    "id": "org/multi-format-7b",
                    "sha": "deadbeef",
                    "gated": False,
                    "siblings": [
                        {"rfilename": "model.safetensors", "size": 15_000_000_000},
                        {"rfilename": "model-Q4_K_M.gguf", "size": 4_900_000_000},
                    ],
                    "safetensors": {"total": 7_500_000_000, "parameters": {"BF16": 7_500_000_000}},
                },
            )
        if path == "/org/multi-format-7b/raw/main/config.json":
            return httpx.Response(
                200,
                json={
                    "architectures": ["Qwen2ForCausalLM"],
                    "num_hidden_layers": 28,
                    "num_key_value_heads": 4,
                    "head_dim": 128,
                    "max_position_embeddings": 32768,
                    "torch_dtype": "bfloat16",
                },
            )
        if path == "/api/models/org/unknown-arch-gguf":
            return httpx.Response(
                200,
                json={
                    "id": "org/unknown-arch-gguf",
                    "sha": "cafe1234",
                    "gated": False,
                    "siblings": [{"rfilename": "model-Q4_K_M.gguf", "size": 4_500_000_000}],
                },
            )
        if path.startswith("/org/unknown-arch-gguf/resolve/"):
            return httpx.Response(206, content=header_unknown)
        if path == "/api/models/org/huge-14b-gguf":
            return httpx.Response(
                200,
                json={
                    "id": "org/huge-14b-gguf",
                    "sha": "feed5678",
                    "gated": False,
                    "siblings": [
                        {"rfilename": "huge-Q4_K_M.gguf", "size": 9_200_000_000},
                        {"rfilename": "huge-F16.gguf", "size": 28_000_000_000},
                    ],
                },
            )
        if path.startswith("/org/huge-14b-gguf/resolve/"):
            return httpx.Response(206, content=header_hunyuan)
        return httpx.Response(404)

    transport = httpx.MockTransport(_hf_handler)

    # 1) Hy-MT3-7B-GGUF auto-routes to llamacpp, picks Q4_K_M balanced, realistic VRAM, T4 tiers
    pf = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="tencent/Hy-MT3-7B-GGUF",
            capability="llm",
            accelerator="T4",
            engine="auto",
        ),
        transport=transport,
    )
    assert pf.status != "incompatible"
    assert not pf.blockers
    assert pf.resolved_engine == "llamacpp"
    assert pf.routing_reason is not None and "llama.cpp" in pf.routing_reason
    assert pf.selected_model_file == "Hy-MT3-7B-Q4_K_M.gguf"
    assert pf.detected_revision == "4447cb3fa166b0a9b7219fe942a7fa979ac46423"
    assert pf.gguf_architecture == "hunyuan-dense"
    assert pf.has_chat_template is True
    # Q4_K_M & Q8_0 at pinned SHA 4447cb3f were live-verified on T4; IQ2 stays theoretical
    assert pf.verification_status == "verified"
    ver_by_file = {v.model_file: v.verification_status for v in pf.gguf_variants}
    assert ver_by_file["Hy-MT3-7B-Q4_K_M.gguf"] == "verified"
    assert ver_by_file["Hy-MT3-7B-Q8_0.gguf"] == "verified"
    assert ver_by_file["Hy-MT3-7B-IQ2.gguf"] == "theoretical"
    assert pf.vram_breakdown is not None
    assert 4.5 <= pf.vram_breakdown.weights_gpu_gb <= 5.0
    assert pf.vram_breakdown.total_vram_gb < 9.0
    assert pf.vram_breakdown.headroom_gb > 6.0
    assert len(pf.gguf_variants) == 3
    assert len(pf.auxiliary_files) == 1 and pf.auxiliary_files[0].kind == "imatrix"
    tiers = {r.tier: r for r in pf.t4_recommendations}
    assert tiers["speed"].model_file == "Hy-MT3-7B-IQ2.gguf"
    assert tiers["balanced"].model_file == "Hy-MT3-7B-Q4_K_M.gguf"
    assert tiers["quality"].model_file == "Hy-MT3-7B-Q8_0.gguf"

    # 2) Hy-MT3-7B-GGUF Q8_0 at 8192 ctx also fits T4 cleanly
    pf_q8 = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="tencent/Hy-MT3-7B-GGUF",
            model_file="Hy-MT3-7B-Q8_0.gguf",
            capability="llm",
            accelerator="T4",
            engine="auto",
            max_model_len=8192,
        ),
        transport=transport,
    )
    assert not pf_q8.blockers
    assert pf_q8.resolved_engine == "llamacpp"
    assert pf_q8.vram_breakdown is not None
    assert 8.0 <= pf_q8.vram_breakdown.weights_gpu_gb <= 8.3
    assert pf_q8.vram_breakdown.total_vram_gb < 12.5
    assert pf_q8.vram_breakdown.headroom_gb > 2.5

    # 3) Forcing vLLM on GGUF-only repo -> deterministic CAPABILITY_MODEL_MISMATCH
    pf_vllm_force = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="tencent/Hy-MT3-7B-GGUF",
            capability="llm",
            accelerator="T4",
            engine="vllm",
        ),
        transport=transport,
    )
    assert pf_vllm_force.status == "incompatible"
    assert any(b.code == "CAPABILITY_MODEL_MISMATCH" for b in pf_vllm_force.blockers)

    # 4) Multi-format repo: SafeTensors 7B OOMs on T4, so auto selects llamacpp GGUF
    pf_multi = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/multi-format-7b",
            capability="llm",
            accelerator="T4",
            engine="auto",
        ),
        transport=transport,
    )
    assert pf_multi.resolved_engine == "llamacpp"
    assert not pf_multi.blockers
    assert "gguf" in pf_multi.detected_formats and "safetensors" in pf_multi.detected_formats

    # 5) Huge F16 GGUF OOMs on T4 and returns concrete OOM suggestions + extreme recommendation
    pf_oom = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/huge-14b-gguf",
            model_file="huge-F16.gguf",
            capability="llm",
            accelerator="T4",
            engine="llamacpp",
        ),
        transport=transport,
    )
    assert pf_oom.status == "incompatible"
    assert any(b.code == "OOM" for b in pf_oom.blockers)
    assert len(pf_oom.oom_suggestions) >= 2
    assert any(r.tier == "extreme" and r.requires_risky_override for r in pf_oom.t4_recommendations)

    # 6) Service guardrails: risky needs opt-in, deterministic blockers never bypassed
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
    )
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)
        prov = MockProvider(cfg.log_dir)
        reg = ProviderRegistry({"mock": prov})
        ep_mgr = EndpointManager(cfg, storage, reg, vault=vault)
        sched = Scheduler(cfg, storage, reg)
        svc = ControlPlaneServices(
            cfg,
            storage,
            reg,
            sched,
            TemplateRegistry(Path("templates")),
            vault=vault,
            endpoints=ep_mgr,
        )
        svc._hf_transport = transport
        await svc.create_account(
            CreateAccountRequest(id="acc-t4", provider="mock", label="Mock Colab")
        )

        # Hard blocker cannot be bypassed even with allow_risky_deploy=True
        with pytest.raises(ServiceError) as exc_hard:
            await svc.create_endpoint(
                CreateEndpointRequest(
                    id="ep-bad-vllm",
                    name="Bad vLLM on GGUF",
                    capability="llm",
                    engine="vllm",
                    account_id="acc-t4",
                    model_name="tencent/Hy-MT3-7B-GGUF",
                    allow_risky_deploy=True,
                )
            )
        assert exc_hard.value.status_code == 422
        assert exc_hard.value.error_code == "CAPABILITY_MODEL_MISMATCH"

        # Non-deterministic risk requires explicit opt-in
        with pytest.raises(ServiceError) as exc_risk:
            await svc.create_endpoint(
                CreateEndpointRequest(
                    id="ep-risky-arch",
                    name="Risky Arch",
                    capability="llm",
                    engine="auto",
                    account_id="acc-t4",
                    model_name="org/unknown-arch-gguf",
                    allow_risky_deploy=False,
                )
            )
        assert exc_risk.value.status_code == 422
        assert exc_risk.value.error_code == "RISKY_DEPLOYMENT_CONFIRMATION_REQUIRED"

        # With allow_risky_deploy=True it succeeds and auto-pins engine, model_file, revision
        created_risky = await svc.create_endpoint(
            CreateEndpointRequest(
                id="ep-risky-arch",
                name="Risky Arch",
                capability="llm",
                engine="auto",
                account_id="acc-t4",
                model_name="org/unknown-arch-gguf",
                allow_risky_deploy=True,
            )
        )
        assert created_risky.engine == "llamacpp"
        assert created_risky.model_file == "model-Q4_K_M.gguf"
        assert created_risky.model_revision == "cafe1234"

        # Clean Hy-MT3-7B-GGUF creation auto-resolves llamacpp + Q4_K_M + revision
        created_hy = await svc.create_endpoint(
            CreateEndpointRequest(
                id="ep-hy-mt3-7b",
                name="Hy-MT3 7B GGUF",
                capability="llm",
                engine="auto",
                account_id="acc-t4",
                model_name="tencent/Hy-MT3-7B-GGUF",
                accelerator="T4",
                lifecycle_mode="always_on",
                max_daily_cu=50.0,
            )
        )
        assert created_hy.engine == "llamacpp"
        assert created_hy.model_file == "Hy-MT3-7B-Q4_K_M.gguf"
        assert created_hy.model_revision == "4447cb3fa166b0a9b7219fe942a7fa979ac46423"
        assert created_hy.max_model_len == 8192

        # PATCH switching model_file while sleeping refreshes authoritative shard & size metadata
        updated_hy = await svc.update_endpoint(
            "ep-hy-mt3-7b",
            UpdateEndpointRequest(model_file="Hy-MT3-7B-Q8_0.gguf", max_model_len=4096),
        )
        assert updated_hy.model_file == "Hy-MT3-7B-Q8_0.gguf"
        assert updated_hy.max_model_len == 4096
        assert updated_hy.engine_config["shard_files"] == ["Hy-MT3-7B-Q8_0.gguf"]
        assert updated_hy.engine_config["expected_size_bytes"] == 8_725_748_608

        # PATCH switching from llamacpp to vllm clears stale shard_files cleanly without 500
        switched_vllm = await svc.update_endpoint(
            "ep-hy-mt3-7b",
            UpdateEndpointRequest(
                engine="vllm",
                model_name="org/small-st-3b",
                quantization="fp16",
            ),
        )
        assert switched_vllm.engine == "vllm"
        assert switched_vllm.model_file is None
        assert "shard_files" not in switched_vllm.engine_config
    finally:
        await storage.close()


def test_llamacpp_worker_script_syntax_and_flags() -> None:
    from gpu_boats.endpoints import _build_remote_worker_script, _resolve_endpoint_engine
    from gpu_boats.models import ModelEndpointRecord

    ep = ModelEndpointRecord(
        id="ep-hymt3-7b",
        name="Hy-MT3 7B GGUF",
        capability="llm",
        engine="auto",
        account_id="acc1",
        model_name="tencent/Hy-MT3-7B-GGUF",
        model_revision="4447cb3fa166b0a9b7219fe942a7fa979ac46423",
        model_file="Hy-MT3-7B-Q4_K_M.gguf",
        quantization="auto",
        accelerator="T4",
        max_model_len=8192,
        engine_config={
            "n_gpu_layers": -1,
            "parallel_slots": 2,
            "batch_size": 512,
            "ubatch_size": 256,
            "kv_cache_type": "q8_0",
            "flash_attn": True,
            "shard_files": ["Hy-MT3-7B-Q4_K_M.gguf"],
            "expected_size_bytes": 5_145_531_232,
        },
        created_at=1000,
        updated_at=1000,
    )
    assert _resolve_endpoint_engine(ep) == "llamacpp"
    src = _build_remote_worker_script(ep)
    # Must compile cleanly as valid Python
    compile(src, "gpuboats_ep_worker.py", "exec")
    assert "ENGINE == 'llamacpp'" in src
    assert "--n-gpu-layers" in src
    assert "--ctx-size" in src
    assert "--parallel" in src
    assert "--cache-type-k" in src
    assert "--jinja" in src
    assert "--list-devices" in src
    assert "CMAKE_CUDA_ARCHITECTURES" in src
    assert "text/event-stream" in src
    assert "LLAMACPP_OOM" in src
    assert "b'GGUF'" in src


@pytest.mark.asyncio
async def test_vault_readonly_env_allows_concurrent_inference_and_persists_refresh(
    tmp_path: Path,
) -> None:
    import asyncio

    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    # Seed initial encrypted keyring blob
    async with vault.isolated_env("acc-conc") as (_rd, env):
        kf = Path(env["XDG_DATA_HOME"]) / "python_keyring" / "keyring_pass.cfg"
        kf.parent.mkdir(parents=True, exist_ok=True)
        kf.write_text("[oauth]\ntoken=initial-secret\n", encoding="utf-8")

    # Verify two concurrent isolated_readonly_env calls overlap simultaneously
    entered = asyncio.Event()
    both_inside = asyncio.Event()
    inside_count = 0

    async def _worker(refresh: bool) -> str:
        nonlocal inside_count
        async with vault.isolated_readonly_env("acc-conc") as (_rd, env):
            kf = Path(env["XDG_DATA_HOME"]) / "python_keyring" / "keyring_pass.cfg"
            content = kf.read_text(encoding="utf-8")
            inside_count += 1
            if inside_count == 1:
                entered.set()
                await asyncio.wait_for(both_inside.wait(), timeout=2.0)
            else:
                both_inside.set()
            if refresh:
                kf.write_text("[oauth]\ntoken=refreshed-secret\n", encoding="utf-8")
            return content

    c1, c2 = await asyncio.gather(_worker(False), _worker(True))
    assert "initial-secret" in c1 and "initial-secret" in c2

    # Verify refreshed token was safely merged back into encrypted vault
    async with vault.isolated_readonly_env("acc-conc") as (_rd, env):
        kf = Path(env["XDG_DATA_HOME"]) / "python_keyring" / "keyring_pass.cfg"
        assert "refreshed-secret" in kf.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_streaming_subprocess_no_stdout_disk_log_and_cancel(tmp_path: Path) -> None:
    import asyncio
    import sys

    from gpu_boats.providers._exec import run_sanitized_subprocess
    from gpu_boats.security import LogSanitizer

    seen: list[str] = []

    async def _on_line(line: str) -> None:
        seen.append(line.strip())

    log_dir = tmp_path / "logs"
    res = await run_sanitized_subprocess(
        [
            sys.executable,
            "-u",
            "-c",
            "print('GPUBOATS_SSE:{\"delta\":\"hello\"}', flush=True);"
            "print('GPUBOATS_DONE', flush=True)",
        ],
        sanitizer=LogSanitizer(),
        log_dir=log_dir,
        job_id="stream-test-1",
        on_stdout_line=_on_line,
        log_stdout_to_disk=False,
    )
    assert res.returncode == 0
    assert seen == ['GPUBOATS_SSE:{"delta":"hello"}', "GPUBOATS_DONE"]
    log_text = (log_dir / "stream-test-1.log").read_text(encoding="utf-8")
    assert "GPUBOATS_SSE" not in log_text and "hello" not in log_text

    # Verify cancel_event terminates streaming child immediately
    cancel_ev = asyncio.Event()
    got_first = asyncio.Event()

    async def _on_line_cancel(line: str) -> None:
        if "FIRST" in line:
            got_first.set()
            cancel_ev.set()

    res_c = await run_sanitized_subprocess(
        [
            sys.executable,
            "-u",
            "-c",
            "import time; print('FIRST', flush=True); time.sleep(30)",
        ],
        sanitizer=LogSanitizer(),
        log_dir=log_dir,
        job_id="stream-test-cancel",
        timeout_seconds=15,
        cancel_event=cancel_ev,
        on_stdout_line=_on_line_cancel,
        log_stdout_to_disk=False,
    )
    assert got_first.is_set()
    assert res_c.cancelled is True


@pytest.mark.asyncio
async def test_llamacpp_endpoint_lifecycle_and_true_sse_streaming_api(tmp_path: Path) -> None:
    import json as _json

    from gpu_boats.app import create_app

    admin_key = "gb_admin_llamacpp_stream_001"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        hdrs = {"Authorization": f"Bearer {admin_key}"}
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_acc = await client.post(
                "/api/v1/accounts",
                headers=hdrs,
                json={"id": "colab-live", "provider": "mock", "label": "Colab T4"},
            )
            assert r_acc.status_code == 201

            # Create always_on llamacpp endpoint
            r_ep = await client.post(
                "/api/v1/endpoints",
                headers=hdrs,
                json={
                    "id": "ep-hy-gguf",
                    "name": "Hy-MT3 7B GGUF",
                    "capability": "llm",
                    "engine": "llamacpp",
                    "account_id": "colab-live",
                    "model_name": "tencent/Hy-MT3-7B-GGUF",
                    "model_file": "Hy-MT3-7B-Q4_K_M.gguf",
                    "accelerator": "T4",
                    "lifecycle_mode": "always_on",
                    "max_daily_cu": 50.0,
                    "max_model_len": 8192,
                    "engine_config": {"n_gpu_layers": -1, "parallel_slots": 2},
                },
            )
            assert r_ep.status_code == 201, r_ep.text
            ep_body = r_ep.json()
            assert ep_body["engine"] == "llamacpp"
            assert ep_body["model_file"] == "Hy-MT3-7B-Q4_K_M.gguf"

            # Wake always-on endpoint
            r_wake = await client.post("/api/v1/endpoints/ep-hy-gguf/wake", headers=hdrs)
            assert r_wake.status_code == 200
            assert r_wake.json()["state"] == "warm"
            assert r_wake.json()["keep_warm_active"] is True

            # PATCH runtime-bound model_file / engine_config while warm must fail 409
            r_patch_warm = await client.patch(
                "/api/v1/endpoints/ep-hy-gguf",
                headers=hdrs,
                json={"model_file": "Hy-MT3-7B-Q8_0.gguf"},
            )
            assert r_patch_warm.status_code == 409
            assert r_patch_warm.json()["error_code"] == "ENDPOINT_MUST_BE_SLEEPING"

            # True multi-chunk incremental SSE streaming
            r_sse = await client.post(
                "/api/v1/endpoints/ep-hy-gguf/chat/completions",
                headers=hdrs,
                json={
                    "messages": [{"role": "user", "content": "Translate hello world to Japanese"}],
                    "stream": True,
                },
            )
            assert r_sse.status_code == 200
            assert "text/event-stream" in r_sse.headers["content-type"]
            data_lines = [
                ln[6:].strip()
                for ln in r_sse.text.splitlines()
                if ln.startswith("data: ")
            ]
            assert data_lines[-1] == "[DONE]"
            chunks = [_json.loads(x) for x in data_lines[:-1]]
            assert len(chunks) >= 3  # Multiple incremental token chunks + final usage chunk
            combined = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            assert "Hy-MT3-7B-GGUF" in combined
            assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
            assert "usage" in chunks[-1]

            # Sleep endpoint cleanly
            r_sleep = await client.post("/api/v1/endpoints/ep-hy-gguf/sleep", headers=hdrs)
            assert r_sleep.status_code == 200
            assert r_sleep.json()["state"] == "sleeping"
            assert r_sleep.json()["pause_reason"] == "manual"


@pytest.mark.asyncio
async def test_codex_review_security_concurrency_integrity_and_sse_regressions(
    tmp_path: Path,
) -> None:
    from gpu_boats.endpoints import ChatStreamHandle, EndpointManager
    from gpu_boats.estimator import compute_llamacpp_vram_breakdown, preflight_endpoint_model
    from gpu_boats.gguf_probe import _is_allowed_hf_cdn_url, group_gguf_repository_files
    from gpu_boats.models import (
        EndpointPreflightRequest,
        LlamaCppEngineConfig,
        ModelEndpointRecord,
    )
    from gpu_boats.providers.base import ExecResult
    from gpu_boats.providers.registry import ProviderRegistry
    from gpu_boats.security import CredentialVault

    # 1. SSRF allowlist rejects userinfo & non-443 ports
    assert _is_allowed_hf_cdn_url("https://huggingface.co/a/b/resolve/main/m.gguf")
    assert _is_allowed_hf_cdn_url("https://cas-bridge.xethub.hf.co/obj/123")
    assert not _is_allowed_hf_cdn_url("https://huggingface.co:pw@evil.example/m.gguf")
    assert not _is_allowed_hf_cdn_url("https://huggingface.co:8443/a/b/m.gguf")
    assert not _is_allowed_hf_cdn_url("http://huggingface.co/a/b/m.gguf")

    # 2. Adversarial 99,999 shard total & conflicting totals stay bounded & incomplete
    variants, _ = group_gguf_repository_files(
        [
            {"rfilename": "huge-Q4_K_M-00001-of-99999.gguf", "size": 1024},
            {"rfilename": "conflict-Q4_K_M-00001-of-00002.gguf", "size": 1024},
            {"rfilename": "conflict-Q4_K_M-00002-of-00003.gguf", "size": 1024},
            {"rfilename": "conflict-Q4_K_M-00003-of-00003.gguf", "size": 1024},
        ]
    )
    by_entry = {v.model_file: v for v in variants}
    huge_v = by_entry["huge-Q4_K_M-00001-of-99999.gguf"]
    assert not huge_v.shards_complete
    assert len(huge_v.missing_shards) <= 16
    assert huge_v.missing_shard_count == 99998
    conf_v = by_entry["conflict-Q4_K_M-00001-of-00002.gguf"]
    assert not conf_v.shards_complete

    # 3. Distinct K and V head dimensions affect KV VRAM math
    cfg = LlamaCppEngineConfig(parallel_slots=2, kv_cache_type="f16")
    bd_eq, _ = compute_llamacpp_vram_breakdown(
        weights_total_gb=4.0,
        usable_vram_gb=15.0,
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        value_head_dim=128,
        hidden_size=4096,
        ctx_len=8192,
        engine_cfg=cfg,
    )
    bd_asym, _ = compute_llamacpp_vram_breakdown(
        weights_total_gb=4.0,
        usable_vram_gb=15.0,
        num_layers=32,
        num_kv_heads=8,
        head_dim=192,
        value_head_dim=128,
        hidden_size=4096,
        ctx_len=8192,
        engine_cfg=cfg,
    )
    assert bd_asym.kv_cache_gb > bd_eq.kv_cache_gb

    # 4. Offline llamacpp requires explicit .gguf file and risk opt-in
    pf_off_no_file = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/offline-gguf",
            capability="llm",
            accelerator="T4",
            engine="llamacpp",
            fetch_hf=False,
        )
    )
    assert any(b.code == "MODEL_FILE_REQUIRED" for b in pf_off_no_file.blockers)

    pf_off_file = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/offline-gguf",
            model_file="m-Q4_K_M.gguf",
            capability="llm",
            accelerator="T4",
            engine="llamacpp",
            fetch_hf=False,
        )
    )
    assert not pf_off_file.blockers
    assert any(r.code == "OFFLINE_GGUF_UNVERIFIED" for r in pf_off_file.risks)

    # 5. Vault ciphertext CAS prevents stale writeback & isolates HOME sessions.json
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    acc_id = "acc-cas"
    aad = f"gpu-boats:v1:{acc_id}".encode()
    blob_path = vault._account_blob_path(acc_id)
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path.write_bytes(vault.encrypt_bytes(b"token=v1", aad=aad))
    sess_dir = vault.account_home_dir(acc_id) / ".config" / "colab-cli"
    sess_dir.mkdir(parents=True, exist_ok=True)
    (sess_dir / "sessions.json").write_text('{"s1": true}', encoding="utf-8")

    async with vault.isolated_readonly_env(acc_id) as (run_dir, env):
        # Isolated HOME snapshot contains sessions.json and does not point at shared account HOME
        assert env["HOME"] != str(vault.account_home_dir(acc_id))
        assert (Path(env["HOME"]) / ".config" / "colab-cli" / "sessions.json").exists()
        # Simulate another concurrent process updating credentials to v2 while this call runs
        blob_path.write_bytes(vault.encrypt_bytes(b"token=v2_newer", aad=aad))
        # Current call writes a stale refresh token
        (run_dir / "data" / "python_keyring" / "keyring_pass.cfg").write_bytes(b"token=stale_v1")

    # CAS MUST preserve v2_newer and discard stale_v1
    assert vault.decrypt_bytes(blob_path.read_bytes(), aad=aad) == b"token=v2_newer"

    # 6. ChatStreamHandle releases eagerly acquired lease even without ever iterating
    released = False

    async def _never_iterated() -> Any:
        yield "never"

    async def _rel() -> None:
        nonlocal released
        released = True

    handle = ChatStreamHandle(_never_iterated, _rel)
    await handle.aclose()
    assert released is True

    # 7. Truncated SSE stream emits error instead of fake [DONE], and 5xx counts failure ONCE
    settings = Settings(
        data_dir=tmp_path / "data-sse",
        run_root=tmp_path / "run-sse",
        provider_mode="mock",
    )
    from typing import cast

    storage = Storage(settings.db_path)
    await storage.open()
    try:
        mgr = EndpointManager(settings, storage, ProviderRegistry())
        ep = ModelEndpointRecord(
            id="ep-sse-edge",
            name="SSE Edge",
            capability="llm",
            engine="llamacpp",
            account_id="acc1",
            model_name="org/m-gguf",
            model_file="m-Q4_K_M.gguf",
            quantization="auto",
            accelerator="T4",
            state="warm",
            created_at=1000,
            updated_at=1000,
        )
        failures: list[str] = []

        async def _fake_rec_fail(ep: ModelEndpointRecord, err_code: str) -> None:
            _ = ep
            failures.append(err_code)

        mgr._record_worker_failure = _fake_rec_fail  # type: ignore[method-assign]

        class _FakeStreamProvider:
            async def upload(self, *_a: Any, **_kw: Any) -> ExecResult:
                return ExecResult(returncode=0, stdout="", stderr="")

            async def execute_script(self, *_a: Any, **_kw: Any) -> ExecResult:
                return ExecResult(returncode=0, stdout="", stderr="")

        fake_prov = cast(Any, _FakeStreamProvider())

        async def _truncated_stream(*_a: Any, **kw: Any) -> ExecResult:
            cb = kw["on_stdout_line"]
            await cb('GPUBOATS_SSE:{"choices":[{"delta":{"content":"partial"}}]}')
            return ExecResult(returncode=0, stdout="", stderr="")

        out_trunc = [
            chunk
            async for chunk in mgr._invoke_remote_sse_stream(
                ep,
                fake_prov,
                _truncated_stream,
                "/chat/completions",
                {"messages": []},
            )
        ]
        assert not any("[DONE]" in c for c in out_trunc)
        assert any("ENDPOINT_STREAM_TRUNCATED" in c for c in out_trunc)
        assert len(failures) == 1

        failures.clear()

        async def _http500_stream(*_a: Any, **kw: Any) -> ExecResult:
            cb = kw["on_stdout_line"]
            await cb('GPUBOATS_ERR:{"status":502,"message":"upstream crash"}')
            return ExecResult(returncode=1, stdout="", stderr="")

        out_500 = [
            chunk
            async for chunk in mgr._invoke_remote_sse_stream(
                ep,
                fake_prov,
                _http500_stream,
                "/chat/completions",
                {"messages": []},
            )
        ]
        assert any("HTTP_502" in c for c in out_500)
        assert len(failures) == 1  # Counted strictly once, not double-counted
    finally:
        await storage.close()

    # 8. _EndpointCorsMiddleware recognizes same-origin HTTPS behind trusted reverse proxy
    from gpu_boats.app import _EndpointCorsMiddleware

    mw = _EndpointCorsMiddleware(
        None,
        trust_proxy_headers=True,
        trusted_proxy_cidrs="127.0.0.1/32,172.30.99.0/28",
    )
    trusted_scope = {"type": "http", "scheme": "http", "client": ("172.30.99.1", 51234)}
    assert mw._is_same_origin(
        trusted_scope,
        "https://host.tail.ts.net:8447",
        "host.tail.ts.net:8447",
        xf_proto="https",
    )
    untrusted_scope = {"type": "http", "scheme": "http", "client": ("203.0.113.9", 51234)}
    assert not mw._is_same_origin(
        untrusted_scope,
        "https://host.tail.ts.net:8447",
        "host.tail.ts.net:8447",
        xf_proto="https",
    )


@pytest.mark.asyncio
async def test_preflight_35b_gguf_single_probe_multi_gpu_matrix_and_target_recs() -> None:
    """Task 1.2: single HF probe evaluates 35B GGUF across G4/H100/A100/L4/T4 + target recs."""
    hdr = _build_synthetic_gguf_header(
        architecture="qwen2",
        layers=40,
        ctx_len=32768,
        hidden_size=5120,
        heads=40,
        kv_heads=8,
        key_len=128,
    )
    api_calls = 0
    resolve_calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal api_calls, resolve_calls
        url = str(request.url)
        if "/api/models/org/qwen-35b-gguf" in url and "/tree/" not in url:
            api_calls += 1
            return httpx.Response(
                200,
                json={
                    "id": "org/qwen-35b-gguf",
                    "sha": "b" * 40,
                    "gated": False,
                    "siblings": [
                        {
                            "rfilename": "qwen-35b-Q4_K_M.gguf",
                            "size": int(20.0 * (1024**3)),
                            "lfs": {"size": int(20.0 * (1024**3)), "sha256": "c" * 64},
                        },
                        {
                            "rfilename": "qwen-35b-Q8_0.gguf",
                            "size": int(36.0 * (1024**3)),
                            "lfs": {"size": int(36.0 * (1024**3)), "sha256": "d" * 64},
                        },
                    ],
                },
            )
        if "/resolve/" in url and url.endswith(".gguf"):
            resolve_calls += 1
            return httpx.Response(206, content=hdr)
        return httpx.Response(404)

    pf = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/qwen-35b-gguf",
            capability="llm",
            accelerator="A100",
            candidate_accelerators=["G4", "H100", "A100", "L4", "T4"],
            engine="auto",
            max_model_len=16384,
        ),
        transport=httpx.MockTransport(_handler),
    )
    assert api_calls == 1
    assert resolve_calls == 1
    assert pf.resolved_engine == "llamacpp"
    assert pf.selected_model_file == "qwen-35b-Q4_K_M.gguf"
    assert pf.status in ("compatible", "warning")
    assert len(pf.target_recommendations) >= 2  # A100 gets valid recommendations!
    by_acc = {item.accelerator: item for item in pf.accelerator_matrix}
    assert list(by_acc.keys()) == ["G4", "H100", "A100", "L4", "T4"]
    assert by_acc["T4"].status == "incompatible"
    assert by_acc["T4"].primary_issue_code == "OOM"
    assert by_acc["L4"].status == "incompatible"
    assert by_acc["L4"].primary_issue_code == "OOM"
    assert by_acc["A100"].status == "compatible"
    assert by_acc["H100"].status == "compatible"
    assert by_acc["G4"].status == "compatible"
    assert by_acc["A100"].recommended_max_model_len is not None
    assert by_acc["A100"].recommended_max_model_len >= 16384


@pytest.mark.asyncio
async def test_qwen4_35b_a3b_gguf_routes_to_llamacpp_not_strata() -> None:
    """Regression: qwen4exp GGUF routes to llamacpp and splits PLE host-RAM table from VRAM."""
    from gpu_boats.endpoints import _resolve_endpoint_engine
    from gpu_boats.gguf_probe import parse_gguf_header_bytes
    from gpu_boats.models import ModelEndpointRecord

    # Build a synthetic qwen4exp GGUF v3 header with PLE table + full_attention_interval=4
    buf = bytearray(b"GGUF")
    kvs_scalar: list[tuple[str, int, str | int]] = [
        ("general.architecture", 8, "qwen4exp"),
        ("general.type", 8, "model"),
        ("qwen4exp.block_count", 4, 40),
        ("qwen4exp.context_length", 4, 1048576),
        ("qwen4exp.embedding_length", 4, 2048),
        ("qwen4exp.attention.head_count", 4, 16),
        ("qwen4exp.attention.head_count_kv", 4, 2),
        ("qwen4exp.attention.key_length", 4, 256),
        ("qwen4exp.attention.value_length", 4, 256),
        ("qwen4exp.full_attention_interval", 4, 4),
        ("qwen4exp.embedding_length_per_layer_input", 4, 128),
    ]
    ple_vocabs = [10_000_180] * 16  # 160,002,880 * 128 ~= 20.48B params
    ple_layers = [1]
    buf.extend(struct.pack("<IQQ", 3, 882, len(kvs_scalar) + 2))
    for k, vt, val in kvs_scalar:
        kb = k.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)))
        buf.extend(kb)
        buf.extend(struct.pack("<I", vt))
        if vt == 8:
            vb = str(val).encode("utf-8")
            buf.extend(struct.pack("<Q", len(vb)))
            buf.extend(vb)
        else:
            buf.extend(struct.pack("<I", int(val)))
    for arr_k, arr_vals in (
        ("qwen4exp.ple.head_vocab_sizes", ple_vocabs),
        ("qwen4exp.ple.layers", ple_layers),
    ):
        kb = arr_k.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)))
        buf.extend(kb)
        buf.extend(struct.pack("<IIQ", 9, 4, len(arr_vals)))
        for item in arr_vals:
            buf.extend(struct.pack("<I", item))
    hdr = bytes(buf)

    parsed_hdr = parse_gguf_header_bytes(hdr)
    assert parsed_hdr["architecture"] == "qwen4exp"
    assert parsed_hdr["kv_cache_layers"] == 10
    assert parsed_hdr["ple_table_params"] == sum(ple_vocabs) * 128

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/api/models/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF" in url and "/tree/" not in url:
            return httpx.Response(
                200,
                json={
                    "id": "sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
                    "sha": "e" * 40,
                    "gated": False,
                    "siblings": [
                        {
                            "rfilename": "Qwen4-35B-A3B-Cyber-Q3_K_M.gguf",
                            "size": int(26.65 * (1024**3)),
                            "lfs": {"size": int(26.65 * (1024**3)), "sha256": "a" * 64},
                        },
                        {
                            "rfilename": "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf",
                            "size": int(30.63 * (1024**3)),
                            "lfs": {"size": int(30.63 * (1024**3)), "sha256": "b" * 64},
                        },
                        {
                            "rfilename": "Qwen4-35B-A3B-Cyber-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
                            "size": int(12.47 * (1024**3)),
                            "lfs": {"size": int(12.47 * (1024**3)), "sha256": "c" * 64},
                        },
                        {
                            "rfilename": "Qwen4-35B-A3B-Cyber-GSQ-RCO-IQ2_S-00002-of-00002.gguf",
                            "size": int(20.27 * (1024**3)),
                            "lfs": {"size": int(20.27 * (1024**3)), "sha256": "d" * 64},
                        },
                    ],
                },
            )
        if "/resolve/" in url and url.endswith(".gguf"):
            return httpx.Response(206, content=hdr)
        if "/api/models/strata-engine/Qwen4-35B-A3B-Strata" in url and "/tree/" not in url:
            return httpx.Response(
                200,
                json={
                    "id": "strata-engine/Qwen4-35B-A3B-Strata",
                    "sha": "f" * 40,
                    "gated": False,
                    "siblings": [{"rfilename": "model.safetensors"}],
                    "safetensors": {"parameters": {"BF16": 35_000_000_000}},
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)

    # 1. GGUF repo with 'qwen4-35b-a3b' routes to llamacpp & separates RAM PLE table -> L4 fits!
    pf_gguf = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
            capability="llm",
            accelerator="L4",
            candidate_accelerators=["T4", "L4", "G4", "A100", "H100"],
            engine="auto",
        ),
        transport=transport,
    )
    assert pf_gguf.resolved_engine == "llamacpp"
    assert not pf_gguf.blockers
    assert pf_gguf.vram_breakdown is not None
    assert pf_gguf.vram_breakdown.weights_ram_gb >= 10.0
    assert pf_gguf.vram_breakdown.weights_gpu_gb < 20.5
    assert any(w.code == "HOST_RAM_TABLE_OFFLOAD" for w in pf_gguf.warnings)
    by_acc = {m.accelerator: m for m in pf_gguf.accelerator_matrix}
    assert by_acc["T4"].status == "incompatible" and by_acc["T4"].primary_issue_code == "OOM"
    assert by_acc["L4"].status == "risky"
    assert by_acc["L4"].headroom_gb is not None and by_acc["L4"].headroom_gb > 0
    assert by_acc["G4"].status == "risky"
    assert by_acc["G4"].primary_issue_code == "UNVERIFIED_GGUF_ARCH"
    assert by_acc["A100"].status == "risky"
    assert by_acc["H100"].status == "risky"

    # 2. Exact 2-shard GSQ-RCO IQ2_S (12.47 GiB GPU + 20.27 GiB RAM) fits T4 with High-RAM notice
    pf_iq2_t4 = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
            model_file="Qwen4-35B-A3B-Cyber-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
            capability="llm",
            accelerator="T4",
            candidate_accelerators=["T4", "L4"],
            engine="auto",
        ),
        transport=transport,
    )
    assert not pf_iq2_t4.blockers
    assert pf_iq2_t4.vram_breakdown is not None
    assert pf_iq2_t4.vram_breakdown.weights_gpu_gb == 12.47
    assert pf_iq2_t4.vram_breakdown.weights_ram_gb == 20.27
    assert any(r.code == "HOST_RAM_HIGH_MEM_REQUIRED" for r in pf_iq2_t4.risks)
    t4_mat = {m.accelerator: m for m in pf_iq2_t4.accelerator_matrix}["T4"]
    assert t4_mat.status == "risky"
    assert t4_mat.primary_issue_code == "HOST_RAM_HIGH_MEM_REQUIRED"

    # 3. Non-GGUF Strata checkpoint still routes to strata
    pf_strata = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="strata-engine/Qwen4-35B-A3B-Strata",
            capability="llm",
            accelerator="L4",
            engine="auto",
        ),
        transport=transport,
    )
    assert pf_strata.resolved_engine == "strata"

    # 4. Runtime engine resolver respects GGUF repo names even before model_file is set
    ep_gguf = ModelEndpointRecord(
        id="ep-qwen4-gguf",
        name="Qwen4 GGUF",
        capability="llm",
        engine="auto",
        account_id="acc-1",
        model_name="sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
        accelerator="L4",
        created_at=1000,
        updated_at=1000,
    )
    assert _resolve_endpoint_engine(ep_gguf) == "llamacpp"
    ep_strata = ep_gguf.model_copy(update={"model_name": "strata-engine/Qwen4-35B-A3B-Strata"})
    assert _resolve_endpoint_engine(ep_strata) == "strata"


def test_llamacpp_anti_loop_sampling_config_chat_payload_and_worker_script() -> None:
    """Verify DRY, reasoning budget, and sampling controls in models, payload, and worker."""
    from gpu_boats.endpoints import EndpointManager, _build_remote_worker_script
    from gpu_boats.models import (
        ChatMessage,
        EndpointChatRequest,
        ModelEndpointRecord,
        normalize_engine_config,
    )

    # 1. Backward compatibility: omitting optional anti-loop keys keeps 6 core keys only
    base_norm = normalize_engine_config(
        {"parallel_slots": 1, "kv_cache_type": "q8_0"}, engine="llamacpp"
    )
    assert set(base_norm.keys()) == {
        "n_gpu_layers",
        "parallel_slots",
        "batch_size",
        "ubatch_size",
        "kv_cache_type",
        "flash_attn",
    }

    # 2. Optional anti-loop keys validate and persist cleanly
    full_norm = normalize_engine_config(
        {
            "parallel_slots": 1,
            "kv_cache_type": "q8_0",
            "top_k": 20,
            "min_p": 0.01,
            "repeat_penalty": 1.0,
            "dry_multiplier": 0.6,
            "dry_base": 1.75,
            "dry_allowed_length": 3,
            "dry_penalty_last_n": 2048,
            "reasoning_budget": 6144,
            "reasoning_budget_message": "Stop thinking and answer.",
            "reasoning_preserve": False,
        },
        engine="llamacpp",
    )
    assert full_norm["top_k"] == 20
    assert full_norm["min_p"] == 0.01
    assert full_norm["dry_multiplier"] == 0.6
    assert full_norm["dry_penalty_last_n"] == 2048
    assert full_norm["reasoning_budget"] == 6144
    assert full_norm["reasoning_budget_message"] == "Stop thinking and answer."
    assert full_norm["reasoning_preserve"] is False

    # Invalid bounds / control chars rejected
    with pytest.raises(ValidationError):
        normalize_engine_config({"reasoning_budget_message": "bad\nnewline"}, engine="llamacpp")
    with pytest.raises(ValidationError):
        normalize_engine_config({"dry_multiplier": 9.9}, engine="llamacpp")

    # 3. Chat request accepts and forwards llamacpp sampling + reasoning_budget_tokens
    chat_req = EndpointChatRequest(
        messages=[ChatMessage(role="user", content="hello")],
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.01,
        repeat_penalty=1.0,
        presence_penalty=0.0,
        dry_multiplier=0.6,
        dry_base=1.75,
        dry_allowed_length=3,
        dry_penalty_last_n=2048,
        enable_thinking=True,
        reasoning_effort="medium",
        reasoning_budget_tokens=6144,
        reasoning_budget_message="Wrap up now.",
    )
    payload = EndpointManager._build_chat_payload(chat_req, stream=True)
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 0.95
    assert payload["top_k"] == 20
    assert payload["min_p"] == 0.01
    assert payload["repeat_penalty"] == 1.0
    assert payload["dry_multiplier"] == 0.6
    assert payload["dry_base"] == 1.75
    assert payload["dry_allowed_length"] == 3
    assert payload["dry_penalty_last_n"] == 2048
    assert payload["reasoning_budget_tokens"] == 6144
    assert payload["reasoning_budget_message"] == "Wrap up now."

    with pytest.raises(ValidationError):
        EndpointChatRequest(
            messages=[ChatMessage(role="user", content="hi")],
            reasoning_budget_message="bad\x00null",
        )

    # Long agentic tool-use sessions (>256 messages) must be accepted up to 2048 messages
    long_req = EndpointChatRequest(
        messages=[ChatMessage(role="user", content=f"turn {i}") for i in range(300)]
    )
    assert len(long_req.messages) == 300
    with pytest.raises(ValidationError):
        EndpointChatRequest(
            messages=[ChatMessage(role="user", content="x") for _ in range(2049)]
        )

    # 4. Generated llamacpp worker script compiles and embeds safe --help-gated flags
    ep_llama = ModelEndpointRecord(
        id="ep-qwen4-loop",
        name="Qwen4 Anti-Loop",
        capability="llm",
        engine="llamacpp",
        account_id="acc-1",
        model_name="sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
        model_file="Qwen4-35B-A3B-Cyber-Q3_K_M.gguf",
        accelerator="L4",
        max_model_len=131072,
        engine_config=full_norm,
        created_at=1000,
        updated_at=1000,
    )
    worker_src = _build_remote_worker_script(ep_llama)
    compile(worker_src, "<llamacpp_worker>", "exec")
    for flag in (
        "--help",
        "--top-k",
        "--min-p",
        "--dry-multiplier",
        "--dry-base",
        "--dry-allowed-length",
        "--dry-penalty-last-n",
        "--reasoning-budget",
        "--reasoning-budget-message",
        "--no-reasoning-preserve",
        "reasoning_budget_tokens",
    ):
        assert flag in worker_src


@pytest.mark.asyncio
async def test_a100_80gb_preflight_auxiliary_patch_filter_and_401_oom_hints() -> None:
    """Verify A100 80GB VRAM budget, Unsloth patch/MTP filtering, and accurate 401/OOM hints."""
    from gpu_boats.estimator import _USABLE_VRAM_GB, preflight_endpoint_model
    from gpu_boats.gguf_probe import classify_gguf_auxiliary
    from gpu_boats.models import EndpointPreflightRequest

    assert _USABLE_VRAM_GB["A100"] == 79.0
    assert (
        classify_gguf_auxiliary(
            "patch-unsloth/patch-unsloth-all/Huihui-Qwen3.8-27B-abliterated-patch-all-5.gguf"
        )
        == "auxiliary"
    )
    assert classify_gguf_auxiliary("MTP/mtp-Qwen3.8-27B-Q4_0.gguf") == "auxiliary"
    assert classify_gguf_auxiliary("Huihui-Qwen3.8-27B-abliterated-Q8_0.gguf") is None

    def _handler(req: httpx.Request) -> httpx.Response:
        if "/api/models/nonexistent-org/missing-90b" in str(req.url):
            return httpx.Response(401, json={"error": "Unauthorized"})
        return httpx.Response(404, json={"error": "Not found"})

    pf = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="nonexistent-org/missing-90b",
            capability="llm",
            accelerator="A100",
        ),
        transport=httpx.MockTransport(_handler),
    )
    gated_b = next((b for b in pf.blockers if b.code == "MODEL_GATED"), None)
    assert gated_b is not None
    assert "does not exist" in gated_b.message
    oom_b = next((b for b in pf.blockers if b.code == "OOM"), None)
    assert oom_b is not None
    assert "upgrade accelerator to L4" not in (oom_b.suggestion or "")
    assert "G4 (96GB)" in (oom_b.suggestion or "")





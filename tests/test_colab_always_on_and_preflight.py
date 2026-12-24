"""Tests for Colab Always-On endpoints, T4 HF pre-flight, and OpenAI serving."""

from __future__ import annotations

from pathlib import Path

import aiosqlite
import pytest
from pydantic import ValidationError

from gpu_boats.config import Settings
from gpu_boats.models import (
    ChatMessage,
    CreateEndpointRequest,
    EndpointChatRequest,
    UpdateEndpointRequest,
)
from gpu_boats.storage import Storage, now_ms


def test_task_1_1_models_and_settings_defaults() -> None:
    cfg = Settings()
    assert cfg.max_warm_endpoints_per_account == 2
    assert cfg.max_total_warm_endpoints == 4
    assert cfg.endpoint_keepalive_interval_seconds == 480

    req = CreateEndpointRequest(
        id="ep-translate",
        name="Fast Translator",
        capability="llm",
        account_id="colab-main",
        model_name="tencent/Hy-MT3-1.8B",
        quantization="gptq",
        lifecycle_mode="always_on",
        idle_ttl_seconds=3600,
        max_model_len=4096,
    )
    assert req.lifecycle_mode == "always_on"
    assert req.idle_ttl_seconds == 3600
    assert req.max_model_len == 4096

    with pytest.raises(ValidationError):
        CreateEndpointRequest(
            id="ep-bad-model",
            name="Bad",
            capability="llm",
            account_id="colab-main",
            model_name="not-a-valid-repo-id",
        )

    upd = UpdateEndpointRequest(lifecycle_mode="always_on", max_daily_cu=50.0)
    assert upd.lifecycle_mode == "always_on"
    assert upd.max_daily_cu == 50.0

    # Permissive OpenAI ChatMessage & EndpointChatRequest
    msg_dev = ChatMessage(role="developer", content="")
    assert msg_dev.role == "developer"
    assert msg_dev.content == ""

    msg_parts = ChatMessage(
        role="user",
        content=[{"type": "text", "text": "Translate:"}, {"type": "text", "text": "Hello"}],
    )
    assert msg_parts.content == "Translate:\nHello"

    with pytest.raises(ValidationError):
        ChatMessage(
            role="user",
            content=[{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
        )

    chat_req = EndpointChatRequest(
        messages=[msg_dev, msg_parts],
        max_tokens=None,
        max_completion_tokens=1024,
        temperature=None,
        top_p=0.9,
        stop=["\n\n"],
        stream=True,
        enable_thinking=False,
    )
    assert chat_req.resolved_max_tokens() == 1024
    assert chat_req.resolved_temperature() == 0.7
    assert chat_req.stream is True
    assert chat_req.enable_thinking is False


@pytest.mark.asyncio
async def test_task_1_2_legacy_db_migration_and_find_stale_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    # Create a legacy pre-v3 model_endpoints table with strict BETWEEN 60 AND 900 CHECK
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
                max_monthly_cu REAL,
                created_at INTEGER NOT NULL
            );
            INSERT INTO accounts (id, provider, label, status, created_at)
            VALUES ('acc-1', 'colab', 'Colab Main', 'active', 1000);
            CREATE TABLE model_endpoints (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                capability TEXT NOT NULL CHECK(capability IN ('embedding','rerank','llm')),
                engine TEXT NOT NULL DEFAULT 'auto',
                account_id TEXT NOT NULL REFERENCES accounts(id),
                model_name TEXT NOT NULL,
                model_revision TEXT,
                quantization TEXT NOT NULL DEFAULT 'auto',
                accelerator TEXT NOT NULL DEFAULT 'T4',
                idle_ttl_seconds INTEGER NOT NULL DEFAULT 300
                    CHECK(idle_ttl_seconds BETWEEN 60 AND 900),
                max_session_seconds INTEGER NOT NULL DEFAULT 3600
                    CHECK(max_session_seconds BETWEEN 300 AND 7200),
                max_daily_cu REAL NOT NULL DEFAULT 5.0,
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
                health_failures INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                UNIQUE(account_id, name)
            );
            INSERT INTO model_endpoints (
                id, name, capability, account_id, model_name, created_at, updated_at
            ) VALUES (
                'ep-legacy', 'Legacy', 'embedding', 'acc-1', 'BAAI/bge-m3', 1000, 1000
            );
            """
        )
        await conn.commit()

    store = Storage(db_path)
    await store.open()
    try:
        legacy = await store.get_endpoint("ep-legacy")
        assert legacy is not None
        assert legacy.lifecycle_mode == "scale_to_zero"
        assert legacy.keep_warm_active is False
        assert legacy.pause_reason is None

        # Relaxed CHECK allows idle_ttl_seconds up to 7200
        ep_on = await store.create_endpoint(
            endpoint_id="ep-always",
            name="Always On Translator",
            capability="llm",
            account_id="acc-1",
            model_name="tencent/Hy-MT3-1.8B",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=3600,
            max_session_seconds=3600,
            max_daily_cu=50.0,
            lifecycle_mode="always_on",
            keep_warm_active=True,
            max_model_len=4096,
        )
        assert ep_on.lifecycle_mode == "always_on"
        assert ep_on.keep_warm_active is True
        assert ep_on.max_model_len == 4096

        t0 = now_ms() - 10_000_000  # well past idle_ttl and max_session
        await store.update_endpoint_state(
            "ep-always",
            state="warm",
            provider_runtime_id="m-s-always",
            session_name="ep-always-sess",
            warmed_at=t0,
            last_invoked_at=t0,
            last_health_at=t0,
            bump_epoch=True,
        )
        await store.update_endpoint_state(
            "ep-legacy",
            state="warm",
            provider_runtime_id="m-s-legacy",
            session_name="ep-legacy-sess",
            warmed_at=t0,
            last_invoked_at=t0,
            last_health_at=t0,
            bump_epoch=True,
        )

        # find_stale_endpoints skips active always_on, returns scale_to_zero
        stale = await store.find_stale_endpoints(now=now_ms())
        stale_ids = {e.id for e in stale}
        assert "ep-legacy" in stale_ids
        assert "ep-always" not in stale_ids

        # update_endpoint_keepalive updates last_keepalive_at WITHOUT touching last_health_at
        ep_before = await store.get_endpoint("ep-always")
        assert ep_before is not None
        ok = await store.update_endpoint_keepalive(
            "ep-always", expected_epoch=ep_before.lease_epoch, keepalive_at=t0 + 500_000
        )
        assert ok is True
        ep_after = await store.get_endpoint("ep-always")
        assert ep_after is not None
        assert ep_after.last_keepalive_at == t0 + 500_000
        assert ep_after.last_health_at == t0
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_task_2_1_and_2_2_preflight_and_creation_guardrails(tmp_path: Path) -> None:
    import httpx
    from httpx import ASGITransport, AsyncClient

    from gpu_boats.app import create_app
    from gpu_boats.estimator import preflight_endpoint_model
    from gpu_boats.models import EndpointPreflightRequest
    from gpu_boats.providers import MockProvider

    def _hf_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        # 307 same-origin canonical casing redirect
        if path == "/api/models/qwen/qwen3-8b-awq":
            return httpx.Response(
                307, headers={"location": "https://huggingface.co/api/models/Qwen/Qwen3-8B-AWQ"}
            )
        if path == "/qwen/qwen3-8b-awq/raw/main/config.json":
            return httpx.Response(
                307, headers={"location": "/Qwen/Qwen3-8B-AWQ/raw/main/config.json"}
            )
        if path == "/api/models/Qwen/Qwen3-8B-AWQ":
            return httpx.Response(
                200,
                json={
                    "id": "Qwen/Qwen3-8B-AWQ",
                    "gated": False,
                    "pipeline_tag": "text-generation",
                    "sha": "abc1234",
                    "siblings": [{"rfilename": "model.safetensors"}],
                    "safetensors": {
                        "total": 8_190_000_000,
                        # ~1.24B BF16 embed/head (~2.31 GiB) + ~868M I32 packed INT4 (~3.23 GiB)
                        "parameters": {"BF16": 1_240_000_000, "I32": 868_000_000},
                    },
                },
            )
        if path == "/Qwen/Qwen3-8B-AWQ/raw/main/config.json":
            return httpx.Response(
                200,
                json={
                    "architectures": ["Qwen3ForCausalLM"],
                    "num_hidden_layers": 36,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "max_position_embeddings": 40960,
                    "quantization_config": {"quant_method": "awq", "bits": 4},
                },
            )
        # Unquantized 7B repo (fake AWQ + T4 OOM)
        if path == "/api/models/tencent/Hy-MT3-7B":
            return httpx.Response(
                200,
                json={
                    "id": "tencent/Hy-MT3-7B",
                    "gated": False,
                    "pipeline_tag": "text-generation",
                    "siblings": [{"rfilename": "model.safetensors"}],
                    "safetensors": {"total": 7_500_000_000, "parameters": {"BF16": 7_500_000_000}},
                },
            )
        if path == "/tencent/Hy-MT3-7B/raw/main/config.json":
            return httpx.Response(
                200,
                json={
                    "architectures": ["HunYuanDenseV1ForCausalLM"],
                    "num_hidden_layers": 32,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "max_position_embeddings": 262144,
                    "torch_dtype": "bfloat16",
                },
            )
        # auto_map repo
        if path == "/api/models/microsoft/Phi-4-mini-instruct":
            return httpx.Response(
                200,
                json={
                    "id": "microsoft/Phi-4-mini-instruct",
                    "gated": False,
                    "pipeline_tag": "text-generation",
                    "siblings": [{"rfilename": "model.safetensors"}],
                    "safetensors": {"total": 3_800_000_000},
                },
            )
        if path == "/microsoft/Phi-4-mini-instruct/raw/main/config.json":
            return httpx.Response(
                200,
                json={
                    "architectures": ["Phi3ForCausalLM"],
                    "auto_map": {"AutoModelForCausalLM": "modeling_phi3.Phi3ForCausalLM"},
                },
            )
        # GGUF-only repo
        if path == "/api/models/bartowski/Qwen2.5-7B-GGUF":
            return httpx.Response(
                200,
                json={
                    "id": "bartowski/Qwen2.5-7B-GGUF",
                    "gated": False,
                    "siblings": [{"rfilename": "qwen2.5-7b-q4_k_m.gguf"}],
                },
            )
        # Compact T4 translator (Hy-MT3-1.8B with huge 262K max_pos)
        if path == "/api/models/tencent/Hy-MT3-1.8B":
            return httpx.Response(
                200,
                json={
                    "id": "tencent/Hy-MT3-1.8B",
                    "gated": False,
                    "pipeline_tag": "text-generation",
                    "siblings": [{"rfilename": "model.safetensors"}],
                    "safetensors": {"total": 1_790_000_000, "parameters": {"BF16": 1_790_000_000}},
                },
            )
        if path == "/tencent/Hy-MT3-1.8B/raw/main/config.json":
            return httpx.Response(
                200,
                json={
                    "architectures": ["HunYuanDenseV1ForCausalLM"],
                    "text_config": {
                        "num_hidden_layers": 24,
                        "num_key_value_heads": 8,
                        "head_dim": 128,
                        "max_position_embeddings": 262144,
                        "dtype": "bfloat16",
                    },
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_hf_handler)

    # 1) Case-mismatched 307 redirect + real AWQ on T4
    pf_awq = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="qwen/qwen3-8b-awq",
            capability="llm",
            accelerator="T4",
            quantization="auto",
        ),
        transport=transport,
    )
    assert pf_awq.status in ("compatible", "warning")
    assert pf_awq.canonical_model_name == "Qwen/Qwen3-8B-AWQ"
    assert pf_awq.detected_quantization == "awq"
    assert pf_awq.estimated_weights_gb is not None
    assert 5.0 <= pf_awq.estimated_weights_gb <= 6.2
    assert pf_awq.recommended_max_model_len is not None
    assert 2048 <= pf_awq.recommended_max_model_len <= 8192

    # 2) Fake AWQ on unquantized 7B repo -> blocked by both FAKE_QUANTIZATION and OOM
    pf_fake = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="tencent/Hy-MT3-7B",
            capability="llm",
            accelerator="T4",
            quantization="awq",
        ),
        transport=transport,
    )
    assert pf_fake.status == "incompatible"
    blocker_codes = {b.code for b in pf_fake.blockers}
    assert "FAKE_QUANTIZATION" in blocker_codes
    assert "OOM" in blocker_codes

    # 3) auto_map repo -> blocked by TRUST_REMOTE_CODE_REQUIRED
    pf_auto = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="microsoft/Phi-4-mini-instruct",
            capability="llm",
            accelerator="T4",
        ),
        transport=transport,
    )
    assert pf_auto.status == "incompatible"
    assert any(b.code == "TRUST_REMOTE_CODE_REQUIRED" for b in pf_auto.blockers)

    # 4) GGUF-only repo -> auto-routes to llamacpp; explicit engine="vllm" is blocked
    pf_gguf = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="bartowski/Qwen2.5-7B-GGUF",
            capability="llm",
            accelerator="T4",
        ),
        transport=transport,
    )
    assert pf_gguf.resolved_engine == "llamacpp"
    assert not pf_gguf.blockers

    pf_gguf_vllm = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="bartowski/Qwen2.5-7B-GGUF",
            capability="llm",
            accelerator="T4",
            engine="vllm",
        ),
        transport=transport,
    )
    assert pf_gguf_vllm.status == "incompatible"
    assert any(b.code == "CAPABILITY_MODEL_MISMATCH" for b in pf_gguf_vllm.blockers)

    # 5) REST API /api/v1/endpoints/preflight & create_endpoint guardrails
    admin_key = "gb_admin_preflight_test_001"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app.router.lifespan_context(app):
        app.state.services._hf_transport = transport
        async with AsyncClient(transport=ASGITransport(app=app), base_url="https://test") as client:
            adm_h = {"Authorization": f"Bearer {admin_key}"}
            r_acc = await client.post(
                "/api/v1/accounts",
                headers=adm_h,
                json={"id": "colab-pf", "label": "Colab PF", "provider": "colab"},
            )
            assert r_acc.status_code == 201

            # Preflight endpoint returns 200 with recommended_max_model_len
            r_pf = await client.post(
                "/api/v1/endpoints/preflight",
                headers=adm_h,
                json={
                    "model_name": "tencent/Hy-MT3-1.8B",
                    "capability": "llm",
                    "accelerator": "T4",
                    "quantization": "fp16",
                },
            )
            assert r_pf.status_code == 200
            pf_json = r_pf.json()
            assert pf_json["status"] == "warning"  # CONTEXT_CAPPED from 262K -> <=8192
            assert pf_json["recommended_max_model_len"] == 8192

            # Reject BF16 on T4 with 422 UNSUPPORTED_QUANTIZATION
            r_bf16 = await client.post(
                "/api/v1/endpoints",
                headers=adm_h,
                json={
                    "id": "ep-bf16-t4",
                    "name": "Bad BF16",
                    "capability": "llm",
                    "account_id": "colab-pf",
                    "model_name": "tencent/Hy-MT3-1.8B",
                    "quantization": "bf16",
                    "accelerator": "T4",
                },
            )
            assert r_bf16.status_code == 422
            assert r_bf16.json()["error_code"] == "UNSUPPORTED_QUANTIZATION"

            # Reject fake AWQ / OOM at creation time
            r_bad = await client.post(
                "/api/v1/endpoints",
                headers=adm_h,
                json={
                    "id": "ep-fake-awq",
                    "name": "Fake AWQ",
                    "capability": "llm",
                    "account_id": "colab-pf",
                    "model_name": "tencent/Hy-MT3-7B",
                    "quantization": "awq",
                    "accelerator": "T4",
                },
            )
            assert r_bad.status_code == 422
            assert r_bad.json()["error_code"] in ("FAKE_QUANTIZATION", "OOM")

            # Valid T4 translator auto-populates recommended max_model_len
            r_ok = await client.post(
                "/api/v1/endpoints",
                headers=adm_h,
                json={
                    "id": "ep-hy-mt3",
                    "name": "Hy-MT3 1.8B Always On",
                    "capability": "llm",
                    "account_id": "colab-pf",
                    "model_name": "tencent/Hy-MT3-1.8B",
                    "quantization": "fp16",
                    "accelerator": "T4",
                    "lifecycle_mode": "always_on",
                    "max_daily_cu": 50.0,
                },
            )
            assert r_ok.status_code == 201
            created = r_ok.json()
            assert created["lifecycle_mode"] == "always_on"
            assert created["max_model_len"] == 8192


class _FakeColabLifecycleProvider:
    """In-memory fake Colab provider for testing keep-alive, 12h reclamation, and self-heal."""

    def __init__(self) -> None:
        self.created: list[str] = []
        self.stopped: list[str] = []
        self.sessions: dict[str, tuple[str, str]] = {}  # rt_id -> (rt_id, session_name)
        self.unnamed_sessions: list[str] = []
        self.ping_mode: str = "ok"  # "ok" | "fail" | "lock_timeout"
        self.fail_stop_when_reclaimed: bool = True
        self.fail_bootstrap: bool = False
        self.ping_calls: int = 0
        self._counter = 0

    def capabilities(self):
        from gpu_boats.providers.base import ProviderCapabilities

        return ProviderCapabilities(
            name="colab",
            supports_endpoints=True,
            supports_persistent_background_process=True,
            supports_session_list=True,
            supports_named_sessions=True,
            billing_unit="CU",
            execution_model="runtime",
        )

    async def whoami(self, account_id: str):
        from gpu_boats.providers.base import WhoamiInfo

        return WhoamiInfo(email="test@example.com", provider="colab", expires_in="3600s", raw="")

    async def get_usage(self, account_id: str):
        from gpu_boats.providers.base import UsageInfo

        return UsageInfo(cu_balance=100.0, usage_rate_per_hr=1.96, active_assignments=1, raw="")

    async def list_sessions(self, account_id: str):
        from gpu_boats.providers.base import RemoteSession

        out = [
            RemoteSession(endpoint_id=rt_id, local_name=sname, hardware="T4", shape="Standard")
            for rt_id, sname in self.sessions.values()
        ]
        for uid in self.unnamed_sessions:
            out.append(
                RemoteSession(endpoint_id=uid, local_name=None, hardware="T4", shape="Standard")
            )
        return out

    async def create_runtime(
        self,
        account_id: str,
        session_name: str,
        accelerator: str,
        *,
        job_id: str,
        cancel_event: object | None = None,
    ) -> str:
        self._counter += 1
        rt_id = f"m-s-colab-{self._counter}"
        self.created.append(rt_id)
        self.sessions[rt_id] = (rt_id, session_name)
        return rt_id

    async def upload(
        self, account_id: str, session_name: str, local_path: Path, remote_path: str, *, job_id: str
    ):
        from gpu_boats.providers.base import ExecResult

        return ExecResult(0, "", "")

    async def execute_script(
        self,
        account_id: str,
        session_name: str,
        local_script: Path,
        *,
        job_id: str,
        env_vars: dict[str, str] | None = None,
        timeout_seconds: int = 300,
        cancel_event: object | None = None,
    ):
        from gpu_boats.providers.base import ExecResult
        from gpu_boats.security import VaultLockTimeoutError

        if "-ping" in job_id:
            self.ping_calls += 1
            if self.ping_mode == "lock_timeout":
                raise VaultLockTimeoutError("vault lock busy")
            if self.ping_mode == "exec_timeout":
                raise TimeoutError("remote subprocess hung")
            if self.ping_mode == "fail":
                return ExecResult(1, "", "connection refused")
            return ExecResult(0, "OK", "")
        if self.fail_bootstrap:
            return ExecResult(1, "", "simulated bootstrap OOM")
        return ExecResult(0, "WORKER_READY", "")

    async def download(
        self,
        account_id: str,
        session_name: str,
        remote_path: str,
        local_path: Path,
        *,
        job_id: str,
        max_bytes: int | None = None,
    ):
        from gpu_boats.providers.base import ExecResult

        return ExecResult(0, "", "")

    async def stop_runtime(
        self, account_id: str, session_or_endpoint: str, *, job_id: str | None = None
    ):
        from gpu_boats.providers.base import ExecResult

        self.stopped.append(session_or_endpoint)
        if session_or_endpoint in self.sessions:
            self.sessions.pop(session_or_endpoint, None)
            return ExecResult(0, "stopped", "")
        # Simulate Colab already reclaimed VM -> stop returns non-zero "not found"
        if self.fail_stop_when_reclaimed:
            return ExecResult(1, "", "session not found")
        return ExecResult(0, "already stopped", "")


@pytest.mark.asyncio
async def test_task_3_1_to_3_3_always_on_vault_keepalive_reclamation_and_self_heal(
    tmp_path: Path,
) -> None:
    from gpu_boats.endpoints import EndpointManager
    from gpu_boats.models import AccountStatus
    from gpu_boats.providers.registry import ProviderRegistry
    from gpu_boats.security import CredentialVault
    from gpu_boats.webhooks import build_endpoint_event_payload

    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="colab",
        endpoint_keepalive_interval_seconds=60,
        colab_assign_min_spacing_seconds=0,
    )
    storage = Storage(cfg.db_path)
    await storage.open()
    vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)
    fake = _FakeColabLifecycleProvider()
    events: list[dict[str, object]] = []

    try:
        await storage.create_account(account_id="acc-c", provider="colab", label="Colab")
        await storage.create_endpoint(
            endpoint_id="ep-tr",
            name="AlwaysOn Translator",
            capability="llm",
            account_id="acc-c",
            model_name="tencent/Hy-MT3-1.8B",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=120,
            max_session_seconds=300,
            max_daily_cu=50.0,
            lifecycle_mode="always_on",
            max_model_len=4096,
        )
        mgr = EndpointManager(
            cfg,
            storage,
            ProviderRegistry({"colab": fake}),
            vault=vault,
            absence_verify_attempts=2,
            absence_verify_delay=0.0,
            on_state_change=lambda ep: events.append(build_endpoint_event_payload(ep)),
        )

        # Wake activates always-on keep_warm_active and saves token to Vault
        ep = await mgr.wake("ep-tr")
        assert ep.state == "warm"
        assert ep.keep_warm_active is True
        assert ep.provider_runtime_id == "m-s-colab-1"

        # Task 3.1: Simulate Control Plane restart with fresh EndpointManager sharing Vault
        mgr2 = EndpointManager(
            cfg,
            storage,
            ProviderRegistry({"colab": fake}),
            vault=vault,
            absence_verify_attempts=2,
            absence_verify_delay=0.0,
            on_state_change=lambda ep: events.append(build_endpoint_event_payload(ep)),
        )
        assert "ep-tr" not in mgr2._worker_tokens
        reaped = await mgr2.reap_stale_endpoints(include_warming=True)
        assert reaped == 0
        assert "ep-tr" in mgr2._worker_tokens
        assert fake.created == ["m-s-colab-1"]  # Survived restart without re-creating VM!

        # Task 3.2: Even far past idle_ttl (120s) and max_session (300s), stays warm!
        # Task 3.3: Keep-alive updates last_keepalive_at WITHOUT resetting CU watermark
        ep_cur = await storage.get_endpoint("ep-tr")
        assert ep_cur is not None
        future_ts = (ep_cur.warmed_at or now_ms()) + 400_000  # > idle_ttl & > max_session
        reaped2 = await mgr2.reap_stale_endpoints(now=future_ts)
        assert reaped2 == 0
        ep_ka = await storage.get_endpoint("ep-tr")
        assert ep_ka is not None
        assert ep_ka.state == "warm"
        assert ep_ka.last_keepalive_at == future_ts
        assert ep_ka.daily_estimated_cu > ep_cur.daily_estimated_cu

        # Task 3.3: Local vault lock TimeoutError does NOT increment health_failures
        fake.ping_mode = "lock_timeout"
        future_ts2 = future_ts + 120_000
        await mgr2.reap_stale_endpoints(now=future_ts2)
        ep_busy = await storage.get_endpoint("ep-tr")
        assert ep_busy is not None
        assert ep_busy.health_failures == 0
        assert ep_busy.state == "warm"

        # Task 3.3: Simulate Google Colab 12h VM reclamation (VM disappears, stop_runtime rc=1)
        fake.sessions.clear()
        fake.ping_mode = "fail"
        t = future_ts2
        for _ in range(3):
            t += 120_000
            await mgr2.reap_stale_endpoints(now=t)
        ep_reclaimed = await storage.get_endpoint("ep-tr")
        assert ep_reclaimed is not None
        assert ep_reclaimed.state == "sleeping"
        assert ep_reclaimed.provider_runtime_id is None
        assert ep_reclaimed.keep_warm_active is True
        assert ep_reclaimed.next_rewake_at is not None
        acc_after = await storage.get_account("acc-c")
        assert acc_after is not None and acc_after.status == AccountStatus.ACTIVE  # NOT frozen!

        # Next tick after backoff self-heals by creating m-s-colab-2 (non-blocking)!
        fake.ping_mode = "ok"
        await mgr2.reap_stale_endpoints(now=ep_reclaimed.next_rewake_at + 1000)
        await mgr2.wait_self_heal_tasks()
        ep_healed = await storage.get_endpoint("ep-tr")
        assert ep_healed is not None
        assert ep_healed.state == "warm"
        assert ep_healed.provider_runtime_id == "m-s-colab-2"
        assert ep_healed.rewake_attempts == 0

        # Task 3.2: Manual sleep sets keep_warm_active=False & pause_reason='manual'
        slept = await mgr2.sleep("ep-tr")
        assert slept.state == "sleeping"
        assert slept.keep_warm_active is False
        assert slept.pause_reason == "manual"
        # Reconciler does NOT re-wake manually paused endpoint
        await mgr2.reap_stale_endpoints(now=now_ms() + 1_000_000)
        still_sleeping = await storage.get_endpoint("ep-tr")
        assert still_sleeping is not None and still_sleeping.state == "sleeping"

        # Task 3.3: 3-strike self-heal exhaustion -> pause_reason='self_heal_exhausted'
        await storage.update_endpoint_always_on_state(
            "ep-tr",
            keep_warm_active=True,
            clear_pause_reason=True,
            rewake_attempts=0,
            clear_next_rewake_at=True,
        )
        fake.fail_bootstrap = True
        base_t = now_ms()
        expected_delays = [180_000, 600_000]
        for step in range(3):
            tick_t = base_t + step * 1_000_000
            await mgr2.reap_stale_endpoints(now=tick_t)
            await mgr2.wait_self_heal_tasks()
            if step < 2:
                ep_mid = await storage.get_endpoint("ep-tr")
                assert ep_mid is not None and ep_mid.next_rewake_at is not None
                assert ep_mid.next_rewake_at >= tick_t + expected_delays[step]
        ep_exhausted = await storage.get_endpoint("ep-tr")
        assert ep_exhausted is not None
        assert ep_exhausted.keep_warm_active is False
        assert ep_exhausted.pause_reason == "self_heal_exhausted"
        assert ep_exhausted.rewake_attempts == 3

        # Webhook payload enrichment check
        last_evt = events[-1]["endpoint"]
        assert isinstance(last_evt, dict)
        assert last_evt["lifecycle_mode"] == "always_on"
        assert last_evt["pause_reason"] == "self_heal_exhausted"
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_task_3_4_patch_endpoint_and_budget_pause(tmp_path: Path) -> None:
    from httpx import ASGITransport, AsyncClient

    from gpu_boats.app import create_app
    from gpu_boats.providers import MockProvider

    admin_key = "gb_admin_patch_test_001"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="https://test") as client,
    ):
        adm_h = {"Authorization": f"Bearer {admin_key}"}
        await client.post(
            "/api/v1/accounts",
            headers=adm_h,
            json={"id": "acc-p", "label": "Mock Colab", "provider": "colab"},
        )
        r_c = await client.post(
            "/api/v1/endpoints",
            headers=adm_h,
            json={
                "id": "ep-edit",
                "name": "Edit Me",
                "capability": "llm",
                "account_id": "acc-p",
                "model_name": "tencent/Hy-MT3-1.8B",
                "accelerator": "T4",
                "quantization": "fp16",
                "max_daily_cu": 50.0,
            },
        )
        assert r_c.status_code == 201

        # Wake -> warm
        r_w = await client.post("/api/v1/endpoints/ep-edit/wake", headers=adm_h)
        assert r_w.status_code == 200

        # Mutating model_name while warm -> 409 ENDPOINT_MUST_BE_SLEEPING
        r_bad = await client.patch(
            "/api/v1/endpoints/ep-edit",
            headers=adm_h,
            json={"model_name": "Qwen/Qwen2.5-3B-Instruct"},
        )
        assert r_bad.status_code == 409
        assert r_bad.json()["error_code"] == "ENDPOINT_MUST_BE_SLEEPING"

        # Switching to always_on while warm succeeds and activates keep_warm_active
        r_mode = await client.patch(
            "/api/v1/endpoints/ep-edit",
            headers=adm_h,
            json={"lifecycle_mode": "always_on"},
        )
        assert r_mode.status_code == 200
        assert r_mode.json()["lifecycle_mode"] == "always_on"
        assert r_mode.json()["keep_warm_active"] is True

        # Lowering max_daily_cu below current daily_estimated_cu sleeps & pauses immediately
        cur_used = r_mode.json()["daily_estimated_cu"]
        r_low = await client.patch(
            "/api/v1/endpoints/ep-edit",
            headers=adm_h,
            json={"max_daily_cu": max(0.01, round(cur_used * 0.5, 4))},
        )
        assert r_low.status_code == 200
        assert r_low.json()["state"] == "sleeping"
        assert r_low.json()["keep_warm_active"] is False
        assert r_low.json()["pause_reason"] == "daily_budget"

        # Now sleeping -> changing model_name & max_model_len succeeds
        r_ok = await client.patch(
            "/api/v1/endpoints/ep-edit",
            headers=adm_h,
            json={
                "model_name": "Qwen/Qwen2.5-3B-Instruct",
                "max_model_len": 4096,
                "max_daily_cu": 50.0,
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["model_name"] == "Qwen/Qwen2.5-3B-Instruct"
        assert r_ok.json()["max_model_len"] == 4096


@pytest.mark.asyncio
async def test_task_4_1_and_4_2_worker_script_and_openai_translation_client_compat(
    tmp_path: Path,
) -> None:
    import json as _json

    from httpx import ASGITransport, AsyncClient

    from gpu_boats.app import create_app
    from gpu_boats.endpoints import EndpointError, EndpointManager, _build_remote_worker_script
    from gpu_boats.models import ModelEndpointRecord
    from gpu_boats.providers import MockProvider
    from gpu_boats.providers.base import ExecResult
    from gpu_boats.providers.registry import ProviderRegistry

    # 1) Generated LLM worker script uses loopback vllm serve with T4 safety flags
    ep_llm = ModelEndpointRecord(
        id="ep-tr-t4",
        name="Translator T4",
        capability="llm",
        engine="auto",
        account_id="acc-1",
        model_name="tencent/Hy-MT3-1.8B",
        quantization="fp16",
        accelerator="T4",
        max_model_len=4096,
        created_at=1000,
        updated_at=1000,
    )
    script_llm = _build_remote_worker_script(ep_llm)
    assert "vllm.entrypoints.openai.api_server" in script_llm
    assert "--enforce-eager" in script_llm
    assert "--gpu-memory-utilization" in script_llm
    assert "--max-model-len" in script_llm
    assert "chat_template_kwargs" in script_llm
    assert "enable_thinking" in script_llm
    assert "assistant:" not in script_llm  # No raw prompt concatenation

    # 2) Generated embedding worker uses _model_lock & float16
    ep_emb = ep_llm.model_copy(update={"capability": "embedding", "model_name": "BAAI/bge-m3"})
    script_emb = _build_remote_worker_script(ep_emb)
    assert "with _model_lock:" in script_emb
    assert "torch.float16" in script_emb

    # 3) Remote 4xx error does NOT increment health_failures
    class _ClientErrProvider(_FakeColabLifecycleProvider):
        async def download(
            self,
            account_id: str,
            session_name: str,
            remote_path: str,
            local_path: Path,
            *,
            job_id: str,
            max_bytes: int | None = None,
        ) -> ExecResult:
            import asyncio

            payload_txt = _json.dumps(
                {"__gpuboats_client_error__": 400, "message": "prompt exceeds max_model_len"}
            )
            await asyncio.to_thread(local_path.write_text, payload_txt, encoding="utf-8")
            return ExecResult(0, "", "")

    cfg_4xx = Settings(
        data_dir=tmp_path / "d4xx",
        run_root=tmp_path / "r4xx",
        provider_mode="colab",
        colab_assign_min_spacing_seconds=0,
    )
    store_4xx = Storage(cfg_4xx.db_path)
    await store_4xx.open()
    try:
        await store_4xx.create_account(account_id="acc-4", provider="colab", label="C")
        await store_4xx.create_endpoint(
            endpoint_id="ep-4xx",
            name="4xx",
            capability="llm",
            account_id="acc-4",
            model_name="tencent/Hy-MT3-1.8B",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
            lifecycle_mode="always_on",
        )
        mgr_4xx = EndpointManager(
            cfg_4xx, store_4xx, ProviderRegistry({"colab": _ClientErrProvider()})
        )
        await mgr_4xx.wake("ep-4xx")
        for _ in range(4):
            with pytest.raises(EndpointError) as exc_400:
                await mgr_4xx.invoke_chat(
                    "ep-4xx",
                    EndpointChatRequest(messages=[ChatMessage(role="user", content="too long")]),
                )
            assert exc_400.value.status_code == 400
            assert exc_400.value.error_code == "ENDPOINT_BAD_REQUEST"
        ep_after_4xx = await store_4xx.get_endpoint("ep-4xx")
        assert ep_after_4xx is not None
        assert ep_after_4xx.state == "warm"
        assert ep_after_4xx.health_failures == 0
        await mgr_4xx.shutdown()
    finally:
        await store_4xx.close()

    # 4) OpenAI /models, synthetic SSE stream=True, OPTIONS CORS, permissive translation payload
    admin_key = "gb_admin_openai_compat_001"
    cfg = Settings(
        data_dir=tmp_path / "data_oai",
        run_root=tmp_path / "run_oai",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="https://test") as client,
    ):
        adm_h = {"Authorization": f"Bearer {admin_key}"}
        await client.post(
            "/api/v1/accounts",
            headers=adm_h,
            json={"id": "acc-oai", "label": "Mock", "provider": "colab"},
        )
        await client.post(
            "/api/v1/endpoints",
            headers=adm_h,
            json={
                "id": "ep-translate-oai",
                "name": "Translate OAI",
                "capability": "llm",
                "account_id": "acc-oai",
                "model_name": "Qwen/Qwen2.5-7B-Instruct-AWQ",
                "accelerator": "T4",
                "quantization": "auto",
                "lifecycle_mode": "always_on",
                "max_daily_cu": 50.0,
            },
        )

        # OPTIONS CORS preflight on /chat/completions & /models (no credentials allowed!)
        opt = await client.options(
            "/api/v1/endpoints/ep-translate-oai/chat/completions",
            headers={
                "Origin": "chrome-extension://immersive-translate",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
        )
        assert opt.status_code == 204
        assert opt.headers.get("access-control-allow-origin") == "*"
        assert "access-control-allow-credentials" not in opt.headers

        # GET /models discovery
        r_models = await client.get(
            "/api/v1/endpoints/ep-translate-oai/models",
            headers={**adm_h, "Origin": "https://translator.example"},
        )
        assert r_models.status_code == 200
        assert r_models.headers.get("access-control-allow-origin") == "*"
        models_body = r_models.json()
        assert models_body["object"] == "list"
        assert models_body["data"][0]["id"] == "Qwen/Qwen2.5-7B-Instruct-AWQ"

        # POST /chat/completions with stream=True + developer role + text parts + enable_thinking
        r_sse = await client.post(
            "/api/v1/endpoints/ep-translate-oai/chat/completions",
            headers={**adm_h, "Origin": "https://translator.example"},
            json={
                "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
                "messages": [
                    {"role": "developer", "content": ""},
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "Translate 'Hello world' to Chinese"}],
                    },
                ],
                "max_tokens": None,
                "max_completion_tokens": 256,
                "temperature": None,
                "top_p": 0.9,
                "stop": ["\n\n"],
                "stream": True,
                "enable_thinking": False,
            },
        )
        assert r_sse.status_code == 200
        assert r_sse.headers["content-type"].startswith("text/event-stream")
        sse_text = r_sse.text
        assert "chat.completion.chunk" in sse_text
        assert "data: [DONE]" in sse_text
        data_lines = [
            line[6:]
            for line in sse_text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert len(data_lines) >= 2
        parsed_chunks = [_json.loads(line) for line in data_lines]
        assert parsed_chunks[0]["choices"][0]["delta"]["role"] == "assistant"
        combined_text = "".join(
            c["choices"][0]["delta"].get("content", "") for c in parsed_chunks
        )
        assert "Hello world" in combined_text
        assert parsed_chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_real_vllm_serve_chat_response_schema_compat() -> None:
    """Real vllm serve returns nested/null usage fields and extra message attributes."""
    from gpu_boats.models import EndpointChatResponse

    raw_vllm = {
        "id": "chatcmpl-9d4e2a1b",
        "object": "chat.completion",
        "created": 1797481132,
        "model": "tencent/Hy-MT3-1.8B",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "你好, 常驻 GPU 端点运行正常!",
                    "reasoning_content": None,
                    "tool_calls": [],
                },
                "logprobs": None,
                "finish_reason": "stop",
                "stop_reason": None,
            }
        ],
        "usage": {
            "prompt_tokens": 35,
            "total_tokens": 48,
            "completion_tokens": 13,
            "prompt_tokens_details": None,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
        "prompt_logprobs": None,
    }
    parsed = EndpointChatResponse.model_validate(raw_vllm)
    assert parsed.choices[0].message.content == "你好, 常驻 GPU 端点运行正常!"
    assert parsed.choices[0].message.reasoning_content is None
    assert parsed.usage["total_tokens"] == 48
    assert parsed.usage["prompt_tokens_details"] is None

    # Reasoning models (Qwen4/DeepSeek-R1) return non-empty reasoning_content even if content==""
    raw_reasoning = {
        **raw_vllm,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Let me think through the three points first...",
                },
                "finish_reason": "length",
            }
        ],
    }
    parsed_r = EndpointChatResponse.model_validate(raw_reasoning)
    assert parsed_r.choices[0].message.content == ""
    assert (
        parsed_r.choices[0].message.reasoning_content
        == "Let me think through the three points first..."
    )

    # OpenAI Tool Calling (tools, tool_choice, tool_calls, tool_call_id, null content)
    from gpu_boats.endpoints import EndpointManager, _build_remote_worker_script
    from gpu_boats.models import EndpointChatRequest, ModelEndpointRecord

    tool_req = EndpointChatRequest.model_validate(
        {
            "messages": [
                {"role": "user", "content": "Check disk space"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command":"df -h"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "name": "bash", "content": "200G free"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": "Run shell command",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "reasoning_effort": "low",
        }
    )
    payload = EndpointManager._build_chat_payload(tool_req, stream=True)
    assert payload["tools"][0]["function"]["name"] == "bash"
    assert payload["tool_choice"] == "auto"
    assert payload["parallel_tool_calls"] is True
    assert payload["reasoning_effort"] == "low"
    assert payload["messages"][1]["tool_calls"][0]["id"] == "call_1"
    assert payload["messages"][2]["tool_call_id"] == "call_1"
    assert payload["messages"][2]["name"] == "bash"

    ep_llama = ModelEndpointRecord(
        id="ep-tc",
        name="TC",
        capability="llm",
        engine="llamacpp",
        account_id="acc1",
        model_name="org/qwen4-gguf",
        model_file="m.gguf",
        accelerator="A100",
        created_at=1000,
        updated_at=1000,
    )
    worker_src = _build_remote_worker_script(ep_llama)
    compile(worker_src, "gpuboats_ep_worker_tc.py", "exec")
    assert "'tools', 'tool_choice', 'parallel_tool_calls'" in worker_src
    assert "x.get('content') is not None" in worker_src


@pytest.mark.asyncio
async def test_codex_p1_p2_lifecycle_cors_webhook_and_preflight_regressions(
    tmp_path: Path,
) -> None:
    """Source-verified regression suite covering Codex P1/P2 review findings."""
    import json as _json

    import httpx
    from httpx import ASGITransport, AsyncClient
    from typer.testing import CliRunner

    from gpu_boats.app import create_app
    from gpu_boats.cli import app as cli_app
    from gpu_boats.endpoints import EndpointError, EndpointManager, _build_remote_worker_script
    from gpu_boats.estimator import preflight_endpoint_model
    from gpu_boats.models import (
        AccountStatus,
        EndpointChatRequest,
        EndpointPreflightRequest,
        ModelEndpointRecord,
        UpdateEndpointRequest,
    )
    from gpu_boats.providers import MockProvider
    from gpu_boats.providers.registry import ProviderRegistry
    from gpu_boats.security import CredentialVault
    from gpu_boats.webhooks import build_endpoint_event_payload

    # 1. Remote worker script: engine cleanup + SIGTERM + explicit ST FP16
    ts = now_ms()
    ep_llm = ModelEndpointRecord(
        id="ep-clean",
        name="Clean LLM",
        capability="llm",
        engine="vllm",
        account_id="acc-1",
        model_name="tencent/Hy-MT3-1.8B",
        accelerator="T4",
        quantization="fp16",
        created_at=ts,
        updated_at=ts,
    )
    llm_src = _build_remote_worker_script(ep_llm)
    assert "_cleanup_engine()" in llm_src
    assert "signal.signal(signal.SIGTERM, _handle_term_signal)" in llm_src
    assert "atexit.register(_cleanup_engine)" in llm_src

    ep_emb = ModelEndpointRecord(
        id="ep-emb",
        name="Embed",
        capability="embedding",
        engine="auto",
        account_id="acc-1",
        model_name="BAAI/bge-m3",
        accelerator="T4",
        quantization="fp16",
        created_at=ts,
        updated_at=ts,
    )
    emb_src = _build_remote_worker_script(ep_emb)
    assert "inspect.signature(SentenceTransformer.__init__)" in emb_src
    assert "_model = _model.half()" in emb_src

    # 2. Webhook redacts secret-bearing last_error
    ep_dirty = ep_llm.model_copy(
        update={"last_error": "CLEANUP_UNKNOWN: Authorization: Bearer sk-secret-token-123456"}
    )
    wh_payload = build_endpoint_event_payload(ep_dirty)
    assert "sk-secret-token-123456" not in str(wh_payload["endpoint"]["last_error"])

    # 3. Pre-flight fixes: model_revision, transient 503s, GGUF+config.json,
    #    non-chat arch without pipeline_tag, context > native, tiered strata engine
    seen_paths: list[str] = []

    def _hf_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        seen_paths.append(path)
        if "/api/models/org/rev-model/revision/v2" in path:
            return httpx.Response(
                200,
                json={
                    "id": "org/rev-model",
                    "sha": "v2sha",
                    "safetensors": {"total": 1_800_000_000},
                },
            )
        if "/org/rev-model/raw/v2/config.json" in path:
            return httpx.Response(
                200,
                json={
                    "architectures": ["LlamaForCausalLM"],
                    "torch_dtype": "float16",
                    "max_position_embeddings": 2048,
                    "num_hidden_layers": 24,
                    "num_key_value_heads": 8,
                    "head_dim": 64,
                },
            )
        if "/api/models/org/transient-503" in path:
            return httpx.Response(200, json={"id": "org/transient-503"})
        if "/org/transient-503/raw/main/config.json" in path:
            return httpx.Response(503, text="Service Unavailable")
        if "/api/models/org/both-503" in path or "/org/both-503/raw/main/config.json" in path:
            return httpx.Response(503, text="Service Unavailable")
        if "/api/models/org/gguf-with-cfg" in path:
            return httpx.Response(
                200,
                json={
                    "id": "org/gguf-with-cfg",
                    "siblings": [
                        {"rfilename": "model.Q4_K_M.gguf"},
                        {"rfilename": "config.json"},
                    ],
                },
            )
        if "/org/gguf-with-cfg/raw/main/config.json" in path:
            return httpx.Response(200, json={"architectures": ["LlamaForCausalLM"]})
        if "/api/models/org/whisper-no-tag" in path:
            return httpx.Response(200, json={"id": "org/whisper-no-tag"})
        if "/org/whisper-no-tag/raw/main/config.json" in path:
            return httpx.Response(
                200,
                json={
                    "architectures": ["WhisperForConditionalGeneration"],
                    "model_type": "whisper",
                },
            )
        if "/api/models/org/huge-tiered" in path:
            return httpx.Response(
                200,
                json={"id": "org/huge-tiered", "safetensors": {"total": 35_000_000_000}},
            )
        if "/org/huge-tiered/raw/main/config.json" in path:
            return httpx.Response(
                200, json={"architectures": ["Qwen2ForCausalLM"], "torch_dtype": "bfloat16"}
            )
        return httpx.Response(404, json={"error": "not found"})

    tr = httpx.MockTransport(_hf_handler)

    # 3a. Revision fetched & max_model_len > native_max_pos blocked
    pf_rev = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/rev-model",
            model_revision="v2",
            capability="llm",
            accelerator="T4",
            quantization="fp16",
            max_model_len=4096,
        ),
        transport=tr,
    )
    assert any("/revision/v2" in p for p in seen_paths)
    assert any("/raw/v2/config.json" in p for p in seen_paths)
    assert any(b.code == "CONTEXT_EXCEEDS_NATIVE" for b in pf_rev.blockers)

    # 3b. Partial 503 config.json does NOT produce false FAKE_QUANTIZATION
    pf_partial = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/transient-503",
            capability="llm",
            accelerator="T4",
            quantization="awq",
        ),
        transport=tr,
    )
    assert not any(b.code == "FAKE_QUANTIZATION" for b in pf_partial.blockers)
    assert any(w.code == "HF_CONFIG_UNAVAILABLE" for w in pf_partial.warnings)

    # 3c. Double 503 treated as HF_UNREACHABLE (not verified compatible)
    pf_503 = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/both-503", capability="llm", accelerator="T4", quantization="fp16"
        ),
        transport=tr,
    )
    assert pf_503.hf_reachable is False
    assert any(w.code == "HF_UNREACHABLE" for w in pf_503.warnings)

    # 3d. GGUF-only with config.json routes to llamacpp under auto, blocked under vllm
    pf_gguf_auto = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/gguf-with-cfg", capability="llm", accelerator="T4", engine="auto"
        ),
        transport=tr,
    )
    assert pf_gguf_auto.resolved_engine == "llamacpp"
    pf_gguf = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/gguf-with-cfg",
            capability="llm",
            accelerator="T4",
            quantization="fp16",
            engine="vllm",
        ),
        transport=tr,
    )
    assert any(b.code == "CAPABILITY_MODEL_MISMATCH" for b in pf_gguf.blockers)

    # 3e. Whisper without pipeline_tag blocked on LLM
    pf_whisper = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/whisper-no-tag", capability="llm", accelerator="T4", quantization="fp16"
        ),
        transport=tr,
    )
    assert any(b.code == "CAPABILITY_MODEL_MISMATCH" for b in pf_whisper.blockers)

    # 3f. Tiered engine 'strata' skips vLLM full-VRAM OOM
    pf_strata = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/huge-tiered",
            capability="llm",
            accelerator="L4",
            quantization="fp16",
            engine="strata",
        ),
        transport=tr,
    )
    assert pf_strata.status != "incompatible"
    assert any(w.code == "TIERED_ENGINE_OFFLOAD" for w in pf_strata.warnings)

    # 4. Lifecycle regressions: paused endpoint cannot wake via inference, durable pause on stop
    #    failure, startup lock_busy deferral, no double probe, cross-mode self-heal fence,
    #    and generic exec TimeoutError counted as failure
    cfg = Settings(
        data_dir=tmp_path / "life",
        run_root=tmp_path / "life-run",
        provider_mode="colab",
        endpoint_keepalive_interval_seconds=60,
        colab_assign_min_spacing_seconds=0,
    )
    storage = Storage(cfg.db_path)
    await storage.open()
    vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)
    fake = _FakeColabLifecycleProvider()
    try:
        await storage.create_account(account_id="acc-c", provider="colab", label="Colab")
        await storage.create_endpoint(
            endpoint_id="ep-paused",
            name="Paused AlwaysOn",
            capability="llm",
            account_id="acc-c",
            model_name="tencent/Hy-MT3-1.8B",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=120,
            max_session_seconds=300,
            max_daily_cu=50.0,
            lifecycle_mode="always_on",
            max_model_len=4096,
        )
        mgr = EndpointManager(
            cfg,
            storage,
            ProviderRegistry({"colab": fake}),
            vault=vault,
            absence_verify_attempts=2,
            absence_verify_delay=0.0,
        )
        await mgr.wake("ep-paused")

        # 4a. Startup lock_busy defers verification & blocks inference until verified
        mgr_restart = EndpointManager(
            cfg,
            storage,
            ProviderRegistry({"colab": fake}),
            vault=vault,
            absence_verify_attempts=2,
            absence_verify_delay=0.0,
        )
        fake.ping_mode = "lock_timeout"
        await mgr_restart.reap_stale_endpoints(include_warming=True)
        assert "ep-paused" not in mgr_restart._worker_tokens
        assert "ep-paused" in mgr_restart._unverified_startup_endpoints
        with pytest.raises(EndpointError) as ver_exc:
            await mgr_restart.invoke_chat(
                "ep-paused",
                EndpointChatRequest(messages=[ChatMessage(role="user", content="hi")]),
            )
        assert ver_exc.value.error_code == "ENDPOINT_VERIFYING"

        # Succeeding startup probe does NOT probe twice in same pass even if stale > keepalive
        fake.ping_mode = "ok"
        before_pings = fake.ping_calls
        await mgr_restart.reap_stale_endpoints(now=now_ms() + 600_000)
        assert fake.ping_calls - before_pings == 1
        assert "ep-paused" not in mgr_restart._unverified_startup_endpoints
        assert "ep-paused" in mgr_restart._worker_tokens

        # 4b. Generic execution TimeoutError DOES increment health_failures
        fake.ping_mode = "exec_timeout"
        await mgr_restart.reap_stale_endpoints(now=now_ms() + 1_200_000)
        ep_to = await storage.get_endpoint("ep-paused")
        assert ep_to is not None and ep_to.health_failures == 1

        # 4c. Manual sleep persists pause intent BEFORE remote cleanup, even if stop fails!
        async def _fail_stop(*_a: object, **_kw: object) -> object:
            from gpu_boats.providers.base import ExecResult

            return ExecResult(1, "", "provider API down")

        orig_stop = fake.stop_runtime
        fake.stop_runtime = _fail_stop  # type: ignore[method-assign]
        with pytest.raises(EndpointError) as stop_exc:
            await mgr_restart.sleep("ep-paused")
        assert stop_exc.value.error_code == "ENDPOINT_CLEANUP_UNKNOWN"
        ep_after_fail_stop = await storage.get_endpoint("ep-paused")
        assert ep_after_fail_stop is not None
        assert ep_after_fail_stop.keep_warm_active is False
        assert ep_after_fail_stop.pause_reason == "manual"
        fake.stop_runtime = orig_stop  # type: ignore[method-assign]
        await storage.update_account_status("acc-c", status=AccountStatus.ACTIVE)
        await mgr_restart.sleep("ep-paused")

        # 4d. Inference MUST NOT wake explicitly paused always-on endpoint (both wait=True/False)
        created_before = len(fake.created)
        with pytest.raises(EndpointError) as pause_exc:
            await mgr_restart.invoke_chat(
                "ep-paused",
                EndpointChatRequest(
                    messages=[ChatMessage(role="user", content="hello")], wait=True
                ),
            )
        assert pause_exc.value.error_code == "ENDPOINT_PAUSED"
        assert len(fake.created) == created_before

        # 4e. Cross-mode fence: mock-mode sleeping always-on endpoint must NOT auto-wake in live
        await storage.create_endpoint(
            endpoint_id="ep-mock-orphan",
            name="Mock Orphan",
            capability="llm",
            account_id="acc-c",
            model_name="tencent/Hy-MT3-1.8B",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=120,
            max_session_seconds=300,
            max_daily_cu=50.0,
            lifecycle_mode="always_on",
            max_model_len=4096,
        )
        conn = storage._require_conn()
        await conn.execute(
            "UPDATE model_endpoints SET provider_mode = 'mock', keep_warm_active = 1 "
            "WHERE id = 'ep-mock-orphan'"
        )
        await conn.commit()
        await mgr_restart.reap_stale_endpoints(now=now_ms() + 2_000_000)
        await mgr_restart.wait_self_heal_tasks()
        ep_mock_row = await storage.get_endpoint("ep-mock-orphan")
        assert ep_mock_row is not None and ep_mock_row.state == "sleeping"
        assert len(fake.created) == created_before
    finally:
        await storage.close()

    # 5. Bearer-only CORS enforcement + PATCH state-first 409 + explicit max_model_len preservation
    admin_key = "gb_admin_codex_cors_001"
    cfg_api = Settings(
        data_dir=tmp_path / "api",
        run_root=tmp_path / "api-run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
        altcha_enabled=False,
        allow_insecure_http_auth=True,
        cookie_secure="never",
    )
    app = create_app(cfg_api, provider=MockProvider(cfg_api.log_dir), start_scheduler=False)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8000") as client,
    ):
        adm_h = {"Authorization": f"Bearer {admin_key}"}
        await client.post(
            "/api/v1/accounts",
            headers=adm_h,
            json={"id": "acc-cors", "label": "Mock", "provider": "colab"},
        )
        await client.post(
            "/api/v1/endpoints",
            headers=adm_h,
            json={
                "id": "ep-cors",
                "name": "CORS Ep",
                "capability": "llm",
                "account_id": "acc-cors",
                "model_name": "org/rev-model",
                "accelerator": "T4",
                "quantization": "fp16",
                "max_model_len": 2048,
            },
        )
        # Attach mock HF transport to verify PATCH preserves explicit 2048 and 409 precedes HF call
        app.state.services._hf_transport = tr
        r_patch_keep = await client.patch(
            "/api/v1/endpoints/ep-cors",
            headers=adm_h,
            json={"model_revision": "v2"},
        )
        assert r_patch_keep.status_code == 200, r_patch_keep.text
        assert r_patch_keep.json()["max_model_len"] == 2048  # Preserved explicit operator cap!

        # Wake endpoint -> runtime-bound PATCH with invalid quant returns 409 (not 422)
        r_w = await client.post("/api/v1/endpoints/ep-cors/wake", headers=adm_h)
        assert r_w.status_code == 200
        r_warm_patch = await client.patch(
            "/api/v1/endpoints/ep-cors",
            headers=adm_h,
            json={"quantization": "bf16"},
        )
        assert r_warm_patch.status_code == 409
        assert r_warm_patch.json()["error_code"] == "ENDPOINT_MUST_BE_SLEEPING"

        # Cross-origin cookie-only request rejected with 401 BEARER_REQUIRED_FOR_CORS
        r_xo_cookie = await client.get(
            "/api/v1/endpoints/ep-cors/models",
            headers={"Origin": "https://evil.example", "Cookie": "gb_session=fake-session"},
        )
        assert r_xo_cookie.status_code == 401
        assert r_xo_cookie.json()["error_code"] == "BEARER_REQUIRED_FOR_CORS"

        # Cross-origin mixed cookie + invalid Bearer does NOT fall back to cookie
        r_xo_mixed = await client.get(
            "/api/v1/endpoints/ep-cors/models",
            headers={
                "Origin": "https://evil.example",
                "Cookie": "gb_session=fake-session",
                "Authorization": "Bearer invalid-key",
            },
        )
        assert r_xo_mixed.status_code == 401

        # Cross-origin valid Bearer succeeds with Access-Control-Allow-Origin: *
        r_xo_ok = await client.get(
            "/api/v1/endpoints/ep-cors/models",
            headers={"Origin": "https://translator.example", **adm_h},
        )
        assert r_xo_ok.status_code == 200
        assert r_xo_ok.headers.get("access-control-allow-origin") == "*"
        assert "access-control-allow-credentials" not in r_xo_ok.headers

    # 6. CLI documented options work via Typer CliRunner (--lifecycle-mode, optional --name)
    runner = CliRunner()
    res_help_create = runner.invoke(cli_app, ["endpoints", "create", "--help"])
    assert res_help_create.exit_code == 0
    assert "--lifecycle-mode" in res_help_create.output
    res_help_update = runner.invoke(cli_app, ["endpoints", "update", "--help"])
    assert res_help_update.exit_code == 0
    assert "--lifecycle-mode" in res_help_update.output
    res_help_wake = runner.invoke(cli_app, ["endpoints", "wake", "--help"])
    assert res_help_wake.exit_code == 0
    assert "--timeout" in res_help_wake.output
    _ = UpdateEndpointRequest(lifecycle_mode="always_on")
    _ = _json.dumps({"ok": True})


@pytest.mark.asyncio
async def test_models_cu_cap_1000_server_keys_and_fp8_accelerator_matrix() -> None:
    """Task 1.1+1.2: widened max_daily_cu, server key stripping, and FP8 multi-GPU matrix."""
    import httpx

    from gpu_boats.estimator import preflight_endpoint_model
    from gpu_boats.models import (
        EndpointPreflightRequest,
        EndpointRuntimeLogsResponse,
        UpsertMediaStudioRuntimeRequest,
        normalize_engine_config,
    )

    # 1. max_daily_cu up to 1000.0 accepted; 1000.5 rejected
    req_600 = CreateEndpointRequest(
        id="ep-h100-cap",
        name="H100 Cap",
        capability="llm",
        account_id="acc1",
        model_name="org/model",
        accelerator="H100",
        max_daily_cu=600.0,
        engine_config={"tier_max_model_lens": {"L4": 131072}, "custom_flag": "ok"},
    )
    assert req_600.max_daily_cu == 600.0
    assert req_600.engine_config == {"custom_flag": "ok"}  # server-owned key stripped!

    req_1000 = CreateEndpointRequest(
        id="ep-h100-max",
        name="H100 Max",
        capability="llm",
        account_id="acc1",
        model_name="org/model",
        accelerator="H100",
        max_daily_cu=1000.0,
    )
    assert req_1000.max_daily_cu == 1000.0

    with pytest.raises(ValidationError):
        CreateEndpointRequest(
            id="ep-h100-over",
            name="Over",
            capability="llm",
            account_id="acc1",
            model_name="org/model",
            max_daily_cu=1001.0,
        )
    with pytest.raises(ValidationError):
        UpdateEndpointRequest(max_daily_cu=1001.0)
    with pytest.raises(ValidationError):
        UpsertMediaStudioRuntimeRequest(
            accelerator_fallback=[{"accelerator": "H100", "high_mem": True}],  # type: ignore[list-item]
            max_daily_cu=1001.0,
        )

    # normalize_engine_config accepts valid server-computed tier_max_model_lens for vllm & llamacpp
    vllm_norm = normalize_engine_config(
        {"tier_max_model_lens": {"a100": 16384, "L4": 4096, "bad!": 999999}},
        engine="vllm",
    )
    assert vllm_norm == {"tier_max_model_lens": {"A100": 16384, "L4": 4096}}
    llama_norm = normalize_engine_config(
        {"n_gpu_layers": -1, "tier_max_model_lens": {"L4": 8192}},
        engine="llamacpp",
    )
    assert llama_norm["tier_max_model_lens"] == {"L4": 8192}

    logs_obj = EndpointRuntimeLogsResponse(
        configured=True,
        runtime_id="ep-1",
        engine="llamacpp",
        active_accelerator="L4",
        active_max_model_len=4096,
    )
    assert logs_obj.engine == "llamacpp"
    assert logs_obj.active_max_model_len == 4096

    # 2. Single-probe FP8 SafeTensors matrix: T4/A100 blocked, L4/H100 compatible
    api_calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal api_calls
        url = str(request.url)
        if "/api/models/org/fp8-7b" in url:
            api_calls += 1
            return httpx.Response(
                200,
                json={
                    "id": "org/fp8-7b",
                    "sha": "a" * 40,
                    "gated": False,
                    "pipeline_tag": "text-generation",
                    "siblings": [{"rfilename": "model.safetensors"}],
                    "safetensors": {"parameters": {"F8_E4M3": 7_000_000_000}},
                },
            )
        if "/raw/" in url and url.endswith("config.json"):
            return httpx.Response(
                200,
                json={
                    "architectures": ["Qwen2ForCausalLM"],
                    "model_type": "qwen2",
                    "num_hidden_layers": 28,
                    "hidden_size": 3584,
                    "num_attention_heads": 28,
                    "num_key_value_heads": 4,
                    "max_position_embeddings": 32768,
                    "quantization_config": {"quant_method": "fp8"},
                },
            )
        return httpx.Response(404)

    pf = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/fp8-7b",
            capability="llm",
            accelerator="T4",
            candidate_accelerators=["t4", "a100", "l4", "h100"],
            quantization="auto",
            engine="auto",
            max_model_len=16384,
        ),
        transport=httpx.MockTransport(_handler),
    )
    assert api_calls == 1
    assert pf.status == "incompatible"  # primary T4 cannot run FP8
    by_acc = {item.accelerator: item for item in pf.accelerator_matrix}
    assert list(by_acc.keys()) == ["T4", "A100", "L4", "H100"]
    assert by_acc["T4"].status == "incompatible"
    assert by_acc["T4"].primary_issue_code == "UNSUPPORTED_QUANTIZATION"
    assert by_acc["A100"].status == "incompatible"
    assert by_acc["A100"].primary_issue_code == "UNSUPPORTED_QUANTIZATION"
    assert by_acc["L4"].status == "compatible"
    assert by_acc["H100"].status == "compatible"
    assert by_acc["H100"].recommended_max_model_len is not None
    assert by_acc["H100"].cu_per_hour == 22.0


@pytest.mark.asyncio
async def test_extended_idle_scale_to_zero_receives_keepalive_and_still_sleeps_at_ttl(
    tmp_path: Path,
) -> None:
    """Task 2.5: scale_to_zero with idle_ttl > 1800s gets Colab keep-alive & sleeps at TTL."""
    from typing import Any

    from gpu_boats.endpoints import EndpointManager
    from gpu_boats.providers import MockProvider, ProviderRegistry
    from gpu_boats.security import CredentialVault

    settings = Settings(
        data_dir=tmp_path / "data",
        provider_mode="mock",
        endpoint_keepalive_interval_seconds=600,
    )
    storage = Storage(settings.db_path)
    await storage.open()
    try:
        await storage.create_account(account_id="acc-ext", label="Ext", provider="colab")
        mock = MockProvider(settings.log_dir)
        reg = ProviderRegistry()
        reg.register("colab", mock)
        vault = CredentialVault(settings.vault_dir, settings.master_key_path, settings.run_root)
        mgr = EndpointManager(settings, storage, reg, vault=vault)

        ep = await storage.create_endpoint(
            endpoint_id="ep-ext-4h",
            name="Extended Idle 4h",
            capability="llm",
            engine="vllm",
            account_id="acc-ext",
            model_name="Qwen/Qwen2.5-3B-Instruct",
            model_revision=None,
            quantization="fp16",
            accelerator="L4",
            lifecycle_mode="scale_to_zero",
            idle_ttl_seconds=14400,
            max_session_seconds=43200,
            max_daily_cu=120.0,
        )
        woken = await mgr.wake(ep.id)
        assert woken.state == "warm"
        assert woken.warmed_at is not None
        base_ts = woken.warmed_at
        # Seed last_invoked_at explicitly to test that keep-alive does NOT reset it
        await storage.update_endpoint_state(ep.id, state="warm", last_invoked_at=base_ts)

        probed_count = 0
        orig_probe = mgr._probe_remote_healthz

        async def _counting_probe(
            provider: Any, ep: Any, worker_token: str | None
        ) -> str:
            nonlocal probed_count
            probed_count += 1
            return await orig_probe(provider, ep, worker_token)

        mgr._probe_remote_healthz = _counting_probe  # type: ignore[method-assign]

        # 1. Advance 20 min (< 4h idle TTL, > 10m keepalive interval): probes & stays warm
        t_20m = base_ts + 20 * 60 * 1000
        reaped_1 = await mgr.reap_stale_endpoints(now=t_20m)
        assert reaped_1 == 0
        assert probed_count == 1
        ep_after_ka = await storage.get_endpoint(ep.id)
        assert ep_after_ka is not None
        assert ep_after_ka.state == "warm"
        assert ep_after_ka.last_keepalive_at == t_20m
        assert ep_after_ka.last_invoked_at == base_ts  # idle clock preserved!

        # 2. Advance past 4h idle TTL (4h + 1m since last_invoked_at): sleeps to 0 CU, no self-heal
        t_over_4h = base_ts + (14400 + 60) * 1000
        reaped_2 = await mgr.reap_stale_endpoints(now=t_over_4h)
        assert reaped_2 == 1
        ep_slept = await storage.get_endpoint(ep.id)
        assert ep_slept is not None
        assert ep_slept.state == "sleeping"
        assert ep_slept.next_rewake_at is None
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_codex_workbench_preflight_services_and_model_regressions(
    tmp_path: Path,
) -> None:
    """Codex P1/P2 regressions: 24-key engine_config, H100 65k ctx, sub-2048 ctx,
    image matrix, primary FP8 matrix blocker, and offline PATCH tier_max_model_lens preservation."""
    import httpx

    from gpu_boats.endpoints import EndpointManager
    from gpu_boats.estimator import preflight_endpoint_model
    from gpu_boats.models import (
        AcceleratorTierSpec,
        CreateAccountRequest,
        EndpointPreflightRequest,
        normalize_engine_config,
    )
    from gpu_boats.providers import MockProvider, ProviderRegistry
    from gpu_boats.scheduler import Scheduler
    from gpu_boats.security import CredentialVault
    from gpu_boats.services import ControlPlaneServices, ServiceError
    from gpu_boats.templates import TemplateRegistry

    # 1. B-P2-9: 24 operator vLLM fields + server-owned tier_max_model_lens does not raise
    op_fields: dict[str, object] = {f"opt_{i}": i for i in range(24)}
    op_fields["tier_max_model_lens"] = {"A100": 16384, "L4": 4096}
    norm = normalize_engine_config(op_fields, engine="vllm")
    assert len(norm) == 25
    assert norm["tier_max_model_lens"] == {"A100": 16384, "L4": 4096}

    # 2. B-P1-8 & B-P2-2: H100 explicit 65536 ctx not capped at 32768; sub-2048 vLLM ctx works
    def _vllm_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/api/models/org/longctx-3b" in url:
            return httpx.Response(
                200,
                json={
                    "id": "org/longctx-3b",
                    "sha": "1" * 40,
                    "gated": False,
                    "pipeline_tag": "text-generation",
                    "siblings": [{"rfilename": "model.safetensors"}],
                    "safetensors": {"parameters": {"BF16": 3_000_000_000}},
                },
            )
        if "/org/longctx-3b/raw/" in url and url.endswith("config.json"):
            return httpx.Response(
                200,
                json={
                    "architectures": ["Qwen2ForCausalLM"],
                    "model_type": "qwen2",
                    "num_hidden_layers": 36,
                    "hidden_size": 2048,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "max_position_embeddings": 131072,
                    "torch_dtype": "bfloat16",
                },
            )
        if "/api/models/org/tight-fp16" in url:
            return httpx.Response(
                200,
                json={
                    "id": "org/tight-fp16",
                    "sha": "2" * 40,
                    "gated": False,
                    "pipeline_tag": "text-generation",
                    "siblings": [{"rfilename": "model.safetensors"}],
                    "safetensors": {"parameters": {"FP16": 5_400_000_000}},
                },
            )
        if "/org/tight-fp16/raw/" in url and url.endswith("config.json"):
            return httpx.Response(
                200,
                json={
                    "architectures": ["LlamaForCausalLM"],
                    "model_type": "llama",
                    "num_hidden_layers": 40,
                    "hidden_size": 4096,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 32,
                    "max_position_embeddings": 8192,
                    "torch_dtype": "float16",
                },
            )
        if "/api/models/org/fp8-primary-7b" in url:
            return httpx.Response(
                200,
                json={
                    "id": "org/fp8-primary-7b",
                    "sha": "3" * 40,
                    "gated": False,
                    "pipeline_tag": "text-generation",
                    "siblings": [{"rfilename": "model.safetensors"}],
                    "safetensors": {"parameters": {"F8_E4M3": 7_000_000_000}},
                },
            )
        if "/org/fp8-primary-7b/raw/" in url and url.endswith("config.json"):
            return httpx.Response(
                200,
                json={
                    "architectures": ["Qwen2ForCausalLM"],
                    "model_type": "qwen2",
                    "num_hidden_layers": 28,
                    "hidden_size": 3584,
                    "num_attention_heads": 28,
                    "num_key_value_heads": 4,
                    "max_position_embeddings": 32768,
                    "quantization_config": {"quant_method": "fp8"},
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_vllm_handler)

    pf_64k = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/longctx-3b",
            capability="llm",
            accelerator="H100",
            candidate_accelerators=["H100", "L4"],
            quantization="fp16",
            engine="vllm",
            max_model_len=65536,
        ),
        transport=transport,
    )
    assert pf_64k.status in ("compatible", "warning")
    assert pf_64k.recommended_max_model_len == 65536
    by_acc_64k = {m.accelerator: m for m in pf_64k.accelerator_matrix}
    assert by_acc_64k["H100"].recommended_max_model_len == 65536

    # Sub-2048 explicit context (1024) accepted when 2048 would exceed tight KV budget on T4
    pf_1k = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/tight-fp16",
            capability="llm",
            accelerator="T4",
            candidate_accelerators=["T4", "L4"],
            quantization="fp16",
            engine="vllm",
            max_model_len=1024,
        ),
        transport=transport,
    )
    by_acc_1k = {m.accelerator: m for m in pf_1k.accelerator_matrix}
    assert pf_1k.status != "incompatible"
    assert by_acc_1k["T4"].status != "incompatible"
    assert by_acc_1k["T4"].recommended_max_model_len == 1024
    # Same model without explicit sub-2048 ctx still requires >=2048 tokens -> OOM on T4
    pf_default_ctx = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="org/tight-fp16",
            capability="llm",
            accelerator="T4",
            candidate_accelerators=["T4", "L4"],
            quantization="fp16",
            engine="vllm",
        ),
        transport=transport,
    )
    assert pf_default_ctx.status == "incompatible"
    assert {m.accelerator: m for m in pf_default_ctx.accelerator_matrix}["T4"].status == (
        "incompatible"
    )

    # 3. B-P2-7: Image preflight populates accelerator_matrix
    pf_img = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="minimax-h3-image",
            capability="image",
            accelerator="L4",
            candidate_accelerators=["H100", "L4", "T4"],
            fetch_hf=False,
        ),
        transport=transport,
    )
    assert [m.accelerator for m in pf_img.accelerator_matrix] == ["H100", "L4", "T4"]

    # 4. B-P1-6 & B-P1-7: Primary GPU FP8 blocked on A100; offline PATCH preserves tier caps
    cfg = Settings(data_dir=tmp_path / "data", run_root=tmp_path / "run", provider_mode="mock")
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)
        mock = MockProvider(cfg.log_dir)
        reg = ProviderRegistry({"colab": mock})
        mgr = EndpointManager(cfg, storage, reg, vault=vault)
        sched = Scheduler(cfg, storage, reg)
        svc = ControlPlaneServices(
            cfg,
            storage,
            reg,
            sched,
            TemplateRegistry(Path("templates")),
            vault=vault,
            endpoints=mgr,
        )
        svc._hf_transport = transport  # type: ignore[attr-defined]
        await svc.create_account(
            CreateAccountRequest(id="acc-reg", provider="colab", label="Mock Colab")
        )

        # Primary A100 with FP8 SafeTensors -> deterministic 422 UNSUPPORTED_QUANTIZATION
        with pytest.raises(ServiceError) as exc_fp8:
            await svc.create_endpoint(
                CreateEndpointRequest(
                    id="ep-a100-fp8",
                    name="A100 FP8",
                    capability="llm",
                    engine="vllm",
                    account_id="acc-reg",
                    model_name="org/fp8-primary-7b",
                    quantization="auto",
                    accelerator="A100",
                    allow_risky_deploy=True,
                )
            )
        assert exc_fp8.value.status_code == 422
        assert exc_fp8.value.error_code == "UNSUPPORTED_QUANTIZATION"

        # Mixed H100 -> L4 creates tier_max_model_lens, and offline non-model PATCH preserves it
        created = await svc.create_endpoint(
            CreateEndpointRequest(
                id="ep-keep-caps",
                name="Keep Caps",
                capability="llm",
                engine="vllm",
                account_id="acc-reg",
                model_name="org/longctx-3b",
                quantization="fp16",
                accelerator="H100",
                accelerator_fallback=[
                    AcceleratorTierSpec(accelerator="H100", high_mem=True),
                    AcceleratorTierSpec(accelerator="L4", high_mem=False),
                ],
                max_model_len=65536,
                max_daily_cu=120.0,
            )
        )
        orig_caps = created.engine_config.get("tier_max_model_lens")
        assert isinstance(orig_caps, dict)
        assert orig_caps["H100"] == 65536
        assert "L4" in orig_caps

        patched = await svc.update_endpoint(
            "ep-keep-caps",
            UpdateEndpointRequest(name="Keep Caps Renamed", max_daily_cu=150.0),
        )
        assert patched.name == "Keep Caps Renamed"
        assert patched.engine_config.get("tier_max_model_lens") == orig_caps
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_circuit_breaker_dedups_rapid_retry_bursts_and_recovers_on_grace_probe(
    tmp_path: Path,
) -> None:
    """Rapid client retry bursts coalesce into 1 strike, and grace /healthz probe preserves
    recovered GPUs instead of immediately calling stop_runtime."""
    import asyncio
    from typing import Any

    from gpu_boats.endpoints import EndpointManager
    from gpu_boats.providers import MockProvider, ProviderRegistry
    from gpu_boats.security import CredentialVault

    settings = Settings(data_dir=tmp_path / "cb_dedup", provider_mode="mock")
    storage = Storage(settings.db_path)
    await storage.open()
    try:
        await storage.create_account(account_id="acc-cb1", label="CB1", provider="colab")
        mock = MockProvider(settings.log_dir)
        stop_calls: list[str] = []
        orig_stop = mock.stop_runtime

        async def _tracking_stop(
            account_id: str, session_or_endpoint: str, *, job_id: str | None = None
        ) -> Any:
            stop_calls.append(session_or_endpoint)
            return await orig_stop(account_id, session_or_endpoint, job_id=job_id)

        mock.stop_runtime = _tracking_stop  # type: ignore[method-assign]
        reg = ProviderRegistry()
        reg.register("colab", mock)
        vault = CredentialVault(settings.vault_dir, settings.master_key_path, settings.run_root)
        mgr = EndpointManager(
            settings,
            storage,
            reg,
            vault=vault,
            failure_dedup_window_seconds=30.0,
            circuit_breaker_grace_seconds=0.12,
            circuit_breaker_confirm_probe=True,
        )
        ep = await storage.create_endpoint(
            endpoint_id="ep-cb-dedup",
            name="CB Dedup",
            capability="llm",
            engine="llamacpp",
            account_id="acc-cb1",
            model_name="org/qwen-test",
            model_revision=None,
            quantization="auto",
            accelerator="A100",
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=120.0,
        )
        warm = await mgr.wake(ep.id)
        assert warm.state == "warm"

        # 1. Rapid sequential + concurrent retry burst (5 failures within <30s) -> only 1 strike!
        await asyncio.gather(
            mgr._record_worker_failure(warm, "ENDPOINT_INVOKE_FAILED"),
            mgr._record_worker_failure(warm, "ENDPOINT_INVOKE_FAILED"),
            mgr._record_worker_failure(warm, "ENDPOINT_INVOKE_FAILED"),
        )
        await mgr._record_worker_failure(warm, "ENDPOINT_STREAM_ERROR")
        await mgr._record_worker_failure(warm, "ENDPOINT_STREAM_FAILED")
        after_burst = await storage.get_endpoint(ep.id)
        assert after_burst is not None
        assert after_burst.health_failures == 1
        assert after_burst.state == "warm"
        assert stop_calls == []

        # 2. Success resets both health_failures and dedup marker
        await mgr._record_worker_success(warm)
        after_ok = await storage.get_endpoint(ep.id)
        assert after_ok is not None
        assert after_ok.health_failures == 0
        assert ep.id not in mgr._last_failure_counted_mono

        # 3. Simulate 3 spaced failures (disable dedup to trip cleanly) + grace probe returning "ok"
        mgr._failure_dedup_window_seconds = 0.0
        probe_calls = 0

        async def _recover_probe(provider: Any, ep: Any, worker_token: str | None) -> str:
            nonlocal probe_calls
            probe_calls += 1
            return "ok"

        mgr._probe_remote_healthz = _recover_probe  # type: ignore[method-assign]
        for _ in range(3):
            await mgr._record_worker_failure(warm, "ENDPOINT_INVOKE_FAILED")

        draining = await storage.get_endpoint(ep.id)
        assert draining is not None
        assert draining.state == "draining"
        assert ep.id in mgr._cb_confirming

        # Reaper must NOT prematurely kill the runtime while grace confirmation is active
        reaped = await mgr.reap_stale_endpoints()
        assert reaped == 0
        assert stop_calls == []

        # Wait for grace confirmation probe to recover draining -> warm
        for _ in range(40):
            cur = await storage.get_endpoint(ep.id)
            if cur is not None and cur.state == "warm":
                break
            await asyncio.sleep(0.02)

        recovered = await storage.get_endpoint(ep.id)
        assert recovered is not None
        assert recovered.state == "warm"
        assert recovered.health_failures == 0
        assert recovered.last_error is None
        assert recovered.provider_runtime_id == warm.provider_runtime_id
        assert probe_calls == 1
        assert stop_calls == []
        await mgr.shutdown()
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_circuit_breaker_grace_probe_releases_dead_runtime_and_honors_kill_switch(
    tmp_path: Path,
) -> None:
    """When grace /healthz still fails (or kill_switch activates), circuit breaker releases GPU."""
    import asyncio
    from typing import Any

    from gpu_boats.endpoints import EndpointManager
    from gpu_boats.providers import MockProvider, ProviderRegistry
    from gpu_boats.security import CredentialVault

    settings = Settings(data_dir=tmp_path / "cb_dead", provider_mode="mock")
    storage = Storage(settings.db_path)
    await storage.open()
    try:
        await storage.create_account(account_id="acc-cb2", label="CB2", provider="colab")
        mock = MockProvider(settings.log_dir)
        reg = ProviderRegistry()
        reg.register("colab", mock)
        vault = CredentialVault(settings.vault_dir, settings.master_key_path, settings.run_root)
        mgr = EndpointManager(
            settings,
            storage,
            reg,
            vault=vault,
            failure_dedup_window_seconds=0.0,
            circuit_breaker_grace_seconds=0.03,
            circuit_breaker_confirm_probe=True,
        )

        # Case A: Grace probe still returns "failed" -> must stop runtime cleanly (0 CU)
        ep_dead = await storage.create_endpoint(
            endpoint_id="ep-cb-dead",
            name="CB Dead",
            capability="llm",
            engine="llamacpp",
            account_id="acc-cb2",
            model_name="org/qwen-test",
            model_revision=None,
            quantization="auto",
            accelerator="A100",
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=120.0,
        )
        warm_dead = await mgr.wake(ep_dead.id)
        assert warm_dead.state == "warm"

        async def _dead_probe(provider: Any, ep: Any, worker_token: str | None) -> str:
            return "failed"

        mgr._probe_remote_healthz = _dead_probe  # type: ignore[method-assign]
        for _ in range(3):
            await mgr._record_worker_failure(warm_dead, "ENDPOINT_INVOKE_FAILED")

        for _ in range(50):
            cur = await storage.get_endpoint(ep_dead.id)
            if cur is not None and cur.state == "sleeping":
                break
            await asyncio.sleep(0.02)

        final_dead = await storage.get_endpoint(ep_dead.id)
        assert final_dead is not None
        assert final_dead.state == "sleeping"
        assert final_dead.provider_runtime_id is None

        # Case B: Kill switch activates during grace -> must NOT recover even if probe would be ok
        ep_ks = await storage.create_endpoint(
            endpoint_id="ep-cb-ks",
            name="CB KillSwitch",
            capability="llm",
            engine="llamacpp",
            account_id="acc-cb2",
            model_name="org/qwen-test",
            model_revision=None,
            quantization="auto",
            accelerator="A100",
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=120.0,
        )
        warm_ks = await mgr.wake(ep_ks.id)
        assert warm_ks.state == "warm"

        async def _ok_probe(provider: Any, ep: Any, worker_token: str | None) -> str:
            return "ok"

        mgr._probe_remote_healthz = _ok_probe  # type: ignore[method-assign]
        settings.gpu_kill_switch = True
        for _ in range(3):
            await mgr._record_worker_failure(warm_ks, "ENDPOINT_INVOKE_FAILED")

        for _ in range(50):
            cur = await storage.get_endpoint(ep_ks.id)
            if cur is not None and cur.state == "sleeping":
                break
            await asyncio.sleep(0.02)

        final_ks = await storage.get_endpoint(ep_ks.id)
        assert final_ks is not None
        assert final_ks.state == "sleeping"
        assert final_ks.provider_runtime_id is None
        await mgr.shutdown()
    finally:
        await storage.close()










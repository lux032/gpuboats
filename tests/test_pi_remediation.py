"""Targeted regression suite covering all verified Pi DeepSeek V4.1 Flash P1 & P2 fixes."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib import error as urlerror

import pytest
from httpx import ASGITransport, AsyncClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.endpoints import EndpointError, EndpointManager
from gpu_boats.models import (
    CleanupState,
    EndpointEmbeddingsRequest,
    RuntimeState,
)
from gpu_boats.providers import (
    AutoDLProvider,
    ColabProvider,
    CompShareProvider,
    ExecResult,
    KaggleProvider,
    MockProvider,
    ModalProvider,
    PreCreateValidationError,
    ProviderCapabilities,
    ProviderRegistry,
    RemoteSession,
    RunPodProvider,
    SSHProvider,
    UsageInfo,
    WhoamiInfo,
    ensure_runpod_ssh_keypair,
)
from gpu_boats.providers._ssh_transport import SSHTarget, ssh_execute_script
from gpu_boats.scheduler import Scheduler
from gpu_boats.security import AltchaCrypto, CredentialVault
from gpu_boats.services import ControlPlaneServices
from gpu_boats.storage import Storage
from gpu_boats.webhooks import WebhookDispatcher

REPO_ROOT = Path(__file__).resolve().parent.parent
_LOCAL_URL = "http://127.0.0.1:8000"


def _load_python_sdk_module() -> Any:
    client_path = REPO_ROOT / "examples" / "integrations" / "python" / "gpu_boats_client.py"
    spec = importlib.util.spec_from_file_location("gpu_boats_sdk_pi_test", client_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Pi P1-1: Endpoint wake failure/cancel deadlock escape hatch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pi_p1_1_endpoint_acknowledge_stopped_breaks_deadlock_and_unfreezes(
    tmp_path: Path,
) -> None:
    """Admin POST /api/v1/endpoints/{id}/acknowledge-stopped resolves stuck error endpoints."""

    class _FailCreateProvider:
        def __init__(self) -> None:
            self.remote_sessions: list[RemoteSession] = []

        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                name="colab",
                supports_endpoints=True,
                supports_persistent_background_process=True,
                accelerators=("T4",),
            )

        async def whoami(self, account_id: str) -> WhoamiInfo:
            return WhoamiInfo(provider="colab", email="a@b.c", expires_in="3600", raw="")

        async def get_usage(self, account_id: str) -> UsageInfo:
            return UsageInfo(
                cu_balance=100.0, usage_rate_per_hr=1.0, active_assignments=0, raw=""
            )

        async def list_sessions(self, account_id: str) -> list[RemoteSession]:
            return list(self.remote_sessions)

        async def create_runtime(
            self,
            account_id: str,
            session_name: str,
            accelerator: str,
            *,
            job_id: str,
            cancel_event: asyncio.Event | None = None,
        ) -> str:
            raise RuntimeError("mid-create transient crash")

        async def upload(
            self,
            account_id: str,
            session_name: str,
            local_path: Path,
            remote_path: str,
            *,
            job_id: str,
        ) -> ExecResult:
            return ExecResult(returncode=0, stdout="", stderr="")

        async def execute_script(
            self,
            account_id: str,
            session_name: str,
            local_script: Path,
            *,
            job_id: str,
            env_vars: dict[str, str] | None = None,
            timeout_seconds: int = 300,
            cancel_event: asyncio.Event | None = None,
        ) -> ExecResult:
            return ExecResult(returncode=0, stdout="", stderr="")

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
            return ExecResult(returncode=0, stdout="", stderr="")

        async def stop_runtime(
            self, account_id: str, session_or_endpoint: str, *, job_id: str | None = None
        ) -> ExecResult:
            return ExecResult(returncode=0, stdout="", stderr="")

    settings = Settings(
        data_dir=tmp_path / "ep_ack_data",
        provider_mode="mock",
        cookie_secure="never",
    )
    prov = _FailCreateProvider()
    registry = ProviderRegistry()
    registry.register("colab", prov)
    registry.register("mock", prov)
    app = create_app(settings, providers=registry, start_scheduler=False)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url=_LOCAL_URL) as admin,
        AsyncClient(transport=ASGITransport(app=app), base_url=_LOCAL_URL) as member,
    ):
        setup_token = settings.setup_token_path.read_text(encoding="utf-8").strip()
        ch1 = (await admin.get("/api/v1/auth/challenge")).json()
        r_setup = await admin.post(
            "/api/v1/auth/setup",
            json={
                "username": "admin",
                "display_name": "Admin",
                "password": "AdminPassword#2026!",
                "setup_token": setup_token,
                "altcha_payload": AltchaCrypto.solve_challenge(ch1),
            },
            headers={"Origin": _LOCAL_URL},
        )
        assert r_setup.status_code == 201, r_setup.text
        admin_csrf = r_setup.json()["csrf_token"]
        admin_hdr = {"Origin": _LOCAL_URL, "X-CSRF-Token": admin_csrf}

        r_mem = await admin.post(
            "/api/v1/users",
            json={
                "username": "bob",
                "display_name": "Bob",
                "password": "BobPassword#2026!",
                "role": "member",
            },
            headers=admin_hdr,
        )
        assert r_mem.status_code == 201
        ch2 = (await member.get("/api/v1/auth/challenge", params={"username": "bob"})).json()
        r_login = await member.post(
            "/api/v1/auth/login",
            json={
                "username": "bob",
                "password": "BobPassword#2026!",
                "altcha_payload": AltchaCrypto.solve_challenge(ch2),
            },
            headers={"Origin": _LOCAL_URL},
        )
        assert r_login.status_code == 200
        member_hdr = {"Origin": _LOCAL_URL, "X-CSRF-Token": r_login.json()["csrf_token"]}

        r_acc = await admin.post(
            "/api/v1/accounts",
            json={"id": "acc-1", "label": "Colab 1", "provider": "colab", "max_monthly_cu": 20.0},
            headers=admin_hdr,
        )
        assert r_acc.status_code == 201
        r_ep = await admin.post(
            "/api/v1/endpoints",
            json={
                "id": "ep-stuck",
                "name": "Stuck EP",
                "capability": "embedding",
                "account_id": "acc-1",
                "model_name": "google/embeddinggemma-2",
                "quantization": "fp16",
                "accelerator": "T4",
                "idle_ttl_seconds": 300,
                "max_session_seconds": 1800,
                "max_daily_cu": 5.0,
            },
            headers=admin_hdr,
        )
        assert r_ep.status_code == 201

        # Wake fails mid-create -> endpoint stuck in error + session_name, account frozen
        r_wake = await admin.post("/api/v1/endpoints/ep-stuck/wake", headers=admin_hdr)
        assert r_wake.status_code == 502

        eps = (await admin.get("/api/v1/endpoints")).json()
        ep_row = next(e for e in eps if e["id"] == "ep-stuck")
        assert ep_row["state"] == "error"
        assert ep_row["session_name"]

        # Unfreeze and delete are both blocked before operator acknowledgement
        r_unfreeze_blocked = await admin.post(
            "/api/v1/accounts/acc-1/unfreeze", headers=admin_hdr
        )
        assert r_unfreeze_blocked.status_code == 409
        r_del_blocked = await admin.delete("/api/v1/endpoints/ep-stuck", headers=admin_hdr)
        assert r_del_blocked.status_code == 502

        # Non-admin member cannot call acknowledge-stopped
        r_mem_ack = await member.post(
            "/api/v1/endpoints/ep-stuck/acknowledge-stopped", headers=member_hdr
        )
        assert r_mem_ack.status_code == 403

        # If remote session IS still reported active -> refuse with 409!
        prov.remote_sessions = [
            RemoteSession(
                local_name=ep_row["session_name"],
                endpoint_id="m-s-still-running",
                hardware="T4",
                shape="RUN",
            )
        ]
        r_still_active = await admin.post(
            "/api/v1/endpoints/ep-stuck/acknowledge-stopped",
            params={"note": "Checked console"},
            headers=admin_hdr,
        )
        assert r_still_active.status_code == 409
        assert r_still_active.json()["error_code"] == "ENDPOINT_REMOTE_STILL_ACTIVE"

        # Once verified absent remotely -> acknowledge-stopped clears deadlock cleanly!
        prov.remote_sessions = []
        r_ack = await admin.post(
            "/api/v1/endpoints/ep-stuck/acknowledge-stopped",
            params={"note": "Verified absent in Colab console"},
            headers=admin_hdr,
        )
        assert r_ack.status_code == 200, r_ack.text
        acked = r_ack.json()
        assert acked["state"] == "sleeping"
        assert acked["provider_runtime_id"] is None
        assert acked["session_name"] is None
        assert "ACKNOWLEDGED_STOPPED" in (acked["last_error"] or "")

        # Now account unfreeze AND endpoint delete BOTH succeed!
        r_unfreeze_ok = await admin.post("/api/v1/accounts/acc-1/unfreeze", headers=admin_hdr)
        assert r_unfreeze_ok.status_code == 200
        assert r_unfreeze_ok.json()["status"] == "active"

        r_del_ok = await admin.delete("/api/v1/endpoints/ep-stuck", headers=admin_hdr)
        assert r_del_ok.status_code == 204


# ---------------------------------------------------------------------------
# Pi P2-7: Endpoint health circuit breaker trips after 3 worker failures
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pi_p2_endpoint_health_circuit_breaker_trips_at_3_failures(
    tmp_path: Path,
) -> None:
    class _FlakyWorkerProvider:
        def __init__(self) -> None:
            self.fail_invoke = False
            self.sessions: dict[str, RemoteSession] = {}

        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                name="colab",
                supports_endpoints=True,
                supports_persistent_background_process=True,
                accelerators=("T4",),
            )

        async def whoami(self, account_id: str) -> WhoamiInfo:
            return WhoamiInfo(provider="colab", email="a@b.c", expires_in="3600", raw="")

        async def get_usage(self, account_id: str) -> UsageInfo:
            return UsageInfo(
                cu_balance=100.0, usage_rate_per_hr=1.0, active_assignments=0, raw=""
            )

        async def list_sessions(self, account_id: str) -> list[RemoteSession]:
            return list(self.sessions.values())

        async def create_runtime(
            self,
            account_id: str,
            session_name: str,
            accelerator: str,
            *,
            job_id: str,
            cancel_event: asyncio.Event | None = None,
        ) -> str:
            eid = f"m-s-{session_name}"
            self.sessions[eid] = RemoteSession(
                local_name=session_name, endpoint_id=eid, hardware="T4", shape="RUN"
            )
            return eid

        async def upload(
            self,
            account_id: str,
            session_name: str,
            local_path: Path,
            remote_path: str,
            *,
            job_id: str,
        ) -> ExecResult:
            return ExecResult(returncode=0, stdout="", stderr="")

        async def execute_script(
            self,
            account_id: str,
            session_name: str,
            local_script: Path,
            *,
            job_id: str,
            env_vars: dict[str, str] | None = None,
            timeout_seconds: int = 300,
            cancel_event: asyncio.Event | None = None,
        ) -> ExecResult:
            if "boot" in job_id:
                return ExecResult(returncode=0, stdout="WORKER_READY\n", stderr="")
            if self.fail_invoke:
                return ExecResult(returncode=1, stdout="", stderr="worker crashed OOM")
            return ExecResult(returncode=0, stdout="", stderr="")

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
            await asyncio.to_thread(
                local_path.write_text,
                json.dumps(
                    {
                        "object": "list",
                        "model": "google/embeddinggemma-2",
                        "data": [{"index": 0, "embedding": [0.5, 0.5]}],
                        "usage": {"prompt_tokens": 1, "total_tokens": 1},
                    }
                ),
                encoding="utf-8",
            )
            return ExecResult(returncode=0, stdout="ok", stderr="")

        async def stop_runtime(
            self, account_id: str, session_or_endpoint: str, *, job_id: str | None = None
        ) -> ExecResult:
            self.sessions = {
                k: v
                for k, v in self.sessions.items()
                if k != session_or_endpoint and v.local_name != session_or_endpoint
            }
            return ExecResult(returncode=0, stdout="stopped", stderr="")

    settings = Settings(data_dir=tmp_path / "cb_data", provider_mode="mock")
    storage = Storage(settings.db_path)
    await storage.open()
    try:
        prov = _FlakyWorkerProvider()
        reg = ProviderRegistry()
        reg.register("colab", prov)
        reg.register("mock", prov)
        mgr = EndpointManager(settings, storage, reg)
        await storage.create_account(
            account_id="acc-cb", label="CB", provider="colab", max_monthly_cu=20.0
        )
        await storage.create_endpoint(
            endpoint_id="ep-cb",
            name="CB Test",
            capability="embedding",
            account_id="acc-cb",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=1800,
            max_daily_cu=5.0,
        )
        warmed = await mgr.wake("ep-cb")
        assert warmed.state == "warm"

        # 2 failures increment health_failures -> 2, then 1 success resets it to 0
        prov.fail_invoke = True
        for expected_count in (1, 2):
            with pytest.raises(EndpointError) as exc_info:
                await mgr.invoke_embeddings("ep-cb", EndpointEmbeddingsRequest(input=["hi"]))
            assert exc_info.value.error_code == "ENDPOINT_INVOKE_FAILED"
            cur = await storage.get_endpoint("ep-cb")
            assert cur is not None and cur.health_failures == expected_count
            assert cur.state == "warm"

        prov.fail_invoke = False
        ok_res = await mgr.invoke_embeddings("ep-cb", EndpointEmbeddingsRequest(input=["hi"]))
        assert len(ok_res.data) == 1
        cur_ok = await storage.get_endpoint("ep-cb")
        assert cur_ok is not None and cur_ok.health_failures == 0

        # 3 consecutive failures trip the circuit breaker -> draining -> sleeping (0 CU)!
        prov.fail_invoke = True
        for _ in range(3):
            with pytest.raises(EndpointError):
                await mgr.invoke_embeddings("ep-cb", EndpointEmbeddingsRequest(input=["boom"]))

        # Wait briefly for scheduled drain task to release the dead runtime
        for _ in range(40):
            cur = await storage.get_endpoint("ep-cb")
            if cur is not None and cur.state == "sleeping":
                break
            await asyncio.sleep(0.05)
        final_ep = await storage.get_endpoint("ep-cb")
        assert final_ep is not None
        assert final_ep.state == "sleeping"
        assert final_ep.provider_runtime_id is None
        assert prov.sessions == {}
        await mgr.shutdown()
    finally:
        await storage.close()


# ---------------------------------------------------------------------------
# Pi P1-2: Pre-download remote size checks prevent disk-fill DoS
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pi_p1_2_download_precheck_blocks_oversized_files_before_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    dummy_pem = "-----BEGIN OPENSSH PRIVATE KEY-----\ndummy\n-----END OPENSSH PRIVATE KEY-----\n"

    # 1. SSHProvider: remote wc -c returns 50MB > max_bytes=1024 -> scp NEVER called!
    vault.save_account_secret_json(
        "acc-ssh",
        "ssh",
        {
            "host": "198.51.100.10",
            "user": "ubuntu",
            "port": 22,
            "private_key_pem": dummy_pem,
            "known_hosts": "198.51.100.10 ssh-ed25519 AAAA",
            "remote_root": "/workspace/gpu-boats",
            "python_bin": "python3",
        },
    )
    ssh_prov = SSHProvider(vault, tmp_path / "logs")
    scp_called = {"n": 0}

    async def _ssh_big_size(*_a: Any, **_kw: Any) -> ExecResult:
        return ExecResult(returncode=0, stdout="52428800\n", stderr="")

    async def _fail_if_scp(*_a: Any, **_kw: Any) -> ExecResult:
        scp_called["n"] += 1
        return ExecResult(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ssh_prov, "_run_ssh", _ssh_big_size)
    monkeypatch.setattr(ssh_prov, "_run_proc", _fail_if_scp)
    out_ssh = tmp_path / "out_ssh.bin"
    res_ssh = await ssh_prov.download(
        "acc-ssh", "sess-1", "/content/huge.bin", out_ssh, job_id="j-ssh", max_bytes=1024
    )
    assert res_ssh.returncode == 1
    assert "ARTIFACT_TOO_LARGE" in res_ssh.stderr
    assert scp_called["n"] == 0
    assert not out_ssh.exists()

    # 2. RunPodProvider: remote wc -c > max_bytes -> scp NEVER called!
    rp_creds = ensure_runpod_ssh_keypair({"api_key": "rp_test_123456"})
    vault.save_account_secret_json("acc-rp", "runpod", rp_creds)
    rp_prov = RunPodProvider(vault, tmp_path / "logs")
    monkeypatch.setattr(rp_prov, "_run_pod_ssh", _ssh_big_size)
    res_rp = await rp_prov.download(
        "acc-rp",
        "sess-1",
        "/content/huge.bin",
        tmp_path / "out_rp.bin",
        job_id="j-rp",
        max_bytes=512,
    )
    assert res_rp.returncode == 1
    assert "ARTIFACT_TOO_LARGE" in res_rp.stderr

    # 3. CompShareProvider: remote wc -c > max_bytes -> instance cp NEVER called!
    vault.save_account_secret_json(
        "acc-cs", "compshare", {"public_key": "pub_123456", "private_key": "priv_123456"}
    )
    cs_prov = CompShareProvider(vault, tmp_path / "logs", installation_id="inst01")
    cs_prov._session_instance_ids[("acc-cs", "sess-1")] = "uhost-1"
    cs_cmds: list[list[str]] = []

    async def _cs_fake_cli(_acc: str, args: list[str], **_kw: Any) -> ExecResult:
        cs_cmds.append(list(args))
        return ExecResult(returncode=0, stdout="9999999\n", stderr="")

    monkeypatch.setattr(cs_prov, "_run_cli", _cs_fake_cli)
    res_cs = await cs_prov.download(
        "acc-cs",
        "sess-1",
        "/content/huge.bin",
        tmp_path / "out_cs.bin",
        job_id="j-cs",
        max_bytes=512,
    )
    assert res_cs.returncode == 1
    assert "ARTIFACT_TOO_LARGE" in res_cs.stderr
    assert all("cp" not in cmd for cmd in cs_cmds)

    # 4. KaggleProvider: candidate file > max_bytes -> rejected without copying!
    kg_prov = KaggleProvider(vault, tmp_path / "logs", tmp_path / "kg_stage")
    kg_out_dir = tmp_path / "kg_stage" / "acc-k" / "sess-1" / "outputs"
    kg_out_dir.mkdir(parents=True, exist_ok=True)
    (kg_out_dir / "big.json").write_bytes(b"x" * 2048)
    kg_prov._session_meta[("acc-k", "sess-1")] = {
        "stage_dir": str(kg_out_dir.parent),
        "kernel_ref": "u/s",
        "pushed": True,
    }
    out_kg = tmp_path / "out_kg.json"
    res_kg = await kg_prov.download(
        "acc-k", "sess-1", "/content/big.json", out_kg, job_id="j-kg", max_bytes=1024
    )
    assert res_kg.returncode == 1
    assert "ARTIFACT_TOO_LARGE" in res_kg.stderr
    assert not out_kg.exists()

    # 5. ModalProvider: forwards min(self.max_download_bytes, max_bytes) to bridge!
    vault.save_account_secret_json(
        "acc-m", "modal", {"token_id": "ak-test12345", "token_secret": "as-secret12345"}
    )
    mp_prov = ModalProvider(vault, tmp_path / "logs", max_download_bytes=10_000_000)
    mp_prov._session_sandbox_ids[("acc-m", "sess-1")] = "sb-1"
    seen_payloads: list[dict[str, Any]] = []

    async def _mp_bridge(
        _acc: str, payload: dict[str, Any], **_kw: Any
    ) -> tuple[dict[str, Any], ExecResult]:
        seen_payloads.append(payload)
        raise RuntimeError("remote file exceeds max_bytes=256")

    monkeypatch.setattr(mp_prov, "_call_bridge", _mp_bridge)
    res_mp = await mp_prov.download(
        "acc-m", "sess-1", "/content/big.bin", tmp_path / "out_mp.bin", job_id="j-mp", max_bytes=256
    )
    assert res_mp.returncode == 1
    assert "ARTIFACT_TOO_LARGE" in res_mp.stderr
    assert seen_payloads[-1]["max_bytes"] == 256


# ---------------------------------------------------------------------------
# Pi P1-3 & P1-4: PreCreateValidationError coverage + stop_runtime config decoupling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pi_p1_3_and_p1_4_precreate_errors_and_stop_config_decoupling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    dummy_pem = "-----BEGIN OPENSSH PRIVATE KEY-----\ndummy\n-----END OPENSSH PRIVATE KEY-----\n"

    # P1-3: Missing/corrupt vault or invalid session raises PreCreateValidationError (never freezes)
    ssh_prov = SSHProvider(vault, tmp_path / "logs")
    ev = asyncio.Event()
    ev.set()
    with pytest.raises(PreCreateValidationError):
        await ssh_prov.create_runtime("missing", "s1", "T4", job_id="j1", cancel_event=ev)
    with pytest.raises(PreCreateValidationError):
        await ssh_prov.create_runtime("missing", "s1", "T4", job_id="j2")

    mp_prov = ModalProvider(vault, tmp_path / "logs")
    with pytest.raises(PreCreateValidationError):
        await mp_prov.create_runtime("missing", "s1", "T4", job_id="j3")

    kg_prov = KaggleProvider(vault, tmp_path / "logs", tmp_path / "kg")
    with pytest.raises(PreCreateValidationError):
        await kg_prov.create_runtime("missing", "s1", "T4", job_id="j4")

    cs_prov = CompShareProvider(vault, tmp_path / "logs")
    with pytest.raises(PreCreateValidationError):
        await cs_prov.create_runtime("missing", "s1", "RTX4090", job_id="j5")

    # P1-4: Bad exec-only params MUST NOT block stop_runtime / list_sessions on any provider!
    # AutoDL with missing ssh_private_key_pem & bad image_uuid
    vault.save_account_secret_json(
        "ad-legacy",
        "autodl",
        {"api_token": "autodl_tok_123456", "image_uuid": "../invalid/img"},
    )
    ad_prov = AutoDLProvider(vault, tmp_path / "logs")
    ad_cfg = ad_prov._load_config("ad-legacy", require_exec_params=False)
    assert ad_cfg.api_token == "autodl_tok_123456"
    with pytest.raises(ValueError):
        ad_prov._load_config("ad-legacy", require_exec_params=True)

    # CompShare with invalid max_price & default_image
    vault.save_account_secret_json(
        "cs-legacy",
        "compshare",
        {
            "public_key": "pub_123456",
            "private_key": "priv_123456",
            "max_price": -99,
            "default_image": "../bad",
        },
    )
    cs_cfg = cs_prov._load_config("cs-legacy", require_exec_params=False)
    assert cs_cfg.public_key == "pub_123456"
    with pytest.raises(ValueError):
        cs_prov._load_config("cs-legacy", require_exec_params=True)

    # Modal with invalid idle_timeout_seconds & default_image
    vault.save_account_secret_json(
        "m-legacy",
        "modal",
        {
            "token_id": "ak-12345678",
            "token_secret": "as-12345678",
            "idle_timeout_seconds": 999999,
            "default_image": "../bad",
        },
    )
    m_cfg = mp_prov._load_config("m-legacy", require_exec_params=False)
    assert m_cfg.token_id == "ak-12345678"
    with pytest.raises(ValueError):
        mp_prov._load_config("m-legacy", require_exec_params=True)

    # SSH with invalid python_bin still allows stop_runtime / list_sessions
    vault.save_account_secret_json(
        "ssh-legacy",
        "ssh",
        {
            "host": "198.51.100.11",
            "user": "ubuntu",
            "port": 22,
            "private_key_pem": dummy_pem,
            "known_hosts": "198.51.100.11 ssh-ed25519 AAAA",
            "remote_root": "/workspace/gpu-boats",
            "python_bin": "../bad/python",
        },
    )
    s_cfg = ssh_prov._load_config("ssh-legacy", require_exec_params=False)
    assert s_cfg.python_bin == "python3"
    with pytest.raises(ValueError):
        ssh_prov._load_config("ssh-legacy", require_exec_params=True)


# ---------------------------------------------------------------------------
# Pi P1-5: User env_vars secrets NEVER appear in subprocess argv
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pi_p1_5_env_vars_never_appear_in_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    secret = "hf_super_secret_987654321"
    script = tmp_path / "job.py"
    script.write_text("import os; print(os.environ.get('HF_TOKEN'))\n", encoding="utf-8")
    dummy_pem = "-----BEGIN OPENSSH PRIVATE KEY-----\ndummy\n-----END OPENSSH PRIVATE KEY-----\n"

    # 1. _ssh_transport.ssh_execute_script (AutoDL)
    import gpu_boats.providers._ssh_transport as tr_mod

    tr_calls: list[dict[str, Any]] = []

    async def _tr_fake_exec(
        argv: list[str], *, stdin_bytes: bytes | None = None, **_kw: Any
    ) -> ExecResult:
        tr_calls.append({"argv": list(argv), "stdin_bytes": stdin_bytes})
        return ExecResult(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(tr_mod, "run_sanitized_subprocess", _tr_fake_exec)
    target = SSHTarget(
        host="203.0.113.20",
        port=22,
        user="root",
        private_key_pem=dummy_pem,
        known_hosts="203.0.113.20 ssh-ed25519 AAAA",
        remote_root="/root/autodl-tmp/gpu-boats",
    )
    await ssh_execute_script(
        vault,
        tmp_path / "logs",
        "acc-ad",
        target,
        session_dir="/root/autodl-tmp/gpu-boats/s1",
        local_script=script,
        job_id="j-ad",
        env_vars={"HF_TOKEN": secret},
    )
    exec_call = tr_calls[-1]
    assert all(secret not in tok for tok in exec_call["argv"])
    assert exec_call["stdin_bytes"] is not None
    assert json.loads(exec_call["stdin_bytes"].decode("utf-8"))["HF_TOKEN"] == secret

    # 2. SSHProvider.execute_script
    vault.save_account_secret_json(
        "acc-ssh",
        "ssh",
        {
            "host": "198.51.100.12",
            "user": "ubuntu",
            "port": 22,
            "private_key_pem": dummy_pem,
            "known_hosts": "198.51.100.12 ssh-ed25519 AAAA",
            "remote_root": "/workspace/gpu-boats",
            "python_bin": "python3",
        },
    )
    ssh_prov = SSHProvider(vault, tmp_path / "logs")
    ssh_calls: list[dict[str, Any]] = []

    async def _ssh_up(*_a: Any, **_kw: Any) -> ExecResult:
        return ExecResult(returncode=0, stdout="", stderr="")

    async def _ssh_cmd(
        _acc: str, remote_cmd: str, *, stdin_bytes: bytes | None = None, **_kw: Any
    ) -> ExecResult:
        ssh_calls.append({"cmd": remote_cmd, "stdin": stdin_bytes})
        return ExecResult(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ssh_prov, "upload", _ssh_up)
    monkeypatch.setattr(ssh_prov, "_run_ssh", _ssh_cmd)
    await ssh_prov.execute_script(
        "acc-ssh", "s1", script, job_id="j-ssh", env_vars={"HF_TOKEN": secret}
    )
    assert secret not in ssh_calls[-1]["cmd"]
    assert json.loads(ssh_calls[-1]["stdin"].decode("utf-8"))["HF_TOKEN"] == secret

    # 3. ColabProvider.execute_script: uses 0600 tmpfs wrapper and wipes it on exit (no --env!)
    colab_prov = ColabProvider(vault, tmp_path / "logs")
    colab_args_seen: list[list[str]] = []
    wrapper_paths_seen: list[Path] = []

    async def _colab_cli(_acc: str, args: list[str], **_kw: Any) -> ExecResult:
        colab_args_seen.append(list(args))
        file_idx = args.index("--file") + 1
        wrapper_path = Path(args[file_idx])
        wrapper_paths_seen.append(wrapper_path)
        assert await asyncio.to_thread(wrapper_path.exists)
        return ExecResult(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(colab_prov, "_run_cli", _colab_cli)
    await colab_prov.execute_script(
        "acc-c", "boats-1", script, job_id="j-c", env_vars={"HF_TOKEN": secret}
    )
    assert "--env" not in colab_args_seen[-1]
    assert all(secret not in tok for tok in colab_args_seen[-1])
    assert not wrapper_paths_seen[-1].exists(), "Ephemeral Colab wrapper MUST be wiped on exit"


# ---------------------------------------------------------------------------
# Pi P1-1 (Shard 3) & P2-1: Python SDK never fails open on global urlopen patch + 503 socket unwrap
# ---------------------------------------------------------------------------


def test_pi_sdk_ignores_global_urlopen_monkeypatch_and_unwraps_503_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk_mod = _load_python_sdk_module()

    # 1. Verify _extract_raw_socket unwraps nested HTTPError -> HTTPResponse -> _sock
    class _FakeSock:
        def __init__(self) -> None:
            self.timeouts: list[float] = []

        def settimeout(self, t: float) -> None:
            self.timeouts.append(t)

    fake_sock = _FakeSock()

    class _RawIO:
        _sock = fake_sock

    class _BufReader:
        raw = _RawIO()

    class _HttpResp:
        fp = _BufReader()

    class _FakeHttpErr:
        fp = _HttpResp()

    assert sdk_mod._extract_raw_socket(_FakeHttpErr()) is fake_sock

    # 2. Even if global urllib.request.urlopen is monkeypatched (APM/gevent), 302 stays blocked!
    target_hits: list[str] = []

    class _Target(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            target_hits.append(self.headers.get("Authorization", ""))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[]}')

        def log_message(self, format: str, *args: Any) -> None:
            return None

    class _Redir(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{t_srv.server_address[1]}/leak")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return None

    t_srv = ThreadingHTTPServer(("127.0.0.1", 0), _Target)
    r_srv = ThreadingHTTPServer(("127.0.0.1", 0), _Redir)
    threading.Thread(target=t_srv.serve_forever, daemon=True).start()
    threading.Thread(target=r_srv.serve_forever, daemon=True).start()
    try:
        # Simulate external APM monkeypatching global urllib.request.urlopen
        orig_urlopen = sdk_mod.request.urlopen
        monkeypatch.setattr(
            sdk_mod.request,
            "urlopen",
            lambda req, timeout=10.0: orig_urlopen(req, timeout=timeout),
        )
        client = sdk_mod.GpuBoatsClient(
            f"http://127.0.0.1:{r_srv.server_address[1]}",
            "gb_live_secret",
            timeout=2.0,
            max_retry_seconds=2.0,
        )
        with pytest.raises(urlerror.HTTPError) as exc_info:
            client.embeddings("ep-1", ["hi"])
        assert exc_info.value.code == 302
        assert target_hits == [], "Global urlopen patch MUST NOT bypass _NoRedirectHandler"
    finally:
        for srv in (r_srv, t_srv):
            srv.shutdown()
            srv.server_close()


# ---------------------------------------------------------------------------
# Pi P2 Core: Safe JSON truncation, 4-char cred redact, cleanup claim check, webhook 429 retry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pi_p2_core_json_truncation_short_redact_cleanup_and_webhook_429(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Safe JSON truncation produces valid JSON <= cap even with CJK & quotes
    settings = Settings(data_dir=tmp_path / "core_p2", provider_mode="mock")
    storage = Storage(settings.db_path)
    await storage.open()
    try:
        await storage.create_account(
            account_id="acc-1", label="A1", provider="colab", max_monthly_cu=10.0
        )
        job, _ = await storage.submit_job(
            account_id="acc-1",
            idempotency_key="json-trunc-1",
            payload={"script_content": "print(1)", "accelerator": "T4"},
            timeout_seconds=30,
            max_cu_budget=1.0,
            estimated_cu=0.1,
            provider_mode="mock",
        )
        huge_detail = {"msg": '中文"引号"' * 1000, "extra": "x" * 3000}
        await storage.append_event(job.id, "test.huge", huge_detail)
        assert storage._conn is not None
        cur = await storage._conn.execute(
            "SELECT detail_json FROM job_events WHERE job_id = ?", (job.id,)
        )
        row = await cur.fetchone()
        await cur.close()
        assert row is not None
        raw_ev = str(row[0])
        assert len(raw_ev) <= 4096
        parsed_ev = json.loads(raw_ev)
        assert parsed_ev["truncated"] is True

        wh = await storage.create_webhook(
            webhook_id="wh-1",
            name="wh1",
            url="https://example.com/hook",
            events=["job.succeeded"],
        )
        huge_payload = json.dumps({"data": '测试"payload"' * 2000}, ensure_ascii=False)
        await storage.record_webhook_delivery(
            webhook_id=wh.id,
            event_type="job.succeeded",
            payload_json=huge_payload,
            status="failed",
            attempts=1,
            http_status=500,
            error_message="err",
        )
        cur2 = await storage._conn.execute(
            "SELECT payload_json FROM webhook_deliveries WHERE webhook_id = ?", (wh.id,)
        )
        row2 = await cur2.fetchone()
        await cur2.close()
        assert row2 is not None
        raw_deliv = str(row2[0])
        assert len(raw_deliv) <= 8192
        parsed_deliv = json.loads(raw_deliv)
        assert parsed_deliv["truncated"] is True

        # 2. _sanitize_credential_error redacts 4-char credential values too
        sanitized = ControlPlaneServices._sanitize_credential_error(
            ValueError("bad token p4ss in field"), {"token": "p4ss"}
        )
        assert "p4ss" not in sanitized
        assert "[REDACTED]" in sanitized

        # 3. _bounded_cleanup checks atomic_confirm_runtime_released return value (claim stolen)
        claimed = await storage.claim_next_job("w1", 60_000, provider_mode="mock")
        assert claimed is not None
        rt = await storage.write_ahead_runtime(
            account_id="acc-1",
            job_id=job.id,
            attempt_token="boats-stolen",
            worker_id="w1",
            lease_epoch=claimed.lease_epoch,
            accelerator="T4",
            provider_mode="mock",
        )
        await storage.bind_provider_runtime_id(
            rt.id, "m-s-stolen", worker_id="w1", lease_epoch=claimed.lease_epoch
        )
        vault = CredentialVault(settings.vault_dir, settings.master_key_path, settings.run_root)
        prov = MockProvider(settings.log_dir)
        sched = Scheduler(settings, storage, prov, vault=vault)

        async def _stolen_confirm(*_a: Any, **_kw: Any) -> Any:
            return None

        monkeypatch.setattr(storage, "atomic_confirm_runtime_released", _stolen_confirm)
        cleanup_res = await sched._bounded_cleanup(
            account_id="acc-1",
            job_id=job.id,
            rt_id=rt.id,
            attempt_token="boats-stolen",
            endpoint_id="m-s-stolen",
            release_owner="w1-owner",
        )
        assert cleanup_res == CleanupState.CLEANUP_PENDING
        rt_after = await storage.get_runtime(rt.id)
        assert rt_after is not None and rt_after.state != RuntimeState.STOPPED
    finally:
        await storage.close()

    # 4. WebhookDispatcher retries HTTP 429 and succeeds on attempt 2!
    wh_settings = Settings(
        data_dir=tmp_path / "wh_429",
        provider_mode="mock",
        allow_private_webhooks=True,
    )
    wh_storage = Storage(wh_settings.db_path)
    await wh_storage.open()
    wh_hits = {"n": 0}

    class _RateLimitHook(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            wh_hits["n"] += 1
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if wh_hits["n"] == 1:
                self.send_response(429)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return None

    wh_srv = ThreadingHTTPServer(("127.0.0.1", 0), _RateLimitHook)
    threading.Thread(target=wh_srv.serve_forever, daemon=True).start()
    try:
        wh_vault = CredentialVault(
            wh_settings.vault_dir, wh_settings.master_key_path, wh_settings.run_root
        )
        disp = WebhookDispatcher(wh_settings, wh_storage, wh_vault)
        wh_rec = await wh_storage.create_webhook(
            webhook_id="wh-429",
            name="wh429",
            url=f"http://127.0.0.1:{wh_srv.server_address[1]}/hook",
            events=["job.succeeded"],
        )

        async def _fake_validate(
            _url: str, *, allow_private: bool = False
        ) -> tuple[str, list[str]]:
            return (f"http://127.0.0.1:{wh_srv.server_address[1]}/hook", ["127.0.0.1"])

        import gpu_boats.webhooks as wh_mod

        monkeypatch.setattr(wh_mod, "validate_webhook_url_async", _fake_validate)
        monkeypatch.setattr(disp, "_load_secret", lambda _wid: "wh_secret_123456")
        ok, status, err_cls, attempts = await disp._deliver_once(
            wh_rec,
            "job.succeeded",
            {"event_type": "job.succeeded"},
            max_attempts=3,
        )
        assert ok is True
        assert status == 200
        assert err_cls is None
        assert attempts == 2
        assert wh_hits["n"] == 2
    finally:
        wh_srv.shutdown()
        wh_srv.server_close()
        await wh_storage.close()

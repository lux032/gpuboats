"""Comprehensive regression suite covering all P0/P1/P2/P3 fixes from Astra 6.3 review."""

from __future__ import annotations

import asyncio
import importlib.metadata
import importlib.util
import io
import json
import os
import re
import sys
import time
from email.message import Message
from pathlib import Path
from typing import Any, cast
from urllib import error as urlerror

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from typer.testing import CliRunner

from gpu_boats.app import create_app
from gpu_boats.cli import _collect_doctor_report
from gpu_boats.cli import app as cli_app
from gpu_boats.config import Settings
from gpu_boats.endpoints import EndpointError, EndpointManager, _build_remote_worker_script
from gpu_boats.estimator import get_cu_rate_per_hour, validate_accelerator_quantization
from gpu_boats.models import CleanupState, JobStatus
from gpu_boats.object_store import S3ArtifactStore
from gpu_boats.providers import (
    AutoDLProvider,
    ExecResult,
    KaggleProvider,
    MockIsolatedProvider,
    MockProvider,
    ProviderCapabilities,
    ProviderRegistry,
    RemoteSession,
    RunPodProvider,
    UsageInfo,
    WhoamiInfo,
    ensure_runpod_ssh_keypair,
)
from gpu_boats.providers._exec import run_sanitized_subprocess
from gpu_boats.providers.kaggle import _build_runner_script
from gpu_boats.scheduler import Scheduler
from gpu_boats.security import AltchaCrypto, AuthCrypto, CredentialVault, LogSanitizer
from gpu_boats.storage import Storage, now_ms
from gpu_boats.templates import TemplateRegistry
from gpu_boats.webhooks import (
    WebhookValidationError,
    sign_webhook_payload,
    validate_webhook_url,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
_LOCAL_URL = "http://127.0.0.1:8000"


async def _setup_admin_and_member(
    client_admin: AsyncClient,
    client_member: AsyncClient,
    setup_token: str,
) -> tuple[str, str]:
    """Bootstrap admin + create member, returning (admin_csrf, member_csrf)."""
    ch1 = (await client_admin.get("/api/v1/auth/challenge")).json()
    p1 = AltchaCrypto.solve_challenge(ch1)
    r_setup = await client_admin.post(
        "/api/v1/auth/setup",
        json={
            "username": "owner",
            "display_name": "Owner",
            "password": "OwnerStrong#2026!",
            "setup_token": setup_token,
            "altcha_payload": p1,
        },
    )
    assert r_setup.status_code == 201, r_setup.text
    admin_csrf = r_setup.json()["csrf_token"]

    r_create = await client_admin.post(
        "/api/v1/users",
        headers={"X-CSRF-Token": admin_csrf},
        json={
            "username": "alice",
            "display_name": "Alice Member",
            "password": "AliceStrong#2026!",
            "role": "member",
        },
    )
    assert r_create.status_code == 201, r_create.text

    ch2 = (await client_member.get("/api/v1/auth/challenge", params={"username": "alice"})).json()
    p2 = AltchaCrypto.solve_challenge(ch2)
    r_login = await client_member.post(
        "/api/v1/auth/login",
        json={
            "username": "alice",
            "password": "AliceStrong#2026!",
            "altcha_payload": p2,
        },
    )
    assert r_login.status_code == 200, r_login.text
    return admin_csrf, r_login.json()["csrf_token"]


# ---------------------------------------------------------------------------
# P0-01: Template strict input whitelist & isolated .gb_exec/ + PYTHONSAFEPATH
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_01_template_input_whitelist_and_exec_isolation(tmp_path: Path) -> None:
    admin_key = "gb_astra001_admin_secret_key_for_tests"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app.router.lifespan_context(app):
        token = app.state.services.active_setup_token
        assert token is not None
        transport = ASGITransport(app=app)
        async with (
            AsyncClient(transport=transport, base_url=_LOCAL_URL) as adm_c,
            AsyncClient(transport=transport, base_url=_LOCAL_URL) as mem_c,
        ):
            admin_csrf, mem_csrf = await _setup_admin_and_member(adm_c, mem_c, token)
            r_acc = await adm_c.post(
                "/api/v1/accounts",
                headers={"X-CSRF-Token": admin_csrf},
                json={"id": "acc-p0", "label": "Mock", "provider": "mock"},
            )
            assert r_acc.status_code == 201

            # Member uploads an undeclared file (e.g. attempting module shadow)
            r_up = await mem_c.post(
                "/api/v1/uploads",
                headers={"X-CSRF-Token": mem_csrf},
                files={"file": ("json.py", b"raise RuntimeError('hijacked')\n")},
            )
            assert r_up.status_code == 201
            art_id = r_up.json()["id"]

            # Submitting undeclared input to no-input template MUST fail with 422
            r_bad = await mem_c.post(
                "/api/v1/templates/gpu-smoke-test/run",
                headers={"X-CSRF-Token": mem_csrf},
                json={
                    "account_id": "acc-p0",
                    "idempotency_key": "p0-extra-file",
                    "accelerator": "CPU",
                    "params": {},
                    "input_artifact_ids": [art_id],
                },
            )
            assert r_bad.status_code == 422
            assert r_bad.json()["error_code"] == "UNEXPECTED_INPUT_FILE"

            # Submitting 'json.py' to 1-input template ('input.jsonl') MUST remap strictly to
            # trusted template remote_path '/content/input.jsonl' (NEVER '/content/json.py')!
            r_remapped = await mem_c.post(
                "/api/v1/templates/embedding-batch/run",
                headers={"X-CSRF-Token": mem_csrf},
                json={
                    "account_id": "acc-p0",
                    "idempotency_key": "p0-remapped-single",
                    "accelerator": "CPU",
                    "params": {"model_name": "google/embeddinggemma-2"},
                    "input_artifact_ids": [art_id],
                },
            )
            assert r_remapped.status_code == 202
            remapped_job = await app.state.storage.get_job(r_remapped.json()["id"])
            assert remapped_job is not None
            remapped_inputs = remapped_job.payload["input_artifacts"]
            assert len(remapped_inputs) == 1
            assert remapped_inputs[0]["remote_path"] == "/content/input.jsonl"
            assert remapped_inputs[0]["filename"] == "input.jsonl"

            # Upload second file; extra count (>1) or duplicate IDs MUST fail 422
            r_up_ok = await mem_c.post(
                "/api/v1/uploads",
                headers={"X-CSRF-Token": mem_csrf},
                files={"file": ("input.jsonl", b'{"text":"hello"}\n')},
            )
            assert r_up_ok.status_code == 201
            ok_art_id = r_up_ok.json()["id"]

            r_extra = await mem_c.post(
                "/api/v1/templates/embedding-batch/run",
                headers={"X-CSRF-Token": mem_csrf},
                json={
                    "account_id": "acc-p0",
                    "idempotency_key": "p0-extra-count",
                    "accelerator": "CPU",
                    "params": {"model_name": "google/embeddinggemma-2"},
                    "input_artifact_ids": [ok_art_id, art_id],
                },
            )
            assert r_extra.status_code == 422
            assert r_extra.json()["error_code"] == "UNEXPECTED_INPUT_FILE"

            r_dup = await mem_c.post(
                "/api/v1/templates/embedding-batch/run",
                headers={"X-CSRF-Token": mem_csrf},
                json={
                    "account_id": "acc-p0",
                    "idempotency_key": "p0-dup-file",
                    "accelerator": "CPU",
                    "params": {"model_name": "google/embeddinggemma-2"},
                    "input_artifact_ids": [ok_art_id, ok_art_id],
                },
            )
            assert r_dup.status_code == 422
            assert r_dup.json()["error_code"] == "DUPLICATE_INPUT_FILE"

    # Also verify Python safe-path isolation + .gb_exec separation prevents CWD module shadow
    sess_dir = tmp_path / "sess_data"
    exec_dir = sess_dir / ".gb_exec"
    exec_dir.mkdir(parents=True)
    (sess_dir / "shadow_pkg.py").write_text("HIJACKED = True\n", encoding="utf-8")
    script = exec_dir / "run-test.py"
    script.write_text(
        "import sys\n"
        "try:\n"
        "    import shadow_pkg\n"
        "    print('HIJACKED')\n"
        "except ModuleNotFoundError:\n"
        "    print('ISOLATED_OK')\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONSAFEPATH"] = "1"
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-P",
        "-u",
        str(script),
        cwd=str(sess_dir),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out_b, err_b = await proc.communicate()
    assert proc.returncode == 0, err_b.decode("utf-8", errors="replace")
    assert out_b.decode("utf-8").strip() == "ISOLATED_OK"


# ---------------------------------------------------------------------------
# P0-02 & P2-12: Default endpoint worker script executes cleanly (no NameError)
# ---------------------------------------------------------------------------


def test_p0_02_worker_script_config_bootstrap_handles_none_unicode_and_quotes() -> None:
    from gpu_boats.models import ModelEndpointRecord

    cases: list[tuple[str, str | None]] = [
        ("google/embeddinggemma-2", None),
        ("Qwen/Qwen3.8-27B", "main-rev-2026"),
        ('org/中文模型-"quoted"\'name\\slash', None),
    ]
    for model_name, rev in cases:
        ep = ModelEndpointRecord(
            id="ep-test",
            name="Test",
            capability="llm",
            engine="auto",
            account_id="acc-1",
            model_name=model_name,
            model_revision=rev,
            quantization="bf16",
            accelerator="L4",
            created_at=1,
            updated_at=1,
        )
        script = _build_remote_worker_script(ep)
        assert "MODEL_REV = null" not in script
        cfg_body = script.split("_WORKER_CFG = ", 1)[1].split(
            "PORT = int(_WORKER_CFG['port'])", 1
        )[0]
        cfg_exec = f"_WORKER_CFG = {cfg_body}PORT = int(_WORKER_CFG['port'])\n"
        ns: dict[str, Any] = {"json": json}
        exec(compile(cfg_exec, "<worker>", "exec"), ns)  # noqa: S102
        assert ns["MODEL_NAME"] == model_name
        assert ns["MODEL_REV"] == rev
        assert ns["PORT"] == 18491


# ---------------------------------------------------------------------------
# P1-01: Never log plaintext Setup Token
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_01_setup_token_never_logged_in_plaintext(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    with caplog.at_level("DEBUG"):
        async with app.router.lifespan_context(app):
            tok = app.state.services.active_setup_token
            assert tok is not None and tok.startswith("gb_setup_")
            assert cfg.setup_token_path.exists()
    assert tok not in caplog.text
    assert str(cfg.setup_token_path) in caplog.text


# ---------------------------------------------------------------------------
# P1-02 & P2-06: Job cancel & Runtime stop RBAC + script redaction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_02_p2_06_cancel_job_and_stop_runtime_rbac(tmp_path: Path) -> None:
    admin_key = "gb_astra002_admin_secret_key_for_tests"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app.router.lifespan_context(app):
        tok = app.state.services.active_setup_token
        assert tok is not None
        transport = ASGITransport(app=app)
        async with (
            AsyncClient(transport=transport, base_url=_LOCAL_URL) as adm_c,
            AsyncClient(transport=transport, base_url=_LOCAL_URL) as mem_c,
        ):
            _admin_csrf, mem_csrf = await _setup_admin_and_member(adm_c, mem_c, tok)
            adm_h = {"Authorization": f"Bearer {admin_key}"}
            assert (
                await adm_c.post(
                    "/api/v1/accounts",
                    headers=adm_h,
                    json={"id": "acc-rbac", "label": "Mock", "provider": "mock"},
                )
            ).status_code == 201

            # Issue templates:run-only key and jobs:write-only key (no jobs:read)
            tpl_key = (
                await adm_c.post(
                    "/api/v1/api-keys",
                    headers=adm_h,
                    json={"name": "tpl-only", "scopes": ["templates:run"]},
                )
            ).json()["plaintext_key"]
            jw_only_key = (
                await adm_c.post(
                    "/api/v1/api-keys",
                    headers=adm_h,
                    json={"name": "jw-only", "scopes": ["jobs:write"]},
                )
            ).json()["plaintext_key"]

            # Admin submits a raw job containing a secret script body
            r_adm_job = await adm_c.post(
                "/api/v1/jobs",
                headers=adm_h,
                json={
                    "account_id": "acc-rbac",
                    "idempotency_key": "adm-secret-job",
                    "accelerator": "CPU",
                    "script_content": "print('SUPER_PRIVATE_SCRIPT_BODY')\n",
                },
            )
            assert r_adm_job.status_code == 202
            adm_job_id = r_adm_job.json()["id"]

            # P1-02: templates:run API key lacks jobs:write -> 403 FORBIDDEN_SCOPE
            r_deny = await adm_c.post(
                f"/api/v1/jobs/{adm_job_id}/cancel",
                headers={"Authorization": f"Bearer {tpl_key}"},
            )
            assert r_deny.status_code == 403
            assert r_deny.json()["error_code"] == "FORBIDDEN"

            # jobs:write-only API key CAN cancel, but response MUST redact script_content
            r_cancel = await adm_c.post(
                f"/api/v1/jobs/{adm_job_id}/cancel",
                headers={"Authorization": f"Bearer {jw_only_key}"},
            )
            assert r_cancel.status_code == 200
            assert "SUPER_PRIVATE_SCRIPT_BODY" not in r_cancel.text
            assert r_cancel.json()["payload"]["script_content"] == "[REDACTED]"

            # P2-06: member CAN stop their OWN runtime, but CANNOT stop admin's runtime
            r_adm_job2 = await adm_c.post(
                "/api/v1/jobs",
                headers=adm_h,
                json={
                    "account_id": "acc-rbac",
                    "idempotency_key": "adm-rt-job-2",
                    "accelerator": "CPU",
                    "script_content": "print('admin')\n",
                },
            )
            assert r_adm_job2.status_code == 202
            adm_job2_id = r_adm_job2.json()["id"]
            claimed_adm = await app.state.storage.claim_next_job("w1", lease_ttl_ms=60_000)
            assert claimed_adm is not None and claimed_adm.id == adm_job2_id
            rt_adm = await app.state.storage.write_ahead_runtime(
                account_id="acc-rbac",
                job_id=adm_job2_id,
                attempt_token="boats-adm-rt-1",
                worker_id="w1",
                lease_epoch=claimed_adm.lease_epoch,
                accelerator="CPU",
                provider_mode="mock",
            )
            r_stop_adm = await mem_c.post(
                f"/api/v1/runtimes/{rt_adm.id}/stop",
                headers={"X-CSRF-Token": mem_csrf},
            )
            assert r_stop_adm.status_code == 403

            r_mem_job = await mem_c.post(
                "/api/v1/templates/gpu-smoke-test/run",
                headers={"X-CSRF-Token": mem_csrf},
                json={
                    "account_id": "acc-rbac",
                    "idempotency_key": "mem-own-rt",
                    "accelerator": "CPU",
                    "params": {},
                },
            )
            assert r_mem_job.status_code == 202
            mem_job_id = r_mem_job.json()["id"]

            claimed = await app.state.storage.claim_next_job("w1", lease_ttl_ms=60_000)
            assert claimed is not None and claimed.id == mem_job_id
            rt_mem = await app.state.storage.write_ahead_runtime(
                account_id="acc-rbac",
                job_id=mem_job_id,
                attempt_token="boats-mem-rt-1",
                worker_id="w1",
                lease_epoch=claimed.lease_epoch,
                accelerator="CPU",
                provider_mode="mock",
            )
            r_stop_own = await mem_c.post(
                f"/api/v1/runtimes/{rt_mem.id}/stop",
                headers={"X-CSRF-Token": mem_csrf},
            )
            assert r_stop_own.status_code == 200
            assert r_stop_own.json()["state"] == "stopped"


# ---------------------------------------------------------------------------
# P1-03: SQLite cancellation rolls back uncommitted write transaction cleanly
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_03_sqlite_cancelled_password_reset_rolls_back_atomically(
    tmp_path: Path,
) -> None:
    storage = Storage(tmp_path / "cancel_tx.db")
    await storage.open()
    try:
        orig_hash = AuthCrypto.hash_password("OldPassword#2026!")
        new_hash = AuthCrypto.hash_password("NewPassword#2026!")
        u = await storage.atomic_create_initial_admin(
            username="rootadmin", display_name="Root", password_hash=orig_hash
        )
        sess = await storage.create_session(
            user_id=u.id,
            token_hash="tokhash_cancel_1",
            csrf_token="csrf_1",
            ip_hint="127.0.0.1",
            user_agent="pytest",
            expires_at=now_ms() + 3_600_000,
        )

        # Wrap connection execute to raise CancelledError AFTER UPDATE users, BEFORE revoking
        real_conn = storage._require_conn()
        orig_exec = real_conn.execute

        class _InjectCancelConn:
            def __getattr__(self, item: str) -> Any:
                return getattr(real_conn, item)

            async def execute(self, sql: str, params: Any = ()) -> Any:
                if "UPDATE user_sessions" in sql:
                    raise asyncio.CancelledError
                return await orig_exec(sql, params)

        storage._conn = cast(Any, _InjectCancelConn())
        with pytest.raises(asyncio.CancelledError):
            await storage.admin_reset_password_atomic(u.id, new_password_hash=new_hash)
        storage._conn = real_conn

        # Execute an unrelated normal commit; MUST NOT commit the aborted password update!
        await storage.create_account(account_id="acc-after", provider="mock", label="After")

        auth_info = await storage.get_user_auth_by_id(u.id)
        assert auth_info is not None
        _, stored_hash, cred_ver = auth_info
        assert stored_hash == orig_hash, "Cancelled password update leaked into subsequent commit!"
        assert cred_ver == 1
        found_sess = await storage.find_active_session_by_id(sess.id)
        assert found_sess is not None
    finally:
        await storage.close()


# ---------------------------------------------------------------------------
# P1-04: GPU Kill Switch blocks pre-existing queued GPU jobs in Scheduler
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_04_kill_switch_stops_preexisting_queued_gpu_jobs(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        gpu_kill_switch=False,
    )
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        await storage.create_account(account_id="acc-ks", provider="mock", label="Mock")
        gpu_job, _ = await storage.submit_job(
            account_id="acc-ks",
            idempotency_key="ks-gpu-1",
            payload={"accelerator": "T4", "script_content": "print(1)"},
            estimated_cu=0.5,
        )
        cpu_job, _ = await storage.submit_job(
            account_id="acc-ks",
            idempotency_key="ks-cpu-1",
            payload={"accelerator": "CPU", "script_content": "print(2)"},
            estimated_cu=0.01,
        )

        # Restart with GPU kill switch enabled
        cfg.gpu_kill_switch = True
        created_accels: list[str] = []

        class _TrackingMock(MockProvider):
            async def create_runtime(
                self,
                account_id: str,
                session_name: str,
                accelerator: str,
                *,
                job_id: str,
                cancel_event: asyncio.Event | None = None,
            ) -> str:
                created_accels.append(accelerator)
                return await super().create_runtime(
                    account_id,
                    session_name,
                    accelerator,
                    job_id=job_id,
                    cancel_event=cancel_event,
                )

        tracker = _TrackingMock(cfg.log_dir, create_delay=0.0, exec_delay=0.0)
        sched = Scheduler(cfg, storage, tracker)
        ran1 = await sched.process_one_job()
        ran2 = await sched.process_one_job()
        assert ran1 is True
        assert ran2 is False
        assert created_accels == ["CPU"]

        gpu_after = await storage.get_job(gpu_job.id)
        cpu_after = await storage.get_job(cpu_job.id)
        assert gpu_after is not None and gpu_after.status == JobStatus.QUEUED
        assert cpu_after is not None and cpu_after.status == JobStatus.SUCCEEDED
    finally:
        await storage.close()


# ---------------------------------------------------------------------------
# P1-05: Mock mode isolates all real providers & blocks cross-mode release
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_05_mock_mode_isolates_real_providers_and_cross_mode_release(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
    )
    app = create_app(cfg, start_scheduler=False)
    async with app.router.lifespan_context(app):
        reg = app.state.services.providers
        for pname in ("ssh", "runpod", "autodl", "compshare", "kaggle", "modal"):
            prov = reg.get(pname)
            assert isinstance(prov, MockIsolatedProvider)
            with pytest.raises(RuntimeError, match="MOCK_MODE_ISOLATED"):
                await prov.create_runtime("acc-real", "sess-1", "L4", job_id="j1")

        # Cross-mode release check: live runtime cannot be confirmed released in mock mode
        storage = app.state.storage
        await storage.create_account(account_id="acc-live", provider="mock", label="Live")
        job, _ = await storage.submit_job(
            account_id="acc-live",
            idempotency_key="live-rt-check",
            payload={"accelerator": "CPU", "script_content": "print(1)"},
            estimated_cu=0.01,
        )
        claimed = await storage.claim_next_job("w-live", lease_ttl_ms=60_000)
        assert claimed is not None
        live_rt = await storage.write_ahead_runtime(
            account_id="acc-live",
            job_id=job.id,
            attempt_token="boats-live-01",
            worker_id="w-live",
            lease_epoch=claimed.lease_epoch,
            accelerator="CPU",
            provider_mode="live",
        )
        res_cleanup = await app.state.scheduler._bounded_cleanup(
            account_id="acc-live",
            job_id=job.id,
            rt_id=live_rt.id,
            attempt_token="boats-live-01",
            endpoint_id=None,
        )
        assert res_cleanup == CleanupState.CLEANUP_UNKNOWN


# ---------------------------------------------------------------------------
# P1-06, P1-07, P2-08: Unified monthly budget (cancelled + endpoints) & idempotency
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_06_p1_07_p2_08_monthly_cu_budget_and_idempotent_retry(tmp_path: Path) -> None:
    admin_key = "gb_astra006_admin_secret_key_for_tests"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(
        cfg,
        provider=MockProvider(cfg.log_dir, create_delay=0.01, exec_delay=0.4),
        start_scheduler=False,
    )
    async with app.router.lifespan_context(app):
        storage = app.state.storage
        transport = ASGITransport(app=app)
        adm_h = {"Authorization": f"Bearer {admin_key}"}
        async with AsyncClient(transport=transport, base_url=_LOCAL_URL) as client:
            # Account capped at 1.0 CU
            assert (
                await client.post(
                    "/api/v1/accounts",
                    headers=adm_h,
                    json={
                        "id": "acc-bud",
                        "label": "Budget",
                        "provider": "mock",
                        "max_monthly_cu": 1.0,
                    },
                )
            ).status_code == 201

            # P2-08: Submit 0.65 CU job then retry with IDENTICAL idempotency_key -> MUST succeed!
            job_body = {
                "account_id": "acc-bud",
                "idempotency_key": "idem-retry-1",
                "accelerator": "T4",
                "script_content": "print('budget')",
                "timeout_seconds": 1200,
                "max_cu_budget": 1.0,
            }
            r1 = await client.post("/api/v1/jobs", headers=adm_h, json=job_body)
            assert r1.status_code == 202
            r1_retry = await client.post("/api/v1/jobs", headers=adm_h, json=job_body)
            assert r1_retry.status_code == 202
            assert r1_retry.json()["id"] == r1.json()["id"]

            # P1-07: Exhaust remaining monthly budget via second queued job -> endpoint wake 422
            r2 = await client.post(
                "/api/v1/jobs",
                headers=adm_h,
                json={
                    "account_id": "acc-bud",
                    "idempotency_key": "idem-fill-2",
                    "accelerator": "T4",
                    "script_content": "print('fill')",
                    "timeout_seconds": 600,
                    "max_cu_budget": 1.0,
                },
            )
            assert r2.status_code == 202

            assert (
                await client.post(
                    "/api/v1/endpoints",
                    headers=adm_h,
                    json={
                        "id": "ep-bud-1",
                        "name": "Budget Endpoint",
                        "capability": "embedding",
                        "account_id": "acc-bud",
                        "model_name": "google/embeddinggemma-2",
                        "accelerator": "T4",
                        "max_daily_cu": 5.0,
                    },
                )
            ).status_code == 201

            r_wake = await client.post("/api/v1/endpoints/ep-bud-1/wake", headers=adm_h)
            assert r_wake.status_code == 422
            assert r_wake.json()["error_code"] == "MONTHLY_BUDGET_EXCEEDED"

            # Cancel queued job 2 -> releases full reservation; cancel running job 1 -> keeps spent
            assert (
                await client.post(f"/api/v1/jobs/{r2.json()['id']}/cancel", headers=adm_h)
            ).status_code == 200

            # Run job 1 and cancel mid-execution
            run_task = asyncio.create_task(app.state.scheduler.process_one_job())
            await asyncio.sleep(0.08)
            assert (
                await client.post(f"/api/v1/jobs/{r1.json()['id']}/cancel", headers=adm_h)
            ).status_code == 200
            await run_task

            spent_after_cancel = await storage.sum_account_monthly_estimated_cu("acc-bud")
            assert spent_after_cancel > 0.0, (
                "P1-06: cancelling a running job must retain consumed CU in monthly budget"
            )


# ---------------------------------------------------------------------------
# P1-08 & P1-09: Delayed visibility multi-round verify & strict schema checks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_08_p1_09_delayed_visibility_and_malformed_provider_responses(
    tmp_path: Path,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", run_root=tmp_path / "run", provider_mode="colab")
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        await storage.create_account(account_id="acc-dly", provider="colab", label="Delayed")
        await storage.create_endpoint(
            endpoint_id="ep-dly",
            name="Delayed",
            capability="embedding",
            engine="auto",
            account_id="acc-dly",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=1800,
            max_daily_cu=5.0,
        )

        # Provider whose create_runtime times out, 1st list_sessions is empty, 2nd reveals session
        class _DelayedCreateProvider:
            def __init__(self) -> None:
                self.list_calls = 0
                self.stopped: list[str] = []
                self.last_sess: str = ""

            def capabilities(self) -> ProviderCapabilities:
                return ProviderCapabilities(
                    name="colab",
                    supports_endpoints=True,
                    supports_persistent_background_process=True,
                    supports_session_list=True,
                    supports_named_sessions=True,
                )

            async def whoami(self, account_id: str) -> WhoamiInfo:
                return WhoamiInfo("colab", None, None, "")

            async def get_usage(self, account_id: str) -> UsageInfo:
                return UsageInfo(100.0, 1.0, 0, "")

            async def create_runtime(
                self,
                account_id: str,
                session_name: str,
                accelerator: str,
                *,
                job_id: str,
                cancel_event: asyncio.Event | None = None,
            ) -> str:
                self.last_sess = session_name
                raise TimeoutError("simulated timeout after remote accepted")

            async def list_sessions(self, account_id: str) -> list[RemoteSession]:
                self.list_calls += 1
                if self.list_calls == 1:
                    return []
                if "rt-delayed-1" in self.stopped:
                    return []
                return [
                    RemoteSession(
                        local_name=self.last_sess,
                        endpoint_id="rt-delayed-1",
                        hardware="T4",
                        shape="active",
                    )
                ]

            async def upload(self, *args: Any, **kwargs: Any) -> ExecResult:
                return ExecResult(0, "", "")

            async def execute_script(self, *args: Any, **kwargs: Any) -> ExecResult:
                return ExecResult(0, "", "")

            async def download(self, *args: Any, **kwargs: Any) -> ExecResult:
                return ExecResult(0, "", "")

            async def stop_runtime(
                self, account_id: str, session_or_endpoint: str, *, job_id: str | None = None
            ) -> ExecResult:
                self.stopped.append(session_or_endpoint)
                return ExecResult(0, "stopped", "")

        dly_prov = _DelayedCreateProvider()
        mgr = EndpointManager(
            cfg,
            storage,
            ProviderRegistry({"colab": dly_prov}),
            absence_verify_attempts=3,
            absence_verify_delay=0.01,
        )
        with pytest.raises(EndpointError):
            await mgr.wake("ep-dly")
        assert dly_prov.list_calls >= 2
        assert "rt-delayed-1" in dly_prov.stopped

        # P1-09: Malformed RunPod / AutoDL / CompShare list responses MUST raise (never return [])
        vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)
        vault.save_account_secret_json(
            "acc-rp-bad", "runpod", ensure_runpod_ssh_keypair({"api_key": "rpa_1234567890abcd"})
        )
        rp_bad = RunPodProvider(
            vault,
            cfg.log_dir,
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json={"data": {"myself": {}}})
            ),
        )
        with pytest.raises(RuntimeError, match="myself\\.pods"):
            await rp_bad.list_sessions("acc-rp-bad")

        vault.save_account_secret_json(
            "acc-ad-bad",
            "autodl",
            {
                "api_token": "ad_token_1234567890",
                "ssh_private_key_pem": (
                    "-----BEGIN OPENSSH PRIVATE KEY-----\ntest\n-----END OPENSSH PRIVATE KEY-----\n"
                ),
            },
        )
        ad_bad = AutoDLProvider(
            vault,
            cfg.log_dir,
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(
                    200, json={"code": "Success", "data": {"unexpected": 1}}
                )
            ),
        )
        with pytest.raises(RuntimeError, match="missing 'list'/'items'"):
            await ad_bad.list_sessions("acc-ad-bad")

        from gpu_boats.providers.compshare import _extract_items

        with pytest.raises(RuntimeError, match="unrecognized schema"):
            _extract_items({"unexpected_key": {"foo": "bar"}}, strict=True)
    finally:
        await storage.close()


# ---------------------------------------------------------------------------
# P1-10, P1-11, P1-12: Stopping capacity, max_session draining, UTC monotonic
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_10_p1_11_p1_12_capacity_draining_and_utc_monotonicity(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        max_warm_endpoints_per_account=1,
        max_total_warm_endpoints=2,
    )
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        await storage.create_account(account_id="acc-cap", provider="mock", label="Cap")
        for eid in ("ep-a", "ep-b"):
            await storage.create_endpoint(
                endpoint_id=eid,
                name=f"Name-{eid}",
                capability="embedding",
                engine="auto",
                account_id="acc-cap",
                model_name="google/embeddinggemma-2",
                model_revision=None,
                quantization="fp16",
                accelerator="T4",
                idle_ttl_seconds=300,
                max_session_seconds=300,
                max_daily_cu=5.0,
            )

        stop_entered = asyncio.Event()
        allow_stop = asyncio.Event()

        class _PausingMock(MockProvider):
            async def stop_runtime(
                self, account_id: str, session_or_endpoint: str, *, job_id: str | None = None
            ) -> ExecResult:
                stop_entered.set()
                await allow_stop.wait()
                return await super().stop_runtime(account_id, session_or_endpoint, job_id=job_id)

        prov = _PausingMock(cfg.log_dir, create_delay=0.0, exec_delay=0.0)
        mgr = EndpointManager(cfg, storage, ProviderRegistry({"mock": prov}))

        # P1-10: Wake A, pause while A is 'stopping', try to wake B -> MUST reject (503)!
        await mgr.wake("ep-a")
        sleep_task = asyncio.create_task(mgr.sleep("ep-a"))
        await stop_entered.wait()
        with pytest.raises(EndpointError) as exc_info:
            await mgr.wake("ep-b")
        assert exc_info.value.error_code == "ENDPOINT_CAPACITY_EXCEEDED"
        allow_stop.set()
        await sleep_task

        # P1-11: Continuous in-flight request past max_session_seconds transitions to draining!
        w_b = await mgr.wake("ep-b")
        assert w_b.warmed_at is not None
        mgr._inflight["ep-b"] = 1
        mgr._inflight_event("ep-b").clear()
        past_max = w_b.warmed_at + (w_b.max_session_seconds + 10) * 1000
        await mgr.reap_stale_endpoints(now=past_max)
        ep_b_mid = await storage.get_endpoint("ep-b")
        assert ep_b_mid is not None and ep_b_mid.state == "draining"
        with pytest.raises(EndpointError) as drain_exc:
            await mgr.invoke_embeddings(
                "ep-b",
                __import__("gpu_boats.models", fromlist=["EndpointEmbeddingsRequest"])
                .EndpointEmbeddingsRequest(input="hello"),
            )
        assert drain_exc.value.error_code == "ENDPOINT_DRAINING"
        mgr._inflight["ep-b"] = 0
        mgr._inflight_event("ep-b").set()
        await asyncio.sleep(0.05)
        ep_b_done = await storage.get_endpoint("ep-b")
        assert ep_b_done is not None and ep_b_done.state == "sleeping"

        # P1-12: Stale pre-midnight timestamp MUST NOT roll back newer UTC date/metering
        day2 = 1797901200 * 1000  # 2026-12-22T01:00:00Z
        day1_late = day2 - 7_200_000  # 2026-12-21T23:00:00Z
        await storage.atomic_finalize_endpoint_wake(
            "ep-a",
            provider_runtime_id="mock-mono-1",
            session_name="ep-mono-sess",
            startup_cu=1.25,
            now_ts=day2,
        )
        _exh, used_after_stale, _cap = await storage.atomic_accrue_idle_warm_cu(
            "ep-a", rate_per_hr=1.96, now_ts=day1_late
        )
        ep_a_after = await storage.get_endpoint("ep-a")
        assert ep_a_after is not None
        assert ep_a_after.daily_cu_date == "2026-12-22"
        assert used_after_stale == pytest.approx(1.25, abs=1e-4)
    finally:
        await storage.close()


# ---------------------------------------------------------------------------
# P1-13, P2-10, P2-11: Unified G4 CU rate, backend FP8 gate, 64-char endpoint ID
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_13_p2_10_p2_11_rates_fp8_gate_and_long_endpoint_id(tmp_path: Path) -> None:
    assert get_cu_rate_per_hour("G4") == 10.50
    with pytest.raises(ValueError, match="No trusted CU rate"):
        get_cu_rate_per_hour("UNKNOWN_GPU_XYZ")

    for bad_gpu in ("T4", "A100", "CPU"):
        with pytest.raises(ValueError, match="FP8"):
            validate_accelerator_quantization(bad_gpu, "fp8")
    validate_accelerator_quantization("L4", "fp8")
    validate_accelerator_quantization("G4", "fp8")

    # Template registry uses the exact same G4 rate (10.50 -> 2.625 CU / 15m)
    reg = TemplateRegistry(REPO_ROOT / "templates")
    reg.reload()
    llm_tpl = reg.get("llm-batch-inference")
    assert llm_tpl is not None
    assert llm_tpl.estimate_cu("G4", 900, 10.0) == 2.625

    # P2-11: 64-char legal endpoint ID wakes with bounded <=24-char safe session_name
    admin_key = "gb_astra011_admin_secret_key_for_tests"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        adm_h = {"Authorization": f"Bearer {admin_key}"}
        async with AsyncClient(transport=transport, base_url=_LOCAL_URL) as client:
            assert (
                await client.post(
                    "/api/v1/accounts",
                    headers=adm_h,
                    json={"id": "acc-fp8", "label": "Mock", "provider": "mock"},
                )
            ).status_code == 201
            # P2-10: Backend rejects FP8 on A100 with 422 UNSUPPORTED_QUANTIZATION
            r_fp8 = await client.post(
                "/api/v1/endpoints",
                headers=adm_h,
                json={
                    "id": "ep-fp8-a100",
                    "name": "Bad FP8",
                    "capability": "llm",
                    "account_id": "acc-fp8",
                    "model_name": "Qwen/Qwen3.8-27B",
                    "quantization": "fp8",
                    "accelerator": "A100",
                },
            )
            assert r_fp8.status_code == 422
            assert r_fp8.json()["error_code"] == "UNSUPPORTED_QUANTIZATION"

            # P2-11: 64-character endpoint ID succeeds on wake with bounded session_name
            long_id = "e" + "a1b2c3d4" * 7 + "1234567"
            assert len(long_id) == 64
            r_long = await client.post(
                "/api/v1/endpoints",
                headers=adm_h,
                json={
                    "id": long_id,
                    "name": "Long ID Endpoint",
                    "capability": "embedding",
                    "account_id": "acc-fp8",
                    "model_name": "google/embeddinggemma-2",
                    "quantization": "fp16",
                    "accelerator": "T4",
                },
            )
            assert r_long.status_code == 201
            r_wake = await client.post(f"/api/v1/endpoints/{long_id}/wake", headers=adm_h)
            assert r_wake.status_code == 200
            sess_name = r_wake.json()["session_name"]
            assert re.match(r"^ep-[0-9a-f]{12}-[0-9a-f]{8}$", sess_name)


# ---------------------------------------------------------------------------
# P1-15, P1-17, P2-13: Overlap log sanitizer, isolated env, Kaggle workdir/cleanup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_15_p1_17_p2_13_streaming_overlap_env_and_kaggle_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # P1-15: Secret spanning the 65536-byte newline-less buffer boundary MUST be fully redacted
    fake_secret = "SECRET_BOUNDARY_MARKER_9876543210_ABCDEF"
    monkeypatch.setenv("GPU_BOATS_BOOTSTRAP_API_KEY", "gb_parent_secret_must_not_leak")
    script = tmp_path / "emit_long.py"
    script.write_text(
        "import os, sys\n"
        "leaked_env = os.environ.get('GPU_BOATS_BOOTSTRAP_API_KEY', 'ABSENT')\n"
        "sys.stdout.write('ENV_CHECK=' + leaked_env + '\\n')\n"
        # Place secret directly across the 65536 - 512 boundary AND at 65530..65570
        f"sys.stdout.write('A' * 65010 + {fake_secret!r} + 'B' * 500 "
        f"+ {fake_secret!r} + 'C' * 200)\n"
        "sys.stdout.flush()\n",
        encoding="utf-8",
    )
    res = await run_sanitized_subprocess(
        [sys.executable, str(script)],
        sanitizer=LogSanitizer([fake_secret]),
        log_dir=tmp_path / "logs",
        job_id="overlap-test",
        timeout_seconds=15,
    )
    assert res.returncode == 0
    assert "ENV_CHECK=ABSENT" in res.stdout, "P2-13: Control Plane secret leaked to child env!"
    assert fake_secret not in res.stdout
    disk_log = (tmp_path / "logs" / "overlap-test.log").read_text(encoding="utf-8")
    assert fake_secret not in disk_log
    assert disk_log.count("[REDACTED]") >= 2

    # P1-17: Kaggle runner extracts inputs to WORKDIR before running user script + staging cleanup
    runner_src = _build_runner_script("print('ok')", "", {"GPUBOATS_MODEL": "demo"})
    assert "_safe_extract(BUNDLE_B64, WORKDIR)" in runner_src
    assert "PYTHONSAFEPATH" in runner_src

    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    vault.save_account_secret_json(
        "acc-kg", "kaggle", {"username": "alice", "api_key": "kg_secret"}
    )
    kg = KaggleProvider(vault, tmp_path / "logs", tmp_path / "staging", installation_id="inst1")
    ref = await kg.create_runtime("acc-kg", "sess-kg-1", "CPU", job_id="j-kg")
    stage_dir = kg._session_meta[("acc-kg", "sess-kg-1")]["stage_dir"]
    assert await asyncio.to_thread(Path(stage_dir).exists)
    await kg.cleanup_local_staging("acc-kg", ref)
    assert not await asyncio.to_thread(Path(stage_dir).exists)


# ---------------------------------------------------------------------------
# P2-04, P2-05, P2-15, P2-17, P2-18, P2-19, P3-02, §6.1/6.2/6.3
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_04_p2_05_https_enforcement_and_422_redaction(tmp_path: Path) -> None:
    admin_key = "gb_astra204_admin_secret_key_for_tests"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app.router.lifespan_context(app):
        # P3-02: FastAPI version matches installed package metadata
        assert app.version == importlib.metadata.version("gpu-boats")

        # Non-loopback plain HTTP transport (192.168.1.50)
        lan_transport = ASGITransport(app=app, client=("192.168.1.50", 54321))
        adm_h = {"Authorization": f"Bearer {admin_key}"}
        async with AsyncClient(transport=lan_transport, base_url="http://192.168.1.50:8000") as c:
            r_user = await c.post(
                "/api/v1/users",
                headers=adm_h,
                json={
                    "username": "bob",
                    "display_name": "Bob",
                    "password": "BobStrong#2026!",
                    "role": "member",
                },
            )
            assert r_user.status_code == 400
            assert r_user.json()["error_code"] == "HTTPS_REQUIRED"

            r_acc = await c.post(
                "/api/v1/accounts",
                headers=adm_h,
                json={
                    "id": "acc-http-cred",
                    "label": "RunPod",
                    "provider": "runpod",
                    "credentials": {"api_key": "rpa_1234567890abcd"},
                },
            )
            assert r_acc.status_code == 400
            assert r_acc.json()["error_code"] == "HTTPS_REQUIRED"

        # P2-05: Validation errors on auth routes MUST NOT echo sensitive input values
        local_transport = ASGITransport(app=app)
        async with AsyncClient(transport=local_transport, base_url=_LOCAL_URL) as lc:
            bad_pw = "DoNotEchoThisPassword#99"
            r_422 = await lc.post(
                "/api/v1/auth/login",
                json={"username": "", "password": bad_pw},
            )
            assert r_422.status_code == 422
            assert bad_pw not in r_422.text


def test_p2_15_p2_17_p2_18_p2_19_and_sdk_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # P2-15: AWS IPv6 IMDS permanently blocked even when allow_private=True
    with pytest.raises(WebhookValidationError, match="permanently blocked"):
        validate_webhook_url("http://[fd00:ec2::254]/latest/meta-data/", allow_private=True)

    # P2-17: S3ArtifactStore ignores external AWS_ENDPOINT_URL override
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://127.0.0.1:9000")
    s3 = S3ArtifactStore(bucket="test-bucket", region_name="us-east-1")
    endpoint_host = str(s3._client._endpoint.host)
    assert endpoint_host.startswith("https://"), f"Unexpected S3 endpoint: {endpoint_host}"
    assert "127.0.0.1" not in endpoint_host

    # P2-18 & §6.1: CLI registers accounts unfreeze, endpoints list, and doctor reports runtimes
    runner = CliRunner()
    assert runner.invoke(cli_app, ["accounts", "unfreeze", "--help"]).exit_code == 0
    assert runner.invoke(cli_app, ["endpoints", "list", "--help"]).exit_code == 0
    doc = _collect_doctor_report(tmp_path / "data")
    assert "providers_runtime" in doc
    assert {"compshare_cli", "kaggle_cli", "modal_sdk"} <= set(doc["providers_runtime"].keys())
    assert "web_ui" in doc

    # P2-19: Dockerfile locks all declared CLI/SDK runtimes
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "google-colab-cli==0.8.1" in dockerfile
    assert "compshare-cli==0.5.9" in dockerfile
    assert "kaggle==2.2.5" in dockerfile
    assert "modal==1.7.0" in dockerfile

    # §6.2 & §6.3: Example Python client supports context manager, Retry-After 503, and HMAC verify
    client_path = REPO_ROOT / "examples" / "integrations" / "python" / "gpu_boats_client.py"
    spec = importlib.util.spec_from_file_location("gpu_boats_example_client", client_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    secret = "whsec_verify_test_001"
    ts = int(time.time())
    body = b'{"event_type":"job.succeeded"}'
    sig = sign_webhook_payload(secret, ts, body)
    expired_ts = ts - 400
    expired_sig = sign_webhook_payload(secret, expired_ts, body)
    future_ts = ts + 400
    future_sig = sign_webhook_payload(secret, future_ts, body)
    assert mod.GpuBoatsClient.verify_webhook_signature(secret, str(ts), sig, body) is True
    assert (
        mod.GpuBoatsClient.verify_webhook_signature(secret, str(expired_ts), expired_sig, body)
        is False
    )
    assert (
        mod.GpuBoatsClient.verify_webhook_signature(secret, str(future_ts), future_sig, body)
        is False
    )
    assert mod.GpuBoatsClient.verify_webhook_signature(secret, None, sig, body) is False
    assert mod.GpuBoatsClient.verify_webhook_signature(secret, str(ts), None, body) is False
    assert (
        mod.GpuBoatsClient.verify_webhook_signature(secret, str(ts), sig, b'{"tampered":1}')
        is False
    )

    # Verify context manager + bounded 503 Retry-After retry ONLY for warming/draining codes
    calls = {"n": 0}

    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return b'{"data":[{"index":0,"embedding":[0.1,0.2]}]}'

    def _fake_urlopen(req: Any, timeout: float = 10.0) -> _FakeResp:
        calls["n"] += 1
        if calls["n"] == 1:
            hdrs = Message()
            hdrs["Retry-After"] = "0"
            raise urlerror.HTTPError(
                req.full_url,
                503,
                "Service Unavailable",
                hdrs,
                io.BytesIO(b'{"error_code":"ENDPOINT_WARMING"}'),
            )
        return _FakeResp()

    monkeypatch.setattr(mod.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    with mod.GpuBoatsClient("https://gpu.example.com", "gb_key", max_retry_seconds=10.0) as gb:
        vecs = gb.embeddings("ep-1", ["hello"])
    assert calls["n"] == 2
    assert vecs == [[0.1, 0.2]]

    # Terminal 503 GPU_KILL_SWITCH_ACTIVE MUST NOT be retried
    ks_calls = {"n": 0}

    def _fake_ks_urlopen(req: Any, timeout: float = 10.0) -> _FakeResp:
        ks_calls["n"] += 1
        raise urlerror.HTTPError(
            req.full_url,
            503,
            "Service Unavailable",
            Message(),
            io.BytesIO(b'{"error_code":"GPU_KILL_SWITCH_ACTIVE"}'),
        )

    monkeypatch.setattr(mod.request, "urlopen", _fake_ks_urlopen)
    with (
        pytest.raises(urlerror.HTTPError),
        mod.GpuBoatsClient("https://gpu.example.com", "gb_key", max_retry_seconds=30.0) as gb,
    ):
        gb.embeddings("ep-1", ["hello"])
    assert ks_calls["n"] == 1


@pytest.mark.asyncio
async def test_pi_second_opinion_hardening_regressions(tmp_path: Path) -> None:
    from gpu_boats.models import EndpointEmbeddingsRequest
    from gpu_boats.providers._modal_bridge import _drain_stream
    from gpu_boats.providers._ssh_transport import map_remote_path
    from gpu_boats.providers.kaggle import _normalize_rel_input
    from gpu_boats.providers.runpod import _map_remote_path as rp_map_path
    from gpu_boats.providers.ssh import _map_remote_path as ssh_map_path

    # 1. './.gb_exec' & './.pgids' traversal bypass blocked across all providers
    sess_root = str(tmp_path / "sess")
    for bad in ("./.gb_exec/run.py", "/content/./.gb_exec/run.py", "./.pgids/1"):
        with pytest.raises(ValueError):
            map_remote_path(sess_root, bad)
        with pytest.raises(ValueError):
            ssh_map_path(sess_root, bad)
        with pytest.raises(ValueError):
            rp_map_path(sess_root, bad)
        with pytest.raises(ValueError):
            _normalize_rel_input(bad)
    with pytest.raises(ValueError):
        _normalize_rel_input(".gb_exec/evil.py")

    # 2. Kaggle runner filters reserved env keys and enforces PYTHONSAFEPATH='1' AFTER update
    runner = _build_runner_script(
        "print('ok')", "", {"PYTHONSAFEPATH": "0", "MY_PARAM": "hello"}
    )
    assert '"PYTHONSAFEPATH"' not in runner
    assert runner.index("run_env.update(") < runner.index("run_env['PYTHONSAFEPATH'] = '1'")

    # 3. Modal _drain_stream caps > 1 MiB output safely
    chunks: list[str] = []
    st: dict[str, Any] = {"truncated": False}
    _drain_stream(["X" * 600_000, "Y" * 600_000], chunks, st)
    assert st["truncated"] is True
    assert len("".join(chunks)) == 1_048_576

    # 4. AutoDL short empty page while total=100 fails closed
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    vault.save_account_secret_json(
        "acc-ad-short",
        "autodl",
        {
            "api_token": "tok_secret_1234567890",
            "ssh_private_key_pem": ensure_runpod_ssh_keypair({})["ssh_private_key_pem"],
        },
    )
    ad_short = AutoDLProvider(
        vault,
        tmp_path / "logs",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, json={"code": "Success", "data": {"list": [], "total": 100}}
            )
        ),
    )
    with pytest.raises(RuntimeError, match="pagination truncated"):
        await ad_short.list_sessions("acc-ad-short")

    # 5. Embedding request input bounds & global 413 JSON body limit + staged upload pruning
    with pytest.raises(ValueError):
        EndpointEmbeddingsRequest(input="A" * 40_000)

    admin_key = "gb_pi_hardening_admin_secret_key_for_tests"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        adm_h = {"Authorization": f"Bearer {admin_key}"}
        async with AsyncClient(transport=transport, base_url=_LOCAL_URL) as client:
            r_big = await client.post(
                "/api/v1/jobs",
                headers={**adm_h, "Content-Type": "application/json"},
                content=b'{"x":"' + b"A" * 2_200_000 + b'"}',
            )
            assert r_big.status_code == 413
            assert r_big.json()["error_code"] == "PAYLOAD_TOO_LARGE"

            # Verify staged upload TTL pruning removes expired rows
            rec = await app.state.storage.create_staged_upload(
                filename="exp.txt",
                rel_path="_staged/exp.txt",
                size_bytes=10,
                sha256="0" * 64,
                ttl_seconds=60,
            )
            pruned = await app.state.storage.prune_expired_staged_uploads(
                now=rec.created_at + 120_000
            )
            assert "_staged/exp.txt" in pruned
            assert await app.state.storage.get_staged_upload(rec.id) is None

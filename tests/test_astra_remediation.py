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
from gpu_boats.models import AccountStatus, CleanupState, JobStatus, RuntimeState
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
from gpu_boats.services import ControlPlaneServices, ServiceError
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

            # jobs:write-only API key CAN cancel, returning ONLY strict 3-field allowlist (P1-02)
            r_cancel = await adm_c.post(
                f"/api/v1/jobs/{adm_job_id}/cancel",
                headers={"Authorization": f"Bearer {jw_only_key}"},
            )
            assert r_cancel.status_code == 200
            cancel_body = r_cancel.json()
            assert "SUPER_PRIVATE_SCRIPT_BODY" not in r_cancel.text
            assert "adm-secret-job" not in r_cancel.text
            assert set(cancel_body.keys()) == {"id", "status", "runtime_cleanup_state"}
            assert cancel_body["id"] == adm_job_id
            assert cancel_body["status"] == "cancelled"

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
            claimed_adm = await app.state.storage.claim_next_job(
                "w1", lease_ttl_ms=60_000, provider_mode="mock"
            )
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

            # Member stops their OWN active bound runtime -> state='stopped'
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

            claimed = await app.state.storage.claim_next_job(
                "w1", lease_ttl_ms=60_000, provider_mode="mock"
            )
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
            prov_rt_id = await app.state.services.providers.get("mock").create_runtime(
                "acc-rbac", "boats-mem-rt-1", "CPU", job_id=mem_job_id
            )
            await app.state.storage.bind_provider_runtime_id(
                rt_mem.id, prov_rt_id, worker_id="w1", lease_epoch=claimed.lease_epoch
            )
            # Member stops their OWN active bound runtime with active lease -> state='stopping'
            # (single release owner: scheduler performs remote stop — N-04/R-06);
            # once lease expires, stopping orphaned runtime stops it directly -> state='stopped'.
            r_stop_own = await mem_c.post(
                f"/api/v1/runtimes/{rt_mem.id}/stop",
                headers={"X-CSRF-Token": mem_csrf},
            )
            assert r_stop_own.status_code == 200
            assert r_stop_own.json()["state"] == "stopping"
            conn_rbac = app.state.storage._require_conn()
            await conn_rbac.execute(
                "UPDATE jobs SET lease_expires_at = 1 WHERE id = ?", (mem_job_id,)
            )
            await conn_rbac.commit()
            r_stop_orphan = await mem_c.post(
                f"/api/v1/runtimes/{rt_mem.id}/stop",
                headers={"X-CSRF-Token": mem_csrf},
            )
            assert r_stop_orphan.status_code == 200
            assert r_stop_orphan.json()["state"] == "stopped"

            # R-06: Stopping a 'creating' runtime with active lease marks 'stopping' (NOT 'stopped')
            # and fences out late bind_provider_runtime_id!
            r_mem_job2 = await mem_c.post(
                "/api/v1/templates/gpu-smoke-test/run",
                headers={"X-CSRF-Token": mem_csrf},
                json={
                    "account_id": "acc-rbac",
                    "idempotency_key": "mem-own-creating-rt",
                    "accelerator": "CPU",
                    "params": {},
                },
            )
            assert r_mem_job2.status_code == 202
            mem_job2_id = r_mem_job2.json()["id"]
            claimed2 = await app.state.storage.claim_next_job(
                "w1", lease_ttl_ms=60_000, provider_mode="mock"
            )
            assert claimed2 is not None and claimed2.id == mem_job2_id
            rt_creating = await app.state.storage.write_ahead_runtime(
                account_id="acc-rbac",
                job_id=mem_job2_id,
                attempt_token="boats-mem-creating-1",
                worker_id="w1",
                lease_epoch=claimed2.lease_epoch,
                accelerator="CPU",
                provider_mode="mock",
            )
            r_stop_creating = await mem_c.post(
                f"/api/v1/runtimes/{rt_creating.id}/stop",
                headers={"X-CSRF-Token": mem_csrf},
            )
            assert r_stop_creating.status_code == 200
            assert r_stop_creating.json()["state"] == "stopping"
            from gpu_boats.storage import LeaseLostError

            with pytest.raises(LeaseLostError):
                await app.state.storage.bind_provider_runtime_id(
                    rt_creating.id,
                    "mock-late-id",
                    worker_id="w1",
                    lease_epoch=claimed2.lease_epoch,
                )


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
            provider_mode="mock",
        )
        cpu_job, _ = await storage.submit_job(
            account_id="acc-ks",
            idempotency_key="ks-cpu-1",
            payload={"accelerator": "CPU", "script_content": "print(2)"},
            estimated_cu=0.01,
            provider_mode="mock",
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
                high_mem: bool = False,
                fast_fail: bool = False,
            ) -> str:
                del high_mem, fast_fail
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
            provider_mode="live",
        )
        claimed = await storage.claim_next_job("w-live", lease_ttl_ms=60_000, provider_mode="live")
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
async def test_p1_06_p1_07_p2_08_monthly_cu_budget_and_idempotent_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gpu_boats.scheduler as sched_mod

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

            # Cancel queued job 2 -> releases full reservation (~0.3267 CU)
            assert (
                await client.post(f"/api/v1/jobs/{r2.json()['id']}/cancel", headers=adm_h)
            ).status_code == 200
            after_q_cancel = await storage.sum_account_monthly_estimated_cu("acc-bud")
            assert after_q_cancel == pytest.approx(float(r1.json()["estimated_cu"]), abs=1e-4)

            # Run job 1, advance deterministic clock +180s (~0.0980 CU on T4), cancel mid-exec
            base_cancel_ts = now_ms()
            run_task = asyncio.create_task(app.state.scheduler.process_one_job())
            await asyncio.sleep(0.08)
            monkeypatch.setattr(sched_mod, "now_ms", lambda: base_cancel_ts + 180_000)
            try:
                assert (
                    await client.post(f"/api/v1/jobs/{r1.json()['id']}/cancel", headers=adm_h)
                ).status_code == 200
                await run_task
            finally:
                monkeypatch.setattr(sched_mod, "now_ms", now_ms)

            j1_after = await storage.get_job(r1.json()["id"])
            assert j1_after is not None and j1_after.status == JobStatus.CANCELLED
            expected_cu = 1.96 * (180.0 / 3600.0)
            assert j1_after.actual_cu == pytest.approx(expected_cu, abs=0.005)
            spent_after_cancel = await storage.sum_account_monthly_estimated_cu("acc-bud")
            assert spent_after_cancel == pytest.approx(expected_cu, abs=0.005), (
                "P1-06 (§6.2 ①): exact consumed CU retained & queued estimate released"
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

        # P1-12: Stale pre-midnight timestamp MUST NOT roll back newer UTC date/metering (§7.2 ④)
        day2 = ((now_ms() // 86_400_000) + 1) * 86_400_000 + 3_600_000  # Tomorrow 01:00:00Z
        expected_day2 = time.strftime("%Y-%m-%d", time.gmtime(day2 / 1000.0))
        day1_late = day2 - 7_200_000  # Today 23:00:00Z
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
        assert ep_a_after.daily_cu_date == expected_day2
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
        # Place secret directly across the 65536-byte newline-less buffer boundary
        f"sys.stdout.write('A ' * 32505 + {fake_secret!r} + ' ' + 'B ' * 250 "
        f"+ {fake_secret!r} + ' C' * 100)\n"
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

    class _FakeOpener:
        def __init__(self, fn: Any) -> None:
            self._fn = fn

        def open(self, req: Any, timeout: float = 10.0) -> Any:
            return self._fn(req, timeout=timeout)

    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    with mod.GpuBoatsClient(
        "https://gpu.example.com",
        "gb_key",
        max_retry_seconds=10.0,
        opener=_FakeOpener(_fake_urlopen),
    ) as gb:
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

    with (
        pytest.raises(urlerror.HTTPError),
        mod.GpuBoatsClient(
            "https://gpu.example.com",
            "gb_key",
            max_retry_seconds=30.0,
            opener=_FakeOpener(_fake_ks_urlopen),
        ) as gb,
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

    # 3. Modal _drain_stream caps per-stream JSON-encoded UTF-8 bytes at 512 KiB (§4.5)
    chunks: list[str] = []
    st: dict[str, Any] = {"truncated": False, "error": None}
    _drain_stream(["X" * 300_000, "Y" * 300_000], chunks, st)
    assert st["truncated"] is True
    assert len("".join(chunks).encode("utf-8")) == 512 * 1024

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


# ---------------------------------------------------------------------------
# Astra Recheck Remediation: R-01..R-12, P2-14, §4.1/4.3/4.5/4.6, §6.2/6.3, §7.2
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r01_r02_cu_accounting_warming_reserve_idle_fuse_midnight_and_uncapped_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gpu_boats.scheduler as sched_mod
    from gpu_boats.models import AccountStatus

    admin_key = "gb_r01r02_admin_secret_key_for_tests"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    wake_entered = asyncio.Event()
    allow_wake = asyncio.Event()

    class _PausingCreateMock(MockProvider):
        async def create_runtime(
            self,
            account_id: str,
            session_name: str,
            accelerator: str,
            *,
            job_id: str,
            cancel_event: asyncio.Event | None = None,
            high_mem: bool = False,
            fast_fail: bool = False,
        ) -> str:
            del high_mem, fast_fail
            if session_name.startswith("ep-"):
                wake_entered.set()
                await allow_wake.wait()
            return await super().create_runtime(
                account_id,
                session_name,
                accelerator,
                job_id=job_id,
                cancel_event=cancel_event,
            )

    prov = _PausingCreateMock(cfg.log_dir, create_delay=0.0, exec_delay=0.0)
    app = create_app(cfg, provider=prov, start_scheduler=False)
    async with app.router.lifespan_context(app):
        storage = app.state.storage
        mgr = app.state.services.endpoints
        transport = ASGITransport(app=app)
        adm_h = {"Authorization": f"Bearer {admin_key}"}
        async with AsyncClient(transport=transport, base_url=_LOCAL_URL) as client:
            # R-01a: Warming endpoint MUST reserve startup CU in monthly ledger BEFORE wake finishes
            assert (
                await client.post(
                    "/api/v1/accounts",
                    headers=adm_h,
                    json={
                        "id": "acc-r01",
                        "label": "R01 Budget",
                        "provider": "mock",
                        "max_monthly_cu": 0.10,
                    },
                )
            ).status_code == 201
            assert (
                await client.post(
                    "/api/v1/endpoints",
                    headers=adm_h,
                    json={
                        "id": "ep-r01",
                        "name": "R01 Endpoint",
                        "capability": "embedding",
                        "account_id": "acc-r01",
                        "model_name": "google/embeddinggemma-2",
                        "accelerator": "T4",
                        "max_daily_cu": 5.0,
                    },
                )
            ).status_code == 201

            wake_task = asyncio.create_task(mgr.wake("ep-r01"))
            await asyncio.wait_for(wake_entered.wait(), timeout=5.0)
            # While warming (reserved ~0.0653 CU of 0.10 cap), a 120s T4 job (~0.0653) MUST fail!
            r_concurrent = await client.post(
                "/api/v1/jobs",
                headers=adm_h,
                json={
                    "account_id": "acc-r01",
                    "idempotency_key": "r01-conc-job",
                    "accelerator": "T4",
                    "script_content": "print(1)",
                    "timeout_seconds": 120,
                    "max_cu_budget": 1.0,
                },
            )
            assert r_concurrent.status_code == 422
            assert r_concurrent.json()["error_code"] == "MONTHLY_BUDGET_EXCEEDED"

            allow_wake.set()
            w_ep = await wake_task
            assert w_ep.state == "warm"
            # Settling the reservation in-place must NOT double-count startup CU
            monthly_after_wake = await storage.sum_account_monthly_estimated_cu("acc-r01")
            assert monthly_after_wake == pytest.approx(0.0653, abs=0.005)

            # R-01b: Idle warm endpoint crossing monthly cap MUST be fused & slept by reaper!
            assert w_ep.warmed_at is not None
            await mgr.reap_stale_endpoints(now=w_ep.warmed_at + 180_000)  # +3m (~0.098 CU > 0.10)
            ep_after_fuse = await storage.get_endpoint("ep-r01")
            assert ep_after_fuse is not None and ep_after_fuse.state == "sleeping"

            # R-01c: Cross-UTC-midnight metering records FULL 2h in monthly ledger while
            # resetting daily CU to post-midnight window only
            assert (
                await client.post(
                    "/api/v1/accounts",
                    headers=adm_h,
                    json={
                        "id": "acc-mid",
                        "label": "Midnight",
                        "provider": "mock",
                        "max_monthly_cu": 50.0,
                    },
                )
            ).status_code == 201
            await storage.create_endpoint(
                endpoint_id="ep-mid",
                name="Mid",
                capability="embedding",
                engine="auto",
                account_id="acc-mid",
                model_name="google/embeddinggemma-2",
                model_revision=None,
                quantization="fp16",
                accelerator="T4",
                idle_ttl_seconds=900,
                max_session_seconds=7200,
                max_daily_cu=10.0,
            )
            day1_23h = ((now_ms() // 86_400_000) + 1) * 86_400_000 - 3_600_000  # Today 23:00 UTC
            day2_01h = day1_23h + 7_200_000  # Tomorrow 01:00 UTC (+2h total, +1h in new day)
            await storage.atomic_finalize_endpoint_wake(
                "ep-mid",
                provider_runtime_id="mock-mid-1",
                session_name="ep-mid-sess",
                startup_cu=0.0,
                monthly_startup_cu=0.0,
                now_ts=day1_23h,
            )
            _exh, daily_used, _cap = await storage.atomic_accrue_idle_warm_cu(
                "ep-mid", rate_per_hr=1.96, now_ts=day2_01h
            )
            # Daily cap resets to 1h (~1.96), while monthly ledger has FULL 2h (~3.92)
            assert daily_used == pytest.approx(1.96, abs=0.02)
            monthly_mid = await storage.sum_account_monthly_estimated_cu("acc-mid")
            assert monthly_mid == pytest.approx(3.92, abs=0.02)

            # R-02a: Batch job actual_cu MUST NOT be capped by estimated_cu
            assert (
                await client.post(
                    "/api/v1/accounts",
                    headers=adm_h,
                    json={
                        "id": "acc-r02",
                        "label": "Uncapped",
                        "provider": "mock",
                        "max_monthly_cu": 10.0,
                    },
                )
            ).status_code == 201
            r_short = await client.post(
                "/api/v1/jobs",
                headers=adm_h,
                json={
                    "account_id": "acc-r02",
                    "idempotency_key": "r02-uncapped",
                    "accelerator": "T4",
                    "script_content": "print('long')",
                    "timeout_seconds": 10,
                    "max_cu_budget": 1.0,
                },
            )
            assert r_short.status_code == 202
            short_job_id = r_short.json()["id"]
            est_cu = float(r_short.json()["estimated_cu"])
            assert est_cu < 0.01

            # Simulate 60s of real execution time (> 10s estimate) via deterministic clock advance
            base_now = now_ms()
            monkeypatch.setattr(sched_mod, "now_ms", lambda: base_now + 60_000)
            try:
                assert await app.state.scheduler.process_one_job() is True
            finally:
                monkeypatch.setattr(sched_mod, "now_ms", now_ms)

            done_job = await storage.get_job(short_job_id)
            assert done_job is not None and done_job.status == JobStatus.SUCCEEDED
            assert done_job.actual_cu is not None
            assert done_job.actual_cu > est_cu
            assert done_job.actual_cu == pytest.approx(1.96 * (60.0 / 3600.0), abs=0.005)

            # R-02b: Job created >30 days ago that finished today MUST count in monthly CU!
            old_created = now_ms() - 40 * 86_400 * 1000
            conn = storage._require_conn()
            await conn.execute(
                "UPDATE jobs SET created_at = ? WHERE id = ?",
                (old_created, short_job_id),
            )
            await conn.commit()
            acc_monthly = await storage.sum_account_monthly_estimated_cu("acc-r02")
            assert acc_monthly == pytest.approx(done_job.actual_cu, abs=1e-5)
            acc_obj = await storage.get_account("acc-r02")
            assert acc_obj is not None and acc_obj.status == AccountStatus.ACTIVE


@pytest.mark.asyncio
async def test_r03_r05_r06_fail_closed_unknown_create_cross_mode_and_creating_stop_race(
    tmp_path: Path,
) -> None:
    from gpu_boats.models import EndpointEmbeddingsRequest

    admin_key = "gb_r03r05r06_admin_secret_key_for_tests"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="colab",
        bootstrap_api_key=admin_key,
    )
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        # R-03a: create_runtime timeout + list_sessions returns [] on ALL retries -> fail closed!
        class _NeverVisibleCreateProvider:
            def __init__(self) -> None:
                self.list_calls = 0
                self.stop_calls: list[str] = []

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
                raise TimeoutError("remote accepted after local timeout")

            async def list_sessions(self, account_id: str) -> list[RemoteSession]:
                self.list_calls += 1
                return []

            async def upload(self, *args: Any, **kwargs: Any) -> ExecResult:
                return ExecResult(0, "", "")

            async def execute_script(self, *args: Any, **kwargs: Any) -> ExecResult:
                return ExecResult(0, "", "")

            async def download(self, *args: Any, **kwargs: Any) -> ExecResult:
                return ExecResult(0, "", "")

            async def stop_runtime(
                self, account_id: str, session_or_endpoint: str, *, job_id: str | None = None
            ) -> ExecResult:
                self.stop_calls.append(session_or_endpoint)
                return ExecResult(0, "stopped", "")

        nv_prov = _NeverVisibleCreateProvider()
        await storage.create_account(account_id="acc-r03", provider="colab", label="NeverVis")
        await storage.create_endpoint(
            endpoint_id="ep-r03",
            name="R03",
            capability="embedding",
            engine="auto",
            account_id="acc-r03",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=1800,
            max_daily_cu=5.0,
        )
        mgr = EndpointManager(
            cfg,
            storage,
            ProviderRegistry({"colab": nv_prov}),
            absence_verify_attempts=3,
            absence_verify_delay=0.01,
        )
        with pytest.raises(EndpointError):
            await mgr.wake("ep-r03")
        assert nv_prov.list_calls >= 3
        ep_after = await storage.get_endpoint("ep-r03")
        assert ep_after is not None
        assert ep_after.state == "error"
        assert ep_after.session_name is not None, "R-03: session_name must stay preserved!"
        assert ep_after.last_error is not None and "CLEANUP_UNKNOWN" in ep_after.last_error
        acc_r03 = await storage.get_account("acc-r03")
        assert acc_r03 is not None and acc_r03.status == AccountStatus.FROZEN
        assert acc_r03.frozen_provider_mode == "live"

        # R-03b: Scheduler _bounded_cleanup with KNOWN endpoint_id MUST ALWAYS call stop_runtime
        # even when list_sessions initially returns []!
        await storage.create_account(account_id="acc-r03b", provider="colab", label="KnownID")
        sched_r03 = Scheduler(cfg, storage, ProviderRegistry({"colab": nv_prov}))
        job_k, _ = await storage.submit_job(
            account_id="acc-r03b",
            idempotency_key="r03-known-id",
            payload={"accelerator": "T4", "script_content": "print(1)"},
            provider_mode="live",
        )
        claimed_k = await storage.claim_next_job("w-r03", lease_ttl_ms=60_000, provider_mode="live")
        assert claimed_k is not None
        rt_k = await storage.write_ahead_runtime(
            account_id="acc-r03b",
            job_id=job_k.id,
            attempt_token="boats-r03-k",
            worker_id="w-r03",
            lease_epoch=claimed_k.lease_epoch,
            accelerator="T4",
            provider_mode="live",
        )
        nv_prov.stop_calls.clear()
        cleanup_res = await sched_r03._bounded_cleanup(
            account_id="acc-r03b",
            job_id=job_k.id,
            rt_id=rt_k.id,
            attempt_token="boats-r03-k",
            endpoint_id="m-s-known-999",
        )
        assert cleanup_res == CleanupState.RELEASED
        assert "m-s-known-999" in nv_prov.stop_calls
    finally:
        await storage.close()

    # R-05 (a/b/c) + R-06 real scheduler create_runtime vs stop_runtime race
    cfg_mock = Settings(
        data_dir=tmp_path / "data2",
        run_root=tmp_path / "run2",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    create_entered = asyncio.Event()
    allow_create_finish = asyncio.Event()
    stopped_ids: list[str] = []

    class _RaceMockProvider(MockProvider):
        async def create_runtime(
            self,
            account_id: str,
            session_name: str,
            accelerator: str,
            *,
            job_id: str,
            cancel_event: asyncio.Event | None = None,
            high_mem: bool = False,
            fast_fail: bool = False,
        ) -> str:
            del high_mem, fast_fail
            create_entered.set()
            await allow_create_finish.wait()
            return await super().create_runtime(
                account_id, session_name, accelerator, job_id=job_id, cancel_event=cancel_event
            )

        async def stop_runtime(
            self, account_id: str, session_or_endpoint: str, *, job_id: str | None = None
        ) -> ExecResult:
            stopped_ids.append(session_or_endpoint)
            return await super().stop_runtime(account_id, session_or_endpoint, job_id=job_id)

    race_prov = _RaceMockProvider(cfg_mock.log_dir, create_delay=0.0, exec_delay=0.0)
    app = create_app(cfg_mock, provider=race_prov, start_scheduler=False)
    async with app.router.lifespan_context(app):
        st2 = app.state.storage
        adm_h = {"Authorization": f"Bearer {admin_key}"}
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url=_LOCAL_URL) as client:
            assert (
                await client.post(
                    "/api/v1/accounts",
                    headers=adm_h,
                    json={"id": "acc-r05", "label": "R05", "provider": "mock"},
                )
            ).status_code == 201

            # R-05a: Job queued in 'mock' mode is NOT claimed in 'live' mode
            await st2.submit_job(
                account_id="acc-r05",
                idempotency_key="r05-mock-only",
                payload={"accelerator": "CPU", "script_content": "print(1)"},
                provider_mode="mock",
            )
            assert (
                await st2.claim_next_job("w-live-test", lease_ttl_ms=5_000, provider_mode="live")
                is None
            )

            # R-05b: Account frozen in 'live' mode CANNOT be unfrozen in 'mock' mode!
            await st2.update_account_status(
                "acc-r05", status=AccountStatus.FROZEN, frozen_provider_mode="live"
            )
            r_unfreeze = await client.post("/api/v1/accounts/acc-r05/unfreeze", headers=adm_h)
            assert r_unfreeze.status_code == 502
            assert r_unfreeze.json()["error_code"] == "CROSS_MODE_UNFREEZE_BLOCKED"

            # Unfreeze properly after restoring matching frozen_provider_mode='mock'
            await st2.update_account_status(
                "acc-r05", status=AccountStatus.FROZEN, frozen_provider_mode="mock"
            )
            assert (
                await client.post("/api/v1/accounts/acc-r05/unfreeze", headers=adm_h)
            ).status_code == 200

            # R-05c: Endpoint warm in 'live' mode is rejected when invoked in 'mock' mode!
            await st2.create_endpoint(
                endpoint_id="ep-r05-live",
                name="Live Warm",
                capability="embedding",
                engine="auto",
                account_id="acc-r05",
                model_name="google/embeddinggemma-2",
                model_revision=None,
                quantization="fp16",
                accelerator="T4",
                idle_ttl_seconds=300,
                max_session_seconds=1800,
                max_daily_cu=5.0,
            )
            await st2.update_endpoint_state(
                "ep-r05-live",
                state="warm",
                provider_runtime_id="m-s-live-999",
                session_name="ep-live-sess",
                warmed_at=now_ms(),
                last_health_at=now_ms(),
            )
            ep_live_check = await st2.get_endpoint("ep-r05-live")
            assert ep_live_check is not None and ep_live_check.provider_mode == "live"
            with pytest.raises(EndpointError) as cm_err:
                await app.state.services.endpoints.invoke_embeddings(
                    "ep-r05-live", EndpointEmbeddingsRequest(input="hello")
                )
            assert cm_err.value.error_code == "CROSS_MODE_ENDPOINT_MISMATCH"
            assert cm_err.value.status_code == 409

            # R-06: Real scheduler create_runtime() vs user stop_runtime() concurrency race!
            sched_task = asyncio.create_task(app.state.scheduler.process_one_job())
            await asyncio.wait_for(create_entered.wait(), timeout=5.0)
            runtimes = await st2.list_runtimes()
            assert len(runtimes) == 1 and runtimes[0].state == "creating"
            r_stop = await client.post(
                f"/api/v1/runtimes/{runtimes[0].id}/stop", headers=adm_h
            )
            assert r_stop.status_code == 200
            assert r_stop.json()["state"] == "stopping"

            # Now provider returns late runtime ID -> scheduler MUST catch LeaseLostError & stop it!
            allow_create_finish.set()
            await sched_task
            assert len(stopped_ids) >= 1, "Late created runtime must be immediately stopped!"
            assert await race_prov.list_sessions("acc-r05") == []


@pytest.mark.asyncio
async def test_r04_provider_strict_pagination_and_malformed_entry_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gpu_boats.providers.compshare import CompShareProvider
    from gpu_boats.providers.kaggle import _parse_kaggle_status
    from gpu_boats.providers.modal_provider import ModalProvider

    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")

    # 1. AutoDL: duplicate pagination loop + non-terminal missing uuid -> RuntimeError
    ad_secret = {
        "api_token": "ad_token_1234567890",
        "ssh_private_key_pem": ensure_runpod_ssh_keypair({})["ssh_private_key_pem"],
    }
    vault.save_account_secret_json("acc-ad-dup", "autodl", ad_secret)
    dup_page = [{"uuid": f"inst-{i}", "status": "running"} for i in range(50)]
    ad_dup = AutoDLProvider(
        vault,
        tmp_path / "logs",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={"code": "Success", "data": {"list": dup_page, "total": 100}},
            )
        ),
    )
    with pytest.raises(RuntimeError, match=r"pagination truncated.*50 unique items"):
        await ad_dup.list_sessions("acc-ad-dup")

    ad_noid = AutoDLProvider(
        vault,
        tmp_path / "logs",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "code": "Success",
                    "data": {"list": [{"status": "running"}], "total": 1},
                },
            )
        ),
    )
    with pytest.raises(RuntimeError, match="missing uuid"):
        await ad_noid.list_sessions("acc-ad-dup")

    # 2. CompShare: non-terminal instance missing ID -> RuntimeError
    vault.save_account_secret_json(
        "acc-cs-bad",
        "compshare",
        {
            "api_key": "cs_secret_key_1234567890",
            "ssh_private_key_pem": ad_secret["ssh_private_key_pem"],
        },
    )
    cs = CompShareProvider(vault, tmp_path / "logs")

    async def _fake_cs_cli(*_args: Any, **_kwargs: Any) -> ExecResult:
        return ExecResult(0, json.dumps({"items": [{"status": "running"}]}), "")

    monkeypatch.setattr(cs, "_run_cli", _fake_cs_cli)
    with pytest.raises(RuntimeError, match="missing UHostId/id"):
        await cs.list_sessions("acc-cs-bad")

    # 3. RunPod: pod with id=None -> RuntimeError
    vault.save_account_secret_json(
        "acc-rp-noid", "runpod", ensure_runpod_ssh_keypair({"api_key": "rpa_1234567890abcd"})
    )
    rp_noid = RunPodProvider(
        vault,
        tmp_path / "logs",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, json={"data": {"myself": {"pods": [{"id": None, "desiredStatus": "RUNNING"}]}}}
            )
        ),
    )
    with pytest.raises(RuntimeError, match="missing valid string id"):
        await rp_noid.list_sessions("acc-rp-noid")

    # 4. Modal: missing 'sessions' key or empty endpoint_id -> RuntimeError
    vault.save_account_secret_json(
        "acc-mod-bad", "modal", {"token_id": "ak-test123456", "token_secret": "as-test123456"}
    )
    mp = ModalProvider(vault, tmp_path / "logs", installation_id="inst1")

    async def _fake_modal_missing(*_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], ExecResult]:
        return ({"ok": True}, ExecResult(0, "{}", ""))

    monkeypatch.setattr(mp, "_call_bridge", _fake_modal_missing)
    with pytest.raises(RuntimeError, match="missing 'sessions' array"):
        await mp.list_sessions("acc-mod-bad")

    async def _fake_modal_bad_entry(
        *_args: Any, **_kwargs: Any
    ) -> tuple[dict[str, Any], ExecResult]:
        return ({"ok": True, "sessions": [{"endpoint_id": ""}]}, ExecResult(0, "{}", ""))

    monkeypatch.setattr(mp, "_call_bridge", _fake_modal_bad_entry)
    with pytest.raises(RuntimeError, match="missing valid endpoint_id"):
        await mp.list_sessions("acc-mod-bad")

    # 5. Kaggle: 'incomplete' MUST NOT match 'complete'; empty page 2 & missing CSV ref fail closed
    assert _parse_kaggle_status("KernelStatus.INCOMPLETE") == "unknown"
    assert _parse_kaggle_status("status: complete") == "complete"
    vault.save_account_secret_json(
        "acc-kg-bad", "kaggle", {"username": "alice", "api_key": "kg_secret_123456"}
    )
    kg = KaggleProvider(vault, tmp_path / "logs", tmp_path / "staging", installation_id="inst1")
    page_counter = {"n": 0}

    async def _fake_kg_empty_p2(*_args: Any, **_kwargs: Any) -> ExecResult:
        page_counter["n"] += 1
        if page_counter["n"] == 1:
            rows = ["ref,title,author,lastRunTime,totalVotes"] + [
                f"alice/k-{i},Title,alice,2026-12-15,0" for i in range(100)
            ]
            return ExecResult(0, "\n".join(rows) + "\n", "")
        return ExecResult(0, "", "")

    monkeypatch.setattr(kg, "_run_cli", _fake_kg_empty_p2)
    with pytest.raises(RuntimeError, match="page 2 returned empty output"):
        await kg.list_sessions("acc-kg-bad")

    async def _fake_kg_no_ref(*_args: Any, **_kwargs: Any) -> ExecResult:
        return ExecResult(0, "title,author\nDemo,alice\n", "")

    monkeypatch.setattr(kg, "_run_cli", _fake_kg_no_ref)
    with pytest.raises(RuntimeError, match="missing 'ref'"):
        await kg.list_sessions("acc-kg-bad")


@pytest.mark.asyncio
async def test_r07_r08_staged_upload_ref_protection_and_atomic_concurrent_quota(
    tmp_path: Path,
) -> None:
    admin_key = "gb_r07r08_admin_secret_key_for_tests"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app.router.lifespan_context(app):
        storage = app.state.storage
        tok = app.state.services.active_setup_token
        assert tok is not None
        transport = ASGITransport(app=app)
        async with (
            AsyncClient(transport=transport, base_url=_LOCAL_URL) as adm_c,
            AsyncClient(transport=transport, base_url=_LOCAL_URL) as mem_c,
        ):
            admin_csrf, mem_csrf = await _setup_admin_and_member(adm_c, mem_c, tok)
            assert (
                await adm_c.post(
                    "/api/v1/accounts",
                    headers={"X-CSRF-Token": admin_csrf},
                    json={"id": "acc-r07", "label": "R07", "provider": "mock"},
                )
            ).status_code == 201

            # R-07: Upload staged file -> bind to queued template job -> advance past expires_at
            r_up = await mem_c.post(
                "/api/v1/uploads",
                headers={"X-CSRF-Token": mem_csrf},
                files={"file": ("input.jsonl", b'{"text":"keep me"}\n')},
            )
            assert r_up.status_code == 201
            bound_id = r_up.json()["id"]

            r_unb = await mem_c.post(
                "/api/v1/uploads",
                headers={"X-CSRF-Token": mem_csrf},
                files={"file": ("orphan.jsonl", b'{"text":"expire me"}\n')},
            )
            assert r_unb.status_code == 201
            unbound_id = r_unb.json()["id"]

            r_job = await mem_c.post(
                "/api/v1/templates/embedding-batch/run",
                headers={"X-CSRF-Token": mem_csrf},
                json={
                    "account_id": "acc-r07",
                    "idempotency_key": "r07-bound-job",
                    "accelerator": "CPU",
                    "params": {"model_name": "google/embeddinggemma-2"},
                    "input_artifact_ids": [bound_id],
                },
            )
            assert r_job.status_code == 202

            # Advance clock past 24h TTL: ONLY unbound upload is eligible; bound upload SURVIVES!
            future_ms = now_ms() + 48 * 3600 * 1000
            candidates = await storage.list_expired_unreferenced_staged_uploads(now=future_ms)
            cand_ids = [uid for uid, _ in candidates]
            assert unbound_id in cand_ids
            assert bound_id not in cand_ids

            # Even after pruning expired unreferenced rows, bound upload's file & row survive!
            await storage.delete_staged_uploads_by_ids([unbound_id])
            assert await storage.get_staged_upload(unbound_id) is None
            # Verify get_staged_upload also rejects an unpruned expired upload
            r_exp = await mem_c.post(
                "/api/v1/uploads",
                headers={"X-CSRF-Token": mem_csrf},
                files={"file": ("stale.jsonl", b'{"text":"stale"}\n')},
            )
            exp_id = r_exp.json()["id"]
            conn = storage._require_conn()
            await conn.execute("UPDATE staged_uploads SET expires_at = 1 WHERE id = ?", (exp_id,))
            await conn.commit()
            assert await storage.get_staged_upload(exp_id) is None

            # R-08: Pre-fill member uploads to 49/50, fire 2 concurrent uploads -> 1x201, 1x413
            alice_auth = await storage.get_user_auth_by_username("alice")
            assert alice_auth is not None
            me_user = alice_auth[0]
            cur_cnt, _ = await storage.get_staged_upload_usage(owner_user_id=me_user.id)
            for idx in range(50 - 1 - cur_cnt):
                await storage.create_staged_upload(
                    filename=f"pad-{idx}.txt",
                    rel_path=f"_staged/pad-{idx}.txt",
                    size_bytes=8,
                    sha256="a" * 64,
                    owner_user_id=me_user.id,
                )
            cnt_before, _ = await storage.get_staged_upload_usage(owner_user_id=me_user.id)
            assert cnt_before == 49

            res1, res2 = await asyncio.gather(
                mem_c.post(
                    "/api/v1/uploads",
                    headers={"X-CSRF-Token": mem_csrf},
                    files={"file": ("race-1.txt", b"payload-1")},
                ),
                mem_c.post(
                    "/api/v1/uploads",
                    headers={"X-CSRF-Token": mem_csrf},
                    files={"file": ("race-2.txt", b"payload-2")},
                ),
            )
            codes = sorted([res1.status_code, res2.status_code])
            assert codes == [201, 413], f"Expected atomic [201, 413], got {codes}"
            cnt_after, _ = await storage.get_staged_upload_usage(owner_user_id=me_user.id)
            assert cnt_after == 50


@pytest.mark.asyncio
async def test_r09_r10_r11_r12_draining_deadline_raw_stream_pump_kaggle_and_runpod_keypair(
    tmp_path: Path,
) -> None:
    from gpu_boats.models import EndpointEmbeddingsRequest
    from gpu_boats.providers._exec import StreamSanitizerPump
    from gpu_boats.providers.runpod import validate_runpod_credentials

    # R-09: Real stuck invoke inside EndpointManager MUST be cancelled after max_drain_seconds
    cfg = Settings(data_dir=tmp_path / "data", run_root=tmp_path / "run", provider_mode="colab")
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        await storage.create_account(account_id="acc-r09", provider="colab", label="R09")
        await storage.create_endpoint(
            endpoint_id="ep-r09",
            name="Stuck Drain",
            capability="embedding",
            engine="auto",
            account_id="acc-r09",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=300,
            max_daily_cu=5.0,
        )
        invoke_stuck = asyncio.Event()
        never_release = asyncio.Event()

        class _StuckInvokeProvider(MockProvider):
            def capabilities(self) -> ProviderCapabilities:
                return ProviderCapabilities(
                    name="colab",
                    supports_endpoints=True,
                    supports_persistent_background_process=True,
                    supports_session_list=True,
                    supports_named_sessions=True,
                )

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
                if "-boot-" in job_id or "-clean-" in job_id:
                    return ExecResult(0, "WORKER_READY\n", "")
                invoke_stuck.set()
                await never_release.wait()
                return ExecResult(0, "", "")

        stuck_prov = _StuckInvokeProvider(cfg.log_dir, create_delay=0.0, exec_delay=0.0)
        mgr = EndpointManager(
            cfg,
            storage,
            ProviderRegistry({"colab": stuck_prov}),
            max_drain_seconds=0.15,
        )
        w = await mgr.wake("ep-r09")
        assert w.warmed_at is not None

        # Launch a REAL remote invoke that blocks inside execute_script (no _inflight tampering!)
        inv_task = asyncio.create_task(
            mgr.invoke_embeddings("ep-r09", EndpointEmbeddingsRequest(input="stuck"))
        )
        await asyncio.wait_for(invoke_stuck.wait(), timeout=5.0)
        await mgr.reap_stale_endpoints(now=w.warmed_at + 360_000)

        ep_mid = await storage.get_endpoint("ep-r09")
        assert ep_mid is not None and ep_mid.state == "draining"

        # Wait past max_drain_seconds=0.15 -> stuck invoke cancelled & endpoint forced sleeping!
        with pytest.raises((asyncio.CancelledError, EndpointError)):
            await asyncio.wait_for(inv_task, timeout=3.0)
        for _ in range(30):
            ep_done = await storage.get_endpoint("ep-r09")
            if ep_done is not None and ep_done.state == "sleeping":
                break
            await asyncio.sleep(0.05)
        ep_final = await storage.get_endpoint("ep-r09")
        assert ep_final is not None and ep_final.state == "sleeping"
        await mgr.shutdown()
    finally:
        await storage.close()

    # R-10: Deterministic StreamSanitizerPump tests across adversarial exact chunk splits
    # (a) Regex Bearer token straddling buffer flush boundary
    pump_a = StreamSanitizerPump(LogSanitizer(), max_line_buffer=300, min_overlap_chars=64)
    secret_tok = "tok_split_across_raw_window_9876543210"
    payload_a = ("x " * 145 + "Bearer " + secret_tok + " tail\n").encode("utf-8")
    out_a: list[str] = []
    for i in range(0, len(payload_a), 53):
        out_a.extend(pump_a.feed(payload_a[i : i + 53]))
    out_a.extend(pump_a.finish())
    joined_a = "".join(out_a)
    assert secret_tok not in joined_a
    assert "tok_split_" not in joined_a and "9876543210" not in joined_a
    assert "[REDACTED]" in joined_a

    # (b) 1500-char custom extra secret (> old 512 overlap) split across multiple chunks
    long_secret = "S" * 750 + "MIDDLE_TOKEN_MARKER" + "Z" * 750
    pump_b = StreamSanitizerPump(LogSanitizer([long_secret]), max_line_buffer=4096)
    payload_b = ("log_prefix " * 250 + long_secret + " log_suffix\n").encode("utf-8")
    out_b: list[str] = []
    for i in range(0, len(payload_b), 199):
        out_b.extend(pump_b.feed(payload_b[i : i + 199]))
    out_b.extend(pump_b.finish())
    joined_b = "".join(out_b)
    assert "MIDDLE_TOKEN_MARKER" not in joined_b
    assert "[REDACTED]" in joined_b

    # (c) UTF-8 multi-byte Chinese characters + Bearer token straddling raw split
    pump_c = StreamSanitizerPump(LogSanitizer(), max_line_buffer=600, min_overlap_chars=64)
    cn_tok = "cn_secret_token_alpha_beta_gamma_777"
    payload_c = ("中文日志前缀 " * 32 + f"Bearer {cn_tok} 结束\n").encode("utf-8")
    out_c: list[str] = []
    for i in range(0, len(payload_c), 37):  # Odd byte chunk splits 3-byte UTF-8 chars!
        out_c.extend(pump_c.feed(payload_c[i : i + 37]))
    out_c.extend(pump_c.finish())
    joined_c = "".join(out_c)
    assert cn_tok not in joined_c and "alpha_beta" not in joined_c
    assert "[REDACTED]" in joined_c

    # (d) Unbroken line exceeding buffer with NO whitespace -> fail-closed [LONG_LINE_TRUNCATED]\n
    pump_d = StreamSanitizerPump(LogSanitizer(), max_line_buffer=1024, min_overlap_chars=128)
    unbroken_secret = "UNBROKEN_SECRET_TAIL_999"
    out_d = pump_d.feed(("A" * 1500).encode("utf-8"))
    out_d.extend(pump_d.feed((unbroken_secret + "B" * 500 + "\nafter\n").encode("utf-8")))
    out_d.extend(pump_d.finish())
    joined_d = "".join(out_d)
    assert "[LONG_LINE_TRUNCATED]\n" in joined_d
    assert unbroken_secret not in joined_d
    assert "after\n" in joined_d

    # (e) Interleaved stdout / stderr PEM blocks stay isolated across independent pumps
    pump_out = StreamSanitizerPump(LogSanitizer())
    pump_err = StreamSanitizerPump(LogSanitizer())
    o1 = "".join(pump_out.feed(b"-----BEGIN PRIVATE KEY-----\nSECRET_OUT_1\n"))
    e1 = "".join(pump_err.feed(b"normal stderr line\n"))
    o2 = "".join(pump_out.feed(b"-----END PRIVATE KEY-----\nok_out\n"))
    assert "SECRET_OUT_1" not in o1
    assert "normal stderr line" in e1
    assert "ok_out" in o2

    # R-11: Kaggle runner fallback uses WORKDIR directly (never WORKDIR / 'content') AND
    # scheduler _bounded_cleanup still cleans local staging even if list_sessions() fails!
    runner_src = _build_runner_script("print('ok')", "", {})
    assert "CONTENT_DIR = WORKDIR" in runner_src
    assert "WORKDIR / 'content'" not in runner_src

    vault = CredentialVault(tmp_path / "v11", tmp_path / "m11.key", tmp_path / "r11")
    vault.save_account_secret_json(
        "acc-kg11", "kaggle", {"username": "alice", "api_key": "kg_12345678"}
    )
    kg11 = KaggleProvider(vault, tmp_path / "logs11", tmp_path / "stg11", installation_id="i11")
    ref11 = await kg11.create_runtime("acc-kg11", "sess-kg-11", "CPU", job_id="j-kg-11")
    stage_dir = Path(kg11._session_meta[("acc-kg11", "sess-kg-11")]["stage_dir"])
    assert await asyncio.to_thread(stage_dir.exists)

    # Force stop_runtime to explode BEFORE Kaggle's internal cleanup so ONLY scheduler's
    # finally block can delete stage_dir (§6.2 ⑥).
    kg11._session_meta[("acc-kg11", "sess-kg-11")]["pushed"] = True

    async def _boom_stop(
        account_id: str, session_or_endpoint: str, *, job_id: str | None = None
    ) -> ExecResult:
        raise RuntimeError(f"kaggle_stop_exploded:{account_id}:{session_or_endpoint}:{job_id}")

    kg11.stop_runtime = _boom_stop  # type: ignore[method-assign]
    st11 = Storage(tmp_path / "st11.db")
    await st11.open()
    try:
        cfg11 = Settings(data_dir=tmp_path / "d11", run_root=tmp_path / "r11", provider_mode="live")
        await st11.create_account(account_id="acc-kg11", provider="kaggle", label="KG11")
        j11, _ = await st11.submit_job(
            account_id="acc-kg11",
            idempotency_key="kg11-job",
            payload={"accelerator": "CPU", "script_content": "print(1)"},
            provider_mode="live",
        )
        claimed11 = await st11.claim_next_job("w11", lease_ttl_ms=60_000, provider_mode="live")
        assert claimed11 is not None
        rt11 = await st11.write_ahead_runtime(
            account_id="acc-kg11",
            job_id=j11.id,
            attempt_token="sess-kg-11",
            worker_id="w11",
            lease_epoch=claimed11.lease_epoch,
            accelerator="CPU",
            provider_mode="live",
        )
        sched11 = Scheduler(cfg11, st11, ProviderRegistry({"kaggle": kg11}))
        res11 = await sched11._bounded_cleanup(
            account_id="acc-kg11",
            job_id=j11.id,
            rt_id=rt11.id,
            attempt_token="sess-kg-11",
            endpoint_id=ref11,
        )
        assert res11 == CleanupState.CLEANUP_UNKNOWN
        assert not await asyncio.to_thread(stage_dir.exists), (
            "R-11: local Kaggle staging must be cleaned in finally!"
        )
    finally:
        await st11.close()

    # R-12: Mismatched RunPod SSH keypair MUST be rejected before provisioning!
    kp1 = ensure_runpod_ssh_keypair({"api_key": "rpa_1234567890abcd"})
    kp2 = ensure_runpod_ssh_keypair({"api_key": "rpa_1234567890abcd"})
    mismatched = {
        "api_key": "rpa_1234567890abcd",
        "ssh_private_key_pem": kp1["ssh_private_key_pem"],
        "ssh_public_key": kp2["ssh_public_key"],
    }
    with pytest.raises(ValueError, match="does not match"):
        ensure_runpod_ssh_keypair(mismatched)
    with pytest.raises(ValueError, match="does not match"):
        validate_runpod_credentials(mismatched)


@pytest.mark.asyncio
async def test_p2_14_and_stage2_vault_env_modal_bytes_chunked_413_webhook_queue_and_sdk_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from gpu_boats.providers._modal_bridge import _handle_exec
    from gpu_boats.webhooks import WebhookDispatcher

    admin_key = "gb_p214_stage2_admin_secret_key_for_tests"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    captured_env: dict[str, str] = {}

    class _EnvCaptureMock(MockProvider):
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
            if env_vars:
                captured_env.update(env_vars)
            return await super().execute_script(
                account_id,
                session_name,
                local_script,
                job_id=job_id,
                env_vars=env_vars,
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
            )

    prov = _EnvCaptureMock(cfg.log_dir, create_delay=0.0, exec_delay=0.0)
    app = create_app(cfg, provider=prov, start_scheduler=False)
    async with app.router.lifespan_context(app):
        storage = app.state.storage
        vault = app.state.services.vault
        adm_h = {"Authorization": f"Bearer {admin_key}"}
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url=_LOCAL_URL) as client:
            assert (
                await client.post(
                    "/api/v1/accounts",
                    headers=adm_h,
                    json={"id": "acc-p214", "label": "P214", "provider": "mock"},
                )
            ).status_code == 201

            # P2-14: Raw job env_vars stored encrypted in Vault, NEVER plaintext in SQLite!
            secret_val = "tok_super_secret_p214_value_xyz"
            job_req = {
                "account_id": "acc-p214",
                "idempotency_key": "p214-env-job",
                "accelerator": "CPU",
                "script_content": "print('env')",
                "env_vars": {"MY_API_TOKEN": secret_val},
            }
            r1 = await client.post("/api/v1/jobs", headers=adm_h, json=job_req)
            assert r1.status_code == 202
            job_id = r1.json()["id"]
            assert secret_val not in r1.text
            assert r1.json()["payload"]["env_vars"]["MY_API_TOKEN"] == "[REDACTED]"

            # Idempotent retry returns exact same job ID
            r1_dup = await client.post("/api/v1/jobs", headers=adm_h, json=job_req)
            assert r1_dup.status_code == 202 and r1_dup.json()["id"] == job_id

            # Inspect raw SQLite jobs.payload_json -> ZERO plaintext secret!
            conn = storage._require_read_conn()
            cur = await conn.execute("SELECT payload_json FROM jobs WHERE id = ?", (job_id,))
            row = await cur.fetchone()
            await cur.close()
            assert row is not None
            raw_payload_json = str(row[0])
            assert secret_val not in raw_payload_json
            parsed_raw = json.loads(raw_payload_json)
            vault_ref = parsed_raw["env_vault_ref"]
            assert vault.load_account_secret_json(vault_ref, "job_env") == {
                "MY_API_TOKEN": secret_val
            }

            # Scheduler decrypts vault_ref for execution and deletes it in finally!
            assert await app.state.scheduler.process_one_job() is True
            assert captured_env.get("MY_API_TOKEN") == secret_val
            with pytest.raises(FileNotFoundError):
                vault.load_account_secret_json(vault_ref, "job_env")

            # P2-05: Custom validator 422 MUST NOT echo untrusted input values
            r_bad_scope = await client.post(
                "/api/v1/api-keys",
                headers=adm_h,
                json={"name": "bad", "scopes": ["UNTRUSTED_ECHO_PROBE_999"]},
            )
            assert r_bad_scope.status_code == 422
            assert "UNTRUSTED_ECHO_PROBE_999" not in r_bad_scope.text

            # §4.3: Streaming chunked body WITHOUT Content-Length exceeding 2 MiB -> 413!
            async def _chunk_gen() -> Any:
                yield b'{"x":"'
                for _ in range(40):
                    yield b"A" * 64_000
                yield b'"}'

            r_chunked = await client.post(
                "/api/v1/jobs",
                headers={**adm_h, "Content-Type": "application/json"},
                content=_chunk_gen(),
            )
            assert r_chunked.status_code == 413
            assert r_chunked.json()["error_code"] == "PAYLOAD_TOO_LARGE"

    # §4.1: Failed rollback quarantines & closes write connection so poisoned tx cannot leak
    st_q = Storage(tmp_path / "quarantine.db")
    await st_q.open()

    class _BadRollbackConn:
        in_transaction = True

        async def rollback(self) -> None:
            raise RuntimeError("disk I/O rollback failure")

        async def close(self) -> None:
            return None

    real_c = st_q._require_conn()
    st_q._conn = cast(Any, _BadRollbackConn())
    await st_q._rollback_uninterruptible(st_q._conn)
    assert st_q._conn is None, "§4.1: Failed rollback must quarantine & clear write connection!"
    await real_c.close()
    await st_q.close()

    # §4.5: Modal _handle_exec with concurrent Barrier-synchronized Chinese UTF-8 dual streams
    barrier = threading.Barrier(2, timeout=5.0)

    def _blocking_chinese_stream() -> Any:
        barrier.wait()  # Would DEADLOCK if stdout & stderr were not drained concurrently!
        for _ in range(100):
            yield "中" * 4_000  # 12 KB UTF-8 per chunk -> 1.2 MB per stream (> 512 KiB cap)

    class _FakeProc:
        stdout = _blocking_chinese_stream()
        stderr = _blocking_chinese_stream()

        def wait(self) -> int:
            return 0

    class _FakeFS:
        def make_directory(self, *_a: Any, **_kw: Any) -> None:
            return None

        def copy_from_local(self, *_a: Any, **_kw: Any) -> None:
            return None

        def remove(self, *_a: Any, **_kw: Any) -> None:
            return None

    class _FakeSB:
        filesystem = _FakeFS()

        def exec(self, *_a: Any, **_kw: Any) -> _FakeProc:
            return _FakeProc()

    class _FakeModal:
        class Sandbox:
            @staticmethod
            def from_id(_sid: str) -> _FakeSB:
                return _FakeSB()

    res_modal = _handle_exec(
        _FakeModal,
        {
            "sandbox_id": "sb-1",
            "session_dir": str(tmp_path / "s1"),
            "local_script": str(tmp_path / "x.py"),
        },
    )
    assert res_modal["ok"] is True and res_modal["truncated"] is True
    encoded_len = len(json.dumps(res_modal, ensure_ascii=False).encode("utf-8"))
    assert encoded_len < 1_500_000, f"JSON payload {encoded_len} must stay well under 4 MiB cap!"

    # §4.6: WebhookDispatcher bounded queue drops gracefully under flood without unbounded tasks
    st_wh = Storage(tmp_path / "wh_q.db")
    await st_wh.open()
    try:
        wh_vault = CredentialVault(tmp_path / "wh_v", tmp_path / "wh_m.key", tmp_path / "wh_r")
        wh_disp = WebhookDispatcher(cfg, st_wh, wh_vault)
        for idx in range(300):
            wh_disp._enqueue_event("job.succeeded", {"event_id": f"e-{idx}"})
        assert len(wh_disp._workers) == 4
        assert wh_disp._dropped_events > 0
        await wh_disp.shutdown()
        assert wh_disp._workers == []
    finally:
        await st_wh.close()

    # §6.3: Python SDK bounds per-attempt HTTP timeout by remaining total deadline
    client_path = REPO_ROOT / "examples" / "integrations" / "python" / "gpu_boats_client.py"
    spec = importlib.util.spec_from_file_location("gpu_boats_sdk_deadline", client_path)
    assert spec is not None and spec.loader is not None
    sdk_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sdk_mod)

    observed_timeouts: list[float] = []
    fake_clock = {"t": 1000.0}

    def _fake_monotonic() -> float:
        return fake_clock["t"]

    def _fake_sleep(sec: float) -> None:
        fake_clock["t"] += sec

    class _OkResp:
        def __enter__(self) -> _OkResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return b'{"data":[{"index":0,"embedding":[1.0]}]}'

    def _deadline_urlopen(req: Any, timeout: float = 120.0) -> _OkResp:
        observed_timeouts.append(timeout)
        if len(observed_timeouts) == 1:
            fake_clock["t"] += 8.0
            hdrs = Message()
            hdrs["Retry-After"] = "1"
            raise urlerror.HTTPError(
                req.full_url,
                503,
                "Service Unavailable",
                hdrs,
                io.BytesIO(b'{"error_code":"ENDPOINT_WARMING"}'),
            )
        return _OkResp()

    class _DeadlineOpener:
        def open(self, req: Any, timeout: float = 120.0) -> _OkResp:
            return _deadline_urlopen(req, timeout=timeout)

    monkeypatch.setattr(sdk_mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(sdk_mod.time, "sleep", _fake_sleep)
    with sdk_mod.GpuBoatsClient(
        "https://gpu.example.com",
        "gb_key",
        timeout=120.0,
        max_retry_seconds=10.0,
        opener=_DeadlineOpener(),
    ) as gb:
        out_vecs = gb.embeddings("ep-1", ["hi"])
    assert out_vecs == [[1.0]]
    assert len(observed_timeouts) == 2
    assert observed_timeouts[0] <= 10.0
    assert observed_timeouts[1] <= 1.01, (
        f"Per-attempt timeout must shrink to remaining: {observed_timeouts}"
    )


# ---------------------------------------------------------------------------
# Final Gate Fault-Injection Suite: G-01..G-14, N-01..N-14, §6.2 & §6.3
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_g01_g02_legacy_db_upgrade_mode_isolation_staged_backfill_and_env_migration(
    tmp_path: Path,
) -> None:
    import hashlib
    import sqlite3

    db_path = tmp_path / "legacy_07bd413.db"
    artifact_dir = tmp_path / "artifacts"
    staged_dir = artifact_dir / "_staged"
    await asyncio.to_thread(staged_dir.mkdir, parents=True, exist_ok=True)
    input_bytes = b'{"text":"legacy queued input"}\n'
    input_sha = hashlib.sha256(input_bytes).hexdigest()
    input_file = staged_dir / "legacy_in.jsonl"
    await asyncio.to_thread(input_file.write_bytes, input_bytes)

    old_ts = now_ms() - 48 * 3600 * 1000
    exp_ts = now_ms() - 3600 * 1000  # Already expired by TTL

    # Build a genuine pre-upgrade SQLite schema (07bd413: NO provider_mode on jobs/runtimes,
    # NO frozen_provider_mode on accounts, NO job_staged_refs rows, plaintext env_vars in jobs)
    def _seed_legacy_db() -> None:
        con = sqlite3.connect(str(db_path))
        con.executescript(
            """
            CREATE TABLE accounts (
                id TEXT PRIMARY KEY,
                provider TEXT NOT NULL DEFAULT 'colab',
                label TEXT NOT NULL,
                email TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                cu_balance REAL,
                max_monthly_cu REAL,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                idempotency_namespace TEXT NOT NULL DEFAULT '',
                payload_hash TEXT NOT NULL,
                template_name TEXT,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL,
                runtime_id TEXT,
                runtime_cleanup_state TEXT NOT NULL DEFAULT 'none',
                attempt INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 1,
                lease_owner TEXT,
                lease_epoch INTEGER NOT NULL DEFAULT 0,
                lease_expires_at INTEGER,
                timeout_seconds INTEGER NOT NULL DEFAULT 300,
                max_cu_budget REAL NOT NULL DEFAULT 2.0,
                estimated_cu REAL NOT NULL DEFAULT 0.0,
                error_code TEXT,
                error_message TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                started_at INTEGER,
                finished_at INTEGER,
                owner_user_id TEXT,
                UNIQUE(account_id, idempotency_namespace, idempotency_key)
            );
            CREATE TABLE runtimes (
                id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                job_id TEXT,
                attempt_token TEXT NOT NULL UNIQUE,
                provider_runtime_id TEXT,
                lease_epoch INTEGER NOT NULL DEFAULT 0,
                accelerator TEXT NOT NULL DEFAULT 'CPU',
                state TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                last_seen_at INTEGER NOT NULL,
                stopped_at INTEGER
            );
            CREATE TABLE staged_uploads (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                rel_path TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                owner_user_id TEXT,
                expires_at INTEGER
            );
            """
        )
        con.execute(
            "INSERT INTO accounts VALUES "
            "('acc-real', 'colab', 'Real', NULL, 'active', NULL, 10.0, ?)",
            (old_ts,),
        )
        con.execute(
            "INSERT INTO accounts VALUES "
            "('acc-frz', 'colab', 'FrozenLegacy', NULL, 'frozen', NULL, 10.0, ?)",
            (old_ts,),
        )
        con.execute(
            "INSERT INTO staged_uploads VALUES "
            "('stg-leg-1', 'input.jsonl', '_staged/legacy_in.jsonl', ?, ?, ?, 'u1', ?)",
            (len(input_bytes), input_sha, old_ts, exp_ts),
        )
        legacy_payload = json.dumps(
            {
                "accelerator": "T4",
                "script_content": "print('legacy')",
                "env_vars": {"LEGACY_SECRET": "legacy_plain_secret_999"},
                "input_artifacts": [
                    {
                        "filename": "input.jsonl",
                        "rel_path": "_staged/legacy_in.jsonl",
                        "remote_path": "/content/input.jsonl",
                        "sha256": input_sha,
                    }
                ],
            }
        )
        con.execute(
            """
            INSERT INTO jobs (
                id, account_id, idempotency_key, idempotency_namespace, payload_hash,
                template_name, payload_json, status, timeout_seconds, max_cu_budget,
                estimated_cu, created_at, updated_at
            ) VALUES (
                'job-leg-1', 'acc-real', 'leg-k1', '', 'hash1',
                'embedding-batch', ?, 'queued', 300, 2.0, 0.2, ?, ?
            )
            """,
            (legacy_payload, old_ts, old_ts),
        )
        con.commit()
        con.close()

    await asyncio.to_thread(_seed_legacy_db)

    # Upgrade using current Storage.open() + Vault migration in LIVE mode
    storage = Storage(db_path)
    await storage.open()
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    try:
        migrated_envs = await storage.migrate_legacy_plaintext_job_envs(vault)
        assert migrated_envs == 1

        # G-01: Legacy queued job MUST become 'legacy_unknown', NEVER claimed in Live mode!
        leg_job = await storage.get_job("job-leg-1")
        assert leg_job is not None and leg_job.provider_mode == "legacy_unknown"
        frz_acc = await storage.get_account("acc-frz")
        assert frz_acc is not None and frz_acc.frozen_provider_mode == "legacy_unknown"

        create_calls = {"n": 0}

        class _CountingLiveProvider(MockProvider):
            def capabilities(self) -> ProviderCapabilities:
                return ProviderCapabilities(
                    name="colab", supports_session_list=True, supports_named_sessions=True
                )

            async def create_runtime(self, *args: Any, **kwargs: Any) -> str:
                create_calls["n"] += 1
                return await super().create_runtime(*args, **kwargs)

        cfg_live = Settings(
            data_dir=tmp_path / "data_live",
            run_root=tmp_path / "run",
            provider_mode="colab",
        )
        live_sched = Scheduler(
            cfg_live,
            storage,
            ProviderRegistry({"colab": _CountingLiveProvider(cfg_live.log_dir)}),
            vault=vault,
        )
        assert await live_sched.process_one_job() is False
        assert create_calls["n"] == 0, "G-01: Legacy unknown-mode job must NEVER launch live GPU!"

        # P2-14 migration: Plaintext env_vars stripped from SQLite and encrypted in Vault
        rconn = storage._require_read_conn()
        cur_pj = await rconn.execute("SELECT payload_json FROM jobs WHERE id = 'job-leg-1'")
        pj_row = await cur_pj.fetchone()
        await cur_pj.close()
        assert pj_row is not None
        assert "legacy_plain_secret_999" not in str(pj_row[0])
        vref = json.loads(str(pj_row[0]))["env_vault_ref"]
        assert vault.load_account_secret_json(vref, "job_env") == {
            "LEGACY_SECRET": "legacy_plain_secret_999"
        }

        # G-02 & N-05: Backfilled job_staged_refs protects expired file from atomic claim AND
        # keeps it counted toward user/global staged upload quota!
        claimed_exp = await storage.claim_expired_unreferenced_staged_uploads()
        assert all(uid != "stg-leg-1" for uid, _ in claimed_exp)
        assert await asyncio.to_thread(input_file.exists)
        actual_sha = hashlib.sha256(await asyncio.to_thread(input_file.read_bytes)).hexdigest()
        assert actual_sha == input_sha
        u_cnt, u_bytes = await storage.get_staged_upload_usage(owner_user_id="u1")
        assert u_cnt == 1 and u_bytes == len(input_bytes)
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_g03_g04_g05_g06_g07_endpoint_settlement_reconcile_repeat_stop_and_manual_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gpu_boats.endpoints as ep_mod
    import gpu_boats.storage as st_mod
    from gpu_boats.models import EndpointEmbeddingsRequest

    admin_key = "gb_g03_g07_admin_secret_key_for_tests"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="colab",
        bootstrap_api_key=admin_key,
    )
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        # G-03: 180s T4 wake where bootstrap AND stop fail -> MUST bill ~0.0980 CU (NOT 0.1633!)
        base_t = now_ms()
        clock = {"t": base_t}

        class _FailBootAndStop(MockProvider):
            def capabilities(self) -> ProviderCapabilities:
                return ProviderCapabilities(
                    name="colab",
                    supports_endpoints=True,
                    supports_persistent_background_process=True,
                    supports_session_list=True,
                    supports_named_sessions=True,
                )

            async def create_runtime(self, *args: Any, **kwargs: Any) -> str:
                clock["t"] += 180_000  # 180s elapsed during create + bootstrap
                return await super().create_runtime(*args, **kwargs)

            async def execute_script(self, *args: Any, **kwargs: Any) -> ExecResult:
                return ExecResult(1, "", "bootstrap crashed")

            async def stop_runtime(self, *args: Any, **kwargs: Any) -> ExecResult:
                return ExecResult(1, "", "stop failed")

        await storage.create_account(
            account_id="acc-g03", provider="colab", label="G03", max_monthly_cu=5.0
        )
        await storage.create_endpoint(
            endpoint_id="ep-g03",
            name="G03",
            capability="embedding",
            engine="auto",
            account_id="acc-g03",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=1800,
            max_daily_cu=5.0,
        )
        p_g03 = _FailBootAndStop(cfg.log_dir, create_delay=0.0, exec_delay=0.0)
        mgr_g03 = EndpointManager(cfg, storage, ProviderRegistry({"colab": p_g03}))
        monkeypatch.setattr(ep_mod, "now_ms", lambda: clock["t"])
        monkeypatch.setattr(st_mod, "now_ms", lambda: clock["t"])
        try:
            with pytest.raises(EndpointError):
                await mgr_g03.wake("ep-g03")
        finally:
            monkeypatch.setattr(ep_mod, "now_ms", now_ms)
            monkeypatch.setattr(st_mod, "now_ms", now_ms)
        cu_g03 = await storage.sum_account_monthly_estimated_cu("acc-g03")
        assert cu_g03 == pytest.approx(0.0980, abs=0.005), f"G-03 double-billed: {cu_g03}"

        # G-04: Crash during warming (before atomic_finalize_endpoint_wake) -> startup reap
        # MUST settle the lingering endpoint_wake_reserve IN-PLACE (zero duplicate / orphan rows!)
        await storage.create_account(
            account_id="acc-g04", provider="colab", label="G04", max_monthly_cu=5.0
        )
        await storage.create_endpoint(
            endpoint_id="ep-g04",
            name="G04",
            capability="embedding",
            engine="auto",
            account_id="acc-g04",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=1800,
            max_daily_cu=5.0,
        )
        st_res, ep_res = await storage.atomic_try_start_endpoint_wake(
            "ep-g04",
            session_name="ep-g04-crash",
            max_per_account=2,
            max_total=4,
            min_startup_cu=0.0653,
            provider_mode="live",
        )
        assert st_res == "reserved" and ep_res is not None
        p_g04 = MockProvider(cfg.log_dir, create_delay=0.0, exec_delay=0.0)
        p_g04.capabilities = lambda: ProviderCapabilities(  # type: ignore[method-assign]
            name="colab",
            supports_endpoints=True,
            supports_persistent_background_process=True,
            supports_session_list=True,
            supports_named_sessions=True,
        )
        rt_g04 = await p_g04.create_runtime("acc-g04", "ep-g04-crash", "T4", job_id="g04")
        await storage.update_endpoint_state(
            "ep-g04", state="warming", provider_runtime_id=rt_g04, session_name="ep-g04-crash"
        )
        mgr_g04 = EndpointManager(cfg, storage, ProviderRegistry({"colab": p_g04}))
        reaped_g04 = await mgr_g04.reap_stale_endpoints(include_warming=True)
        assert reaped_g04 >= 1
        ep_g04_after = await storage.get_endpoint("ep-g04")
        assert ep_g04_after is not None and ep_g04_after.state == "sleeping"
        rconn = storage._require_read_conn()
        cur_res = await rconn.execute(
            "SELECT COUNT(*) FROM account_cu_ledger "
            "WHERE account_id = 'acc-g04' AND source_type = 'endpoint_wake_reserve'"
        )
        res_row = await cur_res.fetchone()
        await cur_res.close()
        assert res_row is not None and int(res_row[0]) == 0, "G-04: reserve row leaked!"

        # R-01 P1-C: Actual cold-start exceeding monthly cap MUST immediately sleep & raise 422!
        await storage.create_account(
            account_id="acc-p1c", provider="colab", label="P1C", max_monthly_cu=0.10
        )
        await storage.create_endpoint(
            endpoint_id="ep-p1c",
            name="P1C",
            capability="embedding",
            engine="auto",
            account_id="acc-p1c",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=1800,
            max_daily_cu=5.0,
        )
        c_p1c = {"t": now_ms()}

        class _SlowWakeOk(MockProvider):
            def capabilities(self) -> ProviderCapabilities:
                return ProviderCapabilities(
                    name="colab",
                    supports_endpoints=True,
                    supports_persistent_background_process=True,
                    supports_session_list=True,
                    supports_named_sessions=True,
                )

            async def create_runtime(self, *args: Any, **kwargs: Any) -> str:
                c_p1c["t"] += 300_000  # 300s (~0.1633 CU > 0.10 monthly cap!)
                return await super().create_runtime(*args, **kwargs)

            async def execute_script(self, *args: Any, **kwargs: Any) -> ExecResult:
                return ExecResult(0, "WORKER_READY\n", "")

        p_p1c = _SlowWakeOk(cfg.log_dir, create_delay=0.0, exec_delay=0.0)
        mgr_p1c = EndpointManager(cfg, storage, ProviderRegistry({"colab": p_p1c}))
        monkeypatch.setattr(ep_mod, "now_ms", lambda: c_p1c["t"])
        monkeypatch.setattr(st_mod, "now_ms", lambda: c_p1c["t"])
        try:
            with pytest.raises(EndpointError) as p1c_err:
                await mgr_p1c.wake("ep-p1c")
            assert p1c_err.value.error_code == "MONTHLY_BUDGET_EXCEEDED"
        finally:
            monkeypatch.setattr(ep_mod, "now_ms", now_ms)
            monkeypatch.setattr(st_mod, "now_ms", now_ms)
        ep_p1c_after = await storage.get_endpoint("ep-p1c")
        assert ep_p1c_after is not None and ep_p1c_after.state == "sleeping"

        # G-05: Unknown create -> 3 empty lists -> Job FAILED + Runtime UNKNOWN -> 4th list reveals
        # session -> reconcile_once() independently stops UNKNOWN runtime & settles job RELEASED!
        class _FourthVisibleProvider:
            def __init__(self) -> None:
                self.calls = 0
                self.last_sess = ""
                self.stopped: list[str] = []

            def capabilities(self) -> ProviderCapabilities:
                return ProviderCapabilities(
                    name="colab", supports_session_list=True, supports_named_sessions=True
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
                raise TimeoutError("timed out after remote create")

            async def list_sessions(self, account_id: str) -> list[RemoteSession]:
                self.calls += 1
                if self.calls <= 3 or "m-s-fourth-1" in self.stopped:
                    return []
                return [
                    RemoteSession(
                        local_name=self.last_sess,
                        endpoint_id="m-s-fourth-1",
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
                return ExecResult(0, "ok", "")

        p_g05 = _FourthVisibleProvider()
        await storage.create_account(account_id="acc-g05", provider="colab", label="G05")
        j_g05, _ = await storage.submit_job(
            account_id="acc-g05",
            idempotency_key="g05-job",
            payload={"accelerator": "T4", "script_content": "print(1)"},
            provider_mode="live",
            estimated_cu=0.1,
        )
        sched_g05 = Scheduler(cfg, storage, ProviderRegistry({"colab": p_g05}))
        assert await sched_g05.process_one_job() is True
        j_mid = await storage.get_job(j_g05.id)
        assert j_mid is not None and j_mid.status == JobStatus.FAILED
        assert j_mid.runtime_cleanup_state == CleanupState.CLEANUP_UNKNOWN
        acc_g05 = await storage.get_account("acc-g05")
        assert acc_g05 is not None and acc_g05.status == AccountStatus.FROZEN

        # 4th poll reveals 'm-s-fourth-1' -> reconcile_once MUST stop it despite FAILED job!
        await sched_g05.reconcile_once()
        assert "m-s-fourth-1" in p_g05.stopped
        j_done = await storage.get_job(j_g05.id)
        assert j_done is not None and j_done.runtime_cleanup_state == CleanupState.RELEASED

        # G-07: Manual sleep() on endpoint with permanently stuck invoke MUST arm bounded drain
        # owner so endpoint transitions to sleeping after max_drain_seconds (never stuck draining!)
        await storage.create_account(account_id="acc-g07", provider="colab", label="G07")
        await storage.create_endpoint(
            endpoint_id="ep-g07",
            name="G07",
            capability="embedding",
            engine="auto",
            account_id="acc-g07",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=1800,
            max_daily_cu=5.0,
        )
        g07_stuck = asyncio.Event()
        g07_never = asyncio.Event()

        class _G07StuckProv(MockProvider):
            def capabilities(self) -> ProviderCapabilities:
                return ProviderCapabilities(
                    name="colab",
                    supports_endpoints=True,
                    supports_persistent_background_process=True,
                    supports_session_list=True,
                    supports_named_sessions=True,
                )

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
                if "-boot-" in job_id or "-clean-" in job_id:
                    return ExecResult(0, "WORKER_READY\n", "")
                g07_stuck.set()
                await g07_never.wait()
                return ExecResult(0, "", "")

        g07_prov = _G07StuckProv(cfg.log_dir, create_delay=0.0, exec_delay=0.0)
        mgr_g07 = EndpointManager(
            cfg,
            storage,
            ProviderRegistry({"colab": g07_prov}),
            max_drain_seconds=0.15,
        )
        await mgr_g07.wake("ep-g07")
        inv_g07 = asyncio.create_task(
            mgr_g07.invoke_embeddings("ep-g07", EndpointEmbeddingsRequest(input="hang"))
        )
        await asyncio.wait_for(g07_stuck.wait(), timeout=5.0)
        # Trigger manual sleep; even if it raises ENDPOINT_BUSY or finishes, drain owner forces stop
        try:
            await mgr_g07.sleep("ep-g07")
        except EndpointError as busy_e:
            assert busy_e.error_code == "ENDPOINT_BUSY"
        with pytest.raises((asyncio.CancelledError, EndpointError)):
            await asyncio.wait_for(inv_g07, timeout=3.0)
        for _ in range(30):
            ep_g07_now = await storage.get_endpoint("ep-g07")
            if ep_g07_now is not None and ep_g07_now.state == "sleeping":
                break
            await asyncio.sleep(0.05)
        ep_g07_final = await storage.get_endpoint("ep-g07")
        assert ep_g07_final is not None and ep_g07_final.state == "sleeping"
        await mgr_g07.shutdown()

        # R-02 P1-A: 31-day-old queued job STILL reserves monthly budget and blocks overspend
        await storage.create_account(
            account_id="acc-oldq", provider="colab", label="OldQ", max_monthly_cu=1.0
        )
        old_j, _ = await storage.submit_job(
            account_id="acc-oldq",
            idempotency_key="old-q-1",
            payload={"accelerator": "T4", "script_content": "print(1)"},
            estimated_cu=0.8,
            provider_mode="live",
        )
        wconn = storage._require_conn()
        await wconn.execute(
            "UPDATE jobs SET created_at = ? WHERE id = ?",
            (now_ms() - 35 * 86_400 * 1000, old_j.id),
        )
        await wconn.commit()
        from gpu_boats.storage import MonthlyBudgetExceededError

        with pytest.raises(MonthlyBudgetExceededError):
            await storage.submit_job(
                account_id="acc-oldq",
                idempotency_key="new-q-2",
                payload={"accelerator": "T4", "script_content": "print(2)"},
                estimated_cu=0.8,
                provider_mode="live",
            )
    finally:
        await storage.close()

    # G-06: Repeating POST /runtimes/{id}/stop twice on creating runtime MUST return 'stopping'
    # both times, AND late provider_runtime_id MUST be persisted even if stop fails!
    cfg_g06 = Settings(
        data_dir=tmp_path / "data_g06",
        run_root=tmp_path / "run_g06",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    g06_entered = asyncio.Event()
    g06_release = asyncio.Event()

    class _G06Prov(MockProvider):
        async def create_runtime(self, *args: Any, **kwargs: Any) -> str:
            g06_entered.set()
            await g06_release.wait()
            return "mock-late-persist-999"

        async def stop_runtime(self, *args: Any, **kwargs: Any) -> ExecResult:
            return ExecResult(1, "", "stop failed")

    app_g06 = create_app(cfg_g06, provider=_G06Prov(cfg_g06.log_dir), start_scheduler=False)
    async with app_g06.router.lifespan_context(app_g06):
        adm_h = {"Authorization": f"Bearer {admin_key}"}
        transport = ASGITransport(app=app_g06)
        async with AsyncClient(transport=transport, base_url=_LOCAL_URL) as c:
            await c.post(
                "/api/v1/accounts",
                headers=adm_h,
                json={"id": "acc-g06", "label": "G06", "provider": "mock"},
            )
            await c.post(
                "/api/v1/jobs",
                headers=adm_h,
                json={
                    "account_id": "acc-g06",
                    "idempotency_key": "g06-j",
                    "accelerator": "CPU",
                    "script_content": "print(1)",
                },
            )
            t_run = asyncio.create_task(app_g06.state.scheduler.process_one_job())
            await asyncio.wait_for(g06_entered.wait(), timeout=5.0)
            rts = await app_g06.state.storage.list_runtimes()
            assert len(rts) == 1
            r_s1 = await c.post(f"/api/v1/runtimes/{rts[0].id}/stop", headers=adm_h)
            r_s2 = await c.post(f"/api/v1/runtimes/{rts[0].id}/stop", headers=adm_h)
            assert r_s1.status_code == 200 and r_s1.json()["state"] == "stopping"
            assert r_s2.status_code == 200 and r_s2.json()["state"] == "stopping"
            g06_release.set()
            await t_run
            rt_after = await app_g06.state.storage.get_runtime(rts[0].id)
            assert rt_after is not None
            assert rt_after.provider_runtime_id == "mock-late-persist-999"
            # Same-mode unfreeze MUST be blocked while UNKNOWN runtime exists (R-03)
            r_uf = await c.post("/api/v1/accounts/acc-g06/unfreeze", headers=adm_h)
            assert r_uf.status_code == 409
            assert r_uf.json()["error_code"] == "UNCONFIRMED_RUNTIMES_PENDING"


@pytest.mark.asyncio
async def test_g08_g09_g10_g11_vault_cancel_decrypt_upload_cancel_and_runpod_legacy_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gpu_boats.models import SubmitJobRequest

    admin_key = "gb_g08_g11_admin_secret_key_for_tests"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app.router.lifespan_context(app):
        storage = app.state.storage
        services = app.state.services
        vault = app.state.vault
        await storage.create_account(account_id="acc-g08", provider="mock", label="G08")

        # G-08: Cancel AFTER SQLite commit inside storage.submit_job -> Vault secret MUST survive!
        orig_get_job = storage.get_job
        inject_once = {"hit": True}

        async def _cancel_post_commit(jid: str) -> Any:
            if inject_once["hit"]:
                inject_once["hit"] = False
                raise asyncio.CancelledError
            return await orig_get_job(jid)

        monkeypatch.setattr(storage, "get_job", _cancel_post_commit)
        with pytest.raises(asyncio.CancelledError):
            await services.submit_job(
                SubmitJobRequest(
                    account_id="acc-g08",
                    idempotency_key="g08-post-commit",
                    accelerator="CPU",
                    script_content="print(1)",
                    env_vars={"KEEP_SECRET": "must_survive_post_commit_cancel"},
                )
            )
        monkeypatch.setattr(storage, "get_job", orig_get_job)
        jobs_list = await storage.list_jobs()
        assert len(jobs_list) == 1
        vref = jobs_list[0].payload["env_vault_ref"]
        assert vault.load_account_secret_json(vref, "job_env") == {
            "KEEP_SECRET": "must_survive_post_commit_cancel"
        }

        # G-09: Corrupt/delete Vault secret + pre-requested cancel -> deterministic CANCELLED,
        # CleanupState.NONE, actual_cu=0.0, account ACTIVE, AND heartbeat task exits cleanly!
        vault.delete_account_secret_json(vref, "job_env")
        claimed_g09 = await storage.claim_next_job(
            "w-g09", lease_ttl_ms=5_000, provider_mode="mock"
        )
        assert claimed_g09 is not None
        await storage.request_cancel(claimed_g09.id)
        hb_tasks_before = {t for t in asyncio.all_tasks() if not t.done()}
        app.state.scheduler.settings.worker_id = "w-g09"
        await app.state.scheduler._execute_claimed_job(claimed_g09)
        hb_tasks_after = {
            t for t in asyncio.all_tasks() if not t.done() and t.get_name() != "gb-webhook-worker"
        }
        assert hb_tasks_after <= hb_tasks_before, "G-09: heartbeat task leaked after decrypt error"
        assert any(t.get_name() == "gb-webhook-worker" for t in asyncio.all_tasks()), (
            "G-09: terminal job.cancelled webhook must be dispatched"
        )
        assert claimed_g09.id not in app.state.scheduler._cancel_events
        j_g09_after = await storage.get_job(claimed_g09.id)
        assert j_g09_after is not None
        assert j_g09_after.status == JobStatus.CANCELLED
        assert j_g09_after.runtime_cleanup_state == CleanupState.NONE
        assert j_g09_after.actual_cu == 0.0
        acc_g08_after = await storage.get_account("acc-g08")
        assert acc_g08_after is not None and acc_g08_after.status == AccountStatus.ACTIVE

        # G-10 / F-07: Real worker-thread barrier right BEFORE os.replace() -> outer task cancelled
        # twice mid-thread -> waits uninterruptibly for os.replace(), then deletes -> ZERO orphans!
        import threading

        entered_replace = threading.Event()
        release_replace = threading.Event()
        replace_ran = {"called": False}
        orig_replace = os.replace

        def _barrier_replace(src: Any, dst: Any) -> None:
            if "_staged" in str(dst):
                entered_replace.set()
                release_replace.wait(timeout=5.0)
                replace_ran["called"] = True
            orig_replace(src, dst)

        monkeypatch.setattr(os, "replace", _barrier_replace)
        try:
            up_task = asyncio.create_task(
                services.upload_staged_input("g10_real_thread.txt", b"real-thread-orphan-check")
            )
            await asyncio.wait_for(asyncio.to_thread(entered_replace.wait, 5.0), timeout=6.0)
            assert entered_replace.is_set(), "F-07: barrier inside real worker thread not hit"
            up_task.cancel()
            await asyncio.sleep(0.02)
            up_task.cancel()  # Repeated cancellation must NOT bypass uninterruptible cleanup
            release_replace.set()
            with pytest.raises(asyncio.CancelledError):
                await up_task
        finally:
            release_replace.set()
            monkeypatch.setattr(os, "replace", orig_replace)
        assert replace_ran["called"] is True, "F-07: real os.replace() must have executed"
        staged_dir = cfg.artifact_dir / "_staged"
        leftover = (
            list(await asyncio.to_thread(lambda: list(staged_dir.iterdir())))
            if await asyncio.to_thread(staged_dir.exists)
            else []
        )
        assert leftover == [], f"F-07: Cancelled thread upload left orphan file(s): {leftover}"
        u_cnt_after, u_bytes_after = await storage.get_staged_upload_usage()
        assert u_cnt_after == 0 and u_bytes_after == 0

    # G-11: Historical RunPod account with valid API key + mismatched SSH keys MUST still allow
    # list_sessions() and stop_runtime() via GraphQL, while create_runtime() still blocks!
    rp_vault = CredentialVault(tmp_path / "rpv", tmp_path / "rpm.key", tmp_path / "rpr")
    kp_a = ensure_runpod_ssh_keypair({"api_key": "rpa_legacy_stop_12345678"})
    kp_b = ensure_runpod_ssh_keypair({"api_key": "rpa_legacy_stop_12345678"})
    rp_vault.save_account_secret_json(
        "acc-rp-leg",
        "runpod",
        {
            "api_key": "rpa_legacy_stop_12345678",
            "ssh_private_key_pem": kp_a["ssh_private_key_pem"],
            "ssh_public_key": kp_b["ssh_public_key"],
        },
    )
    terminated_pods: list[str] = []

    def _rp_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        q = str(body.get("query") or "")
        if "podTerminate" in q:
            terminated_pods.append(body["variables"]["input"]["podId"])
            return httpx.Response(200, json={"data": {"podTerminate": None}})
        return httpx.Response(
            200,
            json={
                "data": {
                    "myself": {
                        "pods": [
                            {
                                "id": "pod-legacy-1",
                                "name": "boats-legacy",
                                "desiredStatus": "RUNNING",
                            }
                        ]
                    }
                }
            },
        )

    rp_leg = RunPodProvider(
        rp_vault, tmp_path / "rplogs", transport=httpx.MockTransport(_rp_handler)
    )
    sessions = await rp_leg.list_sessions("acc-rp-leg")
    assert len(sessions) == 1 and sessions[0].endpoint_id == "pod-legacy-1"
    stop_res = await rp_leg.stop_runtime("acc-rp-leg", "pod-legacy-1")
    assert stop_res.returncode == 0 and terminated_pods == ["pod-legacy-1"]
    with pytest.raises(ValueError, match="does not match"):
        await rp_leg.create_runtime("acc-rp-leg", "boats-new", "L4", job_id="j-new")


@pytest.mark.asyncio
async def test_g12_g13_g14_stream_fixedpoint_modal_bridge_strict_sdk_cli_and_lock_quarantine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import signal

    from gpu_boats.providers._exec import StreamSanitizerPump
    from gpu_boats.providers._modal_bridge import _handle_exec, _handle_list_sessions

    # G-12a / F-10: Space-containing custom secret genuinely triggers multi-split overflow!
    spaced_secret = "alpha secret phrase beta 998877"
    pump_sp = StreamSanitizerPump(
        LogSanitizer([spaced_secret]), max_line_buffer=260, min_overlap_chars=64
    )
    # 700+ byte single line strictly > max_line_buffer (260), placing secret across split point
    payload_sp = ("prefix " * 30 + spaced_secret + " middle " * 55 + "suffix\n").encode("utf-8")
    assert len(payload_sp) > 650
    out_sp: list[str] = []
    for i in range(0, len(payload_sp), 41):
        out_sp.extend(pump_sp.feed(payload_sp[i : i + 41]))
    out_sp.extend(pump_sp.finish())
    assert len(out_sp) >= 3, f"F-10: expected genuine multi-chunk buffer split, got {len(out_sp)}"
    joined_sp = "".join(out_sp)
    assert "alpha secret" not in joined_sp and "998877" not in joined_sp
    assert "[REDACTED]" in joined_sp

    # G-12b: Oversized PEM BEGIN header discarded -> subsequent PEM body lines STILL redacted!
    pump_pem = StreamSanitizerPump(LogSanitizer(), max_line_buffer=300)
    out_pem = pump_pem.feed((b"X" * 280) + b"-----BEGIN PRIVATE KEY-----" + (b"Y" * 100))
    out_pem.extend(
        pump_pem.feed(b"\nTOP_SECRET_PEM_BODY_LINE_12345\n-----END PRIVATE KEY-----\nok\n")
    )
    out_pem.extend(pump_pem.finish())
    joined_pem = "".join(out_pem)
    assert "[LONG_LINE_TRUNCATED]\n" in joined_pem
    assert "TOP_SECRET_PEM_BODY_LINE_12345" not in joined_pem
    assert "ok\n" in joined_pem

    # G-13a: Modal bridge _handle_list_sessions MUST raise on Sandbox missing object_id
    class _MissingIdSB:
        object_id = ""

    class _BadModalList:
        class Sandbox:
            @staticmethod
            def list(**_kw: Any) -> Any:
                return [_MissingIdSB()]

    with pytest.raises(RuntimeError, match="object_id"):
        _handle_list_sessions(_BadModalList, {"installation_id": "i1"})

    # G-13b & N-13: Modal _handle_exec reader failure returns ok=False AND restores SIGTERM!
    prev_sig = signal.getsignal(signal.SIGTERM)

    def _crashing_stream() -> Any:
        yield "partial"
        raise OSError("broken pipe from remote sandbox")

    class _CrashProc:
        stdout = _crashing_stream()
        stderr = iter(())

        def wait(self) -> int:
            return 0

    class _NoopFS:
        def make_directory(self, *_a: Any, **_kw: Any) -> None:
            return None

        def copy_from_local(self, *_a: Any, **_kw: Any) -> None:
            return None

        def remove(self, *_a: Any, **_kw: Any) -> None:
            return None

    class _CrashSB:
        filesystem = _NoopFS()

        def exec(self, *_a: Any, **_kw: Any) -> _CrashProc:
            return _CrashProc()

    class _CrashModal:
        class Sandbox:
            @staticmethod
            def from_id(_sid: str) -> _CrashSB:
                return _CrashSB()

    res_crash = _handle_exec(
        _CrashModal,
        {
            "sandbox_id": "sb-c",
            "session_dir": str(tmp_path / "sc"),
            "local_script": str(tmp_path / "a.py"),
        },
    )
    assert res_crash["ok"] is False and res_crash.get("stream_error") is True
    assert signal.getsignal(signal.SIGTERM) == prev_sig, "N-13: SIGTERM handler leaked!"

    # G-14: Python SDK enforces strict monotonic total deadline across slow streaming body read!
    client_path = REPO_ROOT / "examples" / "integrations" / "python" / "gpu_boats_client.py"
    spec = importlib.util.spec_from_file_location("gpu_boats_sdk_g14", client_path)
    assert spec is not None and spec.loader is not None
    sdk_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sdk_mod)

    clk = {"t": 100.0}

    class _SlowBodyResp:
        def __enter__(self) -> _SlowBodyResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self, _n: int = -1) -> bytes:
            clk["t"] += 2.0  # Slow trickling chunk exceeds total 1.0s budget
            return b'{"partial":'

    class _SlowOpener:
        def open(self, _req: Any, timeout: float = 10.0) -> _SlowBodyResp:
            return _SlowBodyResp()

    with monkeypatch.context() as mp:
        mp.setattr(sdk_mod.time, "monotonic", lambda: clk["t"])
        with (
            pytest.raises(TimeoutError, match="deadline"),
            sdk_mod.GpuBoatsClient(
                "https://gpu.example.com",
                "gb_k",
                max_retry_seconds=1.0,
                opener=_SlowOpener(),
            ) as gb,
        ):
            gb.embeddings("ep-1", ["hi"])

    # N-11: CLI _wait_child_with_signal_escalation handles SIGTERM & escalates to SIGKILL!
    driver_code = (
        "import os, signal, subprocess, sys, threading\n"
        "from gpu_boats.cli import _wait_child_with_signal_escalation\n"
        "child = subprocess.Popen(\n"
        "    [sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print(\"ARMED\", flush=True); time.sleep(30)'],\n"
        "    stdout=subprocess.PIPE,\n"
        "    start_new_session=True,\n"
        ")\n"
        "assert child.stdout is not None\n"
        "assert child.stdout.readline().decode().strip() == 'ARMED'\n"
        "threading.Timer(0.05, lambda: print(f'READY:{child.pid}', flush=True)).start()\n"
        "rc = _wait_child_with_signal_escalation(child, kill_timeout_seconds=0.3)\n"
        "print(f'RC:{rc}', flush=True)\n"
    )
    driver = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        driver_code,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert driver.stdout is not None
    ready_line = (await asyncio.wait_for(driver.stdout.readline(), timeout=10.0)).decode().strip()
    assert ready_line.startswith("READY:"), ready_line
    driver.send_signal(signal.SIGTERM)
    out_drv, err_drv = await asyncio.wait_for(driver.communicate(), timeout=10.0)
    assert driver.returncode == 0, err_drv.decode("utf-8", errors="replace")
    assert f"RC:{-signal.SIGKILL}" in out_drv.decode("utf-8", errors="replace")

    # N-12: Queued concurrent _write_tx waiter fails cleanly after predecessor rollback quarantine!
    st_n12 = Storage(tmp_path / "n12.db")
    await st_n12.open()
    real_conn_n12 = st_n12._require_conn()
    entered_tx1 = asyncio.Event()
    proceed_tx1 = asyncio.Event()

    class _QuarantineConn:
        in_transaction = True

        async def rollback(self) -> None:
            raise RuntimeError("injected rollback failure")

        async def close(self) -> None:
            return None

    st_n12._conn = cast(Any, _QuarantineConn())

    async def _tx1() -> None:
        async with st_n12._write_tx():
            entered_tx1.set()
            await proceed_tx1.wait()
            raise RuntimeError("trigger rollback")

    async def _tx2() -> None:
        async with st_n12._write_tx():
            return None

    t1 = asyncio.create_task(_tx1())
    await asyncio.wait_for(entered_tx1.wait(), timeout=5.0)
    t2 = asyncio.create_task(_tx2())
    await asyncio.sleep(0.03)
    proceed_tx1.set()
    with pytest.raises(RuntimeError, match="trigger rollback"):
        await t1
    with pytest.raises(RuntimeError, match="quarantined"):
        await t2
    await real_conn_n12.close()
    await st_n12.close()

    # P2-05: Template parameter JSON Schema error MUST NOT echo raw invalid input values!
    reg = TemplateRegistry(REPO_ROOT / "templates")
    reg.reload()
    emb_tpl = reg.get("embedding-batch")
    assert emb_tpl is not None
    with pytest.raises(ValueError) as tpl_exc:
        emb_tpl.validate_params({"model_name": 999999, "batch_size": "SECRET_TEMPLATE_PROBE_777"})
    assert "SECRET_TEMPLATE_PROBE_777" not in str(tpl_exc.value)


# ---------------------------------------------------------------------------
# Final Verification Batch: F-01..F-14 Strict Fault Injection & Consistency
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f01_f02_f03_f06_two_hop_upgrade_single_release_owner_atomic_settle_and_fair_queue(
    tmp_path: Path,
) -> None:
    import sqlite3

    # F-01: Simulate genuine 07bd413 -> 72eed65 -> current two-hop upgrade where 72eed65
    # defaulted legacy Mock rows to provider_mode='live' WITHOUT v2 provenance marker!
    db_2hop = tmp_path / "two_hop_72eed65.db"

    def _seed_72eed65_db() -> None:
        con = sqlite3.connect(str(db_2hop))
        ts_old = now_ms() - 3600_000
        con.executescript(
            """
            CREATE TABLE accounts (
                id TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                label TEXT NOT NULL,
                email TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                frozen_provider_mode TEXT,
                cu_balance REAL,
                max_monthly_cu REAL,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                idempotency_namespace TEXT NOT NULL DEFAULT '',
                payload_hash TEXT NOT NULL,
                template_name TEXT,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL,
                runtime_id TEXT,
                runtime_cleanup_state TEXT NOT NULL DEFAULT 'none',
                attempt INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 2,
                lease_owner TEXT,
                lease_epoch INTEGER NOT NULL DEFAULT 0,
                lease_expires_at INTEGER,
                timeout_seconds INTEGER NOT NULL DEFAULT 300,
                max_cu_budget REAL NOT NULL DEFAULT 2.0,
                estimated_cu REAL NOT NULL DEFAULT 0.2,
                actual_cu REAL,
                provider_mode TEXT NOT NULL DEFAULT 'live',
                error_code TEXT,
                error_message TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                started_at INTEGER,
                finished_at INTEGER,
                owner_user_id TEXT,
                UNIQUE(account_id, idempotency_namespace, idempotency_key)
            );
            CREATE TABLE runtimes (
                id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                job_id TEXT,
                attempt_token TEXT NOT NULL UNIQUE,
                provider_runtime_id TEXT,
                lease_epoch INTEGER NOT NULL DEFAULT 0,
                accelerator TEXT NOT NULL DEFAULT 'T4',
                state TEXT NOT NULL,
                provider_mode TEXT NOT NULL DEFAULT 'live',
                created_at INTEGER NOT NULL,
                last_seen_at INTEGER NOT NULL,
                stopped_at INTEGER
            );
            """
        )
        con.execute(
            "INSERT INTO accounts VALUES "
            "('acc-2hop', 'colab', 'TwoHop', NULL, 'active', NULL, NULL, 10.0, ?)",
            (ts_old,),
        )
        con.execute(
            "INSERT INTO accounts VALUES "
            "('acc-2hop-frz', 'colab', 'TwoHopFrz', NULL, 'frozen', 'live', NULL, 10.0, ?)",
            (ts_old,),
        )
        con.execute(
            """
            INSERT INTO jobs (
                id, account_id, idempotency_key, idempotency_namespace, payload_hash,
                template_name, payload_json, status, timeout_seconds, max_cu_budget,
                estimated_cu, provider_mode, created_at, updated_at
            ) VALUES (
                'job-2hop-1', 'acc-2hop', 'k-2hop', '', 'h-2hop',
                NULL, '{"accelerator":"T4","script_content":"print(1)"}',
                'queued', 300, 2.0, 0.2, 'live', ?, ?
            )
            """,
            (ts_old, ts_old),
        )
        con.commit()
        con.close()

    await asyncio.to_thread(_seed_72eed65_db)
    st_2hop = Storage(db_2hop)
    await st_2hop.open()
    try:
        j_2hop = await st_2hop.get_job("job-2hop-1")
        assert j_2hop is not None and j_2hop.provider_mode == "legacy_unknown"
        acc_frz = await st_2hop.get_account("acc-2hop-frz")
        assert acc_frz is not None and acc_frz.frozen_provider_mode == "legacy_unknown"

        create_count = {"n": 0}

        class _LiveGuardProv(MockProvider):
            def capabilities(self) -> ProviderCapabilities:
                return ProviderCapabilities(
                    name="colab", supports_session_list=True, supports_named_sessions=True
                )

            async def create_runtime(self, *args: Any, **kwargs: Any) -> str:
                create_count["n"] += 1
                return await super().create_runtime(*args, **kwargs)

        cfg_2hop = Settings(
            data_dir=tmp_path / "d2hop", run_root=tmp_path / "r2hop", provider_mode="colab"
        )
        sched_2hop = Scheduler(
            cfg_2hop, st_2hop, ProviderRegistry({"colab": _LiveGuardProv(cfg_2hop.log_dir)})
        )
        assert await sched_2hop.process_one_job() is False
        assert create_count["n"] == 0, "F-01: 72eed65-upgraded job must NEVER launch live GPU!"

        # Admin explicit confirmation authorizes it with audit trail
        confirmed = await st_2hop.confirm_legacy_job_mode(
            "job-2hop-1", target_mode="live", note="Verified by operator"
        )
        assert confirmed is not None and confirmed.provider_mode == "live"
    finally:
        await st_2hop.close()

    # F-02 & F-03: Concurrent manual stop_runtime + _reconcile_unconfirmed_runtimes on SAME
    # UNKNOWN runtime -> SINGLE provider stop_runtime call, atomic Runtime + Job + actual_cu +
    # settled_at (>30d delayed attribution), AND STOPPED can NEVER regress to UNKNOWN!
    stop_entered = asyncio.Event()
    stop_release = asyncio.Event()
    stop_calls = {"n": 0}

    class _BarrierStopProv(MockProvider):
        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                name="colab", supports_session_list=True, supports_named_sessions=True
            )

        async def stop_runtime(self, *args: Any, **kwargs: Any) -> ExecResult:
            stop_calls["n"] += 1
            stop_entered.set()
            await asyncio.wait_for(stop_release.wait(), timeout=5.0)
            return await super().stop_runtime(*args, **kwargs)

    admin_key = "gb_f02_f06_admin_secret_key_for_tests"
    cfg = Settings(
        data_dir=tmp_path / "data_f02",
        run_root=tmp_path / "run_f02",
        provider_mode="colab",
        bootstrap_api_key=admin_key,
    )
    prov_f02 = _BarrierStopProv(cfg.log_dir, create_delay=0.0, exec_delay=0.0)
    app = create_app(cfg, provider=prov_f02, start_scheduler=False)
    async with app.router.lifespan_context(app):
        storage = app.state.storage
        services = app.state.services
        scheduler = app.state.scheduler
        await storage.create_account(
            account_id="acc-f02", provider="colab", label="F02", max_monthly_cu=10.0
        )
        old_45d = now_ms() - 45 * 86_400 * 1000
        job_f02, _ = await storage.submit_job(
            account_id="acc-f02",
            idempotency_key="k-f02",
            payload={"accelerator": "T4", "script_content": "print(1)"},
            template_name=None,
            timeout_seconds=300,
            max_cu_budget=2.0,
            estimated_cu=0.5,
            provider_mode="live",
        )
        claimed = await storage.claim_next_job("w-f02", lease_ttl_ms=5_000, provider_mode="live")
        assert claimed is not None
        rt_f02 = await storage.write_ahead_runtime(
            account_id="acc-f02",
            job_id=job_f02.id,
            attempt_token="boats-f02-tok",
            worker_id="w-f02",
            lease_epoch=claimed.lease_epoch,
            accelerator="T4",
            provider_mode="live",
        )
        ep_remote = await prov_f02.create_runtime("acc-f02", "boats-f02-tok", "T4", job_id="f02")
        await storage.bind_provider_runtime_id(
            rt_f02.id, ep_remote, worker_id="w-f02", lease_epoch=claimed.lease_epoch
        )
        # Simulate terminal failed job from 45 days ago with cleanup_unknown + UNKNOWN runtime
        conn = storage._require_conn()
        await conn.execute(
            """
            UPDATE jobs
            SET status = 'failed', runtime_cleanup_state = 'cleanup_unknown',
                created_at = ?, started_at = ?, finished_at = ?, lease_expires_at = ?
            WHERE id = ?
            """,
            (old_45d, old_45d, old_45d, old_45d, job_f02.id),
        )
        await conn.execute(
            "UPDATE runtimes SET state = 'unknown' WHERE id = ?",
            (rt_f02.id,),
        )
        await conn.commit()

        # Race manual stop_runtime against _reconcile_unconfirmed_runtimes concurrently
        t_manual = asyncio.create_task(services.stop_runtime(rt_f02.id))
        await asyncio.wait_for(stop_entered.wait(), timeout=5.0)
        t_rec = asyncio.create_task(scheduler._reconcile_unconfirmed_runtimes())
        await asyncio.sleep(0.05)
        stop_release.set()
        rt_res, rec_res = await asyncio.gather(t_manual, t_rec)
        assert stop_calls["n"] == 1, f"F-02: expected SINGLE stop_runtime, got {stop_calls['n']}"
        assert rt_res.state == RuntimeState.STOPPED
        assert rec_res == []

        # F-02 monotonic guard: late UNKNOWN write MUST NEVER overwrite STOPPED!
        await storage.update_runtime_state(rt_f02.id, RuntimeState.UNKNOWN)
        rt_check = await storage.get_runtime(rt_f02.id)
        assert rt_check is not None and rt_check.state == RuntimeState.STOPPED

        # F-03 & P2-07: Job cleanup_state, actual_cu AND settled_at updated atomically!
        j_after = await storage.get_job(job_f02.id)
        assert j_after is not None
        assert j_after.runtime_cleanup_state == CleanupState.RELEASED
        assert j_after.actual_cu is not None and j_after.actual_cu > 0.0
        monthly_after = await storage.sum_account_monthly_estimated_cu("acc-f02")
        assert monthly_after >= j_after.actual_cu - 1e-4

        # F-01 cross-mode cancel guard: Mock mode cannot cancel Live job!
        await storage.create_account(account_id="acc-xmode", provider="colab", label="XMode")
        cfg_mock_chk = Settings(
            data_dir=tmp_path / "data_f02",
            run_root=tmp_path / "run_f02",
            provider_mode="mock",
            bootstrap_api_key=admin_key,
        )
        mock_svcs = ControlPlaneServices(
            cfg_mock_chk,
            storage,
            ProviderRegistry({"mock": MockProvider(cfg_mock_chk.log_dir)}),
            scheduler,
            TemplateRegistry(cfg_mock_chk.templates_dir),
            vault=app.state.vault,
        )
        j_live_q, _ = await storage.submit_job(
            account_id="acc-xmode",
            idempotency_key="k-live-xmode",
            payload={"accelerator": "CPU", "script_content": "print(1)"},
            template_name=None,
            timeout_seconds=60,
            max_cu_budget=1.0,
            estimated_cu=0.01,
            provider_mode="live",
        )
        with pytest.raises(ServiceError) as cm_exc:
            await mock_svcs.cancel_job(j_live_q.id)
        assert cm_exc.value.status_code == 409
        assert cm_exc.value.error_code == "CROSS_MODE_CANCEL_BLOCKED"

        # F-06: Fair cross-account scheduling past 25 over-budget queued jobs!
        await storage.create_account(
            account_id="acc-hog", provider="colab", label="OverCapA", max_monthly_cu=0.5
        )
        await storage.create_account(
            account_id="acc-fair", provider="colab", label="HealthyB", max_monthly_cu=10.0
        )
        # Queue 26 jobs: 25 for Account A (then inject historical actual_cu exceeding 0.5 cap)
        # followed by job #26 for healthy Account B!
        for idx in range(25):
            await storage.submit_job(
                account_id="acc-hog",
                idempotency_key=f"hog-{idx}",
                payload={"accelerator": "CPU", "script_content": "print(1)"},
                template_name=None,
                timeout_seconds=60,
                max_cu_budget=0.02,
                estimated_cu=0.01,
                provider_mode="live",
            )
        # Push Account A over its 0.5 monthly cap via settled actual CU
        await conn.execute(
            """
            INSERT INTO account_cu_ledger (id, account_id, source_type, source_id, delta_cu,
                                           recorded_at)
            VALUES ('led-hog-over', 'acc-hog', 'endpoint_wake', 'ep-hog:1', 1.0, ?)
            """,
            (now_ms(),),
        )
        await conn.commit()
        job_b, _ = await storage.submit_job(
            account_id="acc-fair",
            idempotency_key="fair-26",
            payload={"accelerator": "CPU", "script_content": "print('fair')"},
            template_name=None,
            timeout_seconds=60,
            max_cu_budget=1.0,
            estimated_cu=0.01,
            provider_mode="live",
        )
        # Cancel earlier j_live_q so only hog(25) + fair(1) are queued
        await storage.request_cancel(j_live_q.id)
        claimed_fair = await storage.claim_next_job(
            "w-fair", lease_ttl_ms=30_000, provider_mode="live"
        )
        assert claimed_fair is not None and claimed_fair.id == job_b.id, (
            "F-06: 25 over-budget jobs on Account A starved healthy Account B!"
        )


@pytest.mark.asyncio
async def test_f04_f05_f08_precreate_rollback_cas_unfreeze_and_concurrent_vault_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gpu_boats.models import RunTemplateRequest, SubmitJobRequest
    from gpu_boats.providers.base import CreateRolledBackError, PreCreateValidationError

    admin_key = "gb_f04_f08_admin_secret_key_for_tests"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="colab",
        bootstrap_api_key=admin_key,
    )

    class _ControlledProv(MockProvider):
        def __init__(self, log_dir: Path) -> None:
            super().__init__(log_dir, create_delay=0.0, exec_delay=0.0)
            self.mode = "precreate"
            self.on_list_sessions: Any = None

        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                name="colab", supports_session_list=True, supports_named_sessions=True
            )

        async def create_runtime(self, *args: Any, **kwargs: Any) -> str:
            if self.mode == "precreate":
                raise PreCreateValidationError("SSH keypair does not match before create")
            if self.mode == "rolled_back":
                raise CreateRolledBackError("SSH probe timed out; instance rollback confirmed")
            if self.mode == "unknown":
                raise RuntimeError("Network reset mid-create")
            return await super().create_runtime(*args, **kwargs)

        async def list_sessions(self, account_id: str) -> list[RemoteSession]:
            if self.on_list_sessions is not None:
                await self.on_list_sessions()
            return await super().list_sessions(account_id)

    prov = _ControlledProv(cfg.log_dir)
    app = create_app(cfg, provider=prov, start_scheduler=False)
    async with app.router.lifespan_context(app):
        storage = app.state.storage
        services = app.state.services
        scheduler = app.state.scheduler
        vault = app.state.vault

        await storage.create_account(account_id="acc-f04", provider="colab", label="F04")

        # F-04a: PreCreateValidationError -> runtime STOPPED, actual_cu=0.0, account STAYS ACTIVE!
        prov.mode = "precreate"
        j1, _ = await services.submit_job(
            SubmitJobRequest(
                account_id="acc-f04",
                idempotency_key="f04-precreate",
                accelerator="T4",
                script_content="print(1)",
            )
        )
        assert await scheduler.process_one_job() is True
        j1_after = await storage.get_job(j1.id)
        assert j1_after is not None and j1_after.status == JobStatus.FAILED
        assert j1_after.error_code == "PRE_CREATE_VALIDATION_ERROR"
        assert j1_after.actual_cu == 0.0
        assert j1_after.runtime_cleanup_state == CleanupState.RELEASED
        acc1 = await storage.get_account("acc-f04")
        assert acc1 is not None and acc1.status == AccountStatus.ACTIVE

        # F-04b: Confirmed CreateRolledBackError -> runtime STOPPED, account STAYS ACTIVE!
        prov.mode = "rolled_back"
        j2, _ = await services.submit_job(
            SubmitJobRequest(
                account_id="acc-f04",
                idempotency_key="f04-rb",
                accelerator="T4",
                script_content="print(1)",
            )
        )
        assert await scheduler.process_one_job() is True
        j2_after = await storage.get_job(j2.id)
        assert j2_after is not None and j2_after.error_code == "CREATE_ROLLED_BACK"
        assert j2_after.runtime_cleanup_state == CleanupState.RELEASED
        acc2 = await storage.get_account("acc-f04")
        assert acc2 is not None and acc2.status == AccountStatus.ACTIVE

        # F-04c: Genuine unknown create error freezes account -> admin acknowledge-stopped unlocks
        prov.mode = "unknown"
        j3, _ = await services.submit_job(
            SubmitJobRequest(
                account_id="acc-f04",
                idempotency_key="f04-unk",
                accelerator="T4",
                script_content="print(1)",
            )
        )
        assert await scheduler.process_one_job() is True
        j3_after = await storage.get_job(j3.id)
        assert j3_after is not None and j3_after.runtime_id is not None
        acc3 = await storage.get_account("acc-f04")
        assert acc3 is not None and acc3.status == AccountStatus.FROZEN
        with pytest.raises(ServiceError) as uf_blk:
            await services.unfreeze_account("acc-f04")
        assert uf_blk.value.status_code == 409

        # Admin acknowledges unknown runtime -> now unfreeze is allowed, EXCEPT F-05 injects a
        # concurrent new freeze + UNKNOWN runtime DURING list_sessions() -> CAS MUST reject 409!
        ack_rt = await services.confirm_unknown_runtime_stopped(
            j3_after.runtime_id, note="Verified absent in console"
        )
        assert ack_rt.state == RuntimeState.STOPPED

        injected_f05 = {"done": False}

        async def _inject_concurrent_freeze() -> None:
            if not injected_f05["done"]:
                injected_f05["done"] = True
                await storage.update_account_status(
                    "acc-f04", status=AccountStatus.FROZEN, frozen_provider_mode="live"
                )

        prov.on_list_sessions = _inject_concurrent_freeze
        with pytest.raises(ServiceError) as f05_exc:
            await services.unfreeze_account("acc-f04")
        assert f05_exc.value.status_code == 409
        acc_f05 = await storage.get_account("acc-f04")
        assert acc_f05 is not None and acc_f05.status == AccountStatus.FROZEN
        prov.on_list_sessions = None
        acc_ok = await services.unfreeze_account("acc-f04")
        assert acc_ok.status == AccountStatus.ACTIVE

        # F-08: Two concurrent idempotent submissions with identical key & env_vars; Request A
        # cancels BEFORE SQLite commit while Request B commits -> B's Vault secret MUST survive!
        req_f08 = SubmitJobRequest(
            account_id="acc-f04",
            idempotency_key="f08-concurrent-idem",
            accelerator="CPU",
            script_content="print(1)",
            env_vars={"CONCURRENT_KEY": "must_never_be_deleted_by_peer_cancel"},
        )
        entered_a = asyncio.Event()
        orig_submit = storage.submit_job
        first_call = {"a": True}

        async def _gated_submit(*args: Any, **kwargs: Any) -> Any:
            if first_call["a"]:
                first_call["a"] = False
                entered_a.set()
                await asyncio.sleep(10.0)  # Will be cancelled before touching SQLite
            return await orig_submit(*args, **kwargs)

        monkeypatch.setattr(storage, "submit_job", _gated_submit)
        task_a = asyncio.create_task(services.submit_job(req_f08))
        await asyncio.wait_for(entered_a.wait(), timeout=5.0)
        task_b = asyncio.create_task(services.submit_job(req_f08))
        task_a.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_a
        job_b, created_b = await task_b
        monkeypatch.setattr(storage, "submit_job", orig_submit)
        assert created_b is True
        raw_b = await storage.get_job(job_b.id)
        assert raw_b is not None
        vref_b = raw_b.payload["env_vault_ref"]
        assert vault.load_account_secret_json(vref_b, "job_env") == {
            "CONCURRENT_KEY": "must_never_be_deleted_by_peer_cancel"
        }

        # P1-07 D: Template run_template ALSO encrypts env_vars into Vault (zero plaintext SQLite)
        tpl_job, tpl_created = await services.run_template(
            "gpu-smoke-test",
            RunTemplateRequest(
                account_id="acc-f04",
                idempotency_key="f08-tpl-vault",
                accelerator="CPU",
                params={},
            ),
        )
        assert tpl_created is True
        rconn = storage._require_read_conn()
        cur_tpl = await rconn.execute("SELECT payload_json FROM jobs WHERE id = ?", (tpl_job.id,))
        tpl_row = await cur_tpl.fetchone()
        await cur_tpl.close()
        assert tpl_row is not None
        tpl_pj = json.loads(str(tpl_row[0]))
        assert "env_vars" not in tpl_pj or not tpl_pj["env_vars"]
        assert "env_vault_ref" in tpl_pj


@pytest.mark.asyncio
async def test_f09_f10_f11_f12_f13_f14_pem_boundary_providers_midnight_reap_webhook_and_real_tcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib
    import shutil
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import gpu_boats.endpoints as ep_mod
    import gpu_boats.storage as st_mod
    import gpu_boats.webhooks as wh_mod
    from gpu_boats.models import CreateAccountRequest
    from gpu_boats.providers._exec import StreamSanitizerPump
    from gpu_boats.providers._modal_bridge import _handle_list_sessions
    from gpu_boats.providers.kaggle import _parse_kaggle_status
    from gpu_boats.webhooks import WebhookDispatcher

    # F-09: PEM BEGIN header straddling the oversized-line discard chunk boundary ->
    # subsequent PEM body lines MUST STILL be redacted!
    pump_f09 = StreamSanitizerPump(LogSanitizer(), max_line_buffer=260, min_overlap_chars=32)
    out_f09 = pump_f09.feed((b"A" * 280) + b"-----BEGIN PRI")
    out_f09.extend(
        pump_f09.feed(
            b"VATE KEY-----" + (b"B" * 40) + b"\nREAL_SECRET_KEY_BODY_XYZ\n"
            b"-----END PRIVATE KEY-----\nclean_after\n"
        )
    )
    out_f09.extend(pump_f09.finish())
    joined_f09 = "".join(out_f09)
    assert "[LONG_LINE_TRUNCATED]\n" in joined_f09
    assert "REAL_SECRET_KEY_BODY_XYZ" not in joined_f09
    assert "[REDACTED_PEM_LINE]\n" in joined_f09
    assert "clean_after\n" in joined_f09

    # F-10 extra (P1-07 B): 6-char custom secret + compound secret containing embedded regex
    san_f10 = LogSanitizer(["sec6ch", "wrap-sk-1234567890abcdefghij1234-tail"])
    red_6 = san_f10.sanitize_line("token=sec6ch ok\n")
    assert "sec6ch" not in red_6 and "[REDACTED]" in red_6
    red_cmp = san_f10.sanitize_line("val=wrap-sk-1234567890abcdefghij1234-tail done\n")
    assert "wrap-" not in red_cmp and "-tail" not in red_cmp and "[REDACTED]" in red_cmp

    # F-10 extra (P1-07 C): Kaggle failed staging dir deletion is retried by sweep_stale_staging()
    kvault = CredentialVault(tmp_path / "kv", tmp_path / "km.key", tmp_path / "kr")
    kprov = KaggleProvider(kvault, tmp_path / "klogs", tmp_path / "kstage")
    bad_dir = kprov._session_stage_dir("acc-k", "sess-retry")
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "main.py").write_text("SECRET='x'\n", encoding="utf-8")
    kprov._session_meta[("acc-k", "sess-retry")] = {
        "stage_dir": str(bad_dir),
        "kernel_ref": "u/s",
    }

    orig_rmtree = shutil.rmtree

    def _fail_rmtree(_p: Any) -> None:
        raise OSError("temporary EBUSY")

    monkeypatch.setattr(shutil, "rmtree", _fail_rmtree)
    await kprov.cleanup_local_staging("acc-k", "sess-retry")
    assert bad_dir.exists() and bad_dir in kprov._failed_cleanup_dirs
    monkeypatch.setattr(shutil, "rmtree", orig_rmtree)
    swept = await kprov.sweep_stale_staging()
    assert swept == 1 and not bad_dir.exists() and not kprov._failed_cleanup_dirs

    # F-11a: AutoDL page 1 declares total=100, page 2 drops total -> MUST raise!
    avault = CredentialVault(tmp_path / "av", tmp_path / "am.key", tmp_path / "ar")
    avault.save_account_secret_json(
        "acc-ad-f11",
        "autodl",
        {
            "api_token": "tok_autodl_f11_123456",
            "ssh_private_key_pem": (
                "-----BEGIN OPENSSH PRIVATE KEY-----\ntest\n-----END OPENSSH PRIVATE KEY-----\n"
            ),
        },
    )

    def _ad_drop_total(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        pg = body.get("page_index", 1)
        if pg == 1:
            items = [{"uuid": f"u-{i}", "status": "running"} for i in range(50)]
            return httpx.Response(
                200, json={"code": "Success", "data": {"list": items, "total": 100}}
            )
        return httpx.Response(
            200,
            json={"code": "Success", "data": {"list": [{"uuid": "u-50", "status": "running"}]}},
        )

    aprov = AutoDLProvider(
        avault, tmp_path / "alogs", transport=httpx.MockTransport(_ad_drop_total)
    )
    with pytest.raises(RuntimeError, match="disappeared"):
        await aprov.list_sessions("acc-ad-f11")

    # AutoDL negative / float total MUST also raise!
    def _ad_bad_total(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": "Success", "data": {"list": [], "total": -1}})

    aprov_neg = AutoDLProvider(
        avault, tmp_path / "alogs2", transport=httpx.MockTransport(_ad_bad_total)
    )
    with pytest.raises(RuntimeError, match="invalid 'total'"):
        await aprov_neg.list_sessions("acc-ad-f11")

    # F-11b: Kaggle mixed status text & trailing garbage MUST fail closed to 'unknown'
    assert _parse_kaggle_status('u/k has status "complete" but error occurred') == "unknown"
    assert _parse_kaggle_status('u/k has status "complete"\nWARNING: partial response') == "unknown"
    assert _parse_kaggle_status('u/k has status "complete"\n') == "complete"

    # F-11c: Modal non-string object_id MUST raise!
    class _IntIdSB:
        object_id = 12345

    class _IntModal:
        class Sandbox:
            @staticmethod
            def list(**_kw: Any) -> Any:
                return [_IntIdSB()]

    with pytest.raises(RuntimeError, match="valid string object_id"):
        _handle_list_sessions(_IntModal, {"installation_id": "i1"})

    # F-11d (P2-02): RunPod management plane works even when unrelated SSH fields are corrupted!
    rpv = CredentialVault(tmp_path / "rpv2", tmp_path / "rpm2.key", tmp_path / "rpr2")
    rpv.save_account_secret_json(
        "acc-rp-corrupt",
        "runpod",
        {
            "api_key": "rpa_valid_mgmt_12345678",
            "ssh_private_key_pem": "not-a-valid-pem",
            "ssh_public_key": "bad\nkey",
            "ssh_user": "bad;user",
            "remote_root": "../escape",
            "python_bin": "bad;bin",
        },
    )

    def _rp_ok(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if "podTerminate" in str(body.get("query") or ""):
            return httpx.Response(200, json={"data": {"podTerminate": None}})
        return httpx.Response(
            200,
            json={
                "data": {
                    "myself": {
                        "pods": [{"id": "pod-c1", "name": "s1", "desiredStatus": "RUNNING"}]
                    }
                }
            },
        )

    rprov = RunPodProvider(rpv, tmp_path / "rplogs2", transport=httpx.MockTransport(_rp_ok))
    assert len(await rprov.list_sessions("acc-rp-corrupt")) == 1
    assert (await rprov.stop_runtime("acc-rp-corrupt", "pod-c1")).returncode == 0

    # F-11e (P2-04): Credential 422 errors MUST NOT echo raw invalid values!
    cfg_422 = Settings(
        data_dir=tmp_path / "d422", run_root=tmp_path / "r422", provider_mode="mock"
    )
    app_422 = create_app(cfg_422, provider=MockProvider(cfg_422.log_dir), start_scheduler=False)
    async with app_422.router.lifespan_context(app_422):
        with pytest.raises(ServiceError) as ssh_err:
            await app_422.state.services.create_account(
                CreateAccountRequest(
                    id="acc-ssh-bad",
                    provider="ssh",
                    label="BadSSH",
                    credentials={
                        "host": "10.0.0.1",
                        "user": "dev",
                        "port": "SUPER_SECRET_PORT_VALUE_999",
                        "private_key_pem": (
                            "-----BEGIN OPENSSH PRIVATE KEY-----\nx\n"
                            "-----END OPENSSH PRIVATE KEY-----"
                        ),
                        "known_hosts": "10.0.0.1 ssh-ed25519 AAAA",
                    },
                )
            )
        assert ssh_err.value.status_code == 422
        assert "SUPER_SECRET_PORT_VALUE_999" not in ssh_err.value.message

    # F-12: Warming crash recovery across UTC midnight -> exact settled CU, source_type, AND
    # running reap_stale_endpoints TWICE produces identical CU (strictly once) + pre-warm monthly
    # cap never exposes 'warm'!
    cfg_f12 = Settings(
        data_dir=tmp_path / "df12", run_root=tmp_path / "rf12", provider_mode="colab"
    )
    st_f12 = Storage(cfg_f12.db_path)
    await st_f12.open()
    try:
        await st_f12.create_account(
            account_id="acc-f12", provider="colab", label="F12", max_monthly_cu=5.0
        )
        await st_f12.create_endpoint(
            endpoint_id="ep-f12",
            name="F12",
            capability="embedding",
            engine="auto",
            account_id="acc-f12",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=1800,
            max_daily_cu=5.0,
        )
        t_before_mid = 1797811140 * 1000  # 2026-12-20T23:59:00Z
        t_after_mid = t_before_mid + 180_000  # 2026-12-21T00:02:00Z (180s across UTC midnight)
        clk_f12 = {"t": t_before_mid}
        with monkeypatch.context() as mp:
            mp.setattr(ep_mod, "now_ms", lambda: clk_f12["t"])
            mp.setattr(st_mod, "now_ms", lambda: clk_f12["t"])
            st_r, _ = await st_f12.atomic_try_start_endpoint_wake(
                "ep-f12",
                session_name="ep-f12-sess",
                max_per_account=2,
                max_total=4,
                min_startup_cu=0.0653,
                provider_mode="live",
            )
            assert st_r == "reserved"
            p_f12 = MockProvider(cfg_f12.log_dir, create_delay=0.0, exec_delay=0.0)
            p_f12.capabilities = lambda: ProviderCapabilities(  # type: ignore[method-assign]
                name="colab",
                supports_endpoints=True,
                supports_persistent_background_process=True,
                supports_session_list=True,
                supports_named_sessions=True,
            )
            rt_f12 = await p_f12.create_runtime("acc-f12", "ep-f12-sess", "T4", job_id="f12")
            await st_f12.update_endpoint_state(
                "ep-f12", state="warming", provider_runtime_id=rt_f12, session_name="ep-f12-sess"
            )
            clk_f12["t"] = t_after_mid
            mgr_f12 = EndpointManager(cfg_f12, st_f12, ProviderRegistry({"colab": p_f12}))
            reap1 = await mgr_f12.reap_stale_endpoints(include_warming=True)
            assert reap1 == 1
            cu1 = await st_f12.sum_account_monthly_estimated_cu("acc-f12")
            assert cu1 == pytest.approx(0.0980, abs=0.005)
            # Second reap MUST be strictly idempotent (zero duplicate CU)
            reap2 = await mgr_f12.reap_stale_endpoints(include_warming=True)
            assert reap2 == 0
            cu2 = await st_f12.sum_account_monthly_estimated_cu("acc-f12")
            assert cu2 == pytest.approx(cu1, abs=1e-6)
            rconn_12 = st_f12._require_read_conn()
            cur_l12 = await rconn_12.execute(
                "SELECT source_type, delta_cu FROM account_cu_ledger WHERE account_id = 'acc-f12'"
            )
            led_rows = list(await cur_l12.fetchall())
            await cur_l12.close()
            assert len(led_rows) == 1 and str(led_rows[0][0]) == "endpoint_wake_settled"
            assert float(led_rows[0][1]) == pytest.approx(0.0980, abs=0.005)
    finally:
        await st_f12.close()

    # F-13: Webhook dispatcher actively mid-HTTP delivery -> shutdown() drains cleanly!
    cfg_wh = Settings(
        data_dir=tmp_path / "dwh",
        run_root=tmp_path / "rwh",
        provider_mode="mock",
        allow_private_webhooks=True,
    )
    st_wh = Storage(cfg_wh.db_path)
    await st_wh.open()
    try:
        wh_vault = CredentialVault(cfg_wh.vault_dir, cfg_wh.master_key_path, cfg_wh.run_root)
        wh_disp = WebhookDispatcher(cfg_wh, st_wh, wh_vault)
        await wh_disp.create_webhook(
            name="in-flight-wh",
            url="https://127.0.0.1/hook",
            events=["job.succeeded"],
        )
        in_http = asyncio.Event()
        release_http = asyncio.Event()

        async def _blocking_http(_req: httpx.Request) -> httpx.Response:
            in_http.set()
            await release_http.wait()
            return httpx.Response(200, text="ok")

        orig_async_client = httpx.AsyncClient

        def _mock_async_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            kwargs["transport"] = httpx.MockTransport(_blocking_http)
            return orig_async_client(*args, **kwargs)

        with monkeypatch.context() as mp_wh:
            mp_wh.setattr(wh_mod.httpx, "AsyncClient", _mock_async_client)
            wh_disp._enqueue_event("job.succeeded", {"job_id": "j-f13"})
            await asyncio.wait_for(in_http.wait(), timeout=5.0)
            await asyncio.wait_for(wh_disp.shutdown(), timeout=5.0)
            assert wh_disp._workers == []
    finally:
        await st_wh.close()

    # F-14: Real local TCP ThreadingHTTPServer strict wall-clock deadline test for Python SDK
    # covering slow headers, slow trickling body (read1), AND repeated 503 Retry-After!
    client_path = REPO_ROOT / "examples" / "integrations" / "python" / "gpu_boats_client.py"
    spec = importlib.util.spec_from_file_location("gpu_boats_sdk_f14", client_path)
    assert spec is not None and spec.loader is not None
    sdk_f14 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sdk_f14)

    stop_srv = threading.Event()

    class _SlowHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args
            return None

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            if clen > 0:
                _ = self.rfile.read(clen)
            if "/slow-hdr/" in self.path:
                stop_srv.wait(2.5)
                with contextlib.suppress(OSError):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"data":[]}')
            elif "/slow-body/" in self.path:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                with contextlib.suppress(OSError):
                    self.wfile.write(b'{"data":')
                    self.wfile.flush()
                    for _ in range(50):
                        if stop_srv.wait(0.04):
                            break
                        self.wfile.write(b" ")
                        self.wfile.flush()
                    self.wfile.write(b"[]}")
                    self.wfile.flush()
            else:
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Retry-After", "1")
                self.end_headers()
                with contextlib.suppress(OSError):
                    self.wfile.write(b'{"error_code":"ENDPOINT_DRAINING","message":"draining"}')

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    try:
        base_tcp = f"http://127.0.0.1:{srv.server_address[1]}"
        with sdk_f14.GpuBoatsClient(base_tcp, "gb_k", timeout=5.0, max_retry_seconds=0.35) as gb:
            t0 = time.monotonic()
            with pytest.raises(TimeoutError):
                await asyncio.to_thread(gb.embeddings, "slow-hdr", ["hi"])
            assert time.monotonic() - t0 < 1.1

            t1 = time.monotonic()
            with pytest.raises(TimeoutError):
                await asyncio.to_thread(gb.embeddings, "slow-body", ["hi"])
            assert time.monotonic() - t1 < 1.1

            t2 = time.monotonic()
            with pytest.raises((TimeoutError, urlerror.HTTPError)):
                await asyncio.to_thread(gb.embeddings, "503-ep", ["hi"])
            assert time.monotonic() - t2 < 1.1
    finally:
        stop_srv.set()
        srv.shutdown()
        srv.server_close()

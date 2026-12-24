"""Regression tests for the full-repository 4-shard Pi Review remediation (6dd338a+)."""

from __future__ import annotations

import ast
import asyncio
import fcntl
import hashlib
import hmac
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import types
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
import typer

from gpu_boats.cli import _safe_path_seg
from gpu_boats.config import Settings, _default_run_root
from gpu_boats.endpoints import EndpointError, EndpointManager
from gpu_boats.models import (
    CleanupState,
    EndpointEmbeddingsRequest,
    RuntimeState,
    SubmitJobRequest,
)
from gpu_boats.object_store import LocalArtifactStore
from gpu_boats.providers import (
    AutoDLProvider,
    ColabProvider,
    CompShareProvider,
    CreateRolledBackError,
    ExecResult,
    MockProvider,
    ModalProvider,
    PreCreateValidationError,
    ProviderCapabilities,
    ProviderRegistry,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
    validate_autodl_credentials,
    validate_runpod_credentials,
)
from gpu_boats.providers._modal_bridge import _handle_download
from gpu_boats.providers.runpod import _map_remote_path as runpod_map_remote_path
from gpu_boats.scheduler import Scheduler
from gpu_boats.security import CredentialVault
from gpu_boats.services import ControlPlaneServices
from gpu_boats.storage import Storage, now_ms
from gpu_boats.templates import TemplateRegistry, TemplateValidationError
from gpu_boats.webhooks import WEBHOOK_VAULT_NAMESPACE, WebhookDispatcher

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_python_sdk_module() -> Any:
    sdk_path = REPO_ROOT / "examples" / "integrations" / "python" / "gpu_boats_client.py"
    spec = importlib.util.spec_from_file_location("gb_py_sdk_full_rem", sdk_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_template_helpers(script_path: Path, names: set[str]) -> dict[str, Any]:
    """Extract & exec ONLY pure helper definitions/constants from a template script."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in names for t in targets):
                selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, Any] = {
        "Path": Path,
        "re": re,
        "os": os,
        "shutil": shutil,
        "hashlib": hashlib,
        "hmac": hmac,
        "tempfile": tempfile,
        "urllib": urllib,
    }
    exec(compile(mod, str(script_path), "exec"), ns)  # noqa: S102
    return ns


# ---------------------------------------------------------------------------
# P1-1 & P2-1 & P2-2: Atomic CAS health breaker, metering anchor preservation,
# and malformed JSON / schema responses converted to 502 + health failure
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_endpoint_health_cas_does_not_clobber_draining_or_advance_meter(
    tmp_path: Path,
) -> None:
    storage = Storage(tmp_path / "test.db")
    await storage.open()
    try:
        await storage.create_account(account_id="acc-1", label="Main", provider="colab")
        ep = await storage.create_endpoint(
            endpoint_id="ep-cas",
            name="CAS Test",
            account_id="acc-1",
            capability="embedding",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=10.0,
        )
        t0 = now_ms() - 60_000
        warm = await storage.update_endpoint_state(
            ep.id,
            state="warm",
            provider_runtime_id="m-s-rt-1",
            session_name="gb-ep-1",
            warmed_at=t0,
            last_health_at=t0,
            health_failures=0,
        )
        assert warm is not None

        # 1. Single failure increments health_failures WITHOUT advancing last_health_at (P2-1)
        after_1, tripped_1 = await storage.atomic_record_endpoint_worker_failure(
            ep.id, expected_epoch=warm.lease_epoch, threshold=3, err_code="WORKER_ERR"
        )
        assert after_1 is not None and not tripped_1
        assert after_1.health_failures == 1
        assert after_1.last_health_at == t0

        # 2. Reset on success clears health_failures WITHOUT advancing last_health_at (P2-1)
        reset_ok = await storage.atomic_reset_endpoint_worker_failures(
            ep.id, expected_epoch=warm.lease_epoch
        )
        assert reset_ok is True
        after_reset = await storage.get_endpoint(ep.id)
        assert after_reset is not None
        assert after_reset.health_failures == 0
        assert after_reset.last_health_at == t0

        # 3. Transition to draining concurrently -> stale failure/success MUST NOT overwrite!
        await storage.update_endpoint_state(
            ep.id, state="draining", expected_state="warm", expected_epoch=warm.lease_epoch
        )
        stale_fail, stale_trip = await storage.atomic_record_endpoint_worker_failure(
            ep.id, expected_epoch=warm.lease_epoch, threshold=3, err_code="LATE_FAIL"
        )
        assert stale_fail is None and not stale_trip
        assert (
            await storage.atomic_reset_endpoint_worker_failures(
                ep.id, expected_epoch=warm.lease_epoch
            )
            is False
        )
        still_draining = await storage.get_endpoint(ep.id)
        assert still_draining is not None
        assert still_draining.state == "draining"
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_endpoint_bad_json_and_schema_trip_circuit_breaker(tmp_path: Path) -> None:
    """Malformed remote JSON / schema fails with 502 ENDPOINT_INVALID_RESPONSE & trips breaker."""
    storage = Storage(tmp_path / "test.db")
    await storage.open()
    cfg = Settings(data_dir=tmp_path, run_root=tmp_path / "run", provider_mode="colab")
    responses = ["not-json-at-all", "[]", json.dumps({"wrong_field": 123})]

    class _BadJsonProvider:
        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                name="colab",
                supports_endpoints=True,
                supports_persistent_background_process=True,
            )

        async def whoami(self, account_id: str) -> WhoamiInfo:
            return WhoamiInfo(provider="colab", email=None, expires_in=None, raw="")

        async def get_usage(self, account_id: str) -> UsageInfo:
            return UsageInfo(
                cu_balance=100.0, usage_rate_per_hr=1.0, active_assignments=0, raw=""
            )

        async def list_sessions(self, account_id: str) -> list[RemoteSession]:
            return []

        async def create_runtime(self, *a: Any, **kw: Any) -> str:
            return "m-s-bad-1"

        async def upload(self, *a: Any, **kw: Any) -> ExecResult:
            return ExecResult(returncode=0, stdout="", stderr="")

        async def execute_script(self, *a: Any, **kw: Any) -> ExecResult:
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
            def _write_resp() -> None:
                local_path.parent.mkdir(parents=True, exist_ok=True)
                local_path.write_text(responses.pop(0), encoding="utf-8")

            await asyncio.to_thread(_write_resp)
            return ExecResult(returncode=0, stdout="", stderr="")

        async def stop_runtime(self, *a: Any, **kw: Any) -> ExecResult:
            return ExecResult(returncode=0, stdout="", stderr="")

    reg = ProviderRegistry()
    reg.register("colab", _BadJsonProvider())
    mgr = EndpointManager(
        cfg,
        storage,
        reg,
        failure_dedup_window_seconds=0.0,
        circuit_breaker_grace_seconds=0.0,
        circuit_breaker_confirm_probe=False,
    )
    try:
        await storage.create_account(account_id="acc-1", label="Main", provider="colab")
        ep = await storage.create_endpoint(
            endpoint_id="ep-bad",
            name="Bad JSON EP",
            account_id="acc-1",
            capability="embedding",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=10.0,
        )
        t0 = now_ms()
        await storage.update_endpoint_state(
            ep.id,
            state="warm",
            provider_runtime_id="m-s-bad-1",
            session_name="gb-ep-bad",
            warmed_at=t0,
            last_health_at=t0,
        )
        mgr._worker_tokens[ep.id] = "tok-123"
        for expected_code in (502, 502, 502):
            with pytest.raises(EndpointError) as ei:
                await mgr.invoke_embeddings(
                    ep.id, EndpointEmbeddingsRequest(input=["hello"], wait=False)
                )
            assert ei.value.status_code == expected_code
            assert ei.value.error_code == "ENDPOINT_INVALID_RESPONSE"

        # Wait briefly for scheduled background drain to stop runtime
        await asyncio.sleep(0.05)
        final_ep = await storage.get_endpoint(ep.id)
        assert final_ep is not None
        assert final_ep.state in ("draining", "sleeping")
        assert final_ep.health_failures >= 3 or final_ep.state == "sleeping"
    finally:
        await mgr.shutdown()
        await storage.close()


# ---------------------------------------------------------------------------
# P2-3, P2-4, P2-5, P2-6: Scheduler staging cleanup, list_jobs strip_script,
# Webhook graceful shutdown + vault rollback, Vault flock timeout, lock cleanup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bounded_cleanup_cleans_local_staging_on_early_return(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "test.db")
    await storage.open()
    cfg = Settings(data_dir=tmp_path, run_root=tmp_path / "run", provider_mode="mock")
    cleaned: list[tuple[str, str]] = []

    class _StagingMock(MockProvider):
        async def cleanup_local_staging(self, account_id: str, session_or_ep: str) -> None:
            cleaned.append((account_id, session_or_ep))

    prov = _StagingMock(tmp_path / "logs")
    sched = Scheduler(cfg, storage, prov)
    try:
        await storage.create_account(account_id="acc-1", label="Main", provider="mock")
        job, _ = await storage.submit_job(
            account_id="acc-1",
            idempotency_key="ik-1",
            payload={"script_content": "print(1)", "accelerator": "CPU"},
            timeout_seconds=60,
            estimated_cu=0.1,
            max_cu_budget=1.0,
            provider_mode="mock",
        )
        claimed = await storage.claim_next_job(
            worker_id="w1", lease_ttl_ms=30_000, provider_mode="mock"
        )
        assert claimed is not None
        rt = await storage.write_ahead_runtime(
            account_id="acc-1",
            job_id=job.id,
            attempt_token="sess-1",
            worker_id="w1",
            lease_epoch=claimed.lease_epoch,
            accelerator="CPU",
            provider_mode="mock",
        )
        await storage.update_runtime_state(rt.id, RuntimeState.STOPPED, stopped=True)
        res = await sched._bounded_cleanup(
            job_id=job.id,
            account_id="acc-1",
            endpoint_id="ep-stopped",
            attempt_token="sess-1",
            rt_id=rt.id,
        )
        assert res == CleanupState.RELEASED
        assert cleaned == [("acc-1", "ep-stopped")]
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_list_jobs_strips_script_content_while_detail_keeps_it(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "test.db")
    await storage.open()
    cfg = Settings(data_dir=tmp_path, run_root=tmp_path / "run", provider_mode="mock")
    vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)
    reg = ProviderRegistry()
    reg.register("mock", MockProvider(tmp_path / "logs"))
    reg.register("colab", MockProvider(tmp_path / "logs"))
    sched = Scheduler(cfg, storage, reg)
    tpls = TemplateRegistry(REPO_ROOT / "templates")
    tpls.reload()
    svc = ControlPlaneServices(cfg, storage, reg, sched, tpls, vault=vault)
    try:
        await storage.create_account(account_id="acc-1", label="Main", provider="colab")
        created, _ = await svc.submit_job(
            SubmitJobRequest(
                account_id="acc-1",
                idempotency_key="ik-strip-1",
                accelerator="CPU",
                script_content="print('VERY_LARGE_SCRIPT_BODY')\n" * 50,
                timeout_seconds=60,
                max_cu_budget=1.0,
            )
        )
        listed, total = await svc.list_jobs_page()
        assert total == 1
        assert listed[0].payload["script_content"] == "[REDACTED]"

        detail = await svc.get_job(created.id)
        assert "VERY_LARGE_SCRIPT_BODY" in str(detail.payload["script_content"])
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_webhook_shutdown_drains_and_create_rolls_back_vault(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "test.db")
    await storage.open()
    cfg = Settings(
        data_dir=tmp_path,
        run_root=tmp_path / "run",
        provider_mode="mock",
        allow_private_webhooks=True,
    )
    vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)
    dispatcher = WebhookDispatcher(cfg, storage, vault)
    try:
        # 1. Vault rollback if storage.create_webhook fails
        orig_create = storage.create_webhook

        async def _boom(**kwargs: Any) -> Any:
            raise RuntimeError("disk full")

        storage.create_webhook = _boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="disk full"):
            await dispatcher.create_webhook(
                name="fail-wh", url="http://127.0.0.1:19999/hook", events=["job.succeeded"]
            )
        assert list(vault.vault_dir.glob(f"*.{WEBHOOK_VAULT_NAMESPACE}.enc")) == []
        storage.create_webhook = orig_create  # type: ignore[method-assign]

        # 2. Shutdown drains queued event and rejects subsequent enqueues
        processed: list[str] = []

        async def _fake_fanout(event_type: str, payload: dict[str, Any]) -> None:
            await asyncio.sleep(0.02)
            processed.append(event_type)

        dispatcher._fanout = _fake_fanout  # type: ignore[method-assign]
        dispatcher._enqueue_event("job.succeeded", {"event": "job.succeeded"})
        await dispatcher.shutdown(timeout_seconds=2.0)
        assert processed == ["job.succeeded"]
        before_drop = dispatcher._dropped_events
        dispatcher._enqueue_event("job.failed", {"event": "job.failed"})
        assert dispatcher._dropped_events == before_drop + 1
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_vault_isolated_env_flock_timeout_and_endpoint_lock_cleanup(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    lock_file = vault._account_lock_file("acc-locked")
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with lock_file.open("a+", encoding="utf-8") as fp:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with pytest.raises(TimeoutError, match="account vault lock"):
                async with vault.isolated_env("acc-locked", lock_timeout_seconds=0.1):
                    pass
        finally:
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)

    # EndpointManager.delete_endpoint frees _locks map entry
    storage = Storage(tmp_path / "ep.db")
    await storage.open()
    cfg = Settings(data_dir=tmp_path, run_root=tmp_path / "run", provider_mode="mock")
    reg = ProviderRegistry()
    reg.register("colab", MockProvider(tmp_path / "logs"))
    mgr = EndpointManager(cfg, storage, reg)
    try:
        await storage.create_account(account_id="acc-1", label="Main", provider="colab")
        ep = await storage.create_endpoint(
            endpoint_id="ep-del",
            name="Del EP",
            account_id="acc-1",
            capability="embedding",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=10.0,
        )
        await mgr.delete_endpoint(ep.id)
        assert ep.id not in mgr._locks
    finally:
        await mgr.shutdown()
        await storage.close()


# ---------------------------------------------------------------------------
# P1-4, P1-5, P1-6, P2-8, P2-9: Providers hardening
# ---------------------------------------------------------------------------


def test_runpod_map_remote_path_rejects_metacharacters_and_flags() -> None:
    assert runpod_map_remote_path("/workspace/s1", "/content/out/file.json") == (
        "/workspace/s1/out/file.json"
    )
    for bad in ("/content/a;id", "/content/a b.txt", "/content/-rf", "/content/../etc/passwd"):
        with pytest.raises(ValueError):
            runpod_map_remote_path("/workspace/s1", bad)


def test_modal_bridge_handle_download_fail_closed_and_zero_cap(tmp_path: Path) -> None:
    class _FakeFS:
        def __init__(self, size: Any) -> None:
            self._size = size
            self.copied = False

        def stat(self, path: str) -> Any:
            return types.SimpleNamespace(size=self._size)

        def copy_to_local(self, remote_path: str, local_path: str) -> None:
            self.copied = True
            Path(local_path).write_bytes(b"hello")

    class _FakeModal:
        def __init__(self, fs: _FakeFS) -> None:
            self._fs = fs
            self.Sandbox = types.SimpleNamespace(
                from_id=lambda _id: types.SimpleNamespace(filesystem=self._fs)
            )

    # 1. Missing st.size MUST fail closed (never treat as 0 bytes!)
    fs_none = _FakeFS(None)
    with pytest.raises(ValueError, match="unable to determine remote size"):
        _handle_download(
            _FakeModal(fs_none),
            {
                "sandbox_id": "sb-1",
                "remote_path": "/workspace/x",
                "local_path": str(tmp_path / "a.bin"),
                "max_bytes": 1024,
            },
        )
    assert not fs_none.copied

    # 2. max_bytes=0 MUST reject 1-byte file (must NOT fall back to 256MB!)
    fs_one = _FakeFS(1)
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        _handle_download(
            _FakeModal(fs_one),
            {
                "sandbox_id": "sb-1",
                "remote_path": "/workspace/x",
                "local_path": str(tmp_path / "b.bin"),
                "max_bytes": 0,
            },
        )
    assert not fs_one.copied


@pytest.mark.asyncio
async def test_colab_download_precheck_blocks_before_downloading(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    colab = ColabProvider(vault, tmp_path / "logs")
    calls: list[list[str]] = []

    async def _fake_run_cli(
        account_id: str, args: list[str], **kwargs: Any
    ) -> ExecResult:
        calls.append(args)
        if args[0] == "exec":
            return ExecResult(returncode=0, stdout="999999\n", stderr="")
        return ExecResult(returncode=0, stdout="", stderr="")

    colab._run_cli = _fake_run_cli  # type: ignore[method-assign]
    local_out = tmp_path / "out" / "big.bin"
    res = await colab.download(
        "acc-c1", "sess-1", "/content/big.bin", local_out, job_id="j1", max_bytes=1024
    )
    assert res.returncode == 1
    assert "ARTIFACT_TOO_LARGE" in res.stderr
    assert len(calls) == 1 and calls[0][0] == "exec"
    assert not local_out.exists()


@pytest.mark.asyncio
async def test_compshare_modal_missing_bin_and_confirmed_rollback_errors(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    vault.save_account_secret_json(
        "cs-1",
        "compshare",
        {"public_key": "pub_12345678", "private_key": "priv_12345678", "region": "cn-wlcb"},
    )
    cs = CompShareProvider(
        vault, tmp_path / "logs", compshare_bin="/nonexistent/definitely-missing-compshare"
    )
    with pytest.raises(PreCreateValidationError):
        await cs.create_runtime("cs-1", "sess-missing", "RTX4090", job_id="j-cs-0")

    # Cancelled creation where remote instance is found, stopped, and verified absent -> RolledBack
    listed_calls = 0

    async def _fake_cs_cli(*a: Any, **kw: Any) -> ExecResult:
        return ExecResult(returncode=137, stdout="", stderr="", cancelled=True)

    async def _fake_cs_list(account_id: str) -> list[RemoteSession]:
        nonlocal listed_calls
        listed_calls += 1
        if listed_calls == 1:
            return [
                RemoteSession(
                    local_name="sess-rb",
                    endpoint_id="uhost-99",
                    hardware="RTX4090",
                    shape="running",
                )
            ]
        return []

    async def _fake_cs_stop(
        account_id: str, session_or_endpoint: str, *, job_id: str | None = None
    ) -> ExecResult:
        return ExecResult(returncode=0, stdout="stopped", stderr="")

    cs._run_cli = _fake_cs_cli  # type: ignore[method-assign]
    cs.list_sessions = _fake_cs_list  # type: ignore[method-assign]
    cs.stop_runtime = _fake_cs_stop  # type: ignore[method-assign]
    with pytest.raises(CreateRolledBackError):
        await cs.create_runtime("cs-1", "sess-rb", "RTX4090", job_id="j-cs-1")

    # Modal missing python binary -> PreCreateValidationError
    vault.save_account_secret_json(
        "md-1", "modal", {"token_id": "ak-12345678", "token_secret": "as-12345678"}
    )
    mp = ModalProvider(
        vault, tmp_path / "logs", modal_python_bin="/nonexistent/definitely-missing-python"
    )
    with pytest.raises(PreCreateValidationError):
        await mp.create_runtime("md-1", "sess-m0", "T4", job_id="j-m0")

    # MockProvider cancel raises PreCreateValidationError
    mock_p = MockProvider(tmp_path / "logs", create_delay=1.0)
    ev = asyncio.Event()
    ev.set()
    with pytest.raises(PreCreateValidationError):
        await mock_p.create_runtime("acc-m", "s-cancel", "T4", job_id="j-mc", cancel_event=ev)


@pytest.mark.asyncio
async def test_autodl_stop_runtime_resolves_bare_session_name_and_config_decoupling(
    tmp_path: Path,
) -> None:
    # P2-9: require_exec_params=False tolerates non-control fields
    ad_cfg = validate_autodl_credentials(
        {"api_token": "tok_12345678", "root_password": "legacy_unused_field"},
        require_exec_params=False,
    )
    assert ad_cfg.api_token == "tok_12345678"
    rp_cfg = validate_runpod_credentials(
        {"api_key": "rpa_12345678", "cloud_type": "BROKEN", "default_image": ""},
        require_ssh_keypair=False,
    )
    assert rp_cfg.api_key == "rpa_12345678"

    # P2-8: bare session_name after restart resolves actual instance UUID instead of false release
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    vault.save_account_secret_json(
        "ad-1", "autodl", {"api_token": "tok_12345678", "region_sign": "west-B"}
    )
    called_paths: list[tuple[str, dict[str, Any]]] = []
    status_state = {"status": "running"}

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8")) if req.content else {}
        called_paths.append((req.url.path, body))
        if req.url.path.endswith("/power_off"):
            if body.get("instance_uuid") != "uuid-real-42":
                return httpx.Response(404, json={"code": "NOT_FOUND", "msg": "unknown uuid"})
            status_state["status"] = "shutdown"
            return httpx.Response(200, json={"code": "Success", "data": {}})
        if req.url.path.endswith("/release"):
            assert body.get("instance_uuid") == "uuid-real-42"
            status_state["status"] = "released"
            return httpx.Response(200, json={"code": "Success", "data": {}})
        if req.url.path.endswith("/list"):
            return httpx.Response(
                200,
                json={
                    "code": "Success",
                    "data": {
                        "list": [
                            {
                                "uuid": "uuid-real-42",
                                "name": "gb-default-sess-bare",
                                "status": status_state["status"],
                            }
                        ]
                    },
                },
            )
        return httpx.Response(404)

    ad = AutoDLProvider(
        vault,
        tmp_path / "logs",
        transport=httpx.MockTransport(_handler),
        installation_id="default",
        poll_interval_seconds=0.01,
    )
    res = await ad.stop_runtime("ad-1", "sess-bare")
    assert res.returncode == 0
    assert any(
        p.endswith("/release") and b.get("instance_uuid") == "uuid-real-42"
        for p, b in called_paths
    )


# ---------------------------------------------------------------------------
# P1-2, P1-3, P2-11, P2-13: Templates path traversal, moe-tiered supply chain,
# NaN/duplicate rejection, ObjectStore bounded read, CLI segment encoding
# ---------------------------------------------------------------------------


def test_media_templates_block_path_traversal_and_moe_requires_pin(tmp_path: Path) -> None:
    media_templates = [
        REPO_ROOT / "templates" / "image-design-gen" / "run.py",
        REPO_ROOT / "templates" / "music-gen-batch" / "run.py",
        REPO_ROOT / "templates" / "tts-batch" / "run.py",
        REPO_ROOT / "templates" / "video-gen-batch" / "run.py",
    ]
    for tpl_py in media_templates:
        ns = _load_template_helpers(tpl_py, {"_SAFE_ID_RE", "_safe_stem", "_safe_output_path"})
        safe_stem = ns["_safe_stem"]
        safe_out = ns["_safe_output_path"]
        assert safe_stem("valid_item-01", "fb-1") == "valid_item-01"
        for bad in ("/etc/pwn", "../../etc/cron", "../escape", "-flag", "a/b"):
            assert safe_stem(bad, "fb-1") == "fb-1"
        with pytest.raises(ValueError, match="Unsafe output path"):
            safe_out(tmp_path, "../escape.png")
        with pytest.raises(ValueError, match="Unsafe output path"):
            safe_out(tmp_path, "/etc/escape.png")

    # P1-3: moe-tiered-inference fails closed without preinstalled binary or pinned SHA-256
    moe_ns = _load_template_helpers(
        REPO_ROOT / "templates" / "moe-tiered-inference" / "run.py",
        {"_ALLOWED_INSTALLER_HOSTS", "_SHA256_RE", "_NoRedirectHandler", "_ensure_engine_binary"},
    )
    ensure_bin = moe_ns["_ensure_engine_binary"]
    old_url = os.environ.pop("GPUBOATS_TIERED_INSTALLER_URL", None)
    old_sha = os.environ.pop("GPUBOATS_TIERED_INSTALLER_SHA256", None)
    try:
        with pytest.raises(
            RuntimeError, match=r"Unverified remote install\.sh execution is disabled"
        ):
            ensure_bin("nonexistent_tiered_bin_xyz")

        # Reject mutable /releases/latest URL even with SHA
        os.environ["GPUBOATS_TIERED_INSTALLER_URL"] = (
            "https://github.com/Niko1221/Strata/releases/latest/download/install.sh"
        )
        os.environ["GPUBOATS_TIERED_INSTALLER_SHA256"] = "a" * 64
        with pytest.raises(ValueError, match="releases/latest"):
            ensure_bin("nonexistent_tiered_bin_xyz")
    finally:
        if old_url is not None:
            os.environ["GPUBOATS_TIERED_INSTALLER_URL"] = old_url
        else:
            os.environ.pop("GPUBOATS_TIERED_INSTALLER_URL", None)
        if old_sha is not None:
            os.environ["GPUBOATS_TIERED_INSTALLER_SHA256"] = old_sha
        else:
            os.environ.pop("GPUBOATS_TIERED_INSTALLER_SHA256", None)


@pytest.mark.asyncio
async def test_templates_nan_rejection_duplicates_and_object_store_and_cli(tmp_path: Path) -> None:
    reg = TemplateRegistry(REPO_ROOT / "templates")
    assert reg.reload() == 15
    tpl = reg.get("llm-batch-inference")
    assert tpl is not None
    with pytest.raises(TemplateValidationError, match="Non-finite"):
        tpl.validate_params({"temperature": float("nan")})
    with pytest.raises(TemplateValidationError, match="Non-finite"):
        tpl.validate_params({"temperature": float("inf")})

    # Duplicate template name fails closed on reload()
    dup_dir = tmp_path / "dups"
    for folder in ("a", "b"):
        d = dup_dir / folder
        d.mkdir(parents=True)
        (d / "run.py").write_text("print(1)\n", encoding="utf-8")
        (d / "template.yaml").write_text(
            "\n".join(
                [
                    "name: dup-tpl",
                    "version: '1.0'",
                    "description: test",
                    "entrypoint: run.py",
                    "recommended_accelerators: [CPU]",
                    "default_timeout_seconds: 60",
                    "max_timeout_seconds: 120",
                    "estimated_cu_per_hour: {CPU: 0.1}",
                    "parameters: {type: object}",
                ]
            ),
            encoding="utf-8",
        )
    with pytest.raises(TemplateValidationError, match="Duplicate template name"):
        TemplateRegistry(dup_dir).reload()

    # LocalArtifactStore.get_bytes enforces max_bytes via fd fstat + bounded chunks
    store = LocalArtifactStore(tmp_path / "artifacts")
    await store.put_bytes("a/file.bin", b"0123456789")
    assert await store.get_bytes("a/file.bin", max_bytes=10) == b"0123456789"
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        await store.get_bytes("a/file.bin", max_bytes=5)

    # CLI _safe_path_seg rejects traversal / query injection
    assert _safe_path_seg("job-123", "job_id") == "job-123"
    for bad_seg in ("../admin", "a/b", "id?x=1", "id#frag"):
        with pytest.raises(typer.Exit):
            _safe_path_seg(bad_seg, "job_id")

    # _default_run_root always returns a Path
    assert isinstance(_default_run_root(), Path)


# ---------------------------------------------------------------------------
# P1-7 & P2-12: Python SDK opener redirect stripping, max_response_bytes,
# and 503 HTTPError socket close + replayable body
# ---------------------------------------------------------------------------


def test_python_sdk_custom_opener_blocks_redirect_and_caps_response_bytes() -> None:
    sdk = _load_python_sdk_module()
    target_hit = False

    class _TargetHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal target_hit
            target_hit = True
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args: Any) -> None:
            return

    target_srv = ThreadingHTTPServer(("127.0.0.1", 0), _TargetHandler)
    target_port = target_srv.server_address[1]
    t_target = threading.Thread(target=target_srv.serve_forever, daemon=True)
    t_target.start()

    mode = {"kind": "redirect"}

    class _MainHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            if mode["kind"] == "redirect":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{target_port}/steal")
                self.end_headers()
            elif mode["kind"] == "oversized":
                payload = json.dumps({"data": [{"index": 0, "embedding": [1.0] * 500}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif mode["kind"] == "503_fatal":
                payload = json.dumps({"error_code": "ENDPOINT_FATAL", "detail": "boom"}).encode()
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    main_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MainHandler)
    main_port = main_srv.server_address[1]
    t_main = threading.Thread(target=main_srv.serve_forever, daemon=True)
    t_main.start()

    try:
        # 1. Passing standard urllib build_opener(ProxyHandler({})) MUST STILL block 302!
        custom_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        client = sdk.GpuBoatsClient(
            f"http://127.0.0.1:{main_port}",
            "gb_super_secret",
            max_retry_seconds=0,
            opener=custom_opener,
        )
        with pytest.raises(urllib.error.HTTPError) as ei:
            client.embeddings("ep-1", ["hi"])
        assert ei.value.code == 302
        assert target_hit is False

        # 2. max_response_bytes rejects oversized payload
        mode["kind"] = "oversized"
        small_client = sdk.GpuBoatsClient(
            f"http://127.0.0.1:{main_port}",
            "gb_super_secret",
            max_retry_seconds=0,
            max_response_bytes=128,
        )
        with pytest.raises(ValueError, match="max_response_bytes"):
            small_client.embeddings("ep-1", ["hi"])

        # 3. Non-retryable 503 closes underlying socket AND preserves readable body on re-raise
        mode["kind"] = "503_fatal"
        with pytest.raises(urllib.error.HTTPError) as e503:
            client.embeddings("ep-1", ["hi"])
        assert e503.value.code == 503
        body_replayed = e503.value.read().decode("utf-8")
        assert "ENDPOINT_FATAL" in body_replayed
    finally:
        main_srv.shutdown()
        main_srv.server_close()
        target_srv.shutdown()
        target_srv.server_close()

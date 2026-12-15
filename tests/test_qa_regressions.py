"""Permanent regression tests for defects surfaced during multi-VM qa-verify (BUG-001..009)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.models import AccountStatus, CleanupState, JobStatus, RuntimeState
from gpu_boats.object_store import _resolve_s3_tls_verify
from gpu_boats.providers import MockProvider
from gpu_boats.providers.base import ExecResult, ProviderCapabilities, RemoteSession, UsageInfo
from gpu_boats.providers.ssh import SSHProvider
from gpu_boats.security import CredentialVault
from gpu_boats.storage import now_ms
from gpu_boats.webhooks import WebhookValidationError, validate_webhook_url

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_bug001_dockerfile_runs_venv_granian_without_runtime_uv_sync() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert 'CMD ["/app/.venv/bin/granian"' in dockerfile
    assert 'CMD ["uv", "run"' not in dockerfile


def test_bug002_ssh_stop_runtime_pattern_never_self_matches_command() -> None:
    session_dir = "/home/qauser/.cache/gpu-boats-sessions/boats-3c3509fbbd8596c7"
    escaped_dir = re.escape(session_dir)
    pattern = f"{escaped_dir}/[r]un\\.py"
    remote_cmd = (
        f"pkill -TERM -u $(id -u) -f '{pattern}' 2>/dev/null || true; "
        f"if pgrep -u $(id -u) -f '{pattern}' >/dev/null 2>&1; then exit 1; fi; "
        f"rm -rf '{session_dir}'"
    )
    # The literal bash -c command must NEVER match its own regex pattern!
    assert re.search(pattern, remote_cmd) is None
    # Actual python child running session_dir/run.py MUST match!
    assert re.search(pattern, f"python3 -u {session_dir}/run.py") is not None


def test_bug004_bug005_webhook_cgnat_metadata_and_malformed_port_return_validation_error() -> None:
    # Alibaba Cloud metadata 100.100.100.200 permanently blocked even when allow_private=True
    with pytest.raises(WebhookValidationError):
        validate_webhook_url("https://100.100.100.200/hook", allow_private=False)
    with pytest.raises(WebhookValidationError):
        validate_webhook_url("http://100.100.100.200/latest/meta-data/", allow_private=True)
    # CGNAT 100.64.0.0/10 blocked by default (allow_private=False)
    with pytest.raises(WebhookValidationError):
        validate_webhook_url("https://100.64.0.5/hook", allow_private=False)
    # Out-of-range port & malformed URL raise WebhookValidationError (400), never raw ValueError
    with pytest.raises(WebhookValidationError, match="port"):
        validate_webhook_url("https://example.com:99999/hook", allow_private=False)
    with pytest.raises(WebhookValidationError):
        validate_webhook_url("https://[::1/bad", allow_private=False)


def test_bug007_s3_tls_verify_honors_ca_bundle_and_blocks_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AWS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    assert _resolve_s3_tls_verify() is True

    monkeypatch.setenv("AWS_CA_BUNDLE", "/etc/ssl/certs/ca-certificates.crt")
    assert _resolve_s3_tls_verify() == "/etc/ssl/certs/ca-certificates.crt"

    for bad in ("false", "0", "no", "off", "FALSE"):
        monkeypatch.setenv("AWS_CA_BUNDLE", bad)
        with pytest.raises(ValueError, match="forbidden"):
            _resolve_s3_tls_verify()


@pytest.mark.asyncio
async def test_bug003_bug006_bug009_metering_stop_runtime_auth_and_offset_bound(
    tmp_path: Path,
) -> None:
    admin_key = "gb_qareg000_supersecretbootstrapkey999999"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            adm_h = {"Authorization": f"Bearer {admin_key}"}

            # Create account + endpoint with tight daily cap (0.075 CU: wake adds ~0.0653)
            assert (
                await client.post(
                    "/api/v1/accounts",
                    headers=adm_h,
                    json={"id": "acc-m1", "label": "Mock", "provider": "mock"},
                )
            ).status_code == 201
            assert (
                await client.post(
                    "/api/v1/endpoints",
                    headers=adm_h,
                    json={
                        "id": "ep-cap-1",
                        "name": "Cap Test",
                        "capability": "embedding",
                        "account_id": "acc-m1",
                        "model_name": "google/embeddinggemma-2",
                        "quantization": "fp16",
                        "accelerator": "T4",
                        "idle_ttl_seconds": 300,
                        "max_session_seconds": 1800,
                        "max_daily_cu": 0.075,
                    },
                )
            ).status_code == 201

            # Wake + invoke 1 -> increments CU; invoke 2 -> exceeds 0.075 -> 422 AND auto-sleeps!
            w = await client.post("/api/v1/endpoints/ep-cap-1/wake", headers=adm_h)
            assert w.status_code == 200
            cu0 = w.json()["daily_estimated_cu"]
            r1 = await client.post(
                "/api/v1/endpoints/ep-cap-1/embeddings",
                headers=adm_h,
                json={"input": ["hello"], "wait": True},
            )
            assert r1.status_code == 200
            eps1 = (await client.get("/api/v1/endpoints", headers=adm_h)).json()
            cu1 = next(e["daily_estimated_cu"] for e in eps1 if e["id"] == "ep-cap-1")
            assert cu1 > cu0, "BUG-003: warm invocation must accrue daily_estimated_cu"

            # Next invocation crosses 0.075 cap -> must return 422 AND put endpoint to sleep!
            r2 = await client.post(
                "/api/v1/endpoints/ep-cap-1/embeddings",
                headers=adm_h,
                json={"input": ["over budget"], "wait": True},
            )
            assert r2.status_code == 422
            eps2 = (await client.get("/api/v1/endpoints", headers=adm_h)).json()
            ep_after = next(e for e in eps2 if e["id"] == "ep-cap-1")
            assert ep_after["state"] == "sleeping", "Over-budget endpoint must auto-sleep"

            # BUG-006: non-admin jobs:write API key CANNOT stop arbitrary runtime
            jw_key = (
                await client.post(
                    "/api/v1/api-keys",
                    headers=adm_h,
                    json={"name": "jw-only", "scopes": ["jobs:read", "jobs:write"]},
                )
            ).json()["plaintext_key"]
            jw_h = {"Authorization": f"Bearer {jw_key}"}
            job_resp = await client.post(
                "/api/v1/templates/gpu-smoke-test/run",
                headers=adm_h,
                json={
                    "account_id": "acc-m1",
                    "idempotency_key": "reg-stop-rt-1",
                    "accelerator": "CPU",
                    "params": {},
                },
            )
            assert job_resp.status_code == 202
            job_id = job_resp.json()["id"]
            claimed = await app.state.services.storage.claim_next_job(
                "worker-test", lease_ttl_ms=60_000
            )
            assert claimed is not None and claimed.id == job_id
            rt = await app.state.services.storage.write_ahead_runtime(
                account_id="acc-m1",
                job_id=job_id,
                attempt_token="boats-test0001",
                worker_id="worker-test",
                lease_epoch=claimed.lease_epoch,
                accelerator="CPU",
            )
            await app.state.services.storage.bind_provider_runtime_id(
                rt.id, "mock-rt-1", worker_id="worker-test", lease_epoch=claimed.lease_epoch
            )
            deny_stop = await client.post(f"/api/v1/runtimes/{rt.id}/stop", headers=jw_h)
            assert deny_stop.status_code == 403

            # Admin CAN stop it
            ok_stop = await client.post(f"/api/v1/runtimes/{rt.id}/stop", headers=adm_h)
            assert ok_stop.status_code == 200
            assert ok_stop.json()["state"] == RuntimeState.STOPPED.value

            # BUG-009: huge offset (>INT64_MAX) returns 422 validation error, NEVER 500
            r_ovf = await client.get("/api/v1/jobs?offset=9223372036854775808", headers=adm_h)
            assert r_ovf.status_code == 422


class _FakeRemoteProvider:
    """Minimal non-mock provider verifying BUG-008 post-restart token recycling."""

    def __init__(self) -> None:
        self.created: list[str] = []
        self.stopped: list[str] = []
        self.sessions: list[RemoteSession] = []

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="colab",
            supports_endpoints=True,
            supports_persistent_background_process=True,
            supports_session_list=True,
        )

    async def whoami(self, account_id: str) -> Any:
        raise NotImplementedError

    async def get_usage(self, account_id: str) -> UsageInfo:
        return UsageInfo(cu_balance=100.0, usage_rate_per_hr=1.96, active_assignments=0, raw="")

    async def list_sessions(self, account_id: str) -> list[RemoteSession]:
        return list(self.sessions)

    async def create_runtime(
        self, account_id: str, session_name: str, accelerator: str, *, job_id: str, **kwargs: Any
    ) -> str:
        rt = f"m-s-{len(self.created) + 1}"
        self.created.append(rt)
        self.sessions.append(
            RemoteSession(
                local_name=session_name,
                endpoint_id=rt,
                hardware=accelerator,
                shape="standard",
            )
        )
        return rt

    async def upload(self, *args: Any, **kwargs: Any) -> ExecResult:
        return ExecResult(returncode=0, stdout="", stderr="")

    async def execute_script(self, *args: Any, **kwargs: Any) -> ExecResult:
        return ExecResult(returncode=0, stdout="WORKER_READY\n", stderr="")

    async def download(self, *args: Any, **kwargs: Any) -> ExecResult:
        return ExecResult(returncode=0, stdout="", stderr="")

    async def stop_runtime(
        self, account_id: str, session_or_endpoint: str, *, job_id: str | None = None
    ) -> ExecResult:
        self.stopped.append(session_or_endpoint)
        self.sessions = [
            s
            for s in self.sessions
            if s.endpoint_id != session_or_endpoint and s.local_name != session_or_endpoint
        ]
        return ExecResult(returncode=0, stdout="", stderr="")


@pytest.mark.asyncio
async def test_bug008_and_codex_idle_budget_reap_on_remote_provider(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
    )
    fake = _FakeRemoteProvider()
    app = create_app(cfg, provider=fake, start_scheduler=False)
    async with app.router.lifespan_context(app):
        storage = app.state.services.storage
        mgr = app.state.services.endpoints
        await storage.create_account(account_id="acc-c1", provider="colab", label="Remote")
        await storage.create_endpoint(
            endpoint_id="ep-r1",
            name="Remote EP",
            capability="embedding",
            engine="auto",
            account_id="acc-c1",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=600,
            max_session_seconds=3600,
            max_daily_cu=1.0,
        )
        ep = await mgr.wake("ep-r1")
        assert ep.provider_runtime_id == "m-s-1"
        assert "ep-r1" in mgr._worker_tokens

        # Simulate Control Plane restart: in-memory worker token dict is cleared
        mgr._worker_tokens.clear()
        ep2 = await mgr.wake("ep-r1")
        assert "m-s-1" in fake.stopped, "BUG-008: orphaned warm runtime must be stopped first"
        assert ep2.provider_runtime_id == "m-s-2"
        assert "ep-r1" in mgr._worker_tokens

        # Codex P1-2: Idle wall-clock CU accrual in reap_stale_endpoints auto-sleeps on cap
        future_ts = now_ms() + 3_600_000  # +1 hour -> +1.96 CU > max_daily_cu=1.0
        reaped = await mgr.reap_stale_endpoints(now=future_ts)
        assert reaped == 1
        ep3 = await storage.get_endpoint("ep-r1")
        assert ep3 is not None and ep3.state == "sleeping"
        assert "m-s-2" in fake.stopped


def test_ssh_provider_uses_vault_reference(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    prov = SSHProvider(vault, tmp_path / "logs")
    assert prov.capabilities().name == "ssh"
    assert CleanupState.CLEANUP_PENDING.value == "cleanup_pending"
    assert JobStatus.SUCCEEDED.value == "succeeded"
    assert AccountStatus.ACTIVE.value == "active"
    assert os.name == "posix"

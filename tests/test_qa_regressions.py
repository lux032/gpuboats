"""Permanent regression tests for defects surfaced during multi-VM qa-verify (BUG-001..009)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.endpoints import EndpointError
from gpu_boats.models import (
    AccountStatus,
    CleanupState,
    EndpointEmbeddingsRequest,
    JobStatus,
    RuntimeState,
)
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
        async with AsyncClient(transport=transport, base_url="https://test") as client:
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

            # Wake + wall-clock metering (P2-09): immediate invoke does NOT charge phantom 10s fee;
            # after advancing wall clock so remaining cap < reserve, next invoke returns 422
            # without committing unexecuted reserve AND puts endpoint to sleep!
            w = await client.post("/api/v1/endpoints/ep-cap-1/wake", headers=adm_h)
            assert w.status_code == 200
            cu0 = w.json()["daily_estimated_cu"]
            assert cu0 >= 0.065, "Wake response must include startup CU immediately"
            r1 = await client.post(
                "/api/v1/endpoints/ep-cap-1/embeddings",
                headers=adm_h,
                json={"input": ["hello"], "wait": True},
            )
            assert r1.status_code == 200
            eps1 = (await client.get("/api/v1/endpoints", headers=adm_h)).json()
            cu1 = next(e["daily_estimated_cu"] for e in eps1 if e["id"] == "ep-cap-1")
            assert cu1 >= cu0 and (cu1 - cu0) < 0.002, (
                "Wall-clock metering must NOT add phantom 10s minimum per rapid request"
            )

            # Advance wall clock by 15s (~0.0082 CU -> ~0.0735/0.075, remaining < 10s reserve)
            await app.state.services.storage.atomic_accrue_idle_warm_cu(
                "ep-cap-1", rate_per_hr=1.96, now_ts=now_ms() + 15_000
            )
            eps_mid = (await client.get("/api/v1/endpoints", headers=adm_h)).json()
            cu_mid = next(e["daily_estimated_cu"] for e in eps_mid if e["id"] == "ep-cap-1")
            assert cu_mid > cu1

            # Next invocation cannot fit reserve -> 422 AND auto-sleeps without adding reserve CU
            r2 = await client.post(
                "/api/v1/endpoints/ep-cap-1/embeddings",
                headers=adm_h,
                json={"input": ["over budget"], "wait": True},
            )
            assert r2.status_code == 422
            eps2 = (await client.get("/api/v1/endpoints", headers=adm_h)).json()
            ep_after = next(e for e in eps2 if e["id"] == "ep-cap-1")
            assert ep_after["state"] == "sleeping", "Over-budget endpoint must auto-sleep"
            assert ep_after["daily_estimated_cu"] <= 0.075, (
                "Rejected over-budget request must not commit phantom reserve CU"
            )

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
                provider_mode="mock",
            )
            await app.state.services.storage.bind_provider_runtime_id(
                rt.id, "mock-rt-1", worker_id="worker-test", lease_epoch=claimed.lease_epoch
            )
            deny_stop = await client.post(f"/api/v1/runtimes/{rt.id}/stop", headers=jw_h)
            assert deny_stop.status_code == 403

            # Admin CAN stop it: while worker holds active lease, transitions to stopping
            # (single release owner, R-06/N-04); once lease expires, force-stops to stopped.
            ok_stop = await client.post(f"/api/v1/runtimes/{rt.id}/stop", headers=adm_h)
            assert ok_stop.status_code == 200
            assert ok_stop.json()["state"] == RuntimeState.STOPPING.value
            conn = app.state.services.storage._require_conn()
            await conn.execute(
                "UPDATE jobs SET lease_expires_at = ? WHERE id = ?",
                (now_ms() - 60_000, job_id),
            )
            await conn.commit()
            ok_stop2 = await client.post(f"/api/v1/runtimes/{rt.id}/stop", headers=adm_h)
            assert ok_stop2.status_code == 200
            assert ok_stop2.json()["state"] == RuntimeState.STOPPED.value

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

        # Simulate Control Plane restart with intact Vault: recovers token and preserves warm GPU
        mgr._worker_tokens.clear()
        ep_kept = await mgr.wake("ep-r1")
        assert ep_kept.provider_runtime_id == "m-s-1"
        assert "ep-r1" in mgr._worker_tokens

        # Simulate lost/corrupted Vault token too: orphaned warm runtime MUST be stopped first
        await mgr._delete_worker_token("ep-r1")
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


class _SlowInvokeRemoteProvider(_FakeRemoteProvider):
    """Remote provider that pauses during inference to test invoke vs sleep/reap races."""

    def __init__(self) -> None:
        super().__init__()
        self.inference_entered = asyncio.Event()
        self.allow_inference_finish = asyncio.Event()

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
        if "boot" not in job_id:
            self.inference_entered.set()
            await self.allow_inference_finish.wait()
        return ExecResult(returncode=0, stdout="WORKER_READY\n", stderr="")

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
        payload = json.dumps(
            {
                "model": "google/embeddinggemma-2",
                "data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }
        )
        await asyncio.to_thread(local_path.write_text, payload, "utf-8")
        return ExecResult(returncode=0, stdout="", stderr="")


@pytest.mark.asyncio
async def test_codex_budget_sleep_accrual_wake_cap_and_inflight_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gpu_boats.endpoints as ep_mod

    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
    )
    prov = _SlowInvokeRemoteProvider()
    app = create_app(cfg, provider=prov, start_scheduler=False)
    async with app.router.lifespan_context(app):
        storage = app.state.services.storage
        mgr = app.state.services.endpoints
        await storage.create_account(account_id="acc-c2", provider="colab", label="Remote")

        # 1a) Pre-wake rejects when min startup CU (T4 ~0.0653) exceeds max_daily_cu=0.05
        await storage.create_endpoint(
            endpoint_id="ep-tiny",
            name="Tiny Cap",
            capability="embedding",
            engine="auto",
            account_id="acc-c2",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=600,
            max_session_seconds=3600,
            max_daily_cu=0.05,
        )
        with pytest.raises(EndpointError) as exc_tiny:
            await mgr.wake("ep-tiny")
        assert exc_tiny.value.error_code == "BUDGET_EXCEEDED"
        assert prov.created == [], "Over-cap wake must never allocate a remote runtime"

        # 1b) Wall-clock slow startup exceeding cap immediately auto-sleeps runtime
        await storage.create_endpoint(
            endpoint_id="ep-slow-boot",
            name="Slow Boot",
            capability="embedding",
            engine="auto",
            account_id="acc-c2",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=600,
            max_session_seconds=3600,
            max_daily_cu=0.10,
        )
        base_now = now_ms()
        ticks = iter([base_now, base_now + 600_000])  # +10 min startup -> ~0.3267 CU > 0.10
        monkeypatch.setattr(ep_mod, "now_ms", lambda: next(ticks, base_now + 600_000))
        with pytest.raises(EndpointError) as exc_slow:
            await mgr.wake("ep-slow-boot")
        monkeypatch.setattr(ep_mod, "now_ms", now_ms)
        assert exc_slow.value.error_code == "BUDGET_EXCEEDED"
        slow_ep = await storage.get_endpoint("ep-slow-boot")
        assert slow_ep is not None and slow_ep.state == "sleeping"
        assert slow_ep.daily_estimated_cu > 0.30
        assert len(prov.created) == 1 and prov.stopped == [prov.created[0]]

        # 2) Manual sleep accrues elapsed wall-clock CU since last_health_at and blocks re-wake
        await storage.create_endpoint(
            endpoint_id="ep-sleep-bill",
            name="Sleep Bill",
            capability="embedding",
            engine="auto",
            account_id="acc-c2",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=600,
            max_session_seconds=3600,
            max_daily_cu=0.5,
        )
        warm_ep = await mgr.wake("ep-sleep-bill")
        assert warm_ep.daily_estimated_cu >= 0.065
        # Simulate 30 minutes of warm runtime (~0.98 CU on T4) before manual sleep
        thirty_min_ago = now_ms() - 1_800_000
        await storage.update_endpoint_state(
            "ep-sleep-bill",
            state="warm",
            warmed_at=thirty_min_ago,
            last_health_at=thirty_min_ago,
        )
        slept_ep = await mgr.sleep("ep-sleep-bill")
        assert slept_ep.state == "sleeping"
        assert slept_ep.daily_estimated_cu >= 1.0, (
            "Manual sleep must accrue elapsed warm wall-clock CU"
        )
        with pytest.raises(EndpointError) as exc_rewake:
            await mgr.wake("ep-sleep-bill")
        assert exc_rewake.value.error_code == "BUDGET_EXCEEDED"

        # 3) Concurrent inference vs reap_stale_endpoints and manual sleep never kills in-flight
        await storage.create_endpoint(
            endpoint_id="ep-race",
            name="Race Test",
            capability="embedding",
            engine="auto",
            account_id="acc-c2",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=60,
            max_session_seconds=1800,
            max_daily_cu=10.0,
        )
        w_race = await mgr.wake("ep-race")
        race_rt = w_race.provider_runtime_id
        assert race_rt is not None

        invoke_task = asyncio.create_task(
            mgr.invoke_embeddings(
                "ep-race",
                EndpointEmbeddingsRequest(input=["concurrent check"], wait=True),
            )
        )
        await asyncio.wait_for(prov.inference_entered.wait(), timeout=5.0)

        # Reaper running mid-inference MUST NOT stop the active runtime
        reaped = await mgr.reap_stale_endpoints(now=now_ms() + 7_200_000)
        assert reaped == 0
        assert race_rt not in prov.stopped

        # Manual sleep started mid-inference MUST wait until inference drains
        sleep_task = asyncio.create_task(mgr.sleep("ep-race"))
        await asyncio.sleep(0.05)
        assert not sleep_task.done()
        assert race_rt not in prov.stopped

        # Release inference -> inference succeeds cleanly AND sleep completes right after
        prov.allow_inference_finish.set()
        emb_resp = await asyncio.wait_for(invoke_task, timeout=5.0)
        assert len(emb_resp.data) == 1
        slept_race = await asyncio.wait_for(sleep_task, timeout=5.0)
        assert slept_race.state == "sleeping"
        assert race_rt in prov.stopped


class _CancelAndFailStopProvider(_FakeRemoteProvider):
    """Provider that pauses bootstrap for cancel testing and can fail stop_runtime."""

    def __init__(self) -> None:
        super().__init__()
        self.boot_entered = asyncio.Event()
        self.fail_stop = False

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
            self.boot_entered.set()
            await asyncio.sleep(30)
        return ExecResult(returncode=0, stdout="WORKER_READY\n", stderr="")

    async def stop_runtime(
        self, account_id: str, session_or_endpoint: str, *, job_id: str | None = None
    ) -> ExecResult:
        if self.fail_stop:
            return ExecResult(returncode=1, stdout="", stderr="simulated stop failure")
        return await super().stop_runtime(account_id, session_or_endpoint, job_id=job_id)


@pytest.mark.asyncio
async def test_codex_gate3_wake_cancel_rollback_orphan_warming_and_error_billing(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
    )
    prov = _CancelAndFailStopProvider()
    app = create_app(cfg, provider=prov, start_scheduler=False)
    async with app.router.lifespan_context(app):
        storage = app.state.services.storage
        mgr = app.state.services.endpoints
        await storage.create_account(account_id="acc-c3", provider="colab", label="Remote3")

        # 1) Cancelling wake() mid-bootstrap rolls back created runtime instead of leaving warming
        await storage.create_endpoint(
            endpoint_id="ep-cancel",
            name="Cancel Wake",
            capability="embedding",
            engine="auto",
            account_id="acc-c3",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=1800,
            max_daily_cu=5.0,
        )
        wake_task = asyncio.create_task(mgr.wake("ep-cancel"))
        await asyncio.wait_for(prov.boot_entered.wait(), timeout=5.0)
        wake_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wake_task
        assert prov.created == ["m-s-1"]
        assert prov.stopped == ["m-s-1"], "Cancelled wake must fail-closed stop created runtime"
        ep_c = await storage.get_endpoint("ep-cancel")
        assert ep_c is not None and ep_c.state == "error" and ep_c.provider_runtime_id is None

        # 2) Orphaned 'warming' row in DB is reaped even with default include_warming=False
        await storage.update_endpoint_state(
            "ep-cancel",
            state="warming",
            provider_runtime_id="m-s-orphan",
            session_name="ep-orphan-sess",
            last_health_at=now_ms() - 600_000,
        )
        reaped_orphan = await mgr.reap_stale_endpoints(include_warming=False)
        assert reaped_orphan == 1
        assert "m-s-orphan" in prov.stopped

        # 3) Failed stop leaves 'error' with runtime ID; subsequent retry MUST accrue elapsed CU
        await storage.update_endpoint_state(
            "ep-cancel",
            state="warm",
            provider_runtime_id="m-s-stuck",
            session_name="ep-stuck-sess",
            warmed_at=now_ms(),
            last_health_at=now_ms(),
        )
        prov.fail_stop = True
        with pytest.raises(EndpointError) as exc_stop:
            await mgr.sleep("ep-cancel")
        assert exc_stop.value.error_code == "ENDPOINT_CLEANUP_UNKNOWN"
        ep_err = await storage.get_endpoint("ep-cancel")
        assert ep_err is not None and ep_err.state == "error"
        cu_at_err = ep_err.daily_estimated_cu

        # Simulate +30 min while runtime stays unreleased in 'error'; reaper retry accrues CU!
        future_ts = now_ms() + 1_800_000
        await mgr.reap_stale_endpoints(now=future_ts)
        ep_err2 = await storage.get_endpoint("ep-cancel")
        assert ep_err2 is not None
        assert ep_err2.daily_estimated_cu > cu_at_err + 0.9, (
            "Unreleased 'error' runtime must keep accruing wall-clock CU across retries"
        )


@pytest.mark.asyncio
async def test_codex_gate3_ssh_concurrent_execute_script_isolation_and_cleanup_regex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    vault.save_account_secret_json(
        "acc-ssh-conc",
        "ssh",
        {
            "host": "10.20.0.93",
            "user": "qauser",
            "port": 22,
            "private_key_pem": (
                "-----BEGIN OPENSSH PRIVATE KEY-----\ntest\n-----END OPENSSH PRIVATE KEY-----\n"
            ),
            "known_hosts": "10.20.0.93 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey",
            "remote_root": "/home/qauser/.cache/gpu-boats-sessions",
            "python_bin": "python3",
        },
    )
    prov = SSHProvider(vault, tmp_path / "logs")
    uploaded_names: list[str] = []
    ssh_cmds: list[str] = []

    async def fake_upload(
        account_id: str,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        job_id: str,
        _allow_exec_dir: bool = False,
    ) -> ExecResult:
        uploaded_names.append(remote_path)
        return ExecResult(returncode=0, stdout="", stderr="")

    async def fake_run_ssh(
        account_id: str,
        remote_cmd: str,
        *,
        job_id: str | None = None,
        timeout_seconds: int = 300,
        cancel_event: asyncio.Event | None = None,
        extra_secrets: Any = None,
        stdin_bytes: bytes | None = None,
    ) -> ExecResult:
        ssh_cmds.append(remote_cmd)
        return ExecResult(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(prov, "upload", fake_upload)
    monkeypatch.setattr(prov, "_run_ssh", fake_run_ssh)

    script_a = tmp_path / "a.py"
    script_b = tmp_path / "b.py"
    await asyncio.to_thread(script_a.write_text, "print('a')\n", "utf-8")
    await asyncio.to_thread(script_b.write_text, "print('b')\n", "utf-8")

    r1, r2 = await asyncio.gather(
        prov.execute_script("acc-ssh-conc", "ep-sess-1", script_a, job_id="req-1"),
        prov.execute_script("acc-ssh-conc", "ep-sess-1", script_b, job_id="req-2"),
    )
    assert r1.returncode == 0 and r2.returncode == 0
    assert len(uploaded_names) == 2 and uploaded_names[0] != uploaded_names[1]
    assert all(re.match(r"^\.gb_exec/run-[0-9a-f]{12}\.py$", n) for n in uploaded_names)
    assert len(ssh_cmds) == 2 and ssh_cmds[0] != ssh_cmds[1]
    assert ".pgids/ep-sess-1/" in ssh_cmds[0] and ".pgids/ep-sess-1/" in ssh_cmds[1]

    # Real Linux process lifecycle verification for stop_runtime script using a SYMLINKED + '/./'
    # unnormalized session path (proving realpath canonicalization matches /proc/<pid>/cwd):
    # 1) Stubborn SIGTERM-ignoring process + scrubbed-env setsid grandchild under /sessions/abc
    # 2) Sibling process under /sessions/abc2 (prefix collision & reused-PGID test)
    real_sessions = tmp_path / "real_sessions"
    sess_abc = real_sessions / "abc"
    sess_abc2 = real_sessions / "abc2"
    link_root = tmp_path / "sym_sessions"
    pgid_dir = real_sessions / ".pgids" / "abc"
    pgid_legacy = real_sessions / ".pgids" / "abc.pgid"
    await asyncio.to_thread(sess_abc.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(sess_abc2.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(pgid_dir.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(link_root.symlink_to, real_sessions)
    unnormalized_abc = f"{link_root}/./abc"

    grandchild_pid_file = tmp_path / "gc.pid"
    gc_snippet = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    )
    stubborn_code = (
        "import os, pathlib, signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "gc = subprocess.Popen(\n"
        f"    [sys.executable, '-c', {gc_snippet!r}],\n"
        "    env={},  # Scrubbed environment: must still be caught via /proc/<pid>/cwd!\n"
        f"    cwd={str(sess_abc)!r},\n"
        "    start_new_session=True,\n"
        ")\n"
        f"pathlib.Path({str(grandchild_pid_file)!r}).write_text(str(gc.pid), encoding='utf-8')\n"
        "time.sleep(60)\n"
    )
    env_abc = {**os.environ, "GPUBOATS_WORKDIR": str(sess_abc)}
    env_abc2 = {**os.environ, "GPUBOATS_WORKDIR": str(sess_abc2)}
    proc_abc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        stubborn_code,
        env=env_abc,
        cwd=str(sess_abc),
        start_new_session=True,
    )
    proc_abc2 = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import time; time.sleep(60)",
        env=env_abc2,
        cwd=str(sess_abc2),
        start_new_session=True,
    )
    try:
        # Wait for detached grandchild PID file to appear
        for _ in range(50):
            if grandchild_pid_file.exists():
                break
            await asyncio.sleep(0.05)
        gc_pid = int((await asyncio.to_thread(grandchild_pid_file.read_text, "utf-8")).strip())
        # Poison pgid_legacy with sibling abc2's PGID to simulate OS PGID reuse!
        await asyncio.to_thread(pgid_legacy.write_text, str(os.getpgid(proc_abc2.pid)), "utf-8")

        stop_script = SSHProvider._build_stop_python_script()
        killer = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            stop_script,
            unnormalized_abc,
            str(pgid_dir),
            str(pgid_legacy),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _out, err = await asyncio.wait_for(killer.communicate(), timeout=15)
        assert killer.returncode == 0, err.decode("utf-8", errors="replace")
        assert await asyncio.wait_for(proc_abc.wait(), timeout=2) != 0
        # Detached SIGTERM-ignoring grandchild must also be dead!
        with pytest.raises(ProcessLookupError):
            os.kill(gc_pid, 0)
        # Sibling under /sessions/abc2 MUST still be alive (no prefix collision or PGID reuse kill)
        assert proc_abc2.returncode is None, "Sibling /sessions/abc2 must NOT be terminated!"
        assert not sess_abc.exists(), "/sessions/abc directory must be removed"
        assert sess_abc2.exists(), "/sessions/abc2 directory must remain intact"

        # Also verify fallback path when pidfd_open returns ENOSYS (older kernel / seccomp sandbox)
        sess_fb = real_sessions / "fb"
        await asyncio.to_thread(sess_fb.mkdir, parents=True, exist_ok=True)
        proc_fb = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import time; time.sleep(60)",
            env={**os.environ, "GPUBOATS_WORKDIR": str(sess_fb)},
            cwd=str(sess_fb),
            start_new_session=True,
        )
        try:
            enosys_wrapper = (
                "import errno, os\n"
                "def _deny(*_a, **_k):\n"
                "    raise OSError(errno.ENOSYS, 'blocked')\n"
                "os.pidfd_open = _deny\n" + stop_script
            )
            killer_fb = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                enosys_wrapper,
                str(sess_fb),
                str(real_sessions / ".pgids" / "fb"),
                str(real_sessions / ".pgids" / "fb.pgid"),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _o2, err2 = await asyncio.wait_for(killer_fb.communicate(), timeout=15)
            assert killer_fb.returncode == 0, err2.decode("utf-8", errors="replace")
            assert await asyncio.wait_for(proc_fb.wait(), timeout=2) != 0
            assert not sess_fb.exists()

            # Verify unexpected pidfd_open probe error (e.g. EMFILE) fails closed (rc=1)
            emfile_wrapper = (
                "import errno, os\n"
                "def _fail_emfile(*_a, **_k):\n"
                "    raise OSError(errno.EMFILE, 'too many open files')\n"
                "os.pidfd_open = _fail_emfile\n" + stop_script
            )
            killer_em = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                emfile_wrapper,
                str(sess_fb),
                str(real_sessions / ".pgids" / "fb"),
                str(real_sessions / ".pgids" / "fb.pgid"),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _o3, err3 = await asyncio.wait_for(killer_em.communicate(), timeout=10)
            assert killer_em.returncode == 1
            assert b"PIDFD_PROBE_FAILED" in err3

            # Verify EPERM when signalling a matched process fails closed (never reports success)
            sess_eperm = real_sessions / "eperm"
            await asyncio.to_thread(sess_eperm.mkdir, parents=True, exist_ok=True)
            proc_ep = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                "import time; time.sleep(60)",
                env={**os.environ, "GPUBOATS_WORKDIR": str(sess_eperm)},
                cwd=str(sess_eperm),
                start_new_session=True,
            )
            try:
                eperm_wrapper = (
                    "import errno, os, signal\n"
                    "def _deny_sig(*_a, **_k):\n"
                    "    raise OSError(errno.EPERM, 'denied')\n"
                    "signal.pidfd_send_signal = _deny_sig\n"
                    "os.kill = _deny_sig\n" + stop_script
                )
                killer_ep = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-c",
                    eperm_wrapper,
                    str(sess_eperm),
                    str(real_sessions / ".pgids" / "eperm"),
                    str(real_sessions / ".pgids" / "eperm.pgid"),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                _o4, err4 = await asyncio.wait_for(killer_ep.communicate(), timeout=10)
                assert killer_ep.returncode == 1
                assert b"SIGNAL_FAILED" in err4
                assert sess_eperm.exists(), "Must not delete session_dir when signalling fails"
            finally:
                if proc_ep.returncode is None:
                    proc_ep.kill()
                    await proc_ep.wait()
        finally:
            if proc_fb.returncode is None:
                proc_fb.kill()
                await proc_fb.wait()
    finally:
        for p in (proc_abc, proc_abc2):
            if p.returncode is None:
                p.kill()
                await p.wait()


@pytest.mark.asyncio
async def test_codex_gate4_utc_midnight_split_and_atomic_wake_finalize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gpu_boats.endpoints as ep_mod

    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app.router.lifespan_context(app):
        storage = app.state.services.storage
        mgr = app.state.services.endpoints
        await storage.create_account(account_id="acc-utc", provider="mock", label="UTC")
        await storage.create_endpoint(
            endpoint_id="ep-utc",
            name="UTC Rollover",
            capability="embedding",
            engine="auto",
            account_id="acc-utc",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=900,
            max_session_seconds=3600,
            max_daily_cu=3.0,
        )
        # 1) Cross-UTC-midnight wake startup (23:30 UTC -> 00:30 UTC next day):
        #    MUST charge ONLY 0.5h (~0.98 CU) to new day, NOT 1.0h (~1.96 CU)!
        day1_2330 = 1797377400 * 1000  # 2026-12-15T23:30:00Z
        day2_0030 = day1_2330 + 3_600_000  # 2026-12-16T00:30:00Z
        ticks = iter([day1_2330, day2_0030])
        monkeypatch.setattr(ep_mod, "now_ms", lambda: next(ticks, day2_0030))
        w_cross = await mgr.wake("ep-utc")
        monkeypatch.setattr(ep_mod, "now_ms", now_ms)
        assert w_cross.state == "warm"
        assert w_cross.daily_estimated_cu == pytest.approx(0.98, abs=0.02)

        # 2) Post-commit cancellation inside atomic_finalize_endpoint_wake must NOT double-charge
        #    (uses a dedicated fresh endpoint so zero date coupling with step 1 or wall clock)
        await storage.create_endpoint(
            endpoint_id="ep-cancel-commit",
            name="Cancel Commit",
            capability="embedding",
            engine="auto",
            account_id="acc-utc",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=900,
            max_session_seconds=3600,
            max_daily_cu=3.0,
        )
        await mgr.sleep("ep-utc")
        orig_get = storage.get_endpoint
        cancel_once = True

        async def cancel_after_commit(eid: str) -> Any:
            nonlocal cancel_once
            res = await orig_get(eid)
            if (
                cancel_once
                and eid == "ep-cancel-commit"
                and res is not None
                and res.state == "warm"
            ):
                cancel_once = False
                raise asyncio.CancelledError
            return res

        monkeypatch.setattr(storage, "get_endpoint", cancel_after_commit)
        with pytest.raises(asyncio.CancelledError):
            await mgr.wake("ep-cancel-commit")
        monkeypatch.setattr(storage, "get_endpoint", orig_get)
        ep_after_c = await storage.get_endpoint("ep-cancel-commit")
        assert ep_after_c is not None and ep_after_c.state == "error"
        assert ep_after_c.provider_runtime_id is None
        # Exactly one T4 min startup fee (~0.0653 CU) recorded (no double-bill)
        assert ep_after_c.daily_estimated_cu == pytest.approx(0.0653, abs=0.005)

        # 3) Future UTC midnight split (23:00 -> 01:00 UTC next day: 2h total, 1h in new day)
        future_day_start = ((now_ms() // 86_400_000) + 10) * 86_400_000
        day1_23h = future_day_start + 23 * 3_600_000
        day2_01h = day1_23h + 7_200_000
        ep = await storage.atomic_finalize_endpoint_wake(
            "ep-utc",
            provider_runtime_id="mock-rt-utc",
            session_name="ep-utc-sess",
            startup_cu=0.0653,
            now_ts=day1_23h,
        )
        assert ep is not None
        assert ep.state == "warm"
        assert ep.daily_estimated_cu == pytest.approx(0.0653, abs=1e-4)
        assert ep.last_health_at == day1_23h

        # Accrue across UTC midnight -> new day must receive ONLY 1.0h (~1.96 CU), NOT 2.0h (~3.92)
        exhausted, used_day2, _cap = await storage.atomic_accrue_idle_warm_cu(
            "ep-utc", rate_per_hr=1.96, now_ts=day2_01h
        )
        assert not exhausted
        assert used_day2 == pytest.approx(1.96, abs=0.02)

        # Also verify atomic_touch_and_meter_warm_endpoint splits across midnight identically
        # (use a dedicated fresh endpoint so P1-12 monotonic UTC date guard is never violated)
        await storage.create_endpoint(
            endpoint_id="ep-utc-touch",
            name="UTC Rollover Touch",
            capability="embedding",
            engine="auto",
            account_id="acc-utc",
            model_name="google/embeddinggemma-2",
            model_revision=None,
            quantization="fp16",
            accelerator="T4",
            idle_ttl_seconds=900,
            max_session_seconds=3600,
            max_daily_cu=3.0,
        )
        ep2 = await storage.atomic_finalize_endpoint_wake(
            "ep-utc-touch",
            provider_runtime_id="mock-rt-utc-2",
            session_name="ep-utc-sess-2",
            startup_cu=0.0,
            now_ts=day1_23h,
        )
        assert ep2 is not None
        st, used_touch, _cap2 = await storage.atomic_touch_and_meter_warm_endpoint(
            "ep-utc-touch",
            expected_runtime_id="mock-rt-utc-2",
            rate_per_hr=1.96,
            min_delta_cu=0.005,
            now_ts=day2_01h,
        )
        assert st == "ok"
        assert used_touch == pytest.approx(1.96, abs=0.02)

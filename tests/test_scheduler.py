"""Scheduler, bounded cancel, and orphan reconciler fault-injection tests."""

from __future__ import annotations

import asyncio
from pathlib import Path

from gpu_boats.config import Settings
from gpu_boats.models import AccountStatus, CleanupState, JobStatus
from gpu_boats.providers.mock import MockProvider
from gpu_boats.scheduler import Scheduler
from gpu_boats.storage import Storage


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "shm",
        provider_mode="mock",
        heartbeat_interval_seconds=0.05,
        lease_ttl_ms=5_000,
    )


async def test_full_job_lifecycle_mock(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        await storage.create_account(account_id="acc-1", provider="colab", label="Primary")
        provider = MockProvider(cfg.log_dir)
        scheduler = Scheduler(cfg, storage, provider)

        job, created = await storage.submit_job(
            account_id="acc-1",
            idempotency_key="job-001",
            payload={"accelerator": "CPU", "script_content": "print('hi')", "env_vars": {}},
            provider_mode="mock",
        )
        assert created is True
        assert await scheduler.process_one_job() is True

        done = await storage.get_job(job.id)
        assert done is not None
        assert done.status == JobStatus.SUCCEEDED
        assert done.runtime_cleanup_state == CleanupState.RELEASED
        assert await provider.list_sessions("acc-1") == []
    finally:
        await storage.close()


async def test_cancel_during_execution_releases_runtime(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        await storage.create_account(account_id="acc-1", provider="colab", label="Primary")
        provider = MockProvider(cfg.log_dir, create_delay=0.01, exec_delay=2.0)
        scheduler = Scheduler(cfg, storage, provider)

        job, _ = await storage.submit_job(
            account_id="acc-1",
            idempotency_key="cancel-001",
            payload={"accelerator": "T4", "script_content": "import time; time.sleep(10)"},
            provider_mode="mock",
        )
        run_task = asyncio.create_task(scheduler.process_one_job())
        await asyncio.sleep(0.08)
        await storage.request_cancel(job.id)
        scheduler.notify_cancel(job.id)
        await run_task

        after = await storage.get_job(job.id)
        assert after is not None
        assert after.status == JobStatus.CANCELLED
        assert after.runtime_cleanup_state == CleanupState.RELEASED
        assert await provider.list_sessions("acc-1") == []
    finally:
        await storage.close()


async def test_unconfirmed_stop_freezes_account(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        await storage.create_account(account_id="acc-1", provider="colab", label="Primary")
        provider = MockProvider(cfg.log_dir, fail_stop=True)
        scheduler = Scheduler(cfg, storage, provider)

        job, _ = await storage.submit_job(
            account_id="acc-1",
            idempotency_key="stop-fail-001",
            payload={"accelerator": "T4", "script_content": "print(1)"},
            provider_mode="mock",
        )
        await scheduler.process_one_job()

        after = await storage.get_job(job.id)
        assert after is not None
        assert after.status == JobStatus.FAILED
        assert after.runtime_cleanup_state == CleanupState.CLEANUP_UNKNOWN
        acc = await storage.get_account("acc-1")
        assert acc is not None
        assert acc.status == AccountStatus.FROZEN
    finally:
        await storage.close()


async def test_reconcile_ambiguous_remote_session_does_not_kill_and_freezes_account(
    tmp_path: Path,
) -> None:
    cfg = _make_settings(tmp_path)
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        await storage.create_account(account_id="acc-1", provider="colab", label="Primary")
        provider = MockProvider(cfg.log_dir)
        # External user session with unknown local_name (`[?]`)
        provider.inject_external_session("acc-1", "m-s-external-user-999", local_name=None)
        scheduler = Scheduler(cfg, storage, provider)

        job, _ = await storage.submit_job(
            account_id="acc-1",
            idempotency_key="crash-creating-001",
            payload={"accelerator": "T4", "script_content": "print(1)"},
            provider_mode="mock",
        )
        claimed = await storage.claim_next_job("dead-worker", lease_ttl_ms=5_000)
        assert claimed is not None
        # Write-ahead runtime with NO provider_runtime_id yet (simulates crash during `colab new`)
        await storage.write_ahead_runtime(
            account_id="acc-1",
            job_id=job.id,
            attempt_token="casa-deadbeef01020304",
            worker_id="dead-worker",
            lease_epoch=claimed.lease_epoch,
            accelerator="T4",
        )
        # Force lease expiration in DB to simulate SIGKILL + TTL elapsed
        conn = storage._require_conn()
        await conn.execute(
            "UPDATE jobs SET lease_expires_at = 1 WHERE id = ?",
            (job.id,),
        )
        await conn.commit()

        # Expired worker heartbeat must fail (cannot renew expired lease)
        assert await storage.heartbeat(job.id, "dead-worker", claimed.lease_epoch) is False

        reconciled = await scheduler.reconcile_once()
        assert reconciled == [job.id]

        # Must NOT kill external `[?]` session; must mark cleanup_unknown and freeze account
        remaining = await provider.list_sessions("acc-1")
        assert len(remaining) == 1
        assert remaining[0].endpoint_id == "m-s-external-user-999"

        after = await storage.get_job(job.id)
        assert after is not None
        assert after.status == JobStatus.INTERRUPTED
        assert after.runtime_cleanup_state == CleanupState.CLEANUP_UNKNOWN
        acc = await storage.get_account("acc-1")
        assert acc is not None
        assert acc.status == AccountStatus.FROZEN
    finally:
        await storage.close()

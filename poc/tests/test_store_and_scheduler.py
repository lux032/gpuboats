"""Gate 2 & security verification suite: pyturso vs aiosqlite."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from colab_poc.credentials import CredentialVault, LogSanitizer
from colab_poc.store import BackendName, IdempotencyConflictError, JobStore, now_ms

BACKENDS: list[BackendName] = ["pyturso", "aiosqlite"]


@pytest.mark.parametrize("backend", BACKENDS)
async def test_idempotency_and_conflict(tmp_path: Path, backend: BackendName) -> None:
    store = JobStore(tmp_path / f"{backend}.db", backend)
    await store.open()
    try:
        await store.ensure_account("acc-1", "colab", "default")
        results = await asyncio.gather(
            *[
                store.submit_job(
                    account_id="acc-1",
                    idempotency_key="idem-001",
                    payload={"script": "smoke.py", "gpu": "T4"},
                )
                for _ in range(5)
            ]
        )
        ids = {r[0] for r in results}
        created_count = sum(1 for _, created in results if created)
        assert len(ids) == 1
        assert created_count == 1

        with pytest.raises(IdempotencyConflictError):
            await store.submit_job(
                account_id="acc-1",
                idempotency_key="idem-001",
                payload={"script": "other.py", "gpu": "L4"},
            )
    finally:
        await store.close()


@pytest.mark.parametrize("backend", BACKENDS)
async def test_atomic_claim_and_fencing_epoch(tmp_path: Path, backend: BackendName) -> None:
    store = JobStore(tmp_path / f"{backend}.db", backend)
    await store.open()
    try:
        await store.ensure_account("acc-1", "colab", "default")
        job_id, _ = await store.submit_job(
            account_id="acc-1",
            idempotency_key="claim-001",
            payload={"script": "test.py"},
        )
        claimed = await asyncio.gather(
            *[store.claim_next_job(f"worker-{i}", lease_ttl_ms=5_000) for i in range(10)]
        )
        winners = [c for c in claimed if c is not None]
        assert len(winners) == 1
        winner = winners[0]
        assert winner.id == job_id
        assert winner.lease_epoch == 1
        assert winner.lease_owner is not None

        assert await store.heartbeat(job_id, winner.lease_owner, lease_epoch=1) is True
        assert await store.heartbeat(job_id, winner.lease_owner, lease_epoch=0) is False
        assert await store.heartbeat(job_id, "wrong-worker", lease_epoch=1) is False
    finally:
        await store.close()


@pytest.mark.parametrize("backend", BACKENDS)
async def test_check_invariant_succeeded_requires_released(
    tmp_path: Path, backend: BackendName
) -> None:
    store = JobStore(tmp_path / f"{backend}.db", backend)
    await store.open()
    try:
        await store.ensure_account("acc-1", "colab", "default")
        job_id, _ = await store.submit_job(
            account_id="acc-1",
            idempotency_key="inv-001",
            payload={"script": "test.py"},
        )
        claimed = await store.claim_next_job("w-1")
        assert claimed is not None
        await store.write_ahead_runtime(
            account_id="acc-1",
            job_id=job_id,
            attempt_token="tok-1",
            lease_epoch=claimed.lease_epoch,
            accelerator="CPU",
        )
        with pytest.raises(Exception):  # noqa: B017
            await store.update_status(
                job_id, status="succeeded", runtime_cleanup_state="active"
            )
        ok = await store.update_status(
            job_id, status="succeeded", runtime_cleanup_state="released"
        )
        assert ok is True
    finally:
        await store.close()


@pytest.mark.parametrize("backend", BACKENDS)
async def test_cancel_and_crash_reconciliation(tmp_path: Path, backend: BackendName) -> None:
    store = JobStore(tmp_path / f"{backend}.db", backend)
    await store.open()
    try:
        await store.ensure_account("acc-1", "colab", "default")
        j_cancel, _ = await store.submit_job(
            account_id="acc-1", idempotency_key="can-1", payload={"n": 1}
        )
        assert await store.request_cancel(j_cancel) is True
        assert await store.claim_next_job("w-1") is None

        j_crash, _ = await store.submit_job(
            account_id="acc-1", idempotency_key="crash-1", payload={"n": 2}
        )
        claimed = await store.claim_next_job("w-dead", lease_ttl_ms=10)
        assert claimed is not None
        await store.write_ahead_runtime(
            account_id="acc-1",
            job_id=j_crash,
            attempt_token="tok-crash",
            lease_epoch=claimed.lease_epoch,
            accelerator="CPU",
        )
        reconciled = await store.reconcile_expired_leases(current_ms=now_ms() + 1000)
        assert reconciled == [j_crash]
        after = await store.get_job(j_crash)
        assert after is not None
        assert after.status == "interrupted"
        assert after.runtime_cleanup_state == "orphan_suspected"
    finally:
        await store.close()


@pytest.mark.parametrize("backend", BACKENDS)
async def test_concurrent_20_readers_2_writers(tmp_path: Path, backend: BackendName) -> None:
    store = JobStore(tmp_path / f"{backend}.db", backend)
    await store.open()
    try:
        await store.ensure_account("acc-1", "colab", "default")
        t0 = time.perf_counter()

        async def writer(wid: int) -> None:
            for i in range(25):
                jid, _ = await store.submit_job(
                    account_id="acc-1",
                    idempotency_key=f"stress-{wid}-{i}",
                    payload={"w": wid, "i": i},
                )
                await store.append_event(jid, "submitted", {"w": wid, "i": i})

        async def reader() -> None:
            for _ in range(20):
                await store.list_jobs(limit=20)

        await asyncio.gather(
            writer(1),
            writer(2),
            *[reader() for _ in range(20)],
        )
        elapsed = time.perf_counter() - t0
        jobs = await store.list_jobs(limit=100)
        assert len(jobs) == 50
        print(f"[{backend}] 20 readers + 2 writers (50 jobs + 50 events): {elapsed:.3f}s")
    finally:
        await store.close()


def test_credential_vault_sweep_and_sanitizer(tmp_path: Path) -> None:
    run_root = tmp_path / "shm_sim"
    vault = CredentialVault(
        vault_dir=tmp_path / "vault",
        master_key_path=tmp_path / "master.key",
        run_root=run_root,
    )
    fake_secret = "1//0gFakeRefreshTokenSecretValue1234567890"
    with vault.isolated_env("acc-1") as (run_dir, env):
        cfg = Path(env["XDG_DATA_HOME"]) / "python_keyring" / "keyring_pass.cfg"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(f"[colab]\ntoken = {fake_secret}\n", encoding="utf-8")
        assert run_dir.exists()

    # After context exit, run_dir is wiped and encrypted blob exists
    assert list(run_root.iterdir()) == []
    blob = (tmp_path / "vault" / "acc-1.keyring.enc").read_bytes()
    assert fake_secret.encode() not in blob

    # Simulate SIGKILL leftover dir in run_root -> startup sweep must remove it
    stale = run_root / "acc-1-99999-deadbeef"
    stale.mkdir(parents=True)
    (stale / "leak.cfg").write_text(fake_secret, encoding="utf-8")
    assert vault.cleanup_stale_run_dirs() == 1
    assert list(run_root.iterdir()) == []

    # Streaming sanitizer must redact tokens before disk write
    san = LogSanitizer(extra_secrets=[fake_secret])
    cleaned = san.sanitize_line(
        f"Authorization: Bearer ya29.abcXYZ123 refresh_token={fake_secret}"
    )
    assert "ya29." not in cleaned
    assert fake_secret not in cleaned
    assert "[REDACTED]" in cleaned

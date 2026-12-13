"""Single-table async job store & scheduler supporting local pyturso and aiosqlite."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import aiosqlite
import turso.aio

BackendName = Literal["pyturso", "aiosqlite"]

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS accounts (
    id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    label TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(id),
    idempotency_key TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    template_name TEXT,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN (
        'queued','provisioning','uploading','running','downloading',
        'stopping','succeeded','failed','cancel_requested','cancelled',
        'interrupted','unknown'
    )),
    runtime_id TEXT,
    runtime_cleanup_state TEXT NOT NULL DEFAULT 'none' CHECK(runtime_cleanup_state IN (
        'none','active','released','orphan_suspected'
    )),
    attempt INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 2,
    lease_owner TEXT,
    lease_epoch INTEGER NOT NULL DEFAULT 0,
    lease_expires_at INTEGER,
    timeout_seconds INTEGER NOT NULL,
    max_cu_budget REAL NOT NULL,
    estimated_cu REAL NOT NULL DEFAULT 0.0,
    error_code TEXT,
    error_message TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    started_at INTEGER,
    finished_at INTEGER,
    UNIQUE(account_id, idempotency_key),
    CHECK(status != 'succeeded' OR runtime_cleanup_state = 'released')
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at);

CREATE TABLE IF NOT EXISTS runtimes (
    id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(id),
    job_id TEXT,
    attempt_token TEXT NOT NULL UNIQUE,
    provider_runtime_id TEXT,
    lease_epoch INTEGER NOT NULL DEFAULT 0,
    accelerator TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN (
        'creating','active','stopping','stopped','orphan','unknown'
    )),
    created_at INTEGER NOT NULL,
    last_seen_at INTEGER NOT NULL,
    stopped_at INTEGER,
    UNIQUE(account_id, provider_runtime_id)
);

CREATE TABLE IF NOT EXISTS job_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    detail_json TEXT NOT NULL CHECK(length(detail_json) <= 4096),
    created_at INTEGER NOT NULL
);
"""


def now_ms() -> int:
    return int(time.time() * 1000)


def new_id() -> str:
    return str(uuid.uuid4())


def hash_payload(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class IdempotencyConflictError(Exception):
    """Raised when an idempotency key is reused with a different payload."""


@dataclass(slots=True)
class JobRecord:
    id: str
    account_id: str
    idempotency_key: str
    payload_hash: str
    status: str
    runtime_id: str | None
    runtime_cleanup_state: str
    attempt: int
    lease_owner: str | None
    lease_epoch: int
    lease_expires_at: int | None


class JobStore:
    """Unified async store for comparing local pyturso vs aiosqlite."""

    def __init__(self, db_path: Path, backend: BackendName) -> None:
        self.db_path = db_path
        self.backend: BackendName = backend
        self._conn: Any = None
        self._write_lock = asyncio.Lock()

    async def open(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "pyturso":
            self._conn = await turso.aio.connect(str(self.db_path))
            await self._conn.executescript(SCHEMA_SQL)
            await self._conn.commit()
        else:
            self._conn = await aiosqlite.connect(str(self.db_path))
            await self._conn.execute("PRAGMA journal_mode=WAL;")
            await self._conn.execute("PRAGMA busy_timeout=5000;")
            await self._conn.execute("PRAGMA foreign_keys=ON;")
            await self._conn.executescript(SCHEMA_SQL)
            await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def ensure_account(self, account_id: str, provider: str, label: str) -> None:
        async with self._write_lock:
            await self._conn.execute(
                """
                INSERT OR IGNORE INTO accounts (id, provider, label, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (account_id, provider, label, now_ms()),
            )
            await self._conn.commit()

    async def submit_job(
        self,
        *,
        account_id: str,
        idempotency_key: str,
        payload: dict[str, Any],
        template_name: str | None = None,
        timeout_seconds: int = 600,
        max_cu_budget: float = 5.0,
    ) -> tuple[str, bool]:
        """Return (job_id, created). Raises IdempotencyConflictError on payload mismatch."""
        ts = now_ms()
        job_id = new_id()
        p_hash = hash_payload(payload)
        p_json = json.dumps(payload, sort_keys=True)

        async with self._write_lock:
            cur = await self._conn.execute(
                """
                INSERT INTO jobs (
                    id, account_id, idempotency_key, payload_hash, template_name,
                    payload_json, status, timeout_seconds, max_cu_budget,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?)
                ON CONFLICT(account_id, idempotency_key) DO NOTHING
                RETURNING id
                """,
                (
                    job_id,
                    account_id,
                    idempotency_key,
                    p_hash,
                    template_name,
                    p_json,
                    timeout_seconds,
                    max_cu_budget,
                    ts,
                    ts,
                ),
            )
            row = await cur.fetchone()
            await cur.close()
            if row is not None:
                await self._conn.commit()
                return str(row[0]), True

            cur2 = await self._conn.execute(
                """
                SELECT id, payload_hash FROM jobs
                WHERE account_id = ? AND idempotency_key = ?
                """,
                (account_id, idempotency_key),
            )
            existing = await cur2.fetchone()
            await cur2.close()
            await self._conn.commit()
            if existing is None:
                raise RuntimeError("Idempotent lookup failed after ON CONFLICT")
            existing_id, existing_hash = str(existing[0]), str(existing[1])
            if existing_hash != p_hash:
                raise IdempotencyConflictError(
                    f"idempotency_key={idempotency_key!r} reused with different payload"
                )
            return existing_id, False

    async def claim_next_job(self, worker_id: str, lease_ttl_ms: int = 30_000) -> JobRecord | None:
        """Dual-guard atomic claim with lease_epoch fencing token."""
        ts = now_ms()
        exp = ts + lease_ttl_ms
        async with self._write_lock:
            cur = await self._conn.execute(
                """
                SELECT id FROM jobs
                WHERE status = 'queued'
                ORDER BY created_at ASC
                LIMIT 1
                """
            )
            picked = await cur.fetchone()
            await cur.close()
            if picked is None:
                return None
            picked_id = str(picked[0])
            cur2 = await self._conn.execute(
                """
                UPDATE jobs
                SET status = 'provisioning',
                    lease_owner = ?,
                    lease_epoch = lease_epoch + 1,
                    lease_expires_at = ?,
                    started_at = COALESCE(started_at, ?),
                    updated_at = ?
                WHERE id = ?
                  AND status = 'queued'
                  AND (lease_expires_at IS NULL OR lease_expires_at < ?)
                RETURNING id, account_id, idempotency_key, payload_hash, status,
                          runtime_id, runtime_cleanup_state, attempt,
                          lease_owner, lease_epoch, lease_expires_at
                """,
                (worker_id, exp, ts, ts, picked_id, ts),
            )
            row = await cur2.fetchone()
            await cur2.close()
            await self._conn.commit()
            if row is None:
                return None
            return self._row_to_job(row)

    async def heartbeat(
        self, job_id: str, worker_id: str, lease_epoch: int, lease_ttl_ms: int = 30_000
    ) -> bool:
        ts = now_ms()
        exp = ts + lease_ttl_ms
        async with self._write_lock:
            cur = await self._conn.execute(
                """
                UPDATE jobs
                SET lease_expires_at = ?, updated_at = ?
                WHERE id = ?
                  AND lease_owner = ?
                  AND lease_epoch = ?
                  AND status NOT IN ('succeeded','failed','cancelled','interrupted','unknown')
                RETURNING id
                """,
                (exp, ts, job_id, worker_id, lease_epoch),
            )
            row = await cur.fetchone()
            await cur.close()
            await self._conn.commit()
            return row is not None

    async def request_cancel(self, job_id: str) -> bool:
        ts = now_ms()
        async with self._write_lock:
            cur = await self._conn.execute(
                """
                UPDATE jobs
                SET status = 'cancel_requested', updated_at = ?
                WHERE id = ?
                  AND status IN ('queued','provisioning','uploading','running','downloading')
                RETURNING id
                """,
                (ts, job_id),
            )
            row = await cur.fetchone()
            await cur.close()
            await self._conn.commit()
            return row is not None

    async def update_status(
        self,
        job_id: str,
        *,
        status: str,
        lease_epoch: int | None = None,
        runtime_cleanup_state: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> bool:
        ts = now_ms()
        finished_at = ts if status in ("succeeded", "failed", "cancelled", "interrupted") else None
        async with self._write_lock:
            if lease_epoch is not None:
                cur = await self._conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?,
                        runtime_cleanup_state = COALESCE(?, runtime_cleanup_state),
                        error_code = COALESCE(?, error_code),
                        error_message = COALESCE(?, error_message),
                        finished_at = COALESCE(?, finished_at),
                        updated_at = ?
                    WHERE id = ? AND lease_epoch = ?
                    RETURNING id
                    """,
                    (
                        status,
                        runtime_cleanup_state,
                        error_code,
                        error_message,
                        finished_at,
                        ts,
                        job_id,
                        lease_epoch,
                    ),
                )
            else:
                cur = await self._conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?,
                        runtime_cleanup_state = COALESCE(?, runtime_cleanup_state),
                        error_code = COALESCE(?, error_code),
                        error_message = COALESCE(?, error_message),
                        finished_at = COALESCE(?, finished_at),
                        updated_at = ?
                    WHERE id = ?
                    RETURNING id
                    """,
                    (
                        status,
                        runtime_cleanup_state,
                        error_code,
                        error_message,
                        finished_at,
                        ts,
                        job_id,
                    ),
                )
            row = await cur.fetchone()
            await cur.close()
            await self._conn.commit()
            return row is not None

    async def write_ahead_runtime(
        self,
        *,
        account_id: str,
        job_id: str,
        attempt_token: str,
        lease_epoch: int,
        accelerator: str,
    ) -> str:
        ts = now_ms()
        rt_id = new_id()
        async with self._write_lock:
            await self._conn.execute(
                """
                INSERT INTO runtimes (
                    id, account_id, job_id, attempt_token, lease_epoch,
                    accelerator, state, created_at, last_seen_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'creating', ?, ?)
                """,
                (rt_id, account_id, job_id, attempt_token, lease_epoch, accelerator, ts, ts),
            )
            await self._conn.execute(
                """
                UPDATE jobs
                SET runtime_id = ?, runtime_cleanup_state = 'active', updated_at = ?
                WHERE id = ? AND lease_epoch = ?
                """,
                (rt_id, ts, job_id, lease_epoch),
            )
            await self._conn.commit()
        return rt_id

    async def bind_provider_runtime_id(self, runtime_id: str, provider_runtime_id: str) -> None:
        ts = now_ms()
        async with self._write_lock:
            await self._conn.execute(
                """
                UPDATE runtimes
                SET provider_runtime_id = ?, state = 'active', last_seen_at = ?
                WHERE id = ?
                """,
                (provider_runtime_id, ts, runtime_id),
            )
            await self._conn.commit()

    async def append_event(self, job_id: str, event_type: str, detail: dict[str, Any]) -> None:
        detail_str = json.dumps(detail, sort_keys=True)
        if len(detail_str) > 4096:
            detail_str = detail_str[:4090] + '"}'
        async with self._write_lock:
            await self._conn.execute(
                """
                INSERT INTO job_events (job_id, event_type, detail_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (job_id, event_type, detail_str, now_ms()),
            )
            await self._conn.commit()

    async def get_job(self, job_id: str) -> JobRecord | None:
        cur = await self._conn.execute(
            """
            SELECT id, account_id, idempotency_key, payload_hash, status,
                   runtime_id, runtime_cleanup_state, attempt,
                   lease_owner, lease_epoch, lease_expires_at
            FROM jobs WHERE id = ?
            """,
            (job_id,),
        )
        row = await cur.fetchone()
        return self._row_to_job(row) if row is not None else None

    async def list_jobs(self, limit: int = 50) -> list[JobRecord]:
        cur = await self._conn.execute(
            """
            SELECT id, account_id, idempotency_key, payload_hash, status,
                   runtime_id, runtime_cleanup_state, attempt,
                   lease_owner, lease_epoch, lease_expires_at
            FROM jobs ORDER BY created_at DESC LIMIT ?
            """,
            (limit,),
        )
        rows = await cur.fetchall()
        return [self._row_to_job(r) for r in rows]

    async def reconcile_expired_leases(self, current_ms: int | None = None) -> list[str]:
        """Mark expired in-flight jobs as interrupted (never blindly re-run GPU)."""
        ts = current_ms if current_ms is not None else now_ms()
        async with self._write_lock:
            cur = await self._conn.execute(
                """
                UPDATE jobs
                SET status = 'interrupted',
                    runtime_cleanup_state = CASE
                        WHEN runtime_cleanup_state = 'active' THEN 'orphan_suspected'
                        ELSE runtime_cleanup_state
                    END,
                    error_code = 'LEASE_EXPIRED_CRASH',
                    error_message = 'Worker lease expired; reconciled after restart',
                    finished_at = ?,
                    updated_at = ?
                WHERE status IN ('provisioning','uploading','running','downloading')
                  AND lease_expires_at IS NOT NULL
                  AND lease_expires_at < ?
                RETURNING id
                """,
                (ts, ts, ts),
            )
            rows = await cur.fetchall()
            await cur.close()
            await self._conn.commit()
            return [str(r[0]) for r in rows]

    @staticmethod
    def _row_to_job(row: Any) -> JobRecord:
        return JobRecord(
            id=str(row[0]),
            account_id=str(row[1]),
            idempotency_key=str(row[2]),
            payload_hash=str(row[3]),
            status=str(row[4]),
            runtime_id=str(row[5]) if row[5] is not None else None,
            runtime_cleanup_state=str(row[6]),
            attempt=int(row[7]),
            lease_owner=str(row[8]) if row[8] is not None else None,
            lease_epoch=int(row[9]),
            lease_expires_at=int(row[10]) if row[10] is not None else None,
        )

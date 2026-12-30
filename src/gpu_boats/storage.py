"""SQLite (aiosqlite WAL) storage layer with fenced writes and explicit cursor cleanup."""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Literal, cast

import aiosqlite

from gpu_boats.models import (
    AcceleratorTierSpec,
    AccountRecord,
    AccountStatus,
    ApiKeyRecord,
    ArtifactRecord,
    CheckpointRecord,
    CleanupState,
    CustomMediaLoraRecord,
    CustomMediaModelRecord,
    EndpointCapability,
    EndpointEngine,
    EndpointLifecycleMode,
    EndpointPauseReason,
    EndpointState,
    HuntingConfig,
    ImageGenerationAssetRecord,
    ImageGenerationRecord,
    ImageGenMode,
    JobRecord,
    JobStatus,
    LoraSourceType,
    MediaFamily,
    MediaGenerationTaskRecord,
    MediaKind,
    MediaTaskStatus,
    ModelEndpointRecord,
    RuntimeRecord,
    RuntimeState,
    StudioScheduleConfig,
    UsageSnapshot,
    UserRecord,
    UserRole,
    UserSessionRecord,
    WebhookDeliveryRecord,
    WebhookRecord,
    clamp_legacy_hunting_config,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS accounts (
    id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    label TEXT NOT NULL,
    email TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN (
        'active','frozen','auth_expired','disabled'
    )),
    frozen_provider_mode TEXT,
    freeze_epoch INTEGER NOT NULL DEFAULT 0,
    cu_balance REAL,
    max_monthly_cu REAL,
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
        'none','active','cleanup_pending','released','cleanup_unknown'
    )),
    attempt INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 2,
    lease_owner TEXT,
    lease_epoch INTEGER NOT NULL DEFAULT 0,
    lease_expires_at INTEGER,
    timeout_seconds INTEGER NOT NULL,
    max_cu_budget REAL NOT NULL,
    estimated_cu REAL NOT NULL DEFAULT 0.0,
    actual_cu REAL,
    settled_at INTEGER,
    provider_mode TEXT NOT NULL DEFAULT 'live',
    error_code TEXT,
    error_message TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    started_at INTEGER,
    finished_at INTEGER,
    owner_user_id TEXT,
    idempotency_namespace TEXT NOT NULL DEFAULT '',
    UNIQUE(account_id, idempotency_namespace, idempotency_key),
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
    release_owner TEXT,
    release_claimed_at INTEGER,
    provider_mode TEXT NOT NULL DEFAULT 'live',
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

CREATE TABLE IF NOT EXISTS usage_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL REFERENCES accounts(id),
    cu_balance REAL NOT NULL,
    usage_rate_per_hr REAL NOT NULL,
    active_assignments INTEGER NOT NULL,
    sampled_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_usage_account_time
    ON usage_snapshots(account_id, sampled_at DESC);

CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    direction TEXT NOT NULL CHECK(direction IN ('input','output')),
    filename TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    expires_at INTEGER
);

CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    step INTEGER NOT NULL,
    rel_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_checkpoints_job_step
    ON checkpoints(job_id, step DESC);

CREATE TABLE IF NOT EXISTS staged_uploads (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    owner_user_id TEXT,
    expires_at INTEGER,
    status TEXT NOT NULL DEFAULT 'ready'
);

CREATE TABLE IF NOT EXISTS job_staged_refs (
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    staged_upload_id TEXT NOT NULL,
    PRIMARY KEY (job_id, staged_upload_id)
);

CREATE INDEX IF NOT EXISTS idx_job_staged_refs_upload
    ON job_staged_refs(staged_upload_id);

CREATE TABLE IF NOT EXISTS api_keys (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    scopes_json TEXT NOT NULL,
    revoked_at INTEGER,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS webhooks (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    events_json TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS webhook_deliveries (
    id TEXT PRIMARY KEY,
    webhook_id TEXT NOT NULL REFERENCES webhooks(id) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL CHECK(length(payload_json) <= 8192),
    status TEXT NOT NULL CHECK(status IN ('pending','delivered','failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    http_status INTEGER,
    error_message TEXT,
    created_at INTEGER NOT NULL,
    delivered_at INTEGER
);

CREATE INDEX IF NOT EXISTS idx_webhook_deliveries_wh_created
    ON webhook_deliveries(webhook_id, created_at DESC);

CREATE TABLE IF NOT EXISTS model_endpoints (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    capability TEXT NOT NULL CHECK(capability IN ('embedding','rerank','llm','image','audio')),
    engine TEXT NOT NULL DEFAULT 'auto'
        CHECK(engine IN ('auto','vllm','llamacpp','strata','magnitude','comfyui')),
    account_id TEXT NOT NULL REFERENCES accounts(id),
    model_name TEXT NOT NULL,
    model_revision TEXT,
    model_file TEXT,
    quantization TEXT NOT NULL DEFAULT 'auto',
    accelerator TEXT NOT NULL DEFAULT 'T4',
    accelerator_fallback_json TEXT,
    hunting_config_json TEXT,
    schedule_config_json TEXT,
    studio_managed INTEGER NOT NULL DEFAULT 0,
    active_accelerator TEXT,
    active_high_mem INTEGER NOT NULL DEFAULT 0,
    hunting_started_at INTEGER,
    hunting_attempts INTEGER NOT NULL DEFAULT 0,
    next_hunt_at INTEGER,
    hunting_status_detail TEXT,
    idle_ttl_seconds INTEGER NOT NULL DEFAULT 300
        CHECK(idle_ttl_seconds = 0 OR idle_ttl_seconds BETWEEN 60 AND 43200),
    max_session_seconds INTEGER NOT NULL DEFAULT 3600
        CHECK(max_session_seconds BETWEEN 300 AND 43200),
    max_daily_cu REAL NOT NULL DEFAULT 5.0,
    lifecycle_mode TEXT NOT NULL DEFAULT 'scale_to_zero'
        CHECK(lifecycle_mode IN ('scale_to_zero','always_on')),
    keep_warm_active INTEGER NOT NULL DEFAULT 0,
    pause_reason TEXT,
    max_model_len INTEGER,
    engine_config_json TEXT,
    daily_estimated_cu REAL NOT NULL DEFAULT 0.0,
    daily_cu_date TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL DEFAULT 'sleeping' CHECK(state IN (
        'sleeping','hunting','warming','warm','draining','stopping','error'
    )),
    lease_epoch INTEGER NOT NULL DEFAULT 0,
    provider_runtime_id TEXT,
    session_name TEXT,
    adopted_external INTEGER NOT NULL DEFAULT 0,
    provider_mode TEXT NOT NULL DEFAULT 'live',
    worker_port INTEGER NOT NULL DEFAULT 18491,
    warmed_at INTEGER,
    last_invoked_at INTEGER,
    last_health_at INTEGER,
    last_keepalive_at INTEGER,
    health_failures INTEGER NOT NULL DEFAULT 0,
    rewake_attempts INTEGER NOT NULL DEFAULT 0,
    next_rewake_at INTEGER,
    last_error TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    UNIQUE(account_id, name)
);

CREATE TABLE IF NOT EXISTS image_generations (
    id TEXT PRIMARY KEY,
    endpoint_id TEXT NOT NULL,
    owner_id TEXT,
    preset_id TEXT NOT NULL,
    mode TEXT NOT NULL CHECK(mode IN ('txt2img','img2img','edit')),
    prompt TEXT NOT NULL,
    negative_prompt TEXT NOT NULL DEFAULT '',
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    steps INTEGER NOT NULL,
    cfg REAL NOT NULL,
    denoise REAL NOT NULL DEFAULT 1.0,
    batch_size INTEGER NOT NULL DEFAULT 1,
    active_accelerator TEXT,
    reference_sha256 TEXT,
    reference_sha256s_json TEXT NOT NULL DEFAULT '[]',
    loras_json TEXT NOT NULL DEFAULT '[]',
    images_json TEXT NOT NULL,
    timings_json TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL,
    deleted_at INTEGER
);

CREATE INDEX IF NOT EXISTS idx_image_generations_created
    ON image_generations(created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_image_generations_endpoint
    ON image_generations(endpoint_id, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_image_generations_owner_created
    ON image_generations(owner_id, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_image_generations_owner_ep_created
    ON image_generations(owner_id, endpoint_id, created_at DESC, id DESC);

CREATE TABLE IF NOT EXISTS media_custom_models (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    media_kind TEXT NOT NULL DEFAULT 'image' CHECK(media_kind IN ('image','video')),
    family TEXT NOT NULL CHECK(
        family IN ('anima','sdxl','qwen_image','minimax_h3_image','moss_image')
    ),
    primary_repo_id TEXT NOT NULL,
    primary_repo_file TEXT NOT NULL,
    primary_subdir TEXT NOT NULL,
    primary_filename TEXT NOT NULL,
    size_gib REAL NOT NULL DEFAULT 6.5,
    supported_modes_json TEXT NOT NULL DEFAULT '["txt2img","img2img"]',
    defaults_json TEXT NOT NULL DEFAULT '{}',
    min_gpu_tier TEXT NOT NULL DEFAULT 'T4',
    description TEXT NOT NULL DEFAULT '',
    owner_id TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS media_custom_loras (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    family TEXT NOT NULL CHECK(
        family IN ('anima','sdxl','qwen_image','minimax_h3_image','moss_image')
    ),
    source_type TEXT NOT NULL DEFAULT 'huggingface'
        CHECK(source_type IN ('huggingface','url','upload')),
    repo_id TEXT NOT NULL,
    repo_file TEXT NOT NULL,
    filename TEXT NOT NULL,
    source_url TEXT,
    object_key TEXT,
    sha256 TEXT,
    size_gib REAL NOT NULL DEFAULT 0.25,
    default_strength REAL NOT NULL DEFAULT 0.8,
    compatibility_note TEXT NOT NULL DEFAULT '',
    owner_id TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS media_generation_tasks (
    id TEXT PRIMARY KEY,
    endpoint_id TEXT NOT NULL,
    owner_id TEXT,
    media_kind TEXT NOT NULL DEFAULT 'image' CHECK(media_kind IN ('image','video')),
    preset_id TEXT NOT NULL,
    mode TEXT NOT NULL CHECK(mode IN ('txt2img','img2img','edit')),
    status TEXT NOT NULL DEFAULT 'queued' CHECK(status IN (
        'queued','downloading','running','uploading','succeeded','failed','cancelled'
    )),
    progress_stage TEXT NOT NULL DEFAULT 'queued',
    progress_step INTEGER NOT NULL DEFAULT 0,
    progress_total INTEGER NOT NULL DEFAULT 0,
    progress_detail TEXT NOT NULL DEFAULT '',
    prompt TEXT NOT NULL DEFAULT '',
    loras_json TEXT NOT NULL DEFAULT '[]',
    active_accelerator TEXT,
    generation_id TEXT,
    error_code TEXT,
    error_message TEXT,
    created_at INTEGER NOT NULL,
    started_at INTEGER,
    updated_at INTEGER NOT NULL,
    finished_at INTEGER
);

CREATE INDEX IF NOT EXISTS idx_media_gen_tasks_created
    ON media_generation_tasks(created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_media_gen_tasks_ep_created
    ON media_generation_tasks(endpoint_id, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_media_gen_tasks_owner_created
    ON media_generation_tasks(owner_id, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_media_gen_tasks_owner_ep_created
    ON media_generation_tasks(owner_id, endpoint_id, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_media_gen_tasks_status
    ON media_generation_tasks(status, created_at ASC);

CREATE TABLE IF NOT EXISTS account_cu_ledger (
    id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(id),
    source_type TEXT NOT NULL,
    source_id TEXT NOT NULL,
    delta_cu REAL NOT NULL,
    recorded_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cu_ledger_acc_time
    ON account_cu_ledger(account_id, recorded_at);

CREATE TABLE IF NOT EXISTS control_plane_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    display_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('admin','member')),
    disabled INTEGER NOT NULL DEFAULT 0,
    credential_version INTEGER NOT NULL DEFAULT 1,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    last_login_at INTEGER
);

CREATE TABLE IF NOT EXISTS user_sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash TEXT NOT NULL UNIQUE,
    csrf_token TEXT NOT NULL,
    ip_hint TEXT,
    user_agent TEXT,
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    revoked_at INTEGER
);

CREATE INDEX IF NOT EXISTS idx_user_sessions_user_revoked
    ON user_sessions(user_id, revoked_at);

CREATE TABLE IF NOT EXISTS auth_used_challenges (
    challenge_hash TEXT PRIMARY KEY,
    expires_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_auth_used_challenges_expires
    ON auth_used_challenges(expires_at);

CREATE TABLE IF NOT EXISTS auth_login_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    bucket_key TEXT NOT NULL,
    attempted_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_auth_login_attempts_bucket_time
    ON auth_login_attempts(bucket_key, attempted_at);

CREATE TABLE IF NOT EXISTS account_assign_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    endpoint_id TEXT,
    accelerator TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_account_assign_events_acc_time
    ON account_assign_events(account_id, created_at);
"""


def now_ms() -> int:
    return int(time.time() * 1000)


def new_uuid() -> str:
    return str(uuid.uuid4())


def hash_payload(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class IdempotencyConflictError(Exception):
    """Raised when an idempotency key is reused with a different payload."""


class LeaseLostError(Exception):
    """Raised when a worker loses lease ownership or its lease expired."""


class MonthlyBudgetExceededError(Exception):
    """Raised when a new job would exceed the account's monthly CU cap."""


class SetupAlreadyCompletedError(Exception):
    """Raised when attempting initial admin setup after a user already exists."""


class UserAlreadyExistsError(Exception):
    """Raised when attempting to create a duplicate username (case-insensitive)."""


class LastAdminProtectedError(Exception):
    """Raised when an operation would remove or disable the last active admin."""


class UserNotFoundError(Exception):
    """Raised when a requested user does not exist."""


class CredentialStaleError(Exception):
    """Raised when a user's credential_version or session changed mid-operation."""


class StagedUploadExpiredError(ValueError):
    """Raised when a staged upload referenced at job submission is missing or expired."""


class StagedUploadQuotaError(ValueError):
    """Raised atomically when per-user or global staged upload quota would be exceeded."""


def _safe_truncate_json(raw_json: str, max_len: int) -> str:
    """Return valid JSON strictly <= max_len chars without slicing mid-token (Pi P2-2)."""
    if len(raw_json) <= max_len:
        return raw_json
    base = {"truncated": True, "original_chars": len(raw_json), "preview": ""}
    overhead = len(json.dumps(base, ensure_ascii=False))
    budget = max(0, max_len - overhead)
    preview = raw_json[:budget]
    while True:
        encoded = json.dumps(
            {"truncated": True, "original_chars": len(raw_json), "preview": preview},
            ensure_ascii=False,
        )
        if len(encoded) <= max_len or not preview:
            return encoded[:max_len]
        # Shrink proportionally if JSON escaping expanded non-ASCII/quotes
        overflow = len(encoded) - max_len
        preview = preview[: max(0, len(preview) - max(1, overflow))]


# Static column list shared by all model_endpoints queries so positional indices in
# _row_to_endpoint never drift (zero dynamic input; S608 does not apply to static constants).
_ENDPOINT_SELECT_COLS = (
    "id, name, capability, engine, account_id, model_name, model_revision, "
    "quantization, accelerator, idle_ttl_seconds, max_session_seconds, "
    "max_daily_cu, daily_estimated_cu, daily_cu_date, state, lease_epoch, "
    "provider_runtime_id, session_name, worker_port, warmed_at, "
    "last_invoked_at, last_health_at, health_failures, last_error, "
    "created_at, updated_at, provider_mode, lifecycle_mode, keep_warm_active, "
    "pause_reason, max_model_len, last_keepalive_at, rewake_attempts, next_rewake_at, "
    "model_file, engine_config_json, "
    "accelerator_fallback_json, hunting_config_json, active_accelerator, active_high_mem, "
    "hunting_started_at, hunting_attempts, next_hunt_at, hunting_status_detail, "
    "schedule_config_json, studio_managed, adopted_external"
)

_SQL_LIST_SCHEDULED_ENDPOINTS = (
    "SELECT "  # noqa: S608
    + _ENDPOINT_SELECT_COLS
    + " FROM model_endpoints WHERE schedule_config_json IS NOT NULL ORDER BY created_at ASC"
)

_SQL_LIST_HUNTING_ENDPOINTS = (
    "SELECT "  # noqa: S608
    + _ENDPOINT_SELECT_COLS
    + " FROM model_endpoints WHERE state = 'hunting' ORDER BY updated_at ASC"
)

_SQL_LIST_ENDPOINTS = (
    "SELECT " + _ENDPOINT_SELECT_COLS + " FROM model_endpoints ORDER BY created_at DESC"  # noqa: S608
)
_SQL_LIST_ALWAYS_ON_ENDPOINTS = (
    "SELECT "  # noqa: S608
    + _ENDPOINT_SELECT_COLS
    + " FROM model_endpoints WHERE lifecycle_mode = 'always_on' ORDER BY created_at DESC"
)
_SQL_GET_ENDPOINT_BY_ID = (
    "SELECT " + _ENDPOINT_SELECT_COLS + " FROM model_endpoints WHERE id = ?"  # noqa: S608
)
_SQL_LIST_WARM_ENDPOINTS = (
    "SELECT " + _ENDPOINT_SELECT_COLS + " FROM model_endpoints WHERE state IN ('warm', 'draining')"  # noqa: S608
)
_SQL_FIND_ENDPOINTS_CLEANUP_WITH_WARMING = (
    "SELECT "  # noqa: S608
    + _ENDPOINT_SELECT_COLS
    + " FROM model_endpoints "
    "WHERE state IN ('warming', 'draining', 'stopping', 'error') "
    "AND (provider_runtime_id IS NOT NULL OR session_name IS NOT NULL)"
)
_SQL_FIND_ENDPOINTS_CLEANUP = (
    "SELECT "  # noqa: S608
    + _ENDPOINT_SELECT_COLS
    + " FROM model_endpoints "
    "WHERE state IN ('draining', 'stopping', 'error') "
    "AND (provider_runtime_id IS NOT NULL OR session_name IS NOT NULL)"
)
_SQL_FIND_STALE_ENDPOINTS = (
    "SELECT "  # noqa: S608
    + _ENDPOINT_SELECT_COLS
    + " FROM model_endpoints "
    "WHERE state IN ('warm', 'warming', 'draining') "
    "AND ("
    "  state = 'draining' "
    "  OR ("
    "    NOT (lifecycle_mode = 'always_on' AND keep_warm_active = 1) "
    "    AND ("
    "      (warmed_at IS NOT NULL AND warmed_at + max_session_seconds * 1000 < ?) "
    "      OR (idle_ttl_seconds > 0 AND last_invoked_at IS NOT NULL "
    "          AND last_invoked_at + idle_ttl_seconds * 1000 < ?) "
    "      OR (idle_ttl_seconds > 0 AND warmed_at IS NULL "
    "          AND updated_at + idle_ttl_seconds * 1000 < ?)"
    "    )"
    "  )"
    ")"
)


class Storage:
    """Single-writer async SQLite store with explicit cursor close before commit."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None
        self._read_conn: aiosqlite.Connection | None = None
        self._quarantined: bool = False
        self._write_lock = asyncio.Lock()

    def _require_conn(self) -> aiosqlite.Connection:
        if self._quarantined:
            raise RuntimeError("Storage write connection quarantined after rollback failure")
        if self._conn is None:
            raise RuntimeError("Storage is not opened")
        return self._conn

    def _require_read_conn(self) -> aiosqlite.Connection:
        if self._read_conn is not None:
            return self._read_conn
        return self._require_conn()

    async def _rollback_uninterruptible(self, conn: aiosqlite.Connection) -> None:
        """Complete SQLite ROLLBACK before releasing _write_lock; quarantine poisoned conn."""
        task = asyncio.ensure_future(conn.rollback())
        rollback_failed = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                rollback_failed = True
                break
        if rollback_failed or conn.in_transaction:
            # Quarantine connection with indeterminate transaction state (§4.1, N-12)
            self._quarantined = True
            if self._read_conn is self._conn:
                self._read_conn = None
            self._conn = None
            with suppress(Exception):
                await conn.close()

    @asynccontextmanager
    async def _write_tx(self) -> AsyncGenerator[aiosqlite.Connection]:
        """Serialize writes and guarantee atomic rollback on ANY error or CancelledError."""
        async with self._write_lock:
            # Acquire connection INSIDE _write_lock so queued waiters never touch a
            # quarantined connection closed by a preceding failed rollback (N-12).
            conn = self._require_conn()
            try:
                yield conn
            except BaseException:
                await self._rollback_uninterruptible(conn)
                raise
            else:
                if conn.in_transaction:
                    await self._rollback_uninterruptible(conn)

    async def open(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        conn = await aiosqlite.connect(str(self.db_path))
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.execute("PRAGMA busy_timeout=5000;")
        await conn.execute("PRAGMA foreign_keys=ON;")
        await conn.executescript(SCHEMA_SQL)
        # Idempotent schema upgrade for existing DBs predating model_endpoints.engine
        cur = await conn.execute("PRAGMA table_info(model_endpoints)")
        ep_cols = {str(r[1]) for r in await cur.fetchall()}
        await cur.close()
        if "engine" not in ep_cols:
            await conn.execute(
                "ALTER TABLE model_endpoints ADD COLUMN engine TEXT NOT NULL DEFAULT 'auto'"
            )
        cur2 = await conn.execute("PRAGMA table_info(usage_snapshots)")
        us_cols = {str(r[1]) for r in await cur2.fetchall()}
        await cur2.close()
        if "billing_unit" not in us_cols:
            await conn.execute(
                "ALTER TABLE usage_snapshots ADD COLUMN billing_unit TEXT NOT NULL DEFAULT 'CU'"
            )
        if "voucher_balance" not in us_cols:
            await conn.execute(
                "ALTER TABLE usage_snapshots ADD COLUMN voucher_balance REAL"
            )
        cur3 = await conn.execute("PRAGMA table_info(accounts)")
        acc_cols = {str(r[1]) for r in await cur3.fetchall()}
        await cur3.close()
        if "billing_unit" not in acc_cols:
            await conn.execute("ALTER TABLE accounts ADD COLUMN billing_unit TEXT")
        if "voucher_balance" not in acc_cols:
            await conn.execute("ALTER TABLE accounts ADD COLUMN voucher_balance REAL")
        if "frozen_provider_mode" not in acc_cols:
            await conn.execute("ALTER TABLE accounts ADD COLUMN frozen_provider_mode TEXT")
            # Fail-closed upgrade: legacy frozen accounts had unknown execution mode (N-01)
            await conn.execute(
                """
                UPDATE accounts
                SET frozen_provider_mode = 'legacy_unknown'
                WHERE status = 'frozen' AND frozen_provider_mode IS NULL
                """
            )
        if "freeze_epoch" not in acc_cols:
            await conn.execute(
                "ALTER TABLE accounts ADD COLUMN freeze_epoch INTEGER NOT NULL DEFAULT 0"
            )
        cur_art = await conn.execute("PRAGMA table_info(artifacts)")
        art_cols = {str(r[1]) for r in await cur_art.fetchall()}
        await cur_art.close()
        if "owner_user_id" not in art_cols:
            await conn.execute("ALTER TABLE artifacts ADD COLUMN owner_user_id TEXT")
        cur_stg = await conn.execute("PRAGMA table_info(staged_uploads)")
        stg_cols = {str(r[1]) for r in await cur_stg.fetchall()}
        await cur_stg.close()
        if "owner_user_id" not in stg_cols:
            await conn.execute("ALTER TABLE staged_uploads ADD COLUMN owner_user_id TEXT")
        if "expires_at" not in stg_cols:
            await conn.execute("ALTER TABLE staged_uploads ADD COLUMN expires_at INTEGER")
        if "status" not in stg_cols:
            await conn.execute(
                "ALTER TABLE staged_uploads ADD COLUMN status TEXT NOT NULL DEFAULT 'ready'"
            )
        cur_u = await conn.execute("PRAGMA table_info(users)")
        user_cols = {str(r[1]) for r in await cur_u.fetchall()}
        await cur_u.close()
        if "credential_version" not in user_cols:
            await conn.execute(
                "ALTER TABLE users ADD COLUMN credential_version INTEGER NOT NULL DEFAULT 1"
            )
        cur_j = await conn.execute("PRAGMA table_info(jobs)")
        job_cols = {str(r[1]) for r in await cur_j.fetchall()}
        await cur_j.close()
        if "idempotency_namespace" not in job_cols:
            # Rebuild pre-existing jobs table using static SQL (no f-strings) to upgrade
            # UNIQUE(account_id, idempotency_key) -> UNIQUE(account_id, namespace, key)
            if "owner_user_id" not in job_cols:
                await conn.execute("ALTER TABLE jobs ADD COLUMN owner_user_id TEXT")
            await conn.commit()
            await conn.execute("PRAGMA foreign_keys=OFF;")
            try:
                await conn.executescript(
                    """
                    BEGIN;
                    CREATE TABLE jobs_migrated (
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
                        runtime_cleanup_state TEXT NOT NULL DEFAULT 'none' CHECK(
                            runtime_cleanup_state IN (
                                'none','active','cleanup_pending','released','cleanup_unknown'
                            )
                        ),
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
                        owner_user_id TEXT,
                        idempotency_namespace TEXT NOT NULL DEFAULT '',
                        UNIQUE(account_id, idempotency_namespace, idempotency_key),
                        CHECK(status != 'succeeded' OR runtime_cleanup_state = 'released')
                    );
                    INSERT INTO jobs_migrated (
                        id, account_id, idempotency_key, payload_hash, template_name,
                        payload_json, status, runtime_id, runtime_cleanup_state,
                        attempt, max_attempts, lease_owner, lease_epoch, lease_expires_at,
                        timeout_seconds, max_cu_budget, estimated_cu,
                        error_code, error_message, created_at, updated_at,
                        started_at, finished_at, owner_user_id, idempotency_namespace
                    )
                    SELECT
                        id, account_id, idempotency_key, payload_hash, template_name,
                        payload_json, status, runtime_id, runtime_cleanup_state,
                        attempt, max_attempts, lease_owner, lease_epoch, lease_expires_at,
                        timeout_seconds, max_cu_budget, estimated_cu,
                        error_code, error_message, created_at, updated_at,
                        started_at, finished_at, owner_user_id, ''
                    FROM jobs;
                    DROP TABLE jobs;
                    ALTER TABLE jobs_migrated RENAME TO jobs;
                    CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at);
                    COMMIT;
                    """
                )
            finally:
                await conn.execute("PRAGMA foreign_keys=ON;")
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_jobs_owner_created "
            "ON jobs(owner_user_id, created_at DESC)"
        )
        cur_j2 = await conn.execute("PRAGMA table_info(jobs)")
        job_cols2 = {str(r[1]) for r in await cur_j2.fetchall()}
        await cur_j2.close()
        if "actual_cu" not in job_cols2:
            await conn.execute("ALTER TABLE jobs ADD COLUMN actual_cu REAL")
        if "settled_at" not in job_cols2:
            await conn.execute("ALTER TABLE jobs ADD COLUMN settled_at INTEGER")
        if "provider_mode" not in job_cols2:
            # Fail-closed upgrade: historical jobs with unknown mode MUST NOT auto-enter
            # live paid scheduling after upgrading from pre-mode-isolation DBs (N-01, R-05).
            await conn.execute(
                "ALTER TABLE jobs ADD COLUMN provider_mode TEXT NOT NULL DEFAULT 'legacy_unknown'"
            )
        cur_rt = await conn.execute("PRAGMA table_info(runtimes)")
        rt_cols = {str(r[1]) for r in await cur_rt.fetchall()}
        await cur_rt.close()
        if "provider_mode" not in rt_cols:
            await conn.execute(
                "ALTER TABLE runtimes ADD COLUMN "
                "provider_mode TEXT NOT NULL DEFAULT 'legacy_unknown'"
            )
        if "release_owner" not in rt_cols:
            await conn.execute("ALTER TABLE runtimes ADD COLUMN release_owner TEXT")
        if "release_claimed_at" not in rt_cols:
            await conn.execute("ALTER TABLE runtimes ADD COLUMN release_claimed_at INTEGER")
        cur_ep_sql = await conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='model_endpoints'"
        )
        ep_sql_row = await cur_ep_sql.fetchone()
        await cur_ep_sql.close()
        ep_sql_str = str(ep_sql_row[0]) if ep_sql_row and ep_sql_row[0] else ""
        if "'draining'" not in ep_sql_str or "provider_mode" not in ep_sql_str:
            cur_ep_cols = await conn.execute("PRAGMA table_info(model_endpoints)")
            existing_ep_cols = {str(r[1]) for r in await cur_ep_cols.fetchall()}
            await cur_ep_cols.close()
            if "provider_mode" not in existing_ep_cols:
                await conn.execute(
                    "ALTER TABLE model_endpoints ADD COLUMN "
                    "provider_mode TEXT NOT NULL DEFAULT 'legacy_unknown'"
                )
            await conn.commit()
            await conn.execute("PRAGMA foreign_keys=OFF;")
            try:
                await conn.executescript(
                    """
                    BEGIN;
                    CREATE TABLE model_endpoints_migrated (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        capability TEXT NOT NULL CHECK(capability IN ('embedding','rerank','llm')),
                        engine TEXT NOT NULL DEFAULT 'auto'
                            CHECK(engine IN ('auto','vllm','strata','magnitude')),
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
                    INSERT INTO model_endpoints_migrated (
                        id, name, capability, engine, account_id, model_name, model_revision,
                        quantization, accelerator, idle_ttl_seconds, max_session_seconds,
                        max_daily_cu, daily_estimated_cu, daily_cu_date, state, lease_epoch,
                        provider_runtime_id, session_name, provider_mode, worker_port, warmed_at,
                        last_invoked_at, last_health_at, health_failures, last_error,
                        created_at, updated_at
                    )
                    SELECT
                        id, name, capability, engine, account_id, model_name, model_revision,
                        quantization, accelerator, idle_ttl_seconds, max_session_seconds,
                        max_daily_cu, daily_estimated_cu, daily_cu_date, state, lease_epoch,
                        provider_runtime_id, session_name, provider_mode, worker_port, warmed_at,
                        last_invoked_at, last_health_at, health_failures, last_error,
                        created_at, updated_at
                    FROM model_endpoints;
                    DROP TABLE model_endpoints;
                    ALTER TABLE model_endpoints_migrated RENAME TO model_endpoints;
                    COMMIT;
                    """
                )
            finally:
                await conn.execute("PRAGMA foreign_keys=ON;")
        # Migration v3: Always-On lifecycle columns & relaxed idle_ttl_seconds CHECK (60..7200).
        # Placed strictly AFTER the legacy 'draining'/provider_mode rebuild block above so
        # legacy DB upgrades never lose newly added columns.
        cur_ep_sql_v3 = await conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='model_endpoints'"
        )
        ep_sql_v3_row = await cur_ep_sql_v3.fetchone()
        await cur_ep_sql_v3.close()
        ep_sql_v3_str = str(ep_sql_v3_row[0]) if ep_sql_v3_row and ep_sql_v3_row[0] else ""
        if (
            "lifecycle_mode" not in ep_sql_v3_str
            or "last_keepalive_at" not in ep_sql_v3_str
            or (
                "BETWEEN 60 AND 7200" not in ep_sql_v3_str
                and "BETWEEN 60 AND 43200" not in ep_sql_v3_str
            )
        ):
            cur_ep_cols_v3 = await conn.execute("PRAGMA table_info(model_endpoints)")
            ep_cols_v3 = {str(r[1]) for r in await cur_ep_cols_v3.fetchall()}
            await cur_ep_cols_v3.close()
            if "lifecycle_mode" not in ep_cols_v3:
                await conn.execute(
                    "ALTER TABLE model_endpoints ADD COLUMN "
                    "lifecycle_mode TEXT NOT NULL DEFAULT 'scale_to_zero'"
                )
            if "keep_warm_active" not in ep_cols_v3:
                await conn.execute(
                    "ALTER TABLE model_endpoints ADD COLUMN "
                    "keep_warm_active INTEGER NOT NULL DEFAULT 0"
                )
            if "pause_reason" not in ep_cols_v3:
                await conn.execute("ALTER TABLE model_endpoints ADD COLUMN pause_reason TEXT")
            if "max_model_len" not in ep_cols_v3:
                await conn.execute("ALTER TABLE model_endpoints ADD COLUMN max_model_len INTEGER")
            if "last_keepalive_at" not in ep_cols_v3:
                await conn.execute(
                    "ALTER TABLE model_endpoints ADD COLUMN last_keepalive_at INTEGER"
                )
            if "rewake_attempts" not in ep_cols_v3:
                await conn.execute(
                    "ALTER TABLE model_endpoints ADD COLUMN "
                    "rewake_attempts INTEGER NOT NULL DEFAULT 0"
                )
            if "next_rewake_at" not in ep_cols_v3:
                await conn.execute("ALTER TABLE model_endpoints ADD COLUMN next_rewake_at INTEGER")
            await conn.commit()
            await conn.execute("PRAGMA foreign_keys=OFF;")
            try:
                await conn.executescript(
                    """
                    BEGIN;
                    CREATE TABLE model_endpoints_v3_migrated (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        capability TEXT NOT NULL CHECK(capability IN ('embedding','rerank','llm')),
                        engine TEXT NOT NULL DEFAULT 'auto'
                            CHECK(engine IN ('auto','vllm','strata','magnitude')),
                        account_id TEXT NOT NULL REFERENCES accounts(id),
                        model_name TEXT NOT NULL,
                        model_revision TEXT,
                        quantization TEXT NOT NULL DEFAULT 'auto',
                        accelerator TEXT NOT NULL DEFAULT 'T4',
                        idle_ttl_seconds INTEGER NOT NULL DEFAULT 300
                            CHECK(idle_ttl_seconds BETWEEN 60 AND 7200),
                        max_session_seconds INTEGER NOT NULL DEFAULT 3600
                            CHECK(max_session_seconds BETWEEN 300 AND 7200),
                        max_daily_cu REAL NOT NULL DEFAULT 5.0,
                        lifecycle_mode TEXT NOT NULL DEFAULT 'scale_to_zero'
                            CHECK(lifecycle_mode IN ('scale_to_zero','always_on')),
                        keep_warm_active INTEGER NOT NULL DEFAULT 0,
                        pause_reason TEXT,
                        max_model_len INTEGER,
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
                        last_keepalive_at INTEGER,
                        health_failures INTEGER NOT NULL DEFAULT 0,
                        rewake_attempts INTEGER NOT NULL DEFAULT 0,
                        next_rewake_at INTEGER,
                        last_error TEXT,
                        created_at INTEGER NOT NULL,
                        updated_at INTEGER NOT NULL,
                        UNIQUE(account_id, name)
                    );
                    INSERT INTO model_endpoints_v3_migrated (
                        id, name, capability, engine, account_id, model_name, model_revision,
                        quantization, accelerator, idle_ttl_seconds, max_session_seconds,
                        max_daily_cu, lifecycle_mode, keep_warm_active, pause_reason,
                        max_model_len, daily_estimated_cu, daily_cu_date, state, lease_epoch,
                        provider_runtime_id, session_name, provider_mode, worker_port, warmed_at,
                        last_invoked_at, last_health_at, last_keepalive_at, health_failures,
                        rewake_attempts, next_rewake_at, last_error, created_at, updated_at
                    )
                    SELECT
                        id, name, capability, engine, account_id, model_name, model_revision,
                        quantization, accelerator, idle_ttl_seconds, max_session_seconds,
                        max_daily_cu, lifecycle_mode, keep_warm_active, pause_reason,
                        max_model_len, daily_estimated_cu, daily_cu_date, state, lease_epoch,
                        provider_runtime_id, session_name, provider_mode, worker_port, warmed_at,
                        last_invoked_at, last_health_at, last_keepalive_at, health_failures,
                        rewake_attempts, next_rewake_at, last_error, created_at, updated_at
                    FROM model_endpoints;
                    DROP TABLE model_endpoints;
                    ALTER TABLE model_endpoints_v3_migrated RENAME TO model_endpoints;
                    COMMIT;
                    """
                )
            finally:
                await conn.execute("PRAGMA foreign_keys=ON;")
        # Idempotent schema upgrade v4: support engine='llamacpp', model_file, engine_config_json
        cur_ep_sql_v4 = await conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='model_endpoints'"
        )
        ep_sql_v4_row = await cur_ep_sql_v4.fetchone()
        await cur_ep_sql_v4.close()
        ep_sql_v4_str = str(ep_sql_v4_row[0]) if ep_sql_v4_row and ep_sql_v4_row[0] else ""
        if (
            "'llamacpp'" not in ep_sql_v4_str
            or "model_file" not in ep_sql_v4_str
            or "engine_config_json" not in ep_sql_v4_str
        ):
            cur_ep_cols_v4 = await conn.execute("PRAGMA table_info(model_endpoints)")
            ep_cols_v4 = {str(r[1]) for r in await cur_ep_cols_v4.fetchall()}
            await cur_ep_cols_v4.close()
            if "model_file" not in ep_cols_v4:
                await conn.execute("ALTER TABLE model_endpoints ADD COLUMN model_file TEXT")
            if "engine_config_json" not in ep_cols_v4:
                await conn.execute(
                    "ALTER TABLE model_endpoints ADD COLUMN engine_config_json TEXT"
                )
            await conn.commit()
            await conn.execute("PRAGMA foreign_keys=OFF;")
            try:
                await conn.executescript(
                    """
                    BEGIN;
                    CREATE TABLE model_endpoints_v4_migrated (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        capability TEXT NOT NULL CHECK(capability IN ('embedding','rerank','llm')),
                        engine TEXT NOT NULL DEFAULT 'auto'
                            CHECK(engine IN ('auto','vllm','llamacpp','strata','magnitude')),
                        account_id TEXT NOT NULL REFERENCES accounts(id),
                        model_name TEXT NOT NULL,
                        model_revision TEXT,
                        model_file TEXT,
                        quantization TEXT NOT NULL DEFAULT 'auto',
                        accelerator TEXT NOT NULL DEFAULT 'T4',
                        idle_ttl_seconds INTEGER NOT NULL DEFAULT 300
                            CHECK(idle_ttl_seconds BETWEEN 60 AND 7200),
                        max_session_seconds INTEGER NOT NULL DEFAULT 3600
                            CHECK(max_session_seconds BETWEEN 300 AND 7200),
                        max_daily_cu REAL NOT NULL DEFAULT 5.0,
                        lifecycle_mode TEXT NOT NULL DEFAULT 'scale_to_zero'
                            CHECK(lifecycle_mode IN ('scale_to_zero','always_on')),
                        keep_warm_active INTEGER NOT NULL DEFAULT 0,
                        pause_reason TEXT,
                        max_model_len INTEGER,
                        engine_config_json TEXT,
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
                        last_keepalive_at INTEGER,
                        health_failures INTEGER NOT NULL DEFAULT 0,
                        rewake_attempts INTEGER NOT NULL DEFAULT 0,
                        next_rewake_at INTEGER,
                        last_error TEXT,
                        created_at INTEGER NOT NULL,
                        updated_at INTEGER NOT NULL,
                        UNIQUE(account_id, name)
                    );
                    INSERT INTO model_endpoints_v4_migrated (
                        id, name, capability, engine, account_id, model_name, model_revision,
                        model_file, quantization, accelerator, idle_ttl_seconds,
                        max_session_seconds, max_daily_cu, lifecycle_mode, keep_warm_active,
                        pause_reason, max_model_len, engine_config_json, daily_estimated_cu,
                        daily_cu_date, state, lease_epoch, provider_runtime_id, session_name,
                        provider_mode, worker_port, warmed_at, last_invoked_at, last_health_at,
                        last_keepalive_at, health_failures, rewake_attempts, next_rewake_at,
                        last_error, created_at, updated_at
                    )
                    SELECT
                        id, name, capability, engine, account_id, model_name, model_revision,
                        model_file, quantization, accelerator, idle_ttl_seconds,
                        max_session_seconds, max_daily_cu, lifecycle_mode, keep_warm_active,
                        pause_reason, max_model_len, engine_config_json, daily_estimated_cu,
                        daily_cu_date, state, lease_epoch, provider_runtime_id, session_name,
                        provider_mode, worker_port, warmed_at, last_invoked_at, last_health_at,
                        last_keepalive_at, health_failures, rewake_attempts, next_rewake_at,
                        last_error, created_at, updated_at
                    FROM model_endpoints;
                    DROP TABLE model_endpoints;
                    ALTER TABLE model_endpoints_v4_migrated RENAME TO model_endpoints;
                    COMMIT;
                    """
                )
            except BaseException:
                if conn.in_transaction:
                    await conn.execute("ROLLBACK;")
                raise
            finally:
                if conn.in_transaction:
                    await conn.execute("ROLLBACK;")
                await conn.execute("PRAGMA foreign_keys=ON;")
        # Idempotent schema upgrade v5: support capability='image', engine='comfyui',
        # state='hunting', fallback/hunting columns, and image_generations table
        cur_ep_sql_v5 = await conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='model_endpoints'"
        )
        ep_sql_v5_row = await cur_ep_sql_v5.fetchone()
        await cur_ep_sql_v5.close()
        ep_sql_v5_str = str(ep_sql_v5_row[0]) if ep_sql_v5_row and ep_sql_v5_row[0] else ""
        if (
            "'image'" not in ep_sql_v5_str
            or "'comfyui'" not in ep_sql_v5_str
            or "'hunting'" not in ep_sql_v5_str
            or "accelerator_fallback_json" not in ep_sql_v5_str
        ):
            cur_ep_cols_v5 = await conn.execute("PRAGMA table_info(model_endpoints)")
            ep_cols_v5 = {str(r[1]) for r in await cur_ep_cols_v5.fetchall()}
            await cur_ep_cols_v5.close()
            if "accelerator_fallback_json" not in ep_cols_v5:
                await conn.execute(
                    "ALTER TABLE model_endpoints ADD COLUMN accelerator_fallback_json TEXT"
                )
            if "hunting_config_json" not in ep_cols_v5:
                await conn.execute(
                    "ALTER TABLE model_endpoints ADD COLUMN hunting_config_json TEXT"
                )
            if "active_accelerator" not in ep_cols_v5:
                await conn.execute(
                    "ALTER TABLE model_endpoints ADD COLUMN active_accelerator TEXT"
                )
            if "active_high_mem" not in ep_cols_v5:
                await conn.execute(
                    "ALTER TABLE model_endpoints "
                    "ADD COLUMN active_high_mem INTEGER NOT NULL DEFAULT 0"
                )
            if "hunting_started_at" not in ep_cols_v5:
                await conn.execute(
                    "ALTER TABLE model_endpoints ADD COLUMN hunting_started_at INTEGER"
                )
            if "hunting_attempts" not in ep_cols_v5:
                await conn.execute(
                    "ALTER TABLE model_endpoints "
                    "ADD COLUMN hunting_attempts INTEGER NOT NULL DEFAULT 0"
                )
            if "next_hunt_at" not in ep_cols_v5:
                await conn.execute("ALTER TABLE model_endpoints ADD COLUMN next_hunt_at INTEGER")
            if "hunting_status_detail" not in ep_cols_v5:
                await conn.execute(
                    "ALTER TABLE model_endpoints ADD COLUMN hunting_status_detail TEXT"
                )
            await conn.commit()
            await conn.execute("PRAGMA foreign_keys=OFF;")
            try:
                await conn.executescript(
                    """
                    BEGIN;
                    CREATE TABLE model_endpoints_v5_migrated (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        capability TEXT NOT NULL
                            CHECK(capability IN ('embedding','rerank','llm','image')),
                        engine TEXT NOT NULL DEFAULT 'auto'
                            CHECK(engine IN (
                                'auto','vllm','llamacpp','strata','magnitude','comfyui'
                            )),
                        account_id TEXT NOT NULL REFERENCES accounts(id),
                        model_name TEXT NOT NULL,
                        model_revision TEXT,
                        model_file TEXT,
                        quantization TEXT NOT NULL DEFAULT 'auto',
                        accelerator TEXT NOT NULL DEFAULT 'T4',
                        accelerator_fallback_json TEXT,
                        hunting_config_json TEXT,
                        active_accelerator TEXT,
                        active_high_mem INTEGER NOT NULL DEFAULT 0,
                        hunting_started_at INTEGER,
                        hunting_attempts INTEGER NOT NULL DEFAULT 0,
                        next_hunt_at INTEGER,
                        hunting_status_detail TEXT,
                        idle_ttl_seconds INTEGER NOT NULL DEFAULT 300
                            CHECK(idle_ttl_seconds BETWEEN 60 AND 7200),
                        max_session_seconds INTEGER NOT NULL DEFAULT 3600
                            CHECK(max_session_seconds BETWEEN 300 AND 7200),
                        max_daily_cu REAL NOT NULL DEFAULT 5.0,
                        lifecycle_mode TEXT NOT NULL DEFAULT 'scale_to_zero'
                            CHECK(lifecycle_mode IN ('scale_to_zero','always_on')),
                        keep_warm_active INTEGER NOT NULL DEFAULT 0,
                        pause_reason TEXT,
                        max_model_len INTEGER,
                        engine_config_json TEXT,
                        daily_estimated_cu REAL NOT NULL DEFAULT 0.0,
                        daily_cu_date TEXT NOT NULL DEFAULT '',
                        state TEXT NOT NULL DEFAULT 'sleeping' CHECK(state IN (
                            'sleeping','hunting','warming','warm','draining','stopping','error'
                        )),
                        lease_epoch INTEGER NOT NULL DEFAULT 0,
                        provider_runtime_id TEXT,
                        session_name TEXT,
                        provider_mode TEXT NOT NULL DEFAULT 'live',
                        worker_port INTEGER NOT NULL DEFAULT 18491,
                        warmed_at INTEGER,
                        last_invoked_at INTEGER,
                        last_health_at INTEGER,
                        last_keepalive_at INTEGER,
                        health_failures INTEGER NOT NULL DEFAULT 0,
                        rewake_attempts INTEGER NOT NULL DEFAULT 0,
                        next_rewake_at INTEGER,
                        last_error TEXT,
                        created_at INTEGER NOT NULL,
                        updated_at INTEGER NOT NULL,
                        UNIQUE(account_id, name)
                    );
                    INSERT INTO model_endpoints_v5_migrated (
                        id, name, capability, engine, account_id, model_name, model_revision,
                        model_file, quantization, accelerator, accelerator_fallback_json,
                        hunting_config_json, active_accelerator, active_high_mem,
                        hunting_started_at, hunting_attempts, next_hunt_at,
                        hunting_status_detail, idle_ttl_seconds, max_session_seconds,
                        max_daily_cu, lifecycle_mode, keep_warm_active, pause_reason,
                        max_model_len, engine_config_json, daily_estimated_cu, daily_cu_date,
                        state, lease_epoch, provider_runtime_id, session_name, provider_mode,
                        worker_port, warmed_at, last_invoked_at, last_health_at,
                        last_keepalive_at, health_failures, rewake_attempts, next_rewake_at,
                        last_error, created_at, updated_at
                    )
                    SELECT
                        id, name, capability, engine, account_id, model_name, model_revision,
                        model_file, quantization, accelerator, accelerator_fallback_json,
                        hunting_config_json, active_accelerator, active_high_mem,
                        hunting_started_at, hunting_attempts, next_hunt_at,
                        hunting_status_detail, idle_ttl_seconds, max_session_seconds,
                        max_daily_cu, lifecycle_mode, keep_warm_active, pause_reason,
                        max_model_len, engine_config_json, daily_estimated_cu, daily_cu_date,
                        state, lease_epoch, provider_runtime_id, session_name, provider_mode,
                        worker_port, warmed_at, last_invoked_at, last_health_at,
                        last_keepalive_at, health_failures, rewake_attempts, next_rewake_at,
                        last_error, created_at, updated_at
                    FROM model_endpoints;
                    DROP TABLE model_endpoints;
                    ALTER TABLE model_endpoints_v5_migrated RENAME TO model_endpoints;
                    COMMIT;
                    """
                )
            except BaseException:
                if conn.in_transaction:
                    await conn.execute("ROLLBACK;")
                raise
            finally:
                if conn.in_transaction:
                    await conn.execute("ROLLBACK;")
                await conn.execute("PRAGMA foreign_keys=ON;")
        # Idempotent v7 model_endpoints migration: schedule_config_json, studio_managed,
        # and extended idle_ttl_seconds (0 or 60..43200) / max_session_seconds (300..43200).
        cur_ep_v7 = await conn.execute("PRAGMA table_info(model_endpoints)")
        ep_cols_v7 = {str(row[1]) for row in await cur_ep_v7.fetchall()}
        await cur_ep_v7.close()
        if "schedule_config_json" not in ep_cols_v7:
            await conn.execute(
                "ALTER TABLE model_endpoints ADD COLUMN schedule_config_json TEXT"
            )
        if "studio_managed" not in ep_cols_v7:
            await conn.execute(
                "ALTER TABLE model_endpoints ADD COLUMN studio_managed INTEGER NOT NULL DEFAULT 0"
            )
        cur_ddl_v7 = await conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='model_endpoints'"
        )
        ddl_row_v7 = await cur_ddl_v7.fetchone()
        await cur_ddl_v7.close()
        me_ddl_v7 = str(ddl_row_v7[0]) if ddl_row_v7 and ddl_row_v7[0] else ""
        if "adopted_external" not in ep_cols_v7:
            await conn.execute(
                "ALTER TABLE model_endpoints "
                "ADD COLUMN adopted_external INTEGER NOT NULL DEFAULT 0"
            )
        if me_ddl_v7 and ("43200" not in me_ddl_v7 or "'audio'" not in me_ddl_v7):
            await conn.commit()
            await conn.execute("PRAGMA foreign_keys=OFF;")
            try:
                await conn.executescript(
                    """
                    BEGIN IMMEDIATE;
                    CREATE TABLE model_endpoints_v7_migrated (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        capability TEXT NOT NULL
                            CHECK(capability IN ('embedding','rerank','llm','image','audio')),
                        engine TEXT NOT NULL DEFAULT 'auto'
                            CHECK(engine IN (
                                'auto','vllm','llamacpp','strata','magnitude','comfyui'
                            )),
                        account_id TEXT NOT NULL REFERENCES accounts(id),
                        model_name TEXT NOT NULL,
                        model_revision TEXT,
                        model_file TEXT,
                        quantization TEXT NOT NULL DEFAULT 'auto',
                        accelerator TEXT NOT NULL DEFAULT 'T4',
                        accelerator_fallback_json TEXT,
                        hunting_config_json TEXT,
                        schedule_config_json TEXT,
                        studio_managed INTEGER NOT NULL DEFAULT 0,
                        active_accelerator TEXT,
                        active_high_mem INTEGER NOT NULL DEFAULT 0,
                        hunting_started_at INTEGER,
                        hunting_attempts INTEGER NOT NULL DEFAULT 0,
                        next_hunt_at INTEGER,
                        hunting_status_detail TEXT,
                        idle_ttl_seconds INTEGER NOT NULL DEFAULT 300
                            CHECK(idle_ttl_seconds = 0 OR idle_ttl_seconds BETWEEN 60 AND 43200),
                        max_session_seconds INTEGER NOT NULL DEFAULT 3600
                            CHECK(max_session_seconds BETWEEN 300 AND 43200),
                        max_daily_cu REAL NOT NULL DEFAULT 5.0,
                        lifecycle_mode TEXT NOT NULL DEFAULT 'scale_to_zero'
                            CHECK(lifecycle_mode IN ('scale_to_zero','always_on')),
                        keep_warm_active INTEGER NOT NULL DEFAULT 0,
                        pause_reason TEXT,
                        max_model_len INTEGER,
                        engine_config_json TEXT,
                        daily_estimated_cu REAL NOT NULL DEFAULT 0.0,
                        daily_cu_date TEXT NOT NULL DEFAULT '',
                        state TEXT NOT NULL DEFAULT 'sleeping' CHECK(state IN (
                            'sleeping','hunting','warming','warm','draining','stopping','error'
                        )),
                        lease_epoch INTEGER NOT NULL DEFAULT 0,
                        provider_runtime_id TEXT,
                        session_name TEXT,
                        adopted_external INTEGER NOT NULL DEFAULT 0,
                        provider_mode TEXT NOT NULL DEFAULT 'live',
                        worker_port INTEGER NOT NULL DEFAULT 18491,
                        warmed_at INTEGER,
                        last_invoked_at INTEGER,
                        last_health_at INTEGER,
                        last_keepalive_at INTEGER,
                        health_failures INTEGER NOT NULL DEFAULT 0,
                        rewake_attempts INTEGER NOT NULL DEFAULT 0,
                        next_rewake_at INTEGER,
                        last_error TEXT,
                        created_at INTEGER NOT NULL,
                        updated_at INTEGER NOT NULL
                    );
                    INSERT INTO model_endpoints_v7_migrated (
                        id, name, capability, engine, account_id, model_name, model_revision,
                        model_file, quantization, accelerator, accelerator_fallback_json,
                        hunting_config_json, schedule_config_json, studio_managed,
                        active_accelerator, active_high_mem, hunting_started_at,
                        hunting_attempts, next_hunt_at, hunting_status_detail,
                        idle_ttl_seconds, max_session_seconds, max_daily_cu, lifecycle_mode,
                        keep_warm_active, pause_reason, max_model_len, engine_config_json,
                        daily_estimated_cu, daily_cu_date, state, lease_epoch,
                        provider_runtime_id, session_name, adopted_external, provider_mode,
                        worker_port,
                        warmed_at, last_invoked_at, last_health_at, last_keepalive_at,
                        health_failures, rewake_attempts, next_rewake_at, last_error,
                        created_at, updated_at
                    )
                    SELECT
                        id, name, capability, engine, account_id, model_name, model_revision,
                        model_file, quantization, accelerator, accelerator_fallback_json,
                        hunting_config_json, schedule_config_json, studio_managed,
                        active_accelerator, active_high_mem, hunting_started_at,
                        hunting_attempts, next_hunt_at, hunting_status_detail,
                        idle_ttl_seconds, max_session_seconds, max_daily_cu, lifecycle_mode,
                        keep_warm_active, pause_reason, max_model_len, engine_config_json,
                        daily_estimated_cu, daily_cu_date, state, lease_epoch,
                        provider_runtime_id, session_name, adopted_external, provider_mode,
                        worker_port,
                        warmed_at, last_invoked_at, last_health_at, last_keepalive_at,
                        health_failures, rewake_attempts, next_rewake_at, last_error,
                        created_at, updated_at
                    FROM model_endpoints;
                    DROP TABLE model_endpoints;
                    ALTER TABLE model_endpoints_v7_migrated RENAME TO model_endpoints;
                    COMMIT;
                    """
                )
            except BaseException:
                if conn.in_transaction:
                    await conn.execute("ROLLBACK;")
                raise
            finally:
                if conn.in_transaction:
                    await conn.execute("ROLLBACK;")
                await conn.execute("PRAGMA foreign_keys=ON;")
        # Idempotent image_generations v5b/v6 migration: deleted_at + loras + multi-ref metadata
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS account_assign_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id TEXT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
                endpoint_id TEXT,
                accelerator TEXT NOT NULL,
                created_at INTEGER NOT NULL
            )
            """
        )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_account_assign_events_acc_time "
            "ON account_assign_events(account_id, created_at)"
        )
        cur_ig = await conn.execute("PRAGMA table_info(image_generations)")
        ig_cols = {str(row[1]) for row in await cur_ig.fetchall()}
        await cur_ig.close()
        if "deleted_at" not in ig_cols:
            await conn.execute("ALTER TABLE image_generations ADD COLUMN deleted_at INTEGER")
        if "loras_json" not in ig_cols:
            await conn.execute(
                "ALTER TABLE image_generations ADD COLUMN loras_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "reference_sha256s_json" not in ig_cols:
            await conn.execute(
                "ALTER TABLE image_generations "
                "ADD COLUMN reference_sha256s_json TEXT NOT NULL DEFAULT '[]'"
            )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_image_generations_owner_created "
            "ON image_generations(owner_id, created_at DESC, id DESC)"
        )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_image_generations_owner_ep_created "
            "ON image_generations(owner_id, endpoint_id, created_at DESC, id DESC)"
        )
        # Idempotent media_custom_loras migration: multi-source (huggingface/url/upload)
        cur_ml = await conn.execute("PRAGMA table_info(media_custom_loras)")
        ml_cols = {str(row[1]) for row in await cur_ml.fetchall()}
        await cur_ml.close()
        if "source_type" not in ml_cols:
            await conn.execute(
                "ALTER TABLE media_custom_loras "
                "ADD COLUMN source_type TEXT NOT NULL DEFAULT 'huggingface'"
            )
        if "source_url" not in ml_cols:
            await conn.execute("ALTER TABLE media_custom_loras ADD COLUMN source_url TEXT")
        if "object_key" not in ml_cols:
            await conn.execute("ALTER TABLE media_custom_loras ADD COLUMN object_key TEXT")
        if "sha256" not in ml_cols:
            await conn.execute("ALTER TABLE media_custom_loras ADD COLUMN sha256 TEXT")
        # Idempotent schema upgrade: atomically allow family='moss_image' in custom media tables
        cur_mm_sql = await conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='media_custom_models'"
        )
        mm_sql_row = await cur_mm_sql.fetchone()
        await cur_mm_sql.close()
        mm_sql_str = str(mm_sql_row[0]) if mm_sql_row and mm_sql_row[0] else ""
        cur_ml_sql = await conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='media_custom_loras'"
        )
        ml_sql_row = await cur_ml_sql.fetchone()
        await cur_ml_sql.close()
        ml_sql_str = str(ml_sql_row[0]) if ml_sql_row and ml_sql_row[0] else ""

        moss_mig_parts: list[str] = []
        if mm_sql_str and "'moss_image'" not in mm_sql_str:
            moss_mig_parts.append(
                """
                CREATE TABLE media_custom_models_moss_migrated (
                    id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    media_kind TEXT NOT NULL DEFAULT 'image'
                        CHECK(media_kind IN ('image','video')),
                    family TEXT NOT NULL CHECK(family IN (
                        'anima','sdxl','qwen_image','minimax_h3_image','moss_image'
                    )),
                    primary_repo_id TEXT NOT NULL,
                    primary_repo_file TEXT NOT NULL,
                    primary_subdir TEXT NOT NULL,
                    primary_filename TEXT NOT NULL,
                    size_gib REAL NOT NULL DEFAULT 6.5,
                    supported_modes_json TEXT NOT NULL DEFAULT '["txt2img","img2img"]',
                    defaults_json TEXT NOT NULL DEFAULT '{}',
                    min_gpu_tier TEXT NOT NULL DEFAULT 'T4',
                    description TEXT NOT NULL DEFAULT '',
                    owner_id TEXT,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                INSERT INTO media_custom_models_moss_migrated (
                    id, display_name, media_kind, family, primary_repo_id, primary_repo_file,
                    primary_subdir, primary_filename, size_gib, supported_modes_json,
                    defaults_json, min_gpu_tier, description, owner_id, created_at, updated_at
                )
                SELECT
                    id, display_name, media_kind, family, primary_repo_id, primary_repo_file,
                    primary_subdir, primary_filename, size_gib, supported_modes_json,
                    defaults_json, min_gpu_tier, description, owner_id, created_at, updated_at
                FROM media_custom_models;
                DROP TABLE media_custom_models;
                ALTER TABLE media_custom_models_moss_migrated RENAME TO media_custom_models;
                """
            )
        if ml_sql_str and "'moss_image'" not in ml_sql_str:
            moss_mig_parts.append(
                """
                CREATE TABLE media_custom_loras_moss_migrated (
                    id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    family TEXT NOT NULL CHECK(family IN (
                        'anima','sdxl','qwen_image','minimax_h3_image','moss_image'
                    )),
                    source_type TEXT NOT NULL DEFAULT 'huggingface'
                        CHECK(source_type IN ('huggingface','url','upload')),
                    repo_id TEXT NOT NULL,
                    repo_file TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    source_url TEXT,
                    object_key TEXT,
                    sha256 TEXT,
                    size_gib REAL NOT NULL DEFAULT 0.25,
                    default_strength REAL NOT NULL DEFAULT 0.8,
                    compatibility_note TEXT NOT NULL DEFAULT '',
                    owner_id TEXT,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                INSERT INTO media_custom_loras_moss_migrated (
                    id, display_name, family, source_type, repo_id, repo_file, filename,
                    source_url, object_key, sha256, size_gib, default_strength,
                    compatibility_note, owner_id, created_at, updated_at
                )
                SELECT
                    id, display_name, family, source_type, repo_id, repo_file, filename,
                    source_url, object_key, sha256, size_gib, default_strength,
                    compatibility_note, owner_id, created_at, updated_at
                FROM media_custom_loras;
                DROP TABLE media_custom_loras;
                ALTER TABLE media_custom_loras_moss_migrated RENAME TO media_custom_loras;
                """
            )
        if moss_mig_parts:
            await conn.commit()
            moss_mig_script = "BEGIN;\n" + "\n".join(moss_mig_parts) + "\nCOMMIT;\n"

            async def _restore_fk_and_rollback() -> None:
                if conn.in_transaction:
                    await conn.execute("ROLLBACK;")
                await conn.execute("PRAGMA foreign_keys=ON;")

            active_exc: BaseException | None = None
            try:
                await conn.execute("PRAGMA foreign_keys=OFF;")
                await conn.executescript(moss_mig_script)
            except BaseException as exc:
                active_exc = exc
                raise
            finally:
                cleanup_task = asyncio.ensure_future(_restore_fk_and_rollback())
                cleanup_cancelled = False
                while not cleanup_task.done():
                    try:
                        await asyncio.shield(cleanup_task)
                    except asyncio.CancelledError:
                        cleanup_cancelled = True
                        continue
                if not cleanup_task.cancelled():
                    cleanup_exc = cleanup_task.exception()
                    if cleanup_exc is not None and active_exc is None:
                        raise cleanup_exc
                if cleanup_cancelled and active_exc is None:
                    raise asyncio.CancelledError
        # Backfill job_staged_refs for pre-upgrade active jobs referencing staged_uploads (N-02)
        cur_bf = await conn.execute(
            """
            SELECT id, payload_json FROM jobs
            WHERE status IN (
                'queued','provisioning','uploading','running',
                'downloading','stopping','cancel_requested'
            )
            """
        )
        active_job_rows = list(await cur_bf.fetchall())
        await cur_bf.close()
        for aj_id, aj_payload_raw in active_job_rows:
            try:
                aj_payload = json.loads(str(aj_payload_raw))
            except ValueError:
                continue
            if not isinstance(aj_payload, dict):
                continue
            inp_arts = aj_payload.get("input_artifacts")
            if not isinstance(inp_arts, list):
                continue
            for item in inp_arts:
                if not isinstance(item, dict):
                    continue
                rel_p = item.get("rel_path")
                if not isinstance(rel_p, str) or not rel_p:
                    continue
                cur_match = await conn.execute(
                    "SELECT id FROM staged_uploads WHERE rel_path = ?",
                    (rel_p,),
                )
                matched = list(await cur_match.fetchall())
                await cur_match.close()
                for mrow in matched:
                    await conn.execute(
                        """
                        INSERT OR IGNORE INTO job_staged_refs (job_id, staged_upload_id)
                        VALUES (?, ?)
                        """,
                        (str(aj_id), str(mrow[0])),
                    )
        # Migration v2 provenance guard (P1-01): DBs upgraded through intermediate releases
        # (e.g. 07bd413 -> 72eed65 -> current) lacked provider_mode_migration_version='2' and
        # had legacy rows defaulted to 'live'. Quarantine ALL pre-v2 unproven rows to
        # 'legacy_unknown' so historical Mock jobs can NEVER auto-dispatch into Live GPUs.
        cur_mv = await conn.execute(
            "SELECT value FROM control_plane_meta WHERE key = 'provider_mode_migration_version'"
        )
        mv_row = await cur_mv.fetchone()
        await cur_mv.close()
        if mv_row is None or str(mv_row[0]) != "2":
            await conn.execute(
                """
                UPDATE jobs
                SET provider_mode = 'legacy_unknown'
                WHERE provider_mode = 'live'
                  AND status IN (
                      'queued','provisioning','uploading','running',
                      'downloading','stopping','cancel_requested'
                  )
                """
            )
            await conn.execute(
                """
                UPDATE runtimes
                SET provider_mode = 'legacy_unknown'
                WHERE provider_mode = 'live' AND state != 'stopped'
                """
            )
            await conn.execute(
                """
                UPDATE model_endpoints
                SET provider_mode = 'legacy_unknown'
                WHERE provider_mode = 'live' AND state != 'sleeping'
                """
            )
            await conn.execute(
                """
                UPDATE accounts
                SET frozen_provider_mode = 'legacy_unknown'
                WHERE status = 'frozen'
                  AND (frozen_provider_mode IS NULL OR frozen_provider_mode = 'live')
                """
            )
            await conn.execute(
                """
                INSERT OR REPLACE INTO control_plane_meta (key, value)
                VALUES ('provider_mode_migration_version', '2')
                """
            )
        await conn.commit()
        self._quarantined = False
        self._conn = conn
        if str(self.db_path) != ":memory:":
            read_conn = await aiosqlite.connect(str(self.db_path))
            await read_conn.execute("PRAGMA busy_timeout=5000;")
            await read_conn.execute("PRAGMA query_only=ON;")
            self._read_conn = read_conn
        else:
            self._read_conn = conn

    async def get_or_create_installation_id(self) -> str:
        """Return a stable 8-hex installation identifier persisted in SQLite."""
        rconn = self._require_read_conn()
        cur = await rconn.execute(
            "SELECT value FROM control_plane_meta WHERE key = 'installation_id'"
        )
        row = await cur.fetchone()
        await cur.close()
        if row is not None and str(row[0]).strip():
            return str(row[0]).strip()
        async with self._write_tx() as conn:
            cur2 = await conn.execute(
                "SELECT value FROM control_plane_meta WHERE key = 'installation_id'"
            )
            row2 = await cur2.fetchone()
            await cur2.close()
            if row2 is not None and str(row2[0]).strip():
                return str(row2[0]).strip()
            inst_id = secrets.token_hex(4)
            await conn.execute(
                "INSERT INTO control_plane_meta (key, value) VALUES ('installation_id', ?)",
                (inst_id,),
            )
            await conn.commit()
            return inst_id

    async def get_meta(self, key: str) -> str | None:
        """Read an entry from control_plane_meta."""
        rconn = self._require_read_conn()
        cur = await rconn.execute(
            "SELECT value FROM control_plane_meta WHERE key = ?",
            (key,),
        )
        row = await cur.fetchone()
        await cur.close()
        return str(row[0]) if row is not None else None

    async def set_meta(self, key: str, value: str) -> None:
        """Upsert an entry in control_plane_meta."""
        async with self._write_tx() as conn:
            cur = await conn.execute(
                "INSERT OR REPLACE INTO control_plane_meta (key, value) VALUES (?, ?)",
                (key, value),
            )
            await cur.close()
            await conn.commit()

    async def close(self) -> None:
        if self._read_conn is not None and self._read_conn is not self._conn:
            await self._read_conn.close()
            self._read_conn = None
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
            self._read_conn = None

    # --- Accounts ---

    async def create_account(
        self,
        *,
        account_id: str,
        provider: str,
        label: str,
        max_monthly_cu: float | None = None,
    ) -> AccountRecord:
        ts = now_ms()
        async with self._write_tx() as conn:
            await conn.execute(
                """
                INSERT INTO accounts (id, provider, label, status, max_monthly_cu, created_at)
                VALUES (?, ?, ?, 'active', ?, ?)
                """,
                (account_id, provider, label, max_monthly_cu, ts),
            )
            await conn.commit()
        acc = await self.get_account(account_id)
        assert acc is not None
        return acc

    async def delete_account(self, account_id: str) -> bool:
        """Delete an account row (used to roll back failed credential vault writes)."""
        async with self._write_tx() as conn:
            cur = await conn.execute("DELETE FROM accounts WHERE id = ?", (account_id,))
            deleted = cur.rowcount > 0
            await cur.close()
            await conn.commit()
        return deleted

    async def get_account(self, account_id: str) -> AccountRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, provider, label, email, status, cu_balance, max_monthly_cu, created_at,
                   billing_unit, voucher_balance, frozen_provider_mode, freeze_epoch
            FROM accounts WHERE id = ?
            """,
            (account_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        return self._row_to_account(row) if row is not None else None

    async def list_accounts(self) -> list[AccountRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, provider, label, email, status, cu_balance, max_monthly_cu, created_at,
                   billing_unit, voucher_balance, frozen_provider_mode, freeze_epoch
            FROM accounts ORDER BY created_at ASC
            """
        )
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_account(r) for r in rows]

    async def update_account_status(
        self,
        account_id: str,
        *,
        status: AccountStatus | None = None,
        email: str | None = None,
        cu_balance: float | None = None,
        billing_unit: str | None = None,
        frozen_provider_mode: str | None = None,
    ) -> bool:
        clear_freeze = 1 if status == AccountStatus.ACTIVE else 0
        inc_freeze = 1 if status == AccountStatus.FROZEN else 0
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE accounts
                SET status = COALESCE(?, status),
                    email = COALESCE(?, email),
                    cu_balance = COALESCE(?, cu_balance),
                    billing_unit = COALESCE(?, billing_unit),
                    frozen_provider_mode = CASE
                        WHEN ? = 1 THEN NULL
                        WHEN ? IS NOT NULL THEN ?
                        ELSE frozen_provider_mode
                    END,
                    freeze_epoch = CASE
                        WHEN ? = 1 THEN freeze_epoch + 1
                        ELSE freeze_epoch
                    END
                WHERE id = ?
                RETURNING id
                """,
                (
                    status.value if status is not None else None,
                    email,
                    cu_balance,
                    billing_unit,
                    clear_freeze,
                    frozen_provider_mode,
                    frozen_provider_mode,
                    inc_freeze,
                    account_id,
                ),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.commit()
            return row is not None

    async def atomic_unfreeze_account_if_clean(
        self,
        account_id: str,
        *,
        expected_freeze_epoch: int,
        current_mode: str,
    ) -> tuple[str, AccountRecord | None]:
        """Atomically unfreeze an account ONLY if freeze_epoch matches and ZERO unconfirmed
        runtimes or endpoints appeared since pre-check (P1-03)."""
        async with self._write_tx() as conn:
            cur_acc = await conn.execute(
                """
                SELECT status, freeze_epoch, frozen_provider_mode
                FROM accounts
                WHERE id = ?
                """,
                (account_id,),
            )
            acc_row = await cur_acc.fetchone()
            await cur_acc.close()
            if acc_row is None:
                return ("not_found", None)
            st_val = str(acc_row[0])
            cur_epoch = int(acc_row[1])
            f_mode = str(acc_row[2]) if acc_row[2] is not None else None
            if f_mode is not None and f_mode != current_mode:
                return ("mode_mismatch", None)
            if cur_epoch != expected_freeze_epoch:
                return ("freeze_epoch_changed", None)

            # Re-verify ZERO unconfirmed or cross-mode active runtimes inside write tx
            cur_rt = await conn.execute(
                """
                SELECT id, state, provider_mode FROM runtimes
                WHERE account_id = ?
                  AND state IN ('creating','active','stopping','orphan','unknown')
                """,
                (account_id,),
            )
            rt_rows = list(await cur_rt.fetchall())
            await cur_rt.close()
            for _rid, rst, rmode in rt_rows:
                if str(rmode) != current_mode:
                    return ("mode_mismatch", None)
                if str(rst) in ("unknown", "stopping", "orphan"):
                    return ("unconfirmed_resources_pending", None)

            cur_ep = await conn.execute(
                """
                SELECT id, state, provider_mode FROM model_endpoints
                WHERE account_id = ?
                  AND (provider_runtime_id IS NOT NULL OR session_name IS NOT NULL)
                """,
                (account_id,),
            )
            ep_rows = list(await cur_ep.fetchall())
            await cur_ep.close()
            for _eid, est, emode in ep_rows:
                if str(emode) != current_mode:
                    return ("mode_mismatch", None)
                if str(est) in ("error", "stopping"):
                    return ("unconfirmed_resources_pending", None)

            if st_val != AccountStatus.FROZEN.value:
                await conn.commit()
                acc = await self.get_account(account_id)
                return ("already_active", acc)

            upd = await conn.execute(
                """
                UPDATE accounts
                SET status = 'active', frozen_provider_mode = NULL
                WHERE id = ? AND status = 'frozen' AND freeze_epoch = ?
                RETURNING id
                """,
                (account_id, expected_freeze_epoch),
            )
            hit = await upd.fetchone()
            await upd.close()
            await conn.commit()
            if hit is None:
                return ("freeze_epoch_changed", None)
        acc = await self.get_account(account_id)
        return ("unfrozen", acc)

    async def confirm_legacy_job_mode(
        self, job_id: str, *, target_mode: str, note: str = ""
    ) -> JobRecord | None:
        """Explicitly confirm execution mode for a quarantined 'legacy_unknown' queued job."""
        ts = now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE jobs
                SET provider_mode = ?, updated_at = ?
                WHERE id = ? AND status = 'queued' AND provider_mode = 'legacy_unknown'
                RETURNING id
                """,
                (target_mode, ts, job_id),
            )
            hit = await cur.fetchone()
            await cur.close()
            if hit is None:
                return None
            await conn.execute(
                """
                INSERT INTO job_events (job_id, event_type, detail_json, created_at)
                VALUES (?, 'legacy_mode_confirmed', ?, ?)
                """,
                (job_id, json.dumps({"target_mode": target_mode, "note": note[:300]}), ts),
            )
            await conn.commit()
        return await self.get_job(job_id)

    # --- Usage Snapshots ---

    async def record_usage_snapshot(
        self,
        *,
        account_id: str,
        cu_balance: float,
        usage_rate_per_hr: float,
        active_assignments: int,
        billing_unit: str = "CU",
        voucher_balance: float | None = None,
    ) -> UsageSnapshot:
        ts = now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                INSERT INTO usage_snapshots (
                    account_id, cu_balance, usage_rate_per_hr, active_assignments,
                    sampled_at, billing_unit, voucher_balance
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                RETURNING id
                """,
                (
                    account_id,
                    cu_balance,
                    usage_rate_per_hr,
                    active_assignments,
                    ts,
                    billing_unit,
                    voucher_balance,
                ),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.execute(
                """
                UPDATE accounts
                SET cu_balance = ?, billing_unit = ?, voucher_balance = ?
                WHERE id = ?
                """,
                (cu_balance, billing_unit, voucher_balance, account_id),
            )
            await conn.commit()
        return UsageSnapshot(
            id=int(row[0]) if row else None,
            account_id=account_id,
            cu_balance=cu_balance,
            usage_rate_per_hr=usage_rate_per_hr,
            active_assignments=active_assignments,
            sampled_at=ts,
            billing_unit=billing_unit,
            voucher_balance=voucher_balance,
        )

    async def latest_usage_snapshot(self, account_id: str) -> UsageSnapshot | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, account_id, cu_balance, usage_rate_per_hr, active_assignments,
                   sampled_at, billing_unit, voucher_balance
            FROM usage_snapshots
            WHERE account_id = ?
            ORDER BY sampled_at DESC
            LIMIT 1
            """,
            (account_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return None
        return UsageSnapshot(
            id=int(row[0]),
            account_id=str(row[1]),
            cu_balance=float(row[2]),
            usage_rate_per_hr=float(row[3]),
            active_assignments=int(row[4]),
            sampled_at=int(row[5]),
            billing_unit=str(row[6]) if row[6] is not None else "CU",
            voucher_balance=float(row[7]) if row[7] is not None else None,
        )

    # --- Jobs ---

    async def submit_job(
        self,
        *,
        account_id: str,
        idempotency_key: str,
        payload: dict[str, Any],
        template_name: str | None = None,
        timeout_seconds: int = 300,
        max_cu_budget: float = 2.0,
        estimated_cu: float = 0.0,
        owner_user_id: str | None = None,
        idempotency_namespace: str = "",
        provider_mode: str = "live",
        staged_upload_ids: list[str] | None = None,
    ) -> tuple[JobRecord, bool]:
        job_id = new_uuid()
        # Exclude per-attempt random env_vault_ref from payload_hash so concurrent identical
        # idempotent submissions compute the exact same hash while owning independent vault keys
        # (P1-06, P3-04).
        payload_for_hash = {k: v for k, v in payload.items() if k != "env_vault_ref"}
        p_hash = hash_payload(
            {
                "payload": payload_for_hash,
                "template_name": template_name,
                "timeout_seconds": timeout_seconds,
                "max_cu_budget": max_cu_budget,
            }
        )
        p_json = json.dumps(payload, sort_keys=True)

        async with self._write_tx() as conn:
            # Compute submission timestamp INSIDE _write_tx so TTL check is strictly ordered
            # with atomic 'deleting' claims by the staged-upload cleaner (R-07).
            ts = now_ms()
            existing_cur = await conn.execute(
                """
                SELECT id, payload_hash FROM jobs
                WHERE account_id = ? AND idempotency_namespace = ? AND idempotency_key = ?
                """,
                (account_id, idempotency_namespace, idempotency_key),
            )
            existing = await existing_cur.fetchone()
            await existing_cur.close()
            if existing is not None:
                existing_id, existing_hash = str(existing[0]), str(existing[1])
                if existing_hash != p_hash:
                    raise IdempotencyConflictError(
                        f"idempotency_key={idempotency_key!r} reused with different payload"
                    )
                existing_job = await self.get_job(existing_id)
                assert existing_job is not None
                return existing_job, False

            # Atomically verify referenced staged uploads are still ready and unexpired (R-07)
            valid_staged_ids: list[str] = []
            for stg_id in staged_upload_ids or []:
                stg_cur = await conn.execute(
                    """
                    SELECT id FROM staged_uploads
                    WHERE id = ? AND status = 'ready'
                      AND (expires_at IS NULL OR expires_at > ?)
                    """,
                    (stg_id, ts),
                )
                stg_row = await stg_cur.fetchone()
                await stg_cur.close()
                if stg_row is None:
                    raise StagedUploadExpiredError(
                        f"Staged upload '{stg_id}' is missing or expired"
                    )
                valid_staged_ids.append(stg_id)

            acc_cur = await conn.execute(
                "SELECT max_monthly_cu FROM accounts WHERE id = ?",
                (account_id,),
            )
            acc_row = await acc_cur.fetchone()
            await acc_cur.close()
            if acc_row is not None and acc_row[0] is not None:
                cap = float(acc_row[0])
                since_ms = ts - 30 * 86_400 * 1000
                used = await self._sum_account_monthly_cu_in_tx(conn, account_id, since_ms)
                if used + estimated_cu > cap:
                    raise MonthlyBudgetExceededError(
                        f"Account '{account_id}' monthly estimated CU "
                        f"({used:.2f} + {estimated_cu:.2f}) exceeds max_monthly_cu ({cap:.2f})"
                    )

            cur = await conn.execute(
                """
                INSERT INTO jobs (
                    id, account_id, idempotency_key, payload_hash, template_name,
                    payload_json, status, timeout_seconds, max_cu_budget, estimated_cu,
                    created_at, updated_at, owner_user_id, idempotency_namespace,
                    provider_mode
                )
                VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id, idempotency_namespace, idempotency_key) DO NOTHING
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
                    estimated_cu,
                    ts,
                    ts,
                    owner_user_id,
                    idempotency_namespace,
                    provider_mode,
                ),
            )
            row = await cur.fetchone()
            await cur.close()
            if row is not None:
                created_id = str(row[0])
                for stg_id in valid_staged_ids:
                    await conn.execute(
                        """
                        INSERT OR IGNORE INTO job_staged_refs (job_id, staged_upload_id)
                        VALUES (?, ?)
                        """,
                        (created_id, stg_id),
                    )
                await conn.commit()
                created_job = await self.get_job(created_id)
                assert created_job is not None
                return created_job, True

            cur2 = await conn.execute(
                """
                SELECT id, payload_hash FROM jobs
                WHERE account_id = ? AND idempotency_namespace = ? AND idempotency_key = ?
                """,
                (account_id, idempotency_namespace, idempotency_key),
            )
            existing2 = await cur2.fetchone()
            await cur2.close()
            await conn.commit()
            if existing2 is None:
                raise RuntimeError("Idempotent lookup failed after ON CONFLICT")
            existing_id, existing_hash = str(existing2[0]), str(existing2[1])
            if existing_hash != p_hash:
                raise IdempotencyConflictError(
                    f"idempotency_key={idempotency_key!r} reused with different payload"
                )
            existing_job = await self.get_job(existing_id)
            assert existing_job is not None
            return existing_job, False

    async def claim_next_job(
        self,
        worker_id: str,
        lease_ttl_ms: int = 30_000,
        *,
        allow_gpu: bool = True,
        provider_mode: str | None = None,
    ) -> JobRecord | None:
        async with self._write_tx() as conn:
            ts = now_ms()
            exp = ts + lease_ttl_ms
            since_ms = ts - 30 * 86_400 * 1000
            # Keyset-paginated scan with per-account exhaustion cache eliminates global
            # head-of-line queue starvation when one account's queued jobs exceed cap (P1-04).
            exhausted_accounts: set[str] = set()
            cursor_created = -1
            cursor_id = ""
            picked_id: str | None = None
            while picked_id is None:
                if allow_gpu:
                    cur = await conn.execute(
                        """
                        SELECT j.id, j.account_id, a.max_monthly_cu, j.created_at
                        FROM jobs j
                        JOIN accounts a ON a.id = j.account_id
                        WHERE j.status = 'queued'
                          AND a.status = 'active'
                          AND (? IS NULL OR j.provider_mode = ?)
                          AND (j.created_at > ? OR (j.created_at = ? AND j.id > ?))
                        ORDER BY j.created_at ASC, j.id ASC
                        LIMIT 50
                        """,
                        (provider_mode, provider_mode, cursor_created, cursor_created, cursor_id),
                    )
                else:
                    cur = await conn.execute(
                        """
                        SELECT j.id, j.account_id, a.max_monthly_cu, j.created_at
                        FROM jobs j
                        JOIN accounts a ON a.id = j.account_id
                        WHERE j.status = 'queued'
                          AND a.status = 'active'
                          AND (? IS NULL OR j.provider_mode = ?)
                          AND COALESCE(json_extract(j.payload_json, '$.accelerator'), 'CPU') = 'CPU'
                          AND (j.created_at > ? OR (j.created_at = ? AND j.id > ?))
                        ORDER BY j.created_at ASC, j.id ASC
                        LIMIT 50
                        """,
                        (provider_mode, provider_mode, cursor_created, cursor_created, cursor_id),
                    )
                candidates = list(await cur.fetchall())
                await cur.close()
                if not candidates:
                    break
                for cand in candidates:
                    c_id = str(cand[0])
                    c_acc = str(cand[1])
                    c_cap = float(cand[2]) if cand[2] is not None else None
                    cursor_created = int(cand[3])
                    cursor_id = c_id
                    if c_acc in exhausted_accounts:
                        continue
                    if c_cap is not None:
                        used = await self._sum_account_monthly_cu_in_tx(conn, c_acc, since_ms)
                        if used > c_cap + 1e-6:
                            exhausted_accounts.add(c_acc)
                            continue
                    picked_id = c_id
                    break
            if picked_id is None:
                return None
            cur2 = await conn.execute(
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
                RETURNING id, account_id, idempotency_key, payload_hash, template_name,
                          payload_json, status, runtime_id, runtime_cleanup_state,
                          attempt, max_attempts, lease_owner, lease_epoch, lease_expires_at,
                          timeout_seconds, max_cu_budget, estimated_cu,
                          error_code, error_message, created_at, updated_at,
                          started_at, finished_at, owner_user_id, actual_cu, provider_mode
                """,
                (worker_id, exp, ts, ts, picked_id, ts),
            )
            row = await cur2.fetchone()
            await cur2.close()
            await conn.commit()
            return self._row_to_job(row) if row is not None else None

    async def requeue_job_for_kill_switch(
        self, job_id: str, *, worker_id: str, lease_epoch: int
    ) -> bool:
        """Return a claimed GPU job to queued before provisioning when kill switch fires."""
        ts = now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE jobs
                SET status = 'queued',
                    lease_owner = NULL,
                    lease_expires_at = NULL,
                    started_at = NULL,
                    updated_at = ?
                WHERE id = ?
                  AND lease_owner = ?
                  AND lease_epoch = ?
                  AND status = 'provisioning'
                  AND runtime_id IS NULL
                RETURNING id
                """,
                (ts, job_id, worker_id, lease_epoch),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.commit()
            return row is not None

    async def heartbeat(
        self, job_id: str, worker_id: str, lease_epoch: int, lease_ttl_ms: int = 30_000
    ) -> bool:
        ts = now_ms()
        exp = ts + lease_ttl_ms
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE jobs
                SET lease_expires_at = ?, updated_at = ?
                WHERE id = ?
                  AND lease_owner = ?
                  AND lease_epoch = ?
                  AND lease_expires_at >= ?
                  AND status NOT IN ('succeeded','failed','cancelled','interrupted','unknown')
                RETURNING id
                """,
                (exp, ts, job_id, worker_id, lease_epoch, ts),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.commit()
            return row is not None

    async def fenced_transition(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_epoch: int,
        expected_statuses: tuple[JobStatus, ...],
        new_status: JobStatus,
        runtime_cleanup_state: CleanupState | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        actual_cu: float | None = None,
    ) -> bool:
        """All worker state writes carry owner + epoch + expected status guards."""
        ts = now_ms()
        finished_at = (
            ts
            if new_status
            in (
                JobStatus.SUCCEEDED,
                JobStatus.FAILED,
                JobStatus.CANCELLED,
                JobStatus.INTERRUPTED,
                JobStatus.UNKNOWN,
            )
            else None
        )
        expected_vals = {s.value for s in expected_statuses}
        async with self._write_tx() as conn:
            cur_chk = await conn.execute(
                """
                SELECT status FROM jobs
                WHERE id = ? AND lease_owner = ? AND lease_epoch = ? AND lease_expires_at >= ?
                """,
                (job_id, worker_id, lease_epoch, ts),
            )
            row_chk = await cur_chk.fetchone()
            await cur_chk.close()
            if row_chk is None or str(row_chk[0]) not in expected_vals:
                return False

            cur = await conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    runtime_cleanup_state = COALESCE(?, runtime_cleanup_state),
                    error_code = COALESCE(?, error_code),
                    error_message = COALESCE(?, error_message),
                    actual_cu = COALESCE(?, actual_cu),
                    finished_at = COALESCE(?, finished_at),
                    updated_at = ?
                WHERE id = ?
                  AND lease_owner = ?
                  AND lease_epoch = ?
                  AND lease_expires_at >= ?
                  AND status = ?
                RETURNING id
                """,
                (
                    new_status.value,
                    runtime_cleanup_state.value if runtime_cleanup_state is not None else None,
                    error_code,
                    error_message,
                    actual_cu,
                    finished_at,
                    ts,
                    job_id,
                    worker_id,
                    lease_epoch,
                    ts,
                    str(row_chk[0]),
                ),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.commit()
            return row is not None

    async def request_cancel(self, job_id: str) -> JobRecord | None:
        ts = now_ms()
        async with self._write_tx() as conn:
            cur_q = await conn.execute(
                """
                UPDATE jobs
                SET status = 'cancelled',
                    runtime_cleanup_state = 'released',
                    actual_cu = 0.0,
                    finished_at = ?,
                    updated_at = ?
                WHERE id = ? AND status = 'queued'
                RETURNING id
                """,
                (ts, ts, job_id),
            )
            row_q = await cur_q.fetchone()
            await cur_q.close()
            if row_q is not None:
                await conn.commit()
                return await self.get_job(job_id)

            cur = await conn.execute(
                """
                UPDATE jobs
                SET status = 'cancel_requested',
                    runtime_cleanup_state = CASE
                        WHEN runtime_cleanup_state = 'active' THEN 'cleanup_pending'
                        ELSE runtime_cleanup_state
                    END,
                    updated_at = ?
                WHERE id = ?
                  AND status IN ('provisioning','uploading','running','downloading')
                RETURNING id
                """,
                (ts, job_id),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.commit()
            return await self.get_job(job_id) if row is not None else None

    async def get_job(self, job_id: str) -> JobRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, account_id, idempotency_key, payload_hash, template_name,
                   payload_json, status, runtime_id, runtime_cleanup_state,
                   attempt, max_attempts, lease_owner, lease_epoch, lease_expires_at,
                   timeout_seconds, max_cu_budget, estimated_cu,
                   error_code, error_message, created_at, updated_at,
                   started_at, finished_at, owner_user_id, actual_cu, provider_mode
            FROM jobs WHERE id = ?
            """,
            (job_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        return self._row_to_job(row) if row is not None else None

    @staticmethod
    def _like_pattern(q: str | None) -> str | None:
        if q is None:
            return None
        cleaned = q.strip().lower()
        if not cleaned:
            return None
        escaped = cleaned.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return f"%{escaped}%"

    async def list_jobs(
        self,
        limit: int = 50,
        *,
        offset: int = 0,
        status: str | None = None,
        account_id: str | None = None,
        template_name: str | None = None,
        q: str | None = None,
        owner_user_id: str | None = None,
    ) -> list[JobRecord]:
        conn = self._require_read_conn()
        pattern = self._like_pattern(q)
        cur = await conn.execute(
            """
            SELECT id, account_id, idempotency_key, payload_hash, template_name,
                   payload_json, status, runtime_id, runtime_cleanup_state,
                   attempt, max_attempts, lease_owner, lease_epoch, lease_expires_at,
                   timeout_seconds, max_cu_budget, estimated_cu,
                   error_code, error_message, created_at, updated_at,
                   started_at, finished_at, owner_user_id, actual_cu, provider_mode
            FROM jobs
            WHERE (? IS NULL OR status = ?)
              AND (? IS NULL OR account_id = ?)
              AND (? IS NULL OR template_name = ?)
              AND (? IS NULL OR owner_user_id = ?)
              AND (
                  ? IS NULL
                  OR lower(id) LIKE ? ESCAPE '\\'
                  OR lower(account_id) LIKE ? ESCAPE '\\'
                  OR lower(COALESCE(template_name, '')) LIKE ? ESCAPE '\\'
              )
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            (
                status,
                status,
                account_id,
                account_id,
                template_name,
                template_name,
                owner_user_id,
                owner_user_id,
                pattern,
                pattern,
                pattern,
                pattern,
                limit,
                offset,
            ),
        )
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_job(r) for r in rows]

    async def count_jobs(
        self,
        *,
        status: str | None = None,
        account_id: str | None = None,
        template_name: str | None = None,
        q: str | None = None,
        owner_user_id: str | None = None,
    ) -> int:
        conn = self._require_read_conn()
        pattern = self._like_pattern(q)
        cur = await conn.execute(
            """
            SELECT COUNT(*)
            FROM jobs
            WHERE (? IS NULL OR status = ?)
              AND (? IS NULL OR account_id = ?)
              AND (? IS NULL OR template_name = ?)
              AND (? IS NULL OR owner_user_id = ?)
              AND (
                  ? IS NULL
                  OR lower(id) LIKE ? ESCAPE '\\'
                  OR lower(account_id) LIKE ? ESCAPE '\\'
                  OR lower(COALESCE(template_name, '')) LIKE ? ESCAPE '\\'
              )
            """,
            (
                status,
                status,
                account_id,
                account_id,
                template_name,
                template_name,
                owner_user_id,
                owner_user_id,
                pattern,
                pattern,
                pattern,
                pattern,
            ),
        )
        row = await cur.fetchone()
        await cur.close()
        return int(row[0]) if row is not None else 0

    # --- Runtimes ---

    async def write_ahead_runtime(
        self,
        *,
        account_id: str,
        job_id: str,
        attempt_token: str,
        worker_id: str,
        lease_epoch: int,
        accelerator: str,
        provider_mode: str = "live",
    ) -> RuntimeRecord:
        ts = now_ms()
        rt_id = new_uuid()
        async with self._write_tx() as conn:
            cur_job = await conn.execute(
                """
                UPDATE jobs
                SET runtime_id = ?, runtime_cleanup_state = 'active', updated_at = ?
                WHERE id = ?
                  AND lease_owner = ?
                  AND lease_epoch = ?
                  AND lease_expires_at >= ?
                RETURNING id
                """,
                (rt_id, ts, job_id, worker_id, lease_epoch, ts),
            )
            hit = await cur_job.fetchone()
            await cur_job.close()
            if hit is None:
                raise LeaseLostError(f"Lease lost before write_ahead_runtime for job {job_id}")

            await conn.execute(
                """
                INSERT INTO runtimes (
                    id, account_id, job_id, attempt_token, lease_epoch,
                    accelerator, state, provider_mode, created_at, last_seen_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'creating', ?, ?, ?)
                """,
                (
                    rt_id,
                    account_id,
                    job_id,
                    attempt_token,
                    lease_epoch,
                    accelerator,
                    provider_mode,
                    ts,
                    ts,
                ),
            )
            await conn.commit()
        rt = await self.get_runtime(rt_id)
        assert rt is not None
        return rt

    async def bind_provider_runtime_id(
        self,
        runtime_id: str,
        provider_runtime_id: str,
        *,
        worker_id: str | None = None,
        lease_epoch: int | None = None,
    ) -> None:
        ts = now_ms()
        async with self._write_tx() as conn:
            if worker_id is not None and lease_epoch is not None:
                cur = await conn.execute(
                    """
                    UPDATE runtimes
                    SET provider_runtime_id = ?, state = 'active', last_seen_at = ?
                    WHERE id = ? AND state = 'creating' AND lease_epoch = ?
                      AND EXISTS (
                          SELECT 1 FROM jobs
                          WHERE jobs.id = runtimes.job_id
                            AND jobs.lease_owner = ?
                            AND jobs.lease_epoch = ?
                            AND jobs.lease_expires_at > ?
                            AND jobs.status NOT IN (
                                'cancel_requested', 'cancelled', 'failed', 'succeeded'
                            )
                      )
                    RETURNING id
                    """,
                    (provider_runtime_id, ts, runtime_id, lease_epoch, worker_id, lease_epoch, ts),
                )
                row = await cur.fetchone()
                await cur.close()
                await conn.commit()
                if row is None:
                    raise LeaseLostError(
                        f"Lost lease ownership before binding runtime '{runtime_id}'"
                    )
                return

            await conn.execute(
                """
                UPDATE runtimes
                SET provider_runtime_id = ?, state = 'active', last_seen_at = ?
                WHERE id = ?
                """,
                (provider_runtime_id, ts, runtime_id),
            )
            await conn.commit()

    async def record_late_provider_runtime_id(
        self, runtime_id: str, provider_runtime_id: str
    ) -> None:
        """Persist a late-returned provider runtime ID WITHOUT activating the runtime (R-06)."""
        ts = now_ms()
        async with self._write_tx() as conn:
            await conn.execute(
                """
                UPDATE runtimes
                SET provider_runtime_id = COALESCE(provider_runtime_id, ?), last_seen_at = ?
                WHERE id = ? AND state IN ('creating', 'stopping', 'unknown')
                """,
                (provider_runtime_id, ts, runtime_id),
            )
            await conn.commit()

    async def claim_runtime_release(
        self,
        runtime_id: str,
        *,
        owner: str,
        claim_ttl_ms: int = 120_000,
    ) -> tuple[str, RuntimeRecord | None]:
        """Atomically claim exclusive release ownership for a non-stopped runtime (P1-02)."""
        ts = now_ms()
        stale_before = ts - claim_ttl_ms
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                SELECT state, release_owner, release_claimed_at
                FROM runtimes
                WHERE id = ?
                """,
                (runtime_id,),
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                return ("not_found", None)
            state_val = str(row[0])
            cur_owner = str(row[1]) if row[1] is not None else None
            claimed_at = int(row[2]) if row[2] is not None else None
            if state_val == RuntimeState.STOPPED.value:
                rt = await self.get_runtime(runtime_id)
                return ("already_stopped", rt)
            if (
                cur_owner is not None
                and cur_owner != owner
                and claimed_at is not None
                and claimed_at >= stale_before
            ):
                rt = await self.get_runtime(runtime_id)
                return ("release_in_progress", rt)
            upd = await conn.execute(
                """
                UPDATE runtimes
                SET release_owner = ?, release_claimed_at = ?, last_seen_at = ?
                WHERE id = ?
                  AND state != 'stopped'
                  AND (
                      release_owner IS NULL
                      OR release_owner = ?
                      OR release_claimed_at IS NULL
                      OR release_claimed_at < ?
                  )
                RETURNING id
                """,
                (owner, ts, ts, runtime_id, owner, stale_before),
            )
            hit = await upd.fetchone()
            await upd.close()
            await conn.commit()
            if hit is None:
                rt = await self.get_runtime(runtime_id)
                if rt is not None and rt.state == RuntimeState.STOPPED:
                    return ("already_stopped", rt)
                return ("release_in_progress", rt)
        rt = await self.get_runtime(runtime_id)
        return ("claimed", rt)

    async def release_runtime_claim(
        self,
        runtime_id: str,
        *,
        owner: str,
        new_state: RuntimeState | None = None,
    ) -> None:
        """Release exclusive ownership after failed/aborted stop; NEVER downgrades STOPPED."""
        ts = now_ms()
        async with self._write_tx() as conn:
            if new_state is not None and new_state != RuntimeState.STOPPED:
                await conn.execute(
                    """
                    UPDATE runtimes
                    SET state = ?, release_owner = NULL, release_claimed_at = NULL,
                        last_seen_at = ?
                    WHERE id = ? AND release_owner = ? AND state != 'stopped'
                    """,
                    (new_state.value, ts, runtime_id, owner),
                )
            else:
                await conn.execute(
                    """
                    UPDATE runtimes
                    SET release_owner = NULL, release_claimed_at = NULL, last_seen_at = ?
                    WHERE id = ? AND release_owner = ?
                    """,
                    (ts, runtime_id, owner),
                )
            await conn.commit()

    async def atomic_confirm_runtime_released(
        self,
        runtime_id: str,
        *,
        release_owner: str | None = None,
        actual_cu: float | None = None,
        settled_at: int | None = None,
        audit_note: str | None = None,
    ) -> RuntimeRecord | None:
        """Atomically mark runtime STOPPED + job cleanup_state RELEASED + actual_cu + settled_at
        in ONE SQLite commit (P1-02, P2-07)."""
        ts = settled_at if settled_at is not None else now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                SELECT job_id, state, release_owner
                FROM runtimes
                WHERE id = ?
                """,
                (runtime_id,),
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                return None
            job_id = str(row[0]) if row[0] is not None else None
            cur_state = str(row[1])
            cur_owner = str(row[2]) if row[2] is not None else None
            if (
                release_owner is not None
                and cur_state != RuntimeState.STOPPED.value
                and cur_owner is not None
                and cur_owner != release_owner
            ):
                return None
            u1 = await conn.execute(
                """
                UPDATE runtimes
                SET state = 'stopped',
                    stopped_at = COALESCE(stopped_at, ?),
                    last_seen_at = ?,
                    release_owner = NULL,
                    release_claimed_at = NULL
                WHERE id = ?
                """,
                (ts, ts, runtime_id),
            )
            await u1.close()
            if job_id is not None:
                u2 = await conn.execute(
                    """
                    UPDATE jobs
                    SET runtime_cleanup_state = 'released',
                        actual_cu = COALESCE(?, actual_cu),
                        settled_at = CASE
                            WHEN ? IS NOT NULL THEN ?
                            ELSE COALESCE(settled_at, ?)
                        END,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (actual_cu, actual_cu, ts, ts, ts, job_id),
                )
                await u2.close()
                if audit_note:
                    u3 = await conn.execute(
                        """
                        INSERT INTO job_events (job_id, event_type, detail_json, created_at)
                        VALUES (?, 'runtime_manually_confirmed_stopped', ?, ?)
                        """,
                        (
                            job_id,
                            _safe_truncate_json(
                                json.dumps({"runtime_id": runtime_id, "note": audit_note[:300]}),
                                4096,
                            ),
                            ts,
                        ),
                    )
                    await u3.close()
            await conn.commit()
        return await self.get_runtime(runtime_id)

    async def update_runtime_state(
        self, runtime_id: str, state: RuntimeState, *, stopped: bool = False
    ) -> None:
        ts = now_ms()
        stopped_at = ts if stopped else None
        async with self._write_tx() as conn:
            if state == RuntimeState.STOPPED:
                await conn.execute(
                    """
                    UPDATE runtimes
                    SET state = 'stopped',
                        last_seen_at = ?,
                        stopped_at = COALESCE(stopped_at, ?),
                        release_owner = NULL,
                        release_claimed_at = NULL
                    WHERE id = ?
                    """,
                    (ts, stopped_at or ts, runtime_id),
                )
            else:
                # Monotonic terminal invariant (P1-02): NEVER downgrade STOPPED -> UNKNOWN/STOPPING
                await conn.execute(
                    """
                    UPDATE runtimes
                    SET state = ?, last_seen_at = ?, stopped_at = COALESCE(?, stopped_at)
                    WHERE id = ? AND state != 'stopped'
                    """,
                    (state.value, ts, stopped_at, runtime_id),
                )
            await conn.commit()

    async def find_unconfirmed_runtimes(
        self, *, provider_mode: str | None = None
    ) -> list[RuntimeRecord]:
        """List runtimes needing independent release confirmation regardless of job state (R-03)."""
        conn = self._require_read_conn()
        ts = now_ms()
        cur = await conn.execute(
            """
            SELECT r.id, r.account_id, r.job_id, r.attempt_token, r.provider_runtime_id,
                   r.lease_epoch, r.accelerator, r.state, r.created_at, r.last_seen_at,
                   r.stopped_at, r.provider_mode
            FROM runtimes r
            LEFT JOIN jobs j ON j.id = r.job_id
            WHERE r.state IN ('unknown', 'stopping', 'orphan')
              AND (? IS NULL OR r.provider_mode = ?)
              AND (
                  j.id IS NULL
                  OR j.status IN ('succeeded', 'failed', 'cancelled', 'interrupted')
                  OR j.lease_expires_at IS NULL
                  OR j.lease_expires_at < ?
              )
            ORDER BY r.created_at ASC
            """,
            (provider_mode, provider_mode, ts),
        )
        rows = list(await cur.fetchall())
        await cur.close()
        return [self._row_to_runtime(r) for r in rows]

    async def mark_job_cleanup_released(
        self, job_id: str, *, actual_cu: float | None = None
    ) -> None:
        """Mark a terminal job's runtime_cleanup_state RELEASED after delayed reconcile (R-03)."""
        ts = now_ms()
        async with self._write_tx() as conn:
            await conn.execute(
                """
                UPDATE jobs
                SET runtime_cleanup_state = 'released',
                    actual_cu = COALESCE(?, actual_cu),
                    updated_at = ?
                WHERE id = ?
                """,
                (actual_cu, ts, job_id),
            )
            await conn.commit()

    async def has_job_referencing_env_vault(self, env_vault_ref: str) -> bool:
        """Check whether ANY job row in SQLite references this vault secret key (N-06)."""
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT 1 FROM jobs
            WHERE json_extract(payload_json, '$.env_vault_ref') = ?
            LIMIT 1
            """,
            (env_vault_ref,),
        )
        row = await cur.fetchone()
        await cur.close()
        return row is not None

    async def list_active_env_vault_refs(self) -> set[str]:
        """Return all env_vault_ref keys still referenced by non-terminal jobs (P2-14 sweep)."""
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT DISTINCT json_extract(payload_json, '$.env_vault_ref')
            FROM jobs
            WHERE status IN (
                'queued','provisioning','uploading','running',
                'downloading','stopping','cancel_requested'
            )
              AND json_extract(payload_json, '$.env_vault_ref') IS NOT NULL
            """
        )
        rows = list(await cur.fetchall())
        await cur.close()
        return {str(r[0]) for r in rows if r[0]}

    async def migrate_legacy_plaintext_job_envs(self, vault: Any) -> int:
        """Encrypt any legacy plaintext env_vars on existing jobs into Vault on startup (P2-14)."""
        migrated = 0
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                SELECT id, account_id, idempotency_namespace, idempotency_key,
                       status, payload_json, template_name, timeout_seconds, max_cu_budget
                FROM jobs
                WHERE json_type(payload_json, '$.env_vars') = 'object'
                  AND payload_json != '{}'
                """
            )
            rows = list(await cur.fetchall())
            await cur.close()
            for (
                j_id,
                acc_id,
                ns,
                idem_key,
                j_status,
                raw_pj,
                tpl_name,
                timeout_s,
                max_cu,
            ) in rows:
                try:
                    payload = json.loads(str(raw_pj))
                except ValueError:
                    continue
                if not isinstance(payload, dict):
                    continue
                env_dict = payload.get("env_vars")
                if not isinstance(env_dict, dict) or not env_dict:
                    continue
                new_payload = dict(payload)
                new_payload.pop("env_vars", None)
                new_payload["env_var_keys"] = sorted(str(k) for k in env_dict)
                env_digest = hashlib.sha256(
                    json.dumps(env_dict, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()
                new_payload["env_vars_digest"] = env_digest
                # Recompute canonical payload_hash excluding env_vault_ref so post-migration
                # idempotent retries with the same payload match cleanly (P3-04).
                migrated_hash = hash_payload(
                    {
                        "payload": {
                            k: v for k, v in new_payload.items() if k != "env_vault_ref"
                        },
                        "template_name": str(tpl_name) if tpl_name is not None else None,
                        "timeout_seconds": int(timeout_s),
                        "max_cu_budget": float(max_cu),
                    }
                )
                if str(j_status) in {
                    "queued",
                    "provisioning",
                    "uploading",
                    "running",
                    "downloading",
                    "stopping",
                    "cancel_requested",
                }:
                    vault_ref = (
                        "je_mig_"
                        + hashlib.sha256(
                            f"{j_id}:{acc_id}:{ns}:{idem_key}:{env_digest}".encode()
                        ).hexdigest()[:20]
                    )
                    vault.save_account_secret_json(
                        vault_ref,
                        "job_env",
                        {str(k): str(v) for k, v in env_dict.items()},
                        overwrite=True,
                    )
                    new_payload["env_vault_ref"] = vault_ref
                await conn.execute(
                    "UPDATE jobs SET payload_json = ?, payload_hash = ? WHERE id = ?",
                    (json.dumps(new_payload, sort_keys=True), migrated_hash, str(j_id)),
                )
                migrated += 1
            if migrated:
                await conn.commit()
        return migrated

    async def get_runtime(self, runtime_id: str) -> RuntimeRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, account_id, job_id, attempt_token, provider_runtime_id,
                   lease_epoch, accelerator, state, created_at, last_seen_at,
                   stopped_at, provider_mode
            FROM runtimes WHERE id = ?
            """,
            (runtime_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        return self._row_to_runtime(row) if row is not None else None

    async def list_runtimes(self, active_only: bool = False) -> list[RuntimeRecord]:
        conn = self._require_read_conn()
        sql = """
            SELECT id, account_id, job_id, attempt_token, provider_runtime_id,
                   lease_epoch, accelerator, state, created_at, last_seen_at,
                   stopped_at, provider_mode
            FROM runtimes
        """
        if active_only:
            sql += " WHERE state IN ('creating','active','stopping','orphan','unknown')"
        sql += " ORDER BY created_at DESC"
        cur = await conn.execute(sql)
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_runtime(r) for r in rows]

    async def find_expired_in_flight_jobs(
        self,
        current_ms: int | None = None,
        *,
        provider_mode: str | None = None,
    ) -> list[JobRecord]:
        conn = self._require_read_conn()
        ts = current_ms if current_ms is not None else now_ms()
        cur = await conn.execute(
            """
            SELECT id, account_id, idempotency_key, payload_hash, template_name,
                   payload_json, status, runtime_id, runtime_cleanup_state,
                   attempt, max_attempts, lease_owner, lease_epoch, lease_expires_at,
                   timeout_seconds, max_cu_budget, estimated_cu,
                   error_code, error_message, created_at, updated_at,
                   started_at, finished_at, owner_user_id, actual_cu, provider_mode
            FROM jobs
            WHERE status IN (
                'provisioning','uploading','running',
                'downloading','stopping','cancel_requested'
            )
              AND lease_expires_at IS NOT NULL
              AND lease_expires_at < ?
              AND (? IS NULL OR provider_mode = ?)
            """,
            (ts, provider_mode, provider_mode),
        )
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_job(r) for r in rows]

    async def claim_expired_job_for_reconcile(
        self,
        job_id: str,
        *,
        expected_epoch: int,
        reconciler_id: str,
        lease_ttl_ms: int = 30_000,
        current_ms: int | None = None,
    ) -> int | None:
        """Atomically take ownership of an expired in-flight job by bumping lease_epoch."""
        ts = current_ms if current_ms is not None else now_ms()
        exp = ts + lease_ttl_ms
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE jobs
                SET lease_owner = ?,
                    lease_epoch = lease_epoch + 1,
                    lease_expires_at = ?,
                    updated_at = ?
                WHERE id = ?
                  AND lease_epoch = ?
                  AND lease_expires_at IS NOT NULL
                  AND lease_expires_at < ?
                  AND status IN (
                      'provisioning','uploading','running',
                      'downloading','stopping','cancel_requested'
                  )
                RETURNING lease_epoch
                """,
                (reconciler_id, exp, ts, job_id, expected_epoch, ts),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.commit()
            return int(row[0]) if row is not None else None

    async def mark_job_reconciled(
        self,
        job_id: str,
        *,
        reconciler_id: str,
        expected_epoch: int,
        status: JobStatus,
        cleanup_state: CleanupState,
        error_code: str,
        error_message: str,
        actual_cu: float | None = None,
    ) -> bool:
        ts = now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    runtime_cleanup_state = ?,
                    error_code = ?,
                    error_message = ?,
                    actual_cu = COALESCE(?, actual_cu),
                    finished_at = COALESCE(finished_at, ?),
                    updated_at = ?
                WHERE id = ? AND lease_owner = ? AND lease_epoch = ?
                RETURNING id
                """,
                (
                    status.value,
                    cleanup_state.value,
                    error_code,
                    error_message,
                    actual_cu,
                    ts,
                    ts,
                    job_id,
                    reconciler_id,
                    expected_epoch,
                ),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.commit()
            return row is not None

    # --- Events ---

    async def append_event(self, job_id: str, event_type: str, detail: dict[str, Any]) -> None:
        detail_str = _safe_truncate_json(
            json.dumps(detail, sort_keys=True, ensure_ascii=False), 4096
        )
        async with self._write_tx() as conn:
            await conn.execute(
                """
                INSERT INTO job_events (job_id, event_type, detail_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (job_id, event_type, detail_str, now_ms()),
            )
            await conn.commit()

    # --- Artifacts ---

    async def create_artifact(
        self,
        *,
        job_id: str,
        direction: str,
        filename: str,
        rel_path: str,
        size_bytes: int,
        sha256: str,
        expires_at: int | None = None,
        owner_user_id: str | None = None,
    ) -> ArtifactRecord:
        ts = now_ms()
        art_id = new_uuid()
        async with self._write_tx() as conn:
            await conn.execute(
                """
                INSERT INTO artifacts (
                    id, job_id, direction, filename, rel_path,
                    size_bytes, sha256, created_at, expires_at, owner_user_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    art_id,
                    job_id,
                    direction,
                    filename,
                    rel_path,
                    size_bytes,
                    sha256,
                    ts,
                    expires_at,
                    owner_user_id,
                ),
            )
            await conn.commit()
        art = await self.get_artifact(art_id)
        assert art is not None
        return art

    async def get_artifact(self, artifact_id: str) -> ArtifactRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, job_id, direction, filename, rel_path,
                   size_bytes, sha256, created_at, expires_at, owner_user_id
            FROM artifacts WHERE id = ?
            """,
            (artifact_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return None
        return ArtifactRecord(
            id=str(row[0]),
            job_id=str(row[1]),
            direction="input" if str(row[2]) == "input" else "output",
            filename=str(row[3]),
            rel_path=str(row[4]),
            size_bytes=int(row[5]),
            sha256=str(row[6]),
            created_at=int(row[7]),
            expires_at=int(row[8]) if row[8] is not None else None,
            owner_user_id=str(row[9]) if len(row) > 9 and row[9] is not None else None,
        )

    async def list_job_artifacts(self, job_id: str) -> list[ArtifactRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, job_id, direction, filename, rel_path,
                   size_bytes, sha256, created_at, expires_at, owner_user_id
            FROM artifacts WHERE job_id = ? ORDER BY created_at ASC
            """,
            (job_id,),
        )
        rows = await cur.fetchall()
        await cur.close()
        return [
            ArtifactRecord(
                id=str(r[0]),
                job_id=str(r[1]),
                direction="input" if str(r[2]) == "input" else "output",
                filename=str(r[3]),
                rel_path=str(r[4]),
                size_bytes=int(r[5]),
                sha256=str(r[6]),
                created_at=int(r[7]),
                expires_at=int(r[8]) if r[8] is not None else None,
                owner_user_id=str(r[9]) if len(r) > 9 and r[9] is not None else None,
            )
            for r in rows
        ]

    # --- Checkpoints ---

    async def create_checkpoint(
        self,
        *,
        job_id: str,
        step: int,
        rel_path: str,
        sha256: str,
        metadata: dict[str, Any] | None = None,
    ) -> CheckpointRecord:
        ts = now_ms()
        cp_id = new_uuid()
        meta_str = json.dumps(metadata or {}, sort_keys=True, ensure_ascii=False)
        async with self._write_tx() as conn:
            await conn.execute(
                """
                INSERT INTO checkpoints (
                    id, job_id, step, rel_path, sha256, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cp_id, job_id, step, rel_path, sha256, meta_str, ts),
            )
            await conn.commit()
        return CheckpointRecord(
            id=cp_id,
            job_id=job_id,
            step=step,
            rel_path=rel_path,
            sha256=sha256,
            metadata=metadata or {},
            created_at=ts,
        )

    async def get_checkpoint(self, checkpoint_id: str) -> CheckpointRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, job_id, step, rel_path, sha256, metadata_json, created_at
            FROM checkpoints WHERE id = ?
            """,
            (checkpoint_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return None
        return CheckpointRecord(
            id=str(row[0]),
            job_id=str(row[1]),
            step=int(row[2]),
            rel_path=str(row[3]),
            sha256=str(row[4]),
            metadata=json.loads(str(row[5])),
            created_at=int(row[6]),
        )

    async def list_job_checkpoints(self, job_id: str) -> list[CheckpointRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, job_id, step, rel_path, sha256, metadata_json, created_at
            FROM checkpoints WHERE job_id = ? ORDER BY step DESC, created_at DESC
            """,
            (job_id,),
        )
        rows = await cur.fetchall()
        await cur.close()
        return [
            CheckpointRecord(
                id=str(r[0]),
                job_id=str(r[1]),
                step=int(r[2]),
                rel_path=str(r[3]),
                sha256=str(r[4]),
                metadata=dict(json.loads(str(r[5]))),
                created_at=int(r[6]),
            )
            for r in rows
        ]

    @staticmethod
    async def _sum_account_monthly_cu_in_tx(
        conn: aiosqlite.Connection, account_id: str, since_ms: int
    ) -> float:
        """Unified 30d CU ledger: ALL active queued/in-flight jobs + 30d terminal + endpoints."""
        cur = await conn.execute(
            """
            SELECT (
                SELECT COALESCE(SUM(COALESCE(actual_cu, estimated_cu)), 0.0)
                FROM jobs
                WHERE account_id = ?
                  AND (
                      status IN (
                          'queued', 'provisioning', 'uploading', 'running',
                          'downloading', 'stopping', 'cancel_requested'
                      )
                      OR (
                          COALESCE(settled_at, finished_at, started_at, created_at) >= ?
                          AND (
                              status != 'cancelled'
                              OR runtime_id IS NOT NULL
                              OR started_at IS NOT NULL
                              OR COALESCE(actual_cu, 0.0) > 0.0
                          )
                      )
                  )
            ) + (
                SELECT COALESCE(SUM(delta_cu), 0.0)
                FROM account_cu_ledger
                WHERE account_id = ?
                  AND recorded_at >= ?
            )
            """,
            (account_id, since_ms, account_id, since_ms),
        )
        row = await cur.fetchone()
        await cur.close()
        return float(row[0]) if row is not None and row[0] is not None else 0.0

    @staticmethod
    async def _record_cu_ledger(
        conn: aiosqlite.Connection,
        *,
        account_id: str,
        source_type: str,
        source_id: str,
        delta_cu: float,
        recorded_at: int,
    ) -> None:
        if delta_cu <= 0.0:
            return
        cur = await conn.execute(
            """
            INSERT INTO account_cu_ledger (
                id, account_id, source_type, source_id, delta_cu, recorded_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (new_uuid(), account_id, source_type, source_id, round(delta_cu, 6), recorded_at),
        )
        await cur.close()

    async def sum_account_monthly_estimated_cu(self, account_id: str) -> float:
        """Sum trailing-30-day CU across batch jobs (including ran-then-cancelled) and endpoints."""
        conn = self._require_read_conn()
        since_ms = now_ms() - 30 * 86_400 * 1000
        return await self._sum_account_monthly_cu_in_tx(conn, account_id, since_ms)

    async def get_staged_upload_usage(
        self, *, owner_user_id: str | None = None
    ) -> tuple[int, int]:
        """Return (count, bytes) of ALL stored staged uploads incl. protected expired (N-05)."""
        conn = self._require_read_conn()
        if owner_user_id is not None:
            cur = await conn.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(size_bytes), 0)
                FROM staged_uploads
                WHERE owner_user_id = ? AND status IN ('pending', 'ready', 'deleting')
                """,
                (owner_user_id,),
            )
        else:
            cur = await conn.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(size_bytes), 0)
                FROM staged_uploads
                WHERE status IN ('pending', 'ready', 'deleting')
                """
            )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return 0, 0
        return int(row[0] or 0), int(row[1] or 0)

    async def reserve_staged_upload(
        self,
        *,
        filename: str,
        rel_path: str,
        size_bytes: int,
        owner_user_id: str | None = None,
        max_user_count: int = 50,
        max_user_bytes: int = 500 * 1024 * 1024,
        max_global_count: int = 200,
        max_global_bytes: int = 2000 * 1024 * 1024,
        ttl_seconds: int = 86_400,
    ) -> str:
        """Atomically check quotas (all stored rows) and insert pending reservation (R-08/N-05)."""
        up_id = new_uuid()
        async with self._write_tx() as conn:
            ts = now_ms()
            expires_at = ts + max(60, ttl_seconds) * 1000
            if owner_user_id is not None:
                cur_u = await conn.execute(
                    """
                    SELECT COUNT(*), COALESCE(SUM(size_bytes), 0)
                    FROM staged_uploads
                    WHERE owner_user_id = ? AND status IN ('pending', 'ready', 'deleting')
                    """,
                    (owner_user_id,),
                )
                u_row = await cur_u.fetchone()
                await cur_u.close()
                u_cnt = int(u_row[0] or 0) if u_row else 0
                u_bytes = int(u_row[1] or 0) if u_row else 0
                if u_cnt >= max_user_count or u_bytes + size_bytes > max_user_bytes:
                    raise StagedUploadQuotaError(
                        "User staged upload quota exceeded; wait for expired uploads to clear"
                    )
            cur_g = await conn.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(size_bytes), 0)
                FROM staged_uploads
                WHERE status IN ('pending', 'ready', 'deleting')
                """
            )
            g_row = await cur_g.fetchone()
            await cur_g.close()
            g_cnt = int(g_row[0] or 0) if g_row else 0
            g_bytes = int(g_row[1] or 0) if g_row else 0
            if g_cnt >= max_global_count or g_bytes + size_bytes > max_global_bytes:
                raise StagedUploadQuotaError("Global staged upload storage quota exceeded")
            await conn.execute(
                """
                INSERT INTO staged_uploads (
                    id, filename, rel_path, size_bytes, sha256, created_at,
                    owner_user_id, expires_at, status
                )
                VALUES (?, ?, ?, ?, '', ?, ?, ?, 'pending')
                """,
                (up_id, filename, rel_path, size_bytes, ts, owner_user_id, expires_at),
            )
            await conn.commit()
        return up_id

    async def confirm_staged_upload(
        self, upload_id: str, *, size_bytes: int, sha256: str
    ) -> ArtifactRecord:
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE staged_uploads
                SET size_bytes = ?, sha256 = ?, status = 'ready'
                WHERE id = ? AND status = 'pending'
                RETURNING id, filename, rel_path, size_bytes, sha256, created_at, owner_user_id
                """,
                (size_bytes, sha256, upload_id),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.commit()
        if row is None:
            raise RuntimeError(f"Staged upload reservation '{upload_id}' not found")
        return ArtifactRecord(
            id=str(row[0]),
            job_id="staged",
            owner_user_id=str(row[6]) if row[6] is not None else None,
            direction="input",
            filename=str(row[1]),
            rel_path=str(row[2]),
            size_bytes=int(row[3]),
            sha256=str(row[4]),
            created_at=int(row[5]),
        )

    async def delete_staged_upload(self, upload_id: str) -> None:
        async with self._write_tx() as conn:
            await conn.execute("DELETE FROM staged_uploads WHERE id = ?", (upload_id,))
            await conn.commit()

    async def mark_staged_upload_deleting(self, upload_id: str) -> None:
        """Mark a failed/cancelled upload as 'deleting' so reconciler retries object cleanup."""
        async with self._write_tx() as conn:
            await conn.execute(
                "UPDATE staged_uploads SET status = 'deleting' WHERE id = ?",
                (upload_id,),
            )
            await conn.commit()

    async def claim_expired_unreferenced_staged_uploads(
        self, *, now: int | None = None
    ) -> list[tuple[str, str]]:
        """Atomically claim exclusive delete ownership (status='deleting') in _write_tx (R-07)."""
        async with self._write_tx() as conn:
            cutoff = now if now is not None else now_ms()
            legacy_cutoff = cutoff - 86_400 * 1000
            pending_cutoff = cutoff - 600 * 1000
            cur = await conn.execute(
                """
                SELECT s.id, s.rel_path FROM staged_uploads s
                WHERE (
                    s.status = 'deleting'
                    OR (s.status = 'pending' AND s.created_at <= ?)
                    OR (s.expires_at IS NOT NULL AND s.expires_at <= ?)
                    OR (s.expires_at IS NULL AND s.created_at <= ?)
                )
                  AND NOT EXISTS (
                      SELECT 1 FROM job_staged_refs r
                      JOIN jobs j ON j.id = r.job_id
                      WHERE r.staged_upload_id = s.id
                        AND j.status IN (
                            'queued','provisioning','uploading','running',
                            'downloading','stopping','cancel_requested'
                        )
                  )
                LIMIT 200
                """,
                (pending_cutoff, cutoff, legacy_cutoff),
            )
            rows = list(await cur.fetchall())
            await cur.close()
            claimed: list[tuple[str, str]] = []
            for r in rows:
                uid, rpath = str(r[0]), str(r[1])
                await conn.execute(
                    "UPDATE staged_uploads SET status = 'deleting' WHERE id = ?",
                    (uid,),
                )
                claimed.append((uid, rpath))
            if claimed:
                await conn.commit()
            return claimed

    async def create_staged_upload(
        self,
        *,
        filename: str,
        rel_path: str,
        size_bytes: int,
        sha256: str,
        owner_user_id: str | None = None,
        ttl_seconds: int = 86_400,
    ) -> ArtifactRecord:
        ts = now_ms()
        expires_at = ts + max(60, ttl_seconds) * 1000
        up_id = new_uuid()
        async with self._write_tx() as conn:
            await conn.execute(
                """
                INSERT INTO staged_uploads (
                    id, filename, rel_path, size_bytes, sha256, created_at,
                    owner_user_id, expires_at, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ready')
                """,
                (up_id, filename, rel_path, size_bytes, sha256, ts, owner_user_id, expires_at),
            )
            await conn.commit()
        return ArtifactRecord(
            id=up_id,
            job_id="staged",
            owner_user_id=owner_user_id,
            direction="input",
            filename=filename,
            rel_path=rel_path,
            size_bytes=size_bytes,
            sha256=sha256,
            created_at=ts,
        )

    async def list_expired_unreferenced_staged_uploads(
        self, *, now: int | None = None
    ) -> list[tuple[str, str]]:
        """List (id, rel_path) for expired staged uploads NOT referenced by any active job."""
        cutoff = now if now is not None else now_ms()
        legacy_cutoff = cutoff - 86_400 * 1000
        pending_cutoff = cutoff - 600 * 1000
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT s.id, s.rel_path FROM staged_uploads s
            WHERE (
                (s.status = 'pending' AND s.created_at <= ?)
                OR (s.expires_at IS NOT NULL AND s.expires_at <= ?)
                OR (s.expires_at IS NULL AND s.created_at <= ?)
            )
              AND NOT EXISTS (
                  SELECT 1 FROM job_staged_refs r
                  JOIN jobs j ON j.id = r.job_id
                  WHERE r.staged_upload_id = s.id
                    AND j.status IN (
                        'queued','provisioning','uploading','running',
                        'downloading','stopping','cancel_requested'
                    )
              )
            LIMIT 200
            """,
            (pending_cutoff, cutoff, legacy_cutoff),
        )
        rows = list(await cur.fetchall())
        await cur.close()
        return [(str(r[0]), str(r[1])) for r in rows]

    async def delete_staged_uploads_by_ids(self, upload_ids: list[str]) -> int:
        if not upload_ids:
            return 0
        deleted = 0
        async with self._write_tx() as conn:
            for uid in upload_ids:
                cur = await conn.execute(
                    """
                    DELETE FROM staged_uploads
                    WHERE id = ?
                      AND NOT EXISTS (
                          SELECT 1 FROM job_staged_refs r
                          JOIN jobs j ON j.id = r.job_id
                          WHERE r.staged_upload_id = staged_uploads.id
                            AND j.status IN (
                                'queued','provisioning','uploading','running',
                                'downloading','stopping','cancel_requested'
                            )
                      )
                    """,
                    (uid,),
                )
                deleted += cur.rowcount
                await cur.close()
            await conn.commit()
        return deleted

    async def prune_expired_staged_uploads(self, *, now: int | None = None) -> list[str]:
        """Delete expired UNREFERENCED staged upload rows and return their rel_paths (R-07)."""
        candidates = await self.list_expired_unreferenced_staged_uploads(now=now)
        if not candidates:
            return []
        ids = [cid for cid, _ in candidates]
        await self.delete_staged_uploads_by_ids(ids)
        return [rp for _, rp in candidates]

    async def get_staged_upload(self, upload_id: str) -> ArtifactRecord | None:
        conn = self._require_read_conn()
        ts = now_ms()
        cur = await conn.execute(
            """
            SELECT id, filename, rel_path, size_bytes, sha256, created_at, owner_user_id
            FROM staged_uploads
            WHERE id = ? AND status = 'ready' AND (expires_at IS NULL OR expires_at > ?)
            """,
            (upload_id, ts),
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return None
        return ArtifactRecord(
            id=str(row[0]),
            job_id="staged",
            owner_user_id=str(row[6]) if len(row) > 6 and row[6] is not None else None,
            direction="input",
            filename=str(row[1]),
            rel_path=str(row[2]),
            size_bytes=int(row[3]),
            sha256=str(row[4]),
            created_at=int(row[5]),
        )

    # --- API Keys ---

    async def create_api_key(
        self, *, name: str, key_prefix: str, key_hash: str, scopes: list[str]
    ) -> ApiKeyRecord:
        ts = now_ms()
        key_id = new_uuid()
        async with self._write_tx() as conn:
            await conn.execute(
                """
                INSERT INTO api_keys (id, name, key_prefix, key_hash, scopes_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (key_id, name, key_prefix, key_hash, json.dumps(scopes), ts),
            )
            await conn.commit()
        return ApiKeyRecord(
            id=key_id, name=name, key_prefix=key_prefix, scopes=scopes, created_at=ts
        )

    async def list_api_keys(self) -> list[ApiKeyRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, name, key_prefix, scopes_json, revoked_at, created_at
            FROM api_keys ORDER BY created_at DESC
            """
        )
        rows = await cur.fetchall()
        await cur.close()
        return [
            ApiKeyRecord(
                id=str(r[0]),
                name=str(r[1]),
                key_prefix=str(r[2]),
                scopes=list(json.loads(str(r[3]))),
                revoked_at=int(r[4]) if r[4] is not None else None,
                created_at=int(r[5]),
            )
            for r in rows
        ]

    async def revoke_api_key(self, key_id: str) -> ApiKeyRecord | None:
        ts = now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE api_keys
                SET revoked_at = COALESCE(revoked_at, ?)
                WHERE id = ?
                RETURNING id, name, key_prefix, scopes_json, revoked_at, created_at
                """,
                (ts, key_id),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.commit()
        if row is None:
            return None
        return ApiKeyRecord(
            id=str(row[0]),
            name=str(row[1]),
            key_prefix=str(row[2]),
            scopes=list(json.loads(str(row[3]))),
            revoked_at=int(row[4]) if row[4] is not None else None,
            created_at=int(row[5]),
        )

    async def find_any_api_key_by_hash(self, key_hash: str) -> ApiKeyRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, name, key_prefix, scopes_json, revoked_at, created_at
            FROM api_keys WHERE key_hash = ?
            """,
            (key_hash,),
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return None
        return ApiKeyRecord(
            id=str(row[0]),
            name=str(row[1]),
            key_prefix=str(row[2]),
            scopes=list(json.loads(str(row[3]))),
            revoked_at=int(row[4]) if row[4] is not None else None,
            created_at=int(row[5]),
        )

    async def find_active_api_key_by_hash(self, key_hash: str) -> ApiKeyRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, name, key_prefix, scopes_json, revoked_at, created_at
            FROM api_keys
            WHERE key_hash = ? AND revoked_at IS NULL
            """,
            (key_hash,),
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return None
        return ApiKeyRecord(
            id=str(row[0]),
            name=str(row[1]),
            key_prefix=str(row[2]),
            scopes=list(json.loads(str(row[3]))),
            revoked_at=int(row[4]) if row[4] is not None else None,
            created_at=int(row[5]),
        )

    async def find_active_api_key_by_id(self, key_id: str) -> ApiKeyRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, name, key_prefix, scopes_json, revoked_at, created_at
            FROM api_keys
            WHERE id = ? AND revoked_at IS NULL
            """,
            (key_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return None
        return ApiKeyRecord(
            id=str(row[0]),
            name=str(row[1]),
            key_prefix=str(row[2]),
            scopes=list(json.loads(str(row[3]))),
            revoked_at=int(row[4]) if row[4] is not None else None,
            created_at=int(row[5]),
        )

    async def count_active_api_keys(self) -> int:
        conn = self._require_read_conn()
        cur = await conn.execute(
            "SELECT COUNT(*) FROM api_keys WHERE revoked_at IS NULL"
        )
        row = await cur.fetchone()
        await cur.close()
        return int(row[0]) if row is not None else 0

    # --- Webhooks ---

    async def create_webhook(
        self,
        *,
        webhook_id: str,
        name: str,
        url: str,
        events: list[str],
    ) -> WebhookRecord:
        now = now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                INSERT INTO webhooks (id, name, url, events_json, enabled, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (webhook_id, name, url, json.dumps(events), now),
            )
            await cur.close()
            await conn.commit()
        return WebhookRecord(
            id=webhook_id,
            name=name,
            url=url,
            events=events,
            enabled=True,
            created_at=now,
        )

    async def list_webhooks(self) -> list[WebhookRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, name, url, events_json, enabled, created_at
            FROM webhooks
            ORDER BY created_at DESC
            """
        )
        rows = await cur.fetchall()
        await cur.close()
        return [
            WebhookRecord(
                id=str(r[0]),
                name=str(r[1]),
                url=str(r[2]),
                events=list(json.loads(str(r[3]))),
                enabled=bool(r[4]),
                created_at=int(r[5]),
            )
            for r in rows
        ]

    async def get_webhook(self, webhook_id: str) -> WebhookRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, name, url, events_json, enabled, created_at
            FROM webhooks
            WHERE id = ?
            """,
            (webhook_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return None
        return WebhookRecord(
            id=str(row[0]),
            name=str(row[1]),
            url=str(row[2]),
            events=list(json.loads(str(row[3]))),
            enabled=bool(row[4]),
            created_at=int(row[5]),
        )

    async def delete_webhook(self, webhook_id: str) -> bool:
        async with self._write_tx() as conn:
            cur = await conn.execute("DELETE FROM webhooks WHERE id = ?", (webhook_id,))
            deleted = cur.rowcount > 0
            await cur.close()
            await conn.commit()
        return deleted

    async def record_webhook_delivery(
        self,
        *,
        webhook_id: str,
        event_type: str,
        payload_json: str,
        status: str,
        attempts: int,
        http_status: int | None,
        error_message: str | None,
        delivered_at: int | None = None,
    ) -> WebhookDeliveryRecord:
        did = new_uuid()
        now = now_ms()
        safe_payload = _safe_truncate_json(payload_json, 8192)
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                INSERT INTO webhook_deliveries (
                    id, webhook_id, event_type, payload_json, status, attempts,
                    http_status, error_message, created_at, delivered_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    did,
                    webhook_id,
                    event_type,
                    safe_payload,
                    status,
                    attempts,
                    http_status,
                    error_message[:512] if error_message else None,
                    now,
                    delivered_at,
                ),
            )
            await cur.close()
            await conn.commit()
        return WebhookDeliveryRecord(
            id=did,
            webhook_id=webhook_id,
            event_type=event_type,
            status=cast(Literal["pending", "delivered", "failed"], status),
            attempts=attempts,
            http_status=http_status,
            error_message=error_message[:512] if error_message else None,
            created_at=now,
            delivered_at=delivered_at,
        )

    async def list_webhook_deliveries(
        self, webhook_id: str, *, limit: int = 50
    ) -> list[WebhookDeliveryRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, webhook_id, event_type, status, attempts, http_status,
                   error_message, created_at, delivered_at
            FROM webhook_deliveries
            WHERE webhook_id = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (webhook_id, limit),
        )
        rows = await cur.fetchall()
        await cur.close()
        return [
            WebhookDeliveryRecord(
                id=str(r[0]),
                webhook_id=str(r[1]),
                event_type=str(r[2]),
                status=cast(Literal["pending", "delivered", "failed"], str(r[3])),
                attempts=int(r[4]),
                http_status=int(r[5]) if r[5] is not None else None,
                error_message=str(r[6]) if r[6] is not None else None,
                created_at=int(r[7]),
                delivered_at=int(r[8]) if r[8] is not None else None,
            )
            for r in rows
        ]

    # --- Model Endpoints (Scale-to-Zero) ---

    async def create_endpoint(
        self,
        *,
        endpoint_id: str,
        name: str,
        capability: EndpointCapability,
        engine: EndpointEngine = "auto",
        account_id: str,
        model_name: str,
        model_revision: str | None,
        model_file: str | None = None,
        quantization: str,
        accelerator: str,
        accelerator_fallback: list[AcceleratorTierSpec] | None = None,
        hunting_config: HuntingConfig | None = None,
        schedule_config: StudioScheduleConfig | None = None,
        studio_managed: bool = False,
        idle_ttl_seconds: int,
        max_session_seconds: int,
        max_daily_cu: float,
        lifecycle_mode: EndpointLifecycleMode = "scale_to_zero",
        keep_warm_active: bool = False,
        max_model_len: int | None = None,
        engine_config: dict[str, Any] | None = None,
    ) -> ModelEndpointRecord:
        now = now_ms()
        today = time.strftime("%Y-%m-%d", time.gmtime())
        cfg_json = (
            json.dumps(engine_config, ensure_ascii=False, sort_keys=True)
            if engine_config
            else None
        )
        fallback_json = (
            json.dumps([t.model_dump() for t in accelerator_fallback], ensure_ascii=False)
            if accelerator_fallback
            else None
        )
        hunt_json = (
            json.dumps(hunting_config.model_dump(), ensure_ascii=False)
            if hunting_config is not None
            else None
        )
        sched_json = (
            json.dumps(schedule_config.model_dump(), ensure_ascii=False)
            if schedule_config is not None
            else None
        )
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                INSERT INTO model_endpoints (
                    id, name, capability, engine, account_id, model_name, model_revision,
                    model_file, quantization, accelerator, accelerator_fallback_json,
                    hunting_config_json, schedule_config_json, studio_managed,
                    idle_ttl_seconds, max_session_seconds,
                    max_daily_cu, lifecycle_mode, keep_warm_active, max_model_len,
                    engine_config_json, daily_estimated_cu, daily_cu_date, state, lease_epoch,
                    created_at, updated_at
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, ?,
                    'sleeping', 0, ?, ?
                )
                """,
                (
                    endpoint_id,
                    name,
                    capability,
                    engine,
                    account_id,
                    model_name,
                    model_revision,
                    model_file,
                    quantization,
                    accelerator,
                    fallback_json,
                    hunt_json,
                    sched_json,
                    1 if studio_managed else 0,
                    idle_ttl_seconds,
                    max_session_seconds,
                    max_daily_cu,
                    lifecycle_mode,
                    1 if keep_warm_active else 0,
                    max_model_len,
                    cfg_json,
                    today,
                    now,
                    now,
                ),
            )
            await cur.close()
            await conn.commit()
        rec = await self.get_endpoint(endpoint_id)
        if rec is None:
            raise RuntimeError("Failed to read back created model endpoint")
        return rec

    async def list_scheduled_endpoints(self) -> list[ModelEndpointRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(_SQL_LIST_SCHEDULED_ENDPOINTS)
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_endpoint(r) for r in rows]

    async def list_hunting_endpoints(self) -> list[ModelEndpointRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(_SQL_LIST_HUNTING_ENDPOINTS)
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_endpoint(r) for r in rows]

    async def list_endpoints(self) -> list[ModelEndpointRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(_SQL_LIST_ENDPOINTS)
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_endpoint(r) for r in rows]

    async def list_always_on_endpoints(self) -> list[ModelEndpointRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(_SQL_LIST_ALWAYS_ON_ENDPOINTS)
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_endpoint(r) for r in rows]

    async def get_endpoint(self, endpoint_id: str) -> ModelEndpointRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(_SQL_GET_ENDPOINT_BY_ID, (endpoint_id,))
        row = await cur.fetchone()
        await cur.close()
        return self._row_to_endpoint(row) if row is not None else None

    async def update_endpoint_config(
        self,
        endpoint_id: str,
        *,
        name: str | None = None,
        account_id: str | None = None,
        lifecycle_mode: EndpointLifecycleMode | None = None,
        keep_warm_active: bool | None = None,
        pause_reason: EndpointPauseReason | None = None,
        clear_pause_reason: bool = False,
        idle_ttl_seconds: int | None = None,
        max_session_seconds: int | None = None,
        max_daily_cu: float | None = None,
        model_name: str | None = None,
        model_revision: str | None = None,
        set_model_revision: bool = False,
        model_file: str | None = None,
        set_model_file: bool = False,
        quantization: str | None = None,
        accelerator: str | None = None,
        accelerator_fallback: list[AcceleratorTierSpec] | None = None,
        set_accelerator_fallback: bool = False,
        hunting_config: HuntingConfig | None = None,
        set_hunting_config: bool = False,
        schedule_config: StudioScheduleConfig | None = None,
        set_schedule_config: bool = False,
        studio_managed: bool | None = None,
        engine: EndpointEngine | None = None,
        max_model_len: int | None = None,
        set_max_model_len: bool = False,
        engine_config: dict[str, Any] | None = None,
        set_engine_config: bool = False,
        reset_rewake: bool = False,
    ) -> ModelEndpointRecord | None:
        now = now_ms()
        cfg_json = (
            json.dumps(engine_config, ensure_ascii=False, sort_keys=True)
            if engine_config
            else None
        )
        fallback_json = (
            json.dumps([t.model_dump() for t in accelerator_fallback], ensure_ascii=False)
            if accelerator_fallback
            else None
        )
        hunt_json = (
            json.dumps(hunting_config.model_dump(), ensure_ascii=False)
            if hunting_config is not None
            else None
        )
        sched_json = (
            json.dumps(schedule_config.model_dump(), ensure_ascii=False)
            if schedule_config is not None
            else None
        )
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE model_endpoints
                SET name = COALESCE(?, name),
                    account_id = COALESCE(?, account_id),
                    lifecycle_mode = COALESCE(?, lifecycle_mode),
                    keep_warm_active = CASE
                        WHEN ? IS NULL THEN keep_warm_active
                        ELSE ?
                    END,
                    pause_reason = CASE
                        WHEN ? THEN NULL
                        ELSE COALESCE(?, pause_reason)
                    END,
                    idle_ttl_seconds = COALESCE(?, idle_ttl_seconds),
                    max_session_seconds = COALESCE(?, max_session_seconds),
                    max_daily_cu = COALESCE(?, max_daily_cu),
                    model_name = COALESCE(?, model_name),
                    model_revision = CASE
                        WHEN ? THEN ?
                        ELSE model_revision
                    END,
                    model_file = CASE
                        WHEN ? THEN ?
                        ELSE model_file
                    END,
                    quantization = COALESCE(?, quantization),
                    accelerator = COALESCE(?, accelerator),
                    accelerator_fallback_json = CASE
                        WHEN ? THEN ?
                        ELSE accelerator_fallback_json
                    END,
                    hunting_config_json = CASE
                        WHEN ? THEN ?
                        ELSE hunting_config_json
                    END,
                    schedule_config_json = CASE
                        WHEN ? THEN ?
                        ELSE schedule_config_json
                    END,
                    studio_managed = CASE
                        WHEN ? IS NULL THEN studio_managed
                        ELSE ?
                    END,
                    engine = COALESCE(?, engine),
                    max_model_len = CASE
                        WHEN ? THEN ?
                        ELSE max_model_len
                    END,
                    engine_config_json = CASE
                        WHEN ? THEN ?
                        ELSE engine_config_json
                    END,
                    rewake_attempts = CASE WHEN ? THEN 0 ELSE rewake_attempts END,
                    next_rewake_at = CASE WHEN ? THEN NULL ELSE next_rewake_at END,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    name,
                    account_id,
                    lifecycle_mode,
                    None if keep_warm_active is None else (1 if keep_warm_active else 0),
                    None if keep_warm_active is None else (1 if keep_warm_active else 0),
                    1 if clear_pause_reason else 0,
                    pause_reason,
                    idle_ttl_seconds,
                    max_session_seconds,
                    max_daily_cu,
                    model_name,
                    1 if set_model_revision else 0,
                    model_revision,
                    1 if set_model_file else 0,
                    model_file,
                    quantization,
                    accelerator,
                    1 if set_accelerator_fallback else 0,
                    fallback_json,
                    1 if set_hunting_config else 0,
                    hunt_json,
                    1 if set_schedule_config else 0,
                    sched_json,
                    None if studio_managed is None else (1 if studio_managed else 0),
                    None if studio_managed is None else (1 if studio_managed else 0),
                    engine,
                    1 if set_max_model_len else 0,
                    max_model_len,
                    1 if set_engine_config else 0,
                    cfg_json,
                    1 if reset_rewake else 0,
                    1 if reset_rewake else 0,
                    now,
                    endpoint_id,
                ),
            )
            await cur.close()
            await conn.commit()
        return await self.get_endpoint(endpoint_id)

    async def update_endpoint_keepalive(
        self,
        endpoint_id: str,
        *,
        expected_epoch: int,
        keepalive_at: int | None = None,
    ) -> bool:
        """Record successful /healthz keep-alive probe without mutating CU watermark."""
        ts = keepalive_at if keepalive_at is not None else now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE model_endpoints
                SET last_keepalive_at = ?,
                    health_failures = 0,
                    updated_at = ?
                WHERE id = ? AND state = 'warm' AND lease_epoch = ?
                """,
                (ts, ts, endpoint_id, expected_epoch),
            )
            updated = cur.rowcount > 0
            await cur.close()
            await conn.commit()
        return updated

    async def update_endpoint_always_on_state(
        self,
        endpoint_id: str,
        *,
        keep_warm_active: bool | None = None,
        pause_reason: EndpointPauseReason | None = None,
        clear_pause_reason: bool = False,
        rewake_attempts: int | None = None,
        next_rewake_at: int | None = None,
        clear_next_rewake_at: bool = False,
    ) -> ModelEndpointRecord | None:
        now = now_ms()
        kwa_val = None if keep_warm_active is None else (1 if keep_warm_active else 0)
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE model_endpoints
                SET keep_warm_active = COALESCE(?, keep_warm_active),
                    pause_reason = CASE
                        WHEN ? THEN NULL
                        ELSE COALESCE(?, pause_reason)
                    END,
                    rewake_attempts = COALESCE(?, rewake_attempts),
                    next_rewake_at = CASE
                        WHEN ? THEN NULL
                        ELSE COALESCE(?, next_rewake_at)
                    END,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    kwa_val,
                    1 if clear_pause_reason else 0,
                    pause_reason,
                    rewake_attempts,
                    1 if clear_next_rewake_at else 0,
                    next_rewake_at,
                    now,
                    endpoint_id,
                ),
            )
            await cur.close()
            await conn.commit()
        return await self.get_endpoint(endpoint_id)

    async def delete_endpoint_if_clean(self, endpoint_id: str) -> bool:
        """Delete an endpoint row only if it has no active or lingering runtime."""
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                DELETE FROM model_endpoints
                WHERE id = ?
                  AND state IN ('sleeping', 'error')
                  AND provider_runtime_id IS NULL
                  AND session_name IS NULL
                """,
                (endpoint_id,),
            )
            deleted = cur.rowcount > 0
            await cur.close()
            await conn.commit()
        return deleted

    async def count_active_endpoints(self, *, account_id: str | None = None) -> int:
        conn = self._require_read_conn()
        if account_id is not None:
            cur = await conn.execute(
                """
                SELECT COUNT(*) FROM model_endpoints
                WHERE account_id = ?
                  AND (
                      state IN ('warming', 'warm', 'draining', 'stopping')
                      OR (
                          state = 'error'
                          AND (provider_runtime_id IS NOT NULL OR session_name IS NOT NULL)
                      )
                  )
                """,
                (account_id,),
            )
        else:
            cur = await conn.execute(
                """
                SELECT COUNT(*) FROM model_endpoints
                WHERE state IN ('warming', 'warm', 'draining', 'stopping')
                   OR (
                       state = 'error'
                       AND (provider_runtime_id IS NOT NULL OR session_name IS NOT NULL)
                   )
                """
            )
        row = await cur.fetchone()
        await cur.close()
        return int(row[0]) if row is not None else 0

    async def update_endpoint_state(
        self,
        endpoint_id: str,
        *,
        state: EndpointState,
        provider_runtime_id: str | None = None,
        session_name: str | None = None,
        active_accelerator: str | None = None,
        active_high_mem: bool | None = None,
        adopted_external: bool | None = None,
        clear_runtime: bool = False,
        clear_hunting: bool = False,
        warmed_at: int | None = None,
        last_invoked_at: int | None = None,
        last_health_at: int | None = None,
        health_failures: int | None = None,
        last_error: str | None = None,
        clear_error: bool = False,
        bump_epoch: bool = False,
        expected_state: EndpointState | None = None,
        expected_epoch: int | None = None,
    ) -> ModelEndpointRecord | None:
        now = now_ms()
        hm_val = None if active_high_mem is None else (1 if active_high_mem else 0)
        ad_val = None if adopted_external is None else (1 if adopted_external else 0)
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE model_endpoints
                SET state = ?,
                    lease_epoch = CASE WHEN ? THEN lease_epoch + 1 ELSE lease_epoch END,
                    provider_runtime_id = CASE
                        WHEN ? THEN NULL
                        ELSE COALESCE(?, provider_runtime_id)
                    END,
                    session_name = CASE
                        WHEN ? THEN NULL
                        ELSE COALESCE(?, session_name)
                    END,
                    active_accelerator = CASE
                        WHEN ? THEN NULL
                        ELSE COALESCE(?, active_accelerator)
                    END,
                    active_high_mem = CASE
                        WHEN ? THEN 0
                        WHEN ? IS NULL THEN active_high_mem
                        ELSE ?
                    END,
                    adopted_external = CASE
                        WHEN ? THEN 0
                        WHEN ? IS NULL THEN adopted_external
                        ELSE ?
                    END,
                    hunting_started_at = CASE WHEN ? THEN NULL ELSE hunting_started_at END,
                    hunting_attempts = CASE WHEN ? THEN 0 ELSE hunting_attempts END,
                    next_hunt_at = CASE WHEN ? THEN NULL ELSE next_hunt_at END,
                    hunting_status_detail = CASE WHEN ? THEN NULL ELSE hunting_status_detail END,
                    warmed_at = CASE
                        WHEN ? THEN NULL
                        ELSE COALESCE(?, warmed_at)
                    END,
                    last_invoked_at = COALESCE(?, last_invoked_at),
                    last_health_at = CASE
                        WHEN ? THEN NULL
                        ELSE COALESCE(?, last_health_at)
                    END,
                    last_keepalive_at = CASE
                        WHEN ? THEN NULL
                        ELSE last_keepalive_at
                    END,
                    health_failures = COALESCE(?, health_failures),
                    last_error = CASE
                        WHEN ? THEN NULL
                        ELSE COALESCE(?, last_error)
                    END,
                    updated_at = ?
                WHERE id = ?
                  AND (? IS NULL OR state = ?)
                  AND (? IS NULL OR lease_epoch = ?)
                """,
                (
                    state,
                    1 if bump_epoch else 0,
                    1 if clear_runtime else 0,
                    provider_runtime_id,
                    1 if clear_runtime else 0,
                    session_name,
                    1 if clear_runtime else 0,
                    active_accelerator,
                    1 if clear_runtime else 0,
                    hm_val,
                    hm_val,
                    1 if clear_runtime else 0,
                    ad_val,
                    ad_val,
                    1 if clear_hunting else 0,
                    1 if clear_hunting else 0,
                    1 if clear_hunting else 0,
                    1 if clear_hunting else 0,
                    1 if clear_runtime else 0,
                    warmed_at,
                    last_invoked_at,
                    1 if clear_runtime else 0,
                    last_health_at,
                    1 if clear_runtime else 0,
                    health_failures,
                    1 if clear_error else 0,
                    last_error,
                    now,
                    endpoint_id,
                    expected_state,
                    expected_state,
                    expected_epoch,
                    expected_epoch,
                ),
            )
            await cur.close()
            await conn.commit()
        return await self.get_endpoint(endpoint_id)

    async def update_endpoint_hunting_state(
        self,
        endpoint_id: str,
        *,
        state: EndpointState = "hunting",
        hunting_started_at: int | None = None,
        hunting_attempts: int | None = None,
        next_hunt_at: int | None = None,
        clear_next_hunt_at: bool = False,
        hunting_status_detail: str | None = None,
        last_error: str | None = None,
        clear_error: bool = False,
        clear_runtime: bool = False,
    ) -> ModelEndpointRecord | None:
        now = now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE model_endpoints
                SET state = ?,
                    provider_runtime_id = CASE WHEN ? THEN NULL ELSE provider_runtime_id END,
                    session_name = CASE WHEN ? THEN NULL ELSE session_name END,
                    active_accelerator = CASE WHEN ? THEN NULL ELSE active_accelerator END,
                    active_high_mem = CASE WHEN ? THEN 0 ELSE active_high_mem END,
                    hunting_started_at = COALESCE(?, hunting_started_at),
                    hunting_attempts = COALESCE(?, hunting_attempts),
                    next_hunt_at = CASE
                        WHEN ? THEN NULL
                        ELSE COALESCE(?, next_hunt_at)
                    END,
                    hunting_status_detail = COALESCE(?, hunting_status_detail),
                    last_error = CASE
                        WHEN ? THEN NULL
                        ELSE COALESCE(?, last_error)
                    END,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    state,
                    1 if clear_runtime else 0,
                    1 if clear_runtime else 0,
                    1 if clear_runtime else 0,
                    1 if clear_runtime else 0,
                    hunting_started_at,
                    hunting_attempts,
                    1 if clear_next_hunt_at else 0,
                    next_hunt_at,
                    hunting_status_detail,
                    1 if clear_error else 0,
                    last_error,
                    now,
                    endpoint_id,
                ),
            )
            await cur.close()
            await conn.commit()
        return await self.get_endpoint(endpoint_id)

    async def atomic_record_endpoint_worker_failure(
        self,
        endpoint_id: str,
        *,
        expected_epoch: int,
        threshold: int,
        err_code: str,
    ) -> tuple[ModelEndpointRecord | None, bool]:
        """Atomically increment health_failures under CAS; never advance last_health_at (P1-1)."""
        now = now_ms()
        tripped = False
        updated = False
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                SELECT state, lease_epoch, health_failures, provider_runtime_id
                FROM model_endpoints
                WHERE id = ?
                """,
                (endpoint_id,),
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                return (None, False)
            cur_state = str(row[0])
            cur_epoch = int(row[1])
            cur_failures = int(row[2])
            cur_rt = row[3]
            if cur_state != "warm" or cur_epoch != expected_epoch or cur_rt is None:
                return (None, False)
            next_failures = cur_failures + 1
            tripped = next_failures >= threshold
            next_state = "draining" if tripped else "warm"
            err_msg = (
                (
                    f"CIRCUIT_BREAKER_TRIPPED: {next_failures} consecutive worker failures "
                    f"({err_code}); draining runtime to 0 CU"
                )[:500]
                if tripped
                else f"WORKER_FAILURE ({err_code}, {next_failures}/{threshold})"[:500]
            )
            upd = await conn.execute(
                """
                UPDATE model_endpoints
                SET health_failures = health_failures + 1,
                    state = ?,
                    last_error = ?,
                    updated_at = ?
                WHERE id = ?
                  AND state = 'warm'
                  AND lease_epoch = ?
                  AND provider_runtime_id IS NOT NULL
                """,
                (next_state, err_msg, now, endpoint_id, expected_epoch),
            )
            updated = upd.rowcount > 0
            await upd.close()
            await conn.commit()
        if not updated:
            return (None, False)
        rec = await self.get_endpoint(endpoint_id)
        return (rec, tripped)

    async def atomic_reset_endpoint_worker_failures(
        self,
        endpoint_id: str,
        *,
        expected_epoch: int,
    ) -> bool:
        """Atomically clear health_failures on warm epoch without touching state/last_health_at."""
        now = now_ms()
        async with self._write_tx() as conn:
            upd = await conn.execute(
                """
                UPDATE model_endpoints
                SET health_failures = 0,
                    updated_at = ?
                WHERE id = ?
                  AND state = 'warm'
                  AND lease_epoch = ?
                  AND provider_runtime_id IS NOT NULL
                  AND health_failures > 0
                """,
                (now, endpoint_id, expected_epoch),
            )
            changed = upd.rowcount > 0
            await upd.close()
            await conn.commit()
        return changed

    async def atomic_recover_draining_endpoint(
        self,
        endpoint_id: str,
        *,
        expected_epoch: int,
        expected_runtime_id: str | None = None,
    ) -> ModelEndpointRecord | None:
        """Atomically restore a circuit-breaker draining endpoint to warm after grace probe."""
        now = now_ms()
        async with self._write_tx() as conn:
            upd = await conn.execute(
                """
                UPDATE model_endpoints
                SET state = 'warm',
                    health_failures = 0,
                    last_error = NULL,
                    last_health_at = ?,
                    updated_at = ?
                WHERE id = ?
                  AND state = 'draining'
                  AND lease_epoch = ?
                  AND provider_runtime_id IS NOT NULL
                  AND (? IS NULL OR provider_runtime_id = ?)
                """,
                (now, now, endpoint_id, expected_epoch, expected_runtime_id, expected_runtime_id),
            )
            changed = upd.rowcount > 0
            await upd.close()
            await conn.commit()
        if not changed:
            return None
        return await self.get_endpoint(endpoint_id)

    async def atomic_touch_and_meter_warm_endpoint(
        self,
        endpoint_id: str,
        *,
        expected_runtime_id: str,
        rate_per_hr: float,
        min_delta_cu: float,
        now_ts: int | None = None,
    ) -> tuple[str, float, float]:
        """Atomically verify warm endpoint, accrue wall-clock CU, and check daily + monthly caps.

        Separates already-elapsed wall-clock CU (committed to DB & ledger) from the
        minimum reserve required to admit the incoming request (NEVER committed on reject).
        Also enforces monotonic UTC daily_cu_date & timestamp guards (P1-12).
        """
        ts = now_ts if now_ts is not None else now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                SELECT state, provider_runtime_id, daily_estimated_cu, daily_cu_date,
                       max_daily_cu, last_health_at, warmed_at, account_id
                FROM model_endpoints
                WHERE id = ?
                """,
                (endpoint_id,),
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                return ("not_warm", 0.0, 0.0)
            state, rt_id, daily_cu, daily_date, max_cu, last_health, warmed_at, account_id = (
                str(row[0]),
                row[1],
                float(row[2]),
                str(row[3] or ""),
                float(row[4]),
                int(row[5]) if row[5] is not None else None,
                int(row[6]) if row[6] is not None else None,
                str(row[7]),
            )
            if state != "warm" or rt_id != expected_runtime_id:
                return ("not_warm", daily_cu, max_cu)

            effective_ts = max(ts, last_health or 0)
            today = time.strftime("%Y-%m-%d", time.gmtime(effective_ts / 1000.0))
            if daily_date and today < daily_date:
                today = daily_date
            used_today = daily_cu if daily_date == today else 0.0
            raw_last_meter_ms = last_health or warmed_at or effective_ts
            # Monthly ledger records FULL wall-clock elapsed CU (never drops pre-midnight time);
            # daily_estimated_cu resets cleanly at UTC midnight (R-01 Problem 3).
            full_elapsed_cu = round(
                max(0.0, (effective_ts - raw_last_meter_ms) / 3_600_000.0) * rate_per_hr, 6
            )
            daily_meter_start = raw_last_meter_ms
            if daily_date != today:
                day_start_ms = (effective_ts // 86_400_000) * 86_400_000
                daily_meter_start = max(daily_meter_start, day_start_ms)
            daily_elapsed_cu = round(
                max(0.0, (effective_ts - daily_meter_start) / 3_600_000.0) * rate_per_hr, 6
            )
            used_after_wall = round(used_today + daily_elapsed_cu, 6)

            # Check account-level 30-day rolling monthly budget (P1-07 / R-01)
            acc_cur = await conn.execute(
                "SELECT max_monthly_cu FROM accounts WHERE id = ?",
                (account_id,),
            )
            acc_row = await acc_cur.fetchone()
            await acc_cur.close()
            acc_cap = float(acc_row[0]) if acc_row is not None and acc_row[0] is not None else None
            acc_monthly_used = 0.0
            if acc_cap is not None:
                since_ms = effective_ts - 30 * 86_400 * 1000
                acc_monthly_used = await self._sum_account_monthly_cu_in_tx(
                    conn, account_id, since_ms
                )

            # Commit ONLY real wall-clock full elapsed CU to monthly ledger
            if full_elapsed_cu > 0.0:
                await self._record_cu_ledger(
                    conn,
                    account_id=account_id,
                    source_type="endpoint_meter",
                    source_id=endpoint_id,
                    delta_cu=full_elapsed_cu,
                    recorded_at=effective_ts,
                )

            daily_over = used_after_wall >= max_cu or (used_after_wall + min_delta_cu) > max_cu
            monthly_over = (
                acc_cap is not None
                and (
                    (acc_monthly_used + full_elapsed_cu) >= acc_cap
                    or (acc_monthly_used + full_elapsed_cu + min_delta_cu) > acc_cap
                )
            )
            if daily_over or monthly_over:
                upd_rej = await conn.execute(
                    """
                    UPDATE model_endpoints
                    SET daily_estimated_cu = ?,
                        daily_cu_date = ?,
                        last_health_at = ?,
                        updated_at = ?
                    WHERE id = ? AND state = 'warm' AND provider_runtime_id = ?
                    """,
                    (used_after_wall, today, effective_ts, effective_ts, endpoint_id, rt_id),
                )
                changed_rej = upd_rej.rowcount
                await upd_rej.close()
                await conn.commit()
                if changed_rej == 0:
                    return ("not_warm", used_today, max_cu)
                if monthly_over and acc_cap is not None:
                    return (
                        "monthly_budget_exceeded",
                        round(acc_monthly_used + full_elapsed_cu, 6),
                        acc_cap,
                    )
                return ("budget_exceeded", used_after_wall, max_cu)

            upd = await conn.execute(
                """
                UPDATE model_endpoints
                SET daily_estimated_cu = ?,
                    daily_cu_date = ?,
                    last_invoked_at = ?,
                    last_health_at = ?,
                    updated_at = ?
                WHERE id = ? AND state = 'warm' AND provider_runtime_id = ?
                """,
                (
                    used_after_wall,
                    today,
                    effective_ts,
                    effective_ts,
                    effective_ts,
                    endpoint_id,
                    expected_runtime_id,
                ),
            )
            changed = upd.rowcount
            await upd.close()
            await conn.commit()
            if changed == 0:
                return ("not_warm", used_today, max_cu)
            return ("ok", used_after_wall, max_cu)

    async def atomic_accrue_idle_warm_cu(
        self,
        endpoint_id: str,
        *,
        rate_per_hr: float,
        now_ts: int | None = None,
        include_lifecycle_states: bool = False,
    ) -> tuple[bool, float, float]:
        """Accrue wall-clock CU with monotonic UTC date guard; return (exhausted, used, cap)."""
        ts = now_ts if now_ts is not None else now_ms()
        allowed_states = (
            ("warm", "warming", "draining", "stopping", "error")
            if include_lifecycle_states
            else ("warm", "draining")
        )
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                SELECT state, daily_estimated_cu, daily_cu_date, max_daily_cu,
                       last_health_at, warmed_at, provider_runtime_id, session_name,
                       account_id, lease_epoch
                FROM model_endpoints
                WHERE id = ?
                """,
                (endpoint_id,),
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None or str(row[0]) not in allowed_states:
                return (False, 0.0, 0.0)
            state = str(row[0])
            daily_cu = float(row[1])
            daily_date = str(row[2] or "")
            max_cu = float(row[3])
            last_health = int(row[4]) if row[4] is not None else None
            warmed_at = int(row[5]) if row[5] is not None else None
            has_runtime = row[6] is not None or row[7] is not None
            account_id = str(row[8])
            ep_lease_epoch = int(row[9])
            if state == "error" and not has_runtime:
                return (False, daily_cu, max_cu)

            # Monotonic UTC date & timestamp protection (P1-12) PLUS guaranteed in-place
            # warming reservation settlement even on 0-elapsed or clock skew (P2-01, F-12).
            reserve_key = f"{endpoint_id}:{ep_lease_epoch}"
            cur_res = await conn.execute(
                """
                SELECT delta_cu FROM account_cu_ledger
                WHERE source_type = 'endpoint_wake_reserve' AND source_id = ?
                LIMIT 1
                """,
                (reserve_key,),
            )
            res_row = await cur_res.fetchone()
            await cur_res.close()
            has_reserve = res_row is not None
            min_reserve_cu = float(res_row[0]) if res_row is not None else 0.0

            req_today = time.strftime("%Y-%m-%d", time.gmtime(ts / 1000.0))
            clock_regressed = (bool(daily_date) and req_today < daily_date) or (
                last_health is not None and ts < last_health
            )
            if clock_regressed and not has_reserve:
                return (daily_cu >= max_cu, daily_cu, max_cu)

            today = daily_date if (daily_date and req_today < daily_date) else req_today
            eff_ts = max(ts, last_health) if last_health is not None else ts
            used_today = daily_cu if daily_date == today else 0.0
            raw_last_meter_ms = last_health or warmed_at or eff_ts
            # Monthly ledger captures FULL wall-clock delta across UTC midnight (R-01 Problem 3)
            full_delta = round(
                max(0.0, (eff_ts - raw_last_meter_ms) / 3_600_000.0) * rate_per_hr, 6
            )
            daily_meter_start = raw_last_meter_ms
            if daily_date != today:
                day_start_ms = (eff_ts // 86_400_000) * 86_400_000
                daily_meter_start = max(daily_meter_start, day_start_ms)
            daily_delta = round(
                max(0.0, (eff_ts - daily_meter_start) / 3_600_000.0) * rate_per_hr, 6
            )
            settled_reserve = 0
            if has_reserve:
                settled_monthly = round(max(min_reserve_cu, full_delta), 6)
                if daily_date == today:
                    daily_delta = max(daily_delta, settled_monthly)
                else:
                    daily_delta = max(daily_delta, 0.0)
                upd_res = await conn.execute(
                    """
                    UPDATE account_cu_ledger
                    SET source_type = 'endpoint_wake_settled', delta_cu = ?, recorded_at = ?
                    WHERE source_type = 'endpoint_wake_reserve' AND source_id = ?
                    """,
                    (settled_monthly, eff_ts, reserve_key),
                )
                settled_reserve = upd_res.rowcount
                await upd_res.close()
            elif full_delta > 0.0:
                await self._record_cu_ledger(
                    conn,
                    account_id=account_id,
                    source_type="endpoint_idle",
                    source_id=endpoint_id,
                    delta_cu=full_delta,
                    recorded_at=eff_ts,
                )
            new_used = round(used_today + daily_delta, 6)
            if full_delta > 0.0 or daily_date != today or settled_reserve > 0:
                if include_lifecycle_states:
                    upd = await conn.execute(
                        """
                        UPDATE model_endpoints
                        SET daily_estimated_cu = ?,
                            daily_cu_date = ?,
                            last_health_at = ?,
                            updated_at = ?
                        WHERE id = ?
                          AND state IN ('warm', 'warming', 'draining', 'stopping', 'error')
                        """,
                        (new_used, today, eff_ts, eff_ts, endpoint_id),
                    )
                else:
                    upd = await conn.execute(
                        """
                        UPDATE model_endpoints
                        SET daily_estimated_cu = ?,
                            daily_cu_date = ?,
                            last_health_at = ?,
                            updated_at = ?
                        WHERE id = ? AND state IN ('warm', 'draining')
                        """,
                        (new_used, today, eff_ts, eff_ts, endpoint_id),
                    )
                await upd.close()
                await conn.commit()

            # Check account-level 30-day rolling monthly budget for idle fuse (R-01 Problem 2)
            monthly_exhausted = False
            acc_cur = await conn.execute(
                "SELECT max_monthly_cu FROM accounts WHERE id = ?",
                (account_id,),
            )
            acc_row = await acc_cur.fetchone()
            await acc_cur.close()
            if acc_row is not None and acc_row[0] is not None:
                monthly_cap = float(acc_row[0])
                since_ms = ts - 30 * 86_400 * 1000
                monthly_used = await self._sum_account_monthly_cu_in_tx(
                    conn, account_id, since_ms
                )
                if monthly_used >= monthly_cap:
                    monthly_exhausted = True
            return (new_used >= max_cu or monthly_exhausted, new_used, max_cu)

    async def list_warm_endpoints(self) -> list[ModelEndpointRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(_SQL_LIST_WARM_ENDPOINTS)
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_endpoint(r) for r in rows]

    async def atomic_finalize_endpoint_wake(
        self,
        endpoint_id: str,
        *,
        provider_runtime_id: str,
        session_name: str,
        startup_cu: float,
        now_ts: int,
        lease_epoch: int | None = None,
        monthly_startup_cu: float | None = None,
        check_monthly_cap: bool = False,
    ) -> ModelEndpointRecord | None:
        """Atomically mark endpoint warm (or stopping if monthly cap exceeded) and settle
        startup reservation + ledger in ONE fenced commit (P2-01)."""
        today = time.strftime("%Y-%m-%d", time.gmtime(now_ts / 1000.0))
        ledger_cu = round(
            monthly_startup_cu if monthly_startup_cu is not None else startup_cu, 6
        )
        async with self._write_tx() as conn:
            cur_acc = await conn.execute(
                """
                SELECT account_id, daily_cu_date, lease_epoch, state
                FROM model_endpoints
                WHERE id = ?
                """,
                (endpoint_id,),
            )
            acc_row = await cur_acc.fetchone()
            await cur_acc.close()
            if acc_row is None:
                return None
            account_id = str(acc_row[0])
            existing_date = str(acc_row[1] or "")
            db_epoch = int(acc_row[2])
            db_state = str(acc_row[3])
            if lease_epoch is not None and (db_epoch != lease_epoch or db_state != "warming"):
                return None
            eff_epoch = lease_epoch if lease_epoch is not None else db_epoch
            effective_date = existing_date if existing_date and today < existing_date else today
            reserve_key = f"{endpoint_id}:{eff_epoch}"
            # Settle existing warming reservation in-place so total monthly CU is exact (R-01)
            upd_res = await conn.execute(
                """
                UPDATE account_cu_ledger
                SET source_type = 'endpoint_wake', delta_cu = ?, recorded_at = ?
                WHERE source_type = 'endpoint_wake_reserve' AND source_id = ?
                """,
                (ledger_cu, now_ts, reserve_key),
            )
            settled = upd_res.rowcount
            await upd_res.close()
            if settled == 0:
                await self._record_cu_ledger(
                    conn,
                    account_id=account_id,
                    source_type="endpoint_wake",
                    source_id=reserve_key,
                    delta_cu=ledger_cu,
                    recorded_at=now_ts,
                )
            # Check monthly CU cap INSIDE the same transaction BEFORE publishing 'warm' (P2-01)
            target_state = "warm"
            if check_monthly_cap:
                cap_cur = await conn.execute(
                    "SELECT max_monthly_cu FROM accounts WHERE id = ?",
                    (account_id,),
                )
                cap_row = await cap_cur.fetchone()
                await cap_cur.close()
                if cap_row is not None and cap_row[0] is not None:
                    cap_val = float(cap_row[0])
                    since_ms = now_ts - 30 * 86_400 * 1000
                    m_used = await self._sum_account_monthly_cu_in_tx(
                        conn, account_id, since_ms
                    )
                    if m_used > cap_val + 1e-6:
                        target_state = "stopping"
            if lease_epoch is not None:
                cur = await conn.execute(
                    """
                    UPDATE model_endpoints
                    SET state = ?,
                        provider_runtime_id = ?,
                        session_name = ?,
                        warmed_at = ?,
                        last_invoked_at = ?,
                        last_health_at = ?,
                        health_failures = 0,
                        last_error = NULL,
                        daily_estimated_cu = CASE
                            WHEN daily_cu_date < ? THEN ?
                            ELSE daily_estimated_cu + ?
                        END,
                        daily_cu_date = CASE
                            WHEN daily_cu_date < ? THEN ?
                            ELSE daily_cu_date
                        END,
                        updated_at = ?
                    WHERE id = ? AND lease_epoch = ? AND state = 'warming'
                    RETURNING id
                    """,
                    (
                        target_state,
                        provider_runtime_id,
                        session_name,
                        now_ts,
                        now_ts,
                        now_ts,
                        effective_date,
                        startup_cu,
                        startup_cu,
                        effective_date,
                        effective_date,
                        now_ts,
                        endpoint_id,
                        lease_epoch,
                    ),
                )
                hit = await cur.fetchone()
                await cur.close()
                if hit is None:
                    await conn.rollback()
                    return None
            else:
                cur = await conn.execute(
                    """
                    UPDATE model_endpoints
                    SET state = ?,
                        provider_runtime_id = ?,
                        session_name = ?,
                        warmed_at = ?,
                        last_invoked_at = ?,
                        last_health_at = ?,
                        health_failures = 0,
                        last_error = NULL,
                        daily_estimated_cu = CASE
                            WHEN daily_cu_date < ? THEN ?
                            ELSE daily_estimated_cu + ?
                        END,
                        daily_cu_date = CASE
                            WHEN daily_cu_date < ? THEN ?
                            ELSE daily_cu_date
                        END,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        target_state,
                        provider_runtime_id,
                        session_name,
                        now_ts,
                        now_ts,
                        now_ts,
                        effective_date,
                        startup_cu,
                        startup_cu,
                        effective_date,
                        effective_date,
                        now_ts,
                        endpoint_id,
                    ),
                )
                await cur.close()
            await conn.commit()
        return await self.get_endpoint(endpoint_id)

    async def is_account_monthly_budget_exhausted(
        self, account_id: str, *, now_ts: int | None = None
    ) -> tuple[bool, float, float | None]:
        """Check whether account 30-day rolling CU has reached/exceeded max_monthly_cu."""
        ts = now_ts if now_ts is not None else now_ms()
        conn = self._require_read_conn()
        cur = await conn.execute(
            "SELECT max_monthly_cu FROM accounts WHERE id = ?",
            (account_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None or row[0] is None:
            return (False, 0.0, None)
        cap = float(row[0])
        since_ms = ts - 30 * 86_400 * 1000
        used = await self._sum_account_monthly_cu_in_tx(conn, account_id, since_ms)
        return (used >= cap, used, cap)

    async def atomic_settle_endpoint_lifecycle(
        self,
        endpoint_id: str,
        *,
        lease_epoch: int,
        rate_per_hr: float,
        min_cu: float,
        target_state: EndpointState,
        clear_runtime: bool = False,
        provider_runtime_id: str | None = None,
        session_name: str | None = None,
        last_error: str | None = None,
        hunting_started_at: int | None = None,
        hunting_attempts: int | None = None,
        next_hunt_at: int | None = None,
        hunting_status_detail: str | None = None,
        now_ts: int | None = None,
    ) -> ModelEndpointRecord | None:
        """Atomically settle warming reservation + wall-clock CU + state in ONE tx (N-03)."""
        ts = now_ts if now_ts is not None else now_ms()
        reserve_key = f"{endpoint_id}:{lease_epoch}"
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                SELECT account_id, daily_estimated_cu, daily_cu_date,
                       last_health_at, warmed_at, lease_epoch
                FROM model_endpoints
                WHERE id = ?
                """,
                (endpoint_id,),
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                return None
            account_id = str(row[0])
            daily_cu = float(row[1])
            daily_date = str(row[2] or "")
            last_health = int(row[3]) if row[3] is not None else None
            warmed_at = int(row[4]) if row[4] is not None else None
            cur_epoch = int(row[5])
            if cur_epoch != lease_epoch:
                return None

            req_today = time.strftime("%Y-%m-%d", time.gmtime(ts / 1000.0))
            effective_date = daily_date if daily_date and req_today < daily_date else req_today
            used_today = daily_cu if daily_date == effective_date else 0.0
            raw_start = last_health or warmed_at or ts
            full_delta = round(max(0.0, (ts - raw_start) / 3_600_000.0) * rate_per_hr, 6)
            settled_monthly = round(max(min_cu, full_delta), 6)

            daily_start = raw_start
            if daily_date != effective_date:
                day_start_ms = (ts // 86_400_000) * 86_400_000
                daily_start = max(daily_start, day_start_ms)
                daily_delta = round(max(0.0, (ts - daily_start) / 3_600_000.0) * rate_per_hr, 6)
            else:
                daily_delta = settled_monthly
            new_daily = round(used_today + daily_delta, 6)

            if settled_monthly <= 0.0:
                res_cur = await conn.execute(
                    """
                    DELETE FROM account_cu_ledger
                    WHERE source_type = 'endpoint_wake_reserve' AND source_id = ?
                    """,
                    (reserve_key,),
                )
                await res_cur.close()
            else:
                res_cur = await conn.execute(
                    """
                    UPDATE account_cu_ledger
                    SET source_type = 'endpoint_wake_failed', delta_cu = ?, recorded_at = ?
                    WHERE source_type = 'endpoint_wake_reserve' AND source_id = ?
                    """,
                    (settled_monthly, ts, reserve_key),
                )
                settled = res_cur.rowcount
                await res_cur.close()
                if settled == 0:
                    # Reservation was already finalized (e.g. post-commit cancellation);
                    # accrue ONLY elapsed delta since last_health (never double-bill min_cu!).
                    if full_delta > 0.0:
                        await self._record_cu_ledger(
                            conn,
                            account_id=account_id,
                            source_type="endpoint_idle",
                            source_id=endpoint_id,
                            delta_cu=full_delta,
                            recorded_at=ts,
                        )
                    daily_delta_after_final = round(
                        max(0.0, (ts - daily_start) / 3_600_000.0) * rate_per_hr, 6
                    )
                    new_daily = round(used_today + daily_delta_after_final, 6)

            clear_hunting_flag = 1 if target_state != "hunting" else 0
            if clear_runtime:
                upd = await conn.execute(
                    """
                    UPDATE model_endpoints
                    SET state = ?,
                        provider_runtime_id = NULL,
                        session_name = NULL,
                        active_accelerator = NULL,
                        active_high_mem = 0,
                        adopted_external = 0,
                        warmed_at = NULL,
                        last_health_at = ?,
                        daily_estimated_cu = ?,
                        daily_cu_date = ?,
                        hunting_started_at = CASE
                            WHEN ? THEN NULL ELSE COALESCE(?, hunting_started_at)
                        END,
                        hunting_attempts = CASE
                            WHEN ? THEN 0 ELSE COALESCE(?, hunting_attempts)
                        END,
                        next_hunt_at = CASE
                            WHEN ? THEN NULL ELSE COALESCE(?, next_hunt_at)
                        END,
                        hunting_status_detail = CASE
                            WHEN ? THEN NULL ELSE COALESCE(?, hunting_status_detail)
                        END,
                        last_error = ?,
                        updated_at = ?
                    WHERE id = ? AND lease_epoch = ?
                    """,
                    (
                        target_state,
                        ts,
                        new_daily,
                        effective_date,
                        clear_hunting_flag,
                        hunting_started_at,
                        clear_hunting_flag,
                        hunting_attempts,
                        clear_hunting_flag,
                        next_hunt_at,
                        clear_hunting_flag,
                        hunting_status_detail,
                        last_error,
                        ts,
                        endpoint_id,
                        lease_epoch,
                    ),
                )
            else:
                upd = await conn.execute(
                    """
                    UPDATE model_endpoints
                    SET state = ?,
                        provider_runtime_id = COALESCE(?, provider_runtime_id),
                        session_name = COALESCE(?, session_name),
                        last_health_at = ?,
                        daily_estimated_cu = ?,
                        daily_cu_date = ?,
                        hunting_started_at = CASE WHEN ? THEN NULL ELSE hunting_started_at END,
                        hunting_attempts = CASE WHEN ? THEN 0 ELSE hunting_attempts END,
                        next_hunt_at = CASE WHEN ? THEN NULL ELSE next_hunt_at END,
                        hunting_status_detail = CASE
                            WHEN ? THEN NULL ELSE hunting_status_detail
                        END,
                        last_error = ?,
                        updated_at = ?
                    WHERE id = ? AND lease_epoch = ?
                    """,
                    (
                        target_state,
                        provider_runtime_id,
                        session_name,
                        ts,
                        new_daily,
                        effective_date,
                        clear_hunting_flag,
                        clear_hunting_flag,
                        clear_hunting_flag,
                        clear_hunting_flag,
                        last_error,
                        ts,
                        endpoint_id,
                        lease_epoch,
                    ),
                )
            await upd.close()
            await conn.commit()
        return await self.get_endpoint(endpoint_id)

    async def settle_endpoint_wake_reservation(
        self,
        endpoint_id: str,
        *,
        lease_epoch: int,
        actual_cu: float,
        now_ts: int | None = None,
    ) -> None:
        """Settle or release a warming budget reservation on failed/cancelled wake (R-01)."""
        ts = now_ts if now_ts is not None else now_ms()
        reserve_key = f"{endpoint_id}:{lease_epoch}"
        async with self._write_tx() as conn:
            if actual_cu <= 0.0:
                cur = await conn.execute(
                    """
                    DELETE FROM account_cu_ledger
                    WHERE source_type = 'endpoint_wake_reserve' AND source_id = ?
                    """,
                    (reserve_key,),
                )
                await cur.close()
            else:
                cur = await conn.execute(
                    """
                    UPDATE account_cu_ledger
                    SET source_type = 'endpoint_wake_failed', delta_cu = ?, recorded_at = ?
                    WHERE source_type = 'endpoint_wake_reserve' AND source_id = ?
                    """,
                    (round(actual_cu, 6), ts, reserve_key),
                )
                await cur.close()
            await conn.commit()

    async def add_endpoint_daily_cu(self, endpoint_id: str, delta_cu: float) -> float:
        """Atomically reset daily CU on UTC rollover, add delta_cu, and record account ledger."""
        today = time.strftime("%Y-%m-%d", time.gmtime())
        now = now_ms()
        async with self._write_tx() as conn:
            cur_acc = await conn.execute(
                "SELECT account_id FROM model_endpoints WHERE id = ?",
                (endpoint_id,),
            )
            acc_row = await cur_acc.fetchone()
            await cur_acc.close()
            if acc_row is not None:
                await self._record_cu_ledger(
                    conn,
                    account_id=str(acc_row[0]),
                    source_type="endpoint_manual",
                    source_id=endpoint_id,
                    delta_cu=delta_cu,
                    recorded_at=now,
                )
            cur = await conn.execute(
                """
                UPDATE model_endpoints
                SET daily_estimated_cu = CASE
                        WHEN daily_cu_date < ? THEN ?
                        ELSE daily_estimated_cu + ?
                    END,
                    daily_cu_date = CASE
                        WHEN daily_cu_date < ? THEN ?
                        ELSE daily_cu_date
                    END,
                    updated_at = ?
                WHERE id = ?
                RETURNING daily_estimated_cu
                """,
                (today, delta_cu, delta_cu, today, today, now, endpoint_id),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.commit()
        return float(row[0]) if row is not None else 0.0

    async def atomic_try_start_endpoint_wake(
        self,
        endpoint_id: str,
        *,
        session_name: str,
        max_per_account: int,
        max_total: int,
        min_startup_cu: float = 0.0,
        provider_mode: str = "live",
        allow_from_hunting: bool = False,
    ) -> tuple[str, ModelEndpointRecord | None]:
        """Atomically verify account/global capacity, daily & monthly CU caps, and reserve wake."""
        now = now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(_SQL_GET_ENDPOINT_BY_ID, (endpoint_id,))
            ep_row = await cur.fetchone()
            await cur.close()
            if ep_row is None:
                return ("not_found", None)
            ep = self._row_to_endpoint(ep_row)
            if ep.state == "warm" and ep.provider_runtime_id:
                return ("warm", ep)
            if ep.state == "hunting" and not allow_from_hunting:
                return ("hunting", ep)
            if ep.state in ("warming", "draining", "stopping", "error") and (
                ep.provider_runtime_id or ep.session_name
            ):
                return ("cleanup_pending", ep)
            today = time.strftime("%Y-%m-%d", time.gmtime(now / 1000.0))
            used_today = ep.daily_estimated_cu if ep.daily_cu_date >= today else 0.0
            if used_today >= ep.max_daily_cu or (used_today + min_startup_cu) > ep.max_daily_cu:
                return ("daily_budget", ep)

            acc_cur = await conn.execute(
                "SELECT status, max_monthly_cu FROM accounts WHERE id = ?",
                (ep.account_id,),
            )
            acc_row = await acc_cur.fetchone()
            await acc_cur.close()
            if acc_row is None or str(acc_row[0]) != AccountStatus.ACTIVE.value:
                return ("account_not_active", ep)
            if acc_row[1] is not None:
                monthly_cap = float(acc_row[1])
                since_ms = now - 30 * 86_400 * 1000
                monthly_used = await self._sum_account_monthly_cu_in_tx(
                    conn, ep.account_id, since_ms
                )
                if monthly_used >= monthly_cap or (monthly_used + min_startup_cu) > monthly_cap:
                    return ("monthly_budget", ep)

            # Count ALL endpoints with unreleased/in-flight resources (P1-10)
            cnt_acc_cur = await conn.execute(
                """
                SELECT COUNT(*) FROM model_endpoints
                WHERE account_id = ? AND id <> ?
                  AND (
                      state IN ('warming', 'warm', 'draining', 'stopping')
                      OR (
                          state = 'error'
                          AND (provider_runtime_id IS NOT NULL OR session_name IS NOT NULL)
                      )
                  )
                """,
                (ep.account_id, endpoint_id),
            )
            acc_active = int((await cnt_acc_cur.fetchone() or (0,))[0])
            await cnt_acc_cur.close()
            if acc_active >= max_per_account:
                return ("account_capacity", ep)

            cnt_tot_cur = await conn.execute(
                """
                SELECT COUNT(*) FROM model_endpoints
                WHERE id <> ?
                  AND (
                      state IN ('warming', 'warm', 'draining', 'stopping')
                      OR (
                          state = 'error'
                          AND (provider_runtime_id IS NOT NULL OR session_name IS NOT NULL)
                      )
                  )
                """,
                (endpoint_id,),
            )
            total_active = int((await cnt_tot_cur.fetchone() or (0,))[0])
            await cnt_tot_cur.close()
            if total_active >= max_total:
                return ("global_capacity", ep)

            new_lease_epoch = ep.lease_epoch + 1
            reset_hunting = 0 if allow_from_hunting else 1
            upd = await conn.execute(
                """
                UPDATE model_endpoints
                SET state = 'warming',
                    lease_epoch = ?,
                    session_name = ?,
                    provider_mode = ?,
                    last_health_at = ?,
                    last_error = NULL,
                    pause_reason = CASE WHEN ? THEN NULL ELSE pause_reason END,
                    hunting_started_at = CASE WHEN ? THEN NULL ELSE hunting_started_at END,
                    hunting_attempts = CASE WHEN ? THEN 0 ELSE hunting_attempts END,
                    next_hunt_at = CASE WHEN ? THEN NULL ELSE next_hunt_at END,
                    hunting_status_detail = CASE WHEN ? THEN NULL ELSE hunting_status_detail END,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    new_lease_epoch,
                    session_name,
                    provider_mode,
                    now,
                    reset_hunting,
                    reset_hunting,
                    reset_hunting,
                    reset_hunting,
                    reset_hunting,
                    now,
                    endpoint_id,
                ),
            )
            await upd.close()
            # Atomically reserve min_startup_cu in account_cu_ledger in the SAME tx so concurrent
            # batch jobs or endpoint wakes immediately see this warming reservation (R-01).
            if min_startup_cu > 0.0:
                await self._record_cu_ledger(
                    conn,
                    account_id=ep.account_id,
                    source_type="endpoint_wake_reserve",
                    source_id=f"{endpoint_id}:{new_lease_epoch}",
                    delta_cu=min_startup_cu,
                    recorded_at=now,
                )
            await conn.commit()

        refreshed = await self.get_endpoint(endpoint_id)
        return ("reserved", refreshed)

    async def atomic_try_start_endpoint_adopt(
        self,
        endpoint_id: str,
        *,
        remote_endpoint_id: str,
        matched_local_name: str | None = None,
        session_name: str,
        accelerator: str,
        high_mem: bool,
        max_per_account: int,
        max_total: int,
        min_startup_cu: float = 0.0,
        provider_mode: str = "live",
    ) -> tuple[str, ModelEndpointRecord | None]:
        """Atomically verify exclusivity, budgets, and reserve warming for an adopted runtime."""
        now = now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(_SQL_GET_ENDPOINT_BY_ID, (endpoint_id,))
            ep_row = await cur.fetchone()
            await cur.close()
            if ep_row is None:
                return ("not_found", None)
            ep = self._row_to_endpoint(ep_row)
            if ep.state == "warm" and ep.provider_runtime_id:
                return ("warm", ep)
            if ep.state in ("warming", "draining", "stopping", "error") and (
                ep.provider_runtime_id or ep.session_name
            ):
                return ("cleanup_pending", ep)
            if ep.state not in ("sleeping", "hunting", "error"):
                return ("invalid_state", ep)

            # Enforce strict runtime exclusivity across endpoints and active batch runtimes,
            # matching BOTH provider_runtime_id and local session_name/attempt_token.
            ep_bind_cur = await conn.execute(
                """
                SELECT id FROM model_endpoints
                WHERE id <> ? AND state <> 'sleeping'
                  AND (
                      provider_runtime_id = ?
                      OR (? IS NOT NULL AND session_name = ?)
                  )
                LIMIT 1
                """,
                (endpoint_id, remote_endpoint_id, matched_local_name, matched_local_name),
            )
            ep_bind_row = await ep_bind_cur.fetchone()
            await ep_bind_cur.close()
            if ep_bind_row is not None:
                return ("already_bound", ep)

            rt_bind_cur = await conn.execute(
                """
                SELECT id FROM runtimes
                WHERE state IN ('creating', 'active', 'stopping', 'unknown')
                  AND (
                      provider_runtime_id = ?
                      OR (? IS NOT NULL AND attempt_token = ?)
                  )
                LIMIT 1
                """,
                (remote_endpoint_id, matched_local_name, matched_local_name),
            )
            rt_bind_row = await rt_bind_cur.fetchone()
            await rt_bind_cur.close()
            if rt_bind_row is not None:
                return ("already_bound", ep)

            # If another endpoint/job on the same account has an unresolved in-flight or
            # failed create (provider_runtime_id IS NULL), reject adopting an unnamed session
            # whose local ownership cannot be ruled out.
            if matched_local_name is None:
                pend_ep_cur = await conn.execute(
                    """
                    SELECT id FROM model_endpoints
                    WHERE account_id = ? AND id <> ?
                      AND provider_runtime_id IS NULL
                      AND session_name IS NOT NULL
                      AND state IN ('warming', 'stopping', 'error')
                    LIMIT 1
                    """,
                    (ep.account_id, endpoint_id),
                )
                pend_ep_row = await pend_ep_cur.fetchone()
                await pend_ep_cur.close()
                if pend_ep_row is not None:
                    return ("ambiguous_ownership", ep)

                pend_rt_cur = await conn.execute(
                    """
                    SELECT id FROM runtimes
                    WHERE account_id = ?
                      AND provider_runtime_id IS NULL
                      AND state IN ('creating', 'stopping', 'unknown')
                    LIMIT 1
                    """,
                    (ep.account_id,),
                )
                pend_rt_row = await pend_rt_cur.fetchone()
                await pend_rt_cur.close()
                if pend_rt_row is not None:
                    return ("ambiguous_ownership", ep)

            today = time.strftime("%Y-%m-%d", time.gmtime(now / 1000.0))
            used_today = ep.daily_estimated_cu if ep.daily_cu_date >= today else 0.0
            if used_today >= ep.max_daily_cu or (used_today + min_startup_cu) > ep.max_daily_cu:
                return ("daily_budget", ep)

            acc_cur = await conn.execute(
                "SELECT status, max_monthly_cu FROM accounts WHERE id = ?",
                (ep.account_id,),
            )
            acc_row = await acc_cur.fetchone()
            await acc_cur.close()
            if acc_row is None or str(acc_row[0]) != AccountStatus.ACTIVE.value:
                return ("account_not_active", ep)
            if acc_row[1] is not None:
                monthly_cap = float(acc_row[1])
                since_ms = now - 30 * 86_400 * 1000
                monthly_used = await self._sum_account_monthly_cu_in_tx(
                    conn, ep.account_id, since_ms
                )
                if monthly_used >= monthly_cap or (monthly_used + min_startup_cu) > monthly_cap:
                    return ("monthly_budget", ep)

            cnt_acc_cur = await conn.execute(
                """
                SELECT COUNT(*) FROM model_endpoints
                WHERE account_id = ? AND id <> ?
                  AND (
                      state IN ('warming', 'warm', 'draining', 'stopping')
                      OR (
                          state = 'error'
                          AND (provider_runtime_id IS NOT NULL OR session_name IS NOT NULL)
                      )
                  )
                """,
                (ep.account_id, endpoint_id),
            )
            acc_active = int((await cnt_acc_cur.fetchone() or (0,))[0])
            await cnt_acc_cur.close()
            if acc_active >= max_per_account:
                return ("account_capacity", ep)

            cnt_tot_cur = await conn.execute(
                """
                SELECT COUNT(*) FROM model_endpoints
                WHERE id <> ?
                  AND (
                      state IN ('warming', 'warm', 'draining', 'stopping')
                      OR (
                          state = 'error'
                          AND (provider_runtime_id IS NOT NULL OR session_name IS NOT NULL)
                      )
                  )
                """,
                (endpoint_id,),
            )
            total_active = int((await cnt_tot_cur.fetchone() or (0,))[0])
            await cnt_tot_cur.close()
            if total_active >= max_total:
                return ("global_capacity", ep)

            new_lease_epoch = ep.lease_epoch + 1
            upd = await conn.execute(
                """
                UPDATE model_endpoints
                SET state = 'warming',
                    lease_epoch = ?,
                    provider_runtime_id = ?,
                    session_name = ?,
                    active_accelerator = ?,
                    active_high_mem = ?,
                    adopted_external = 1,
                    provider_mode = ?,
                    last_health_at = ?,
                    last_error = NULL,
                    pause_reason = NULL,
                    hunting_started_at = NULL,
                    hunting_attempts = 0,
                    next_hunt_at = NULL,
                    hunting_status_detail = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    new_lease_epoch,
                    remote_endpoint_id,
                    session_name,
                    accelerator.upper(),
                    1 if high_mem else 0,
                    provider_mode,
                    now,
                    now,
                    endpoint_id,
                ),
            )
            await upd.close()
            if min_startup_cu > 0.0:
                await self._record_cu_ledger(
                    conn,
                    account_id=ep.account_id,
                    source_type="endpoint_wake_reserve",
                    source_id=f"{endpoint_id}:{new_lease_epoch}",
                    delta_cu=min_startup_cu,
                    recorded_at=now,
                )
            await conn.commit()

        refreshed = await self.get_endpoint(endpoint_id)
        return ("reserved", refreshed)

    async def list_account_active_bindings(
        self, account_id: str
    ) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
        """Return ({provider_runtime_id: (ep_id, ep_name)}, {provider_runtime_id: job_id})."""
        ep_rt, job_rt, _, _, _ = await self.list_account_ownership_snapshot(account_id)
        return ep_rt, job_rt

    async def list_account_ownership_snapshot(
        self, account_id: str, *, exclude_endpoint_id: str | None = None
    ) -> tuple[
        dict[str, tuple[str, str]],
        dict[str, str],
        dict[str, tuple[str, str]],
        dict[str, str],
        bool,
    ]:
        """Return active runtime-id bindings, local session-name bindings, and pending flag.

        Returns (ep_rt_map, job_rt_map, ep_sess_map, job_tok_map, has_unresolved_pending).
        """
        conn = self._require_conn()
        ep_cur = await conn.execute(
            """
            SELECT provider_runtime_id, session_name, id, name, state
            FROM model_endpoints
            WHERE account_id = ?
              AND state <> 'sleeping'
            """,
            (account_id,),
        )
        ep_rows = list(await ep_cur.fetchall())
        await ep_cur.close()
        ep_rt_map: dict[str, tuple[str, str]] = {}
        ep_sess_map: dict[str, tuple[str, str]] = {}
        has_unresolved_pending = False
        for r in ep_rows:
            rt_id = str(r[0]) if r[0] else None
            sess_nm = str(r[1]) if r[1] else None
            ep_id = str(r[2])
            ep_name = str(r[3])
            ep_state = str(r[4])
            if rt_id:
                ep_rt_map[rt_id] = (ep_id, ep_name)
            if sess_nm:
                ep_sess_map[sess_nm] = (ep_id, ep_name)
            if (
                rt_id is None
                and sess_nm is not None
                and ep_state in ("warming", "stopping", "error")
                and (exclude_endpoint_id is None or ep_id != exclude_endpoint_id)
            ):
                has_unresolved_pending = True

        rt_cur = await conn.execute(
            """
            SELECT provider_runtime_id, attempt_token, job_id, state
            FROM runtimes
            WHERE account_id = ?
              AND state IN ('creating', 'active', 'stopping', 'unknown')
            """,
            (account_id,),
        )
        rt_rows = list(await rt_cur.fetchall())
        await rt_cur.close()
        job_rt_map: dict[str, str] = {}
        job_tok_map: dict[str, str] = {}
        for r in rt_rows:
            rt_id = str(r[0]) if r[0] else None
            tok = str(r[1]) if r[1] else None
            job_id = str(r[2]) if r[2] else ""
            rt_state = str(r[3])
            if rt_id and job_id:
                job_rt_map[rt_id] = job_id
            if tok and job_id:
                job_tok_map[tok] = job_id
            if rt_id is None and rt_state in ("creating", "stopping", "unknown"):
                has_unresolved_pending = True

        return ep_rt_map, job_rt_map, ep_sess_map, job_tok_map, has_unresolved_pending

    async def list_account_endpoints_for_halt(
        self, account_id: str
    ) -> list[ModelEndpointRecord]:
        """List only hunting, non-adopted warming, or queued self-healing endpoints on account."""
        conn = self._require_conn()
        cur = await conn.execute(
            "SELECT "  # noqa: S608
            + _ENDPOINT_SELECT_COLS
            + " FROM model_endpoints WHERE account_id = ? "
            "AND ("
            "  state = 'hunting'"
            "  OR (state = 'warming' AND adopted_external = 0 AND provider_runtime_id IS NULL)"
            "  OR (state IN ('sleeping', 'error') "
            "      AND (keep_warm_active = 1 OR next_rewake_at IS NOT NULL))"
            ")",
            (account_id,),
        )
        rows = list(await cur.fetchall())
        await cur.close()
        return [self._row_to_endpoint(r) for r in rows]

    async def atomic_pause_idle_peers_for_abuse(
        self,
        account_id: str,
        *,
        exclude_endpoint_id: str,
        reason_msg: str,
    ) -> list[ModelEndpointRecord]:
        """Atomically persist anti_abuse_guard pause on all idle/self-healing peers."""
        now = now_ms()
        async with self._write_tx() as conn:
            sel = await conn.execute(
                "SELECT id FROM model_endpoints WHERE account_id = ? AND id <> ? "
                "AND state IN ('sleeping', 'error') "
                "AND (keep_warm_active = 1 OR next_rewake_at IS NOT NULL)",
                (account_id, exclude_endpoint_id),
            )
            ids = [str(r[0]) for r in await sel.fetchall()]
            await sel.close()
            if ids:
                upd = await conn.execute(
                    """
                    UPDATE model_endpoints
                    SET keep_warm_active = 0,
                        pause_reason = 'anti_abuse_guard',
                        rewake_attempts = 0,
                        next_rewake_at = NULL,
                        last_error = COALESCE(last_error, ?),
                        updated_at = ?
                    WHERE account_id = ? AND id <> ?
                      AND state IN ('sleeping', 'error')
                      AND (keep_warm_active = 1 OR next_rewake_at IS NOT NULL)
                    """,
                    (reason_msg, now, account_id, exclude_endpoint_id),
                )
                await upd.close()
            await conn.commit()
        updated: list[ModelEndpointRecord] = []
        for ep_id in ids:
            rec = await self.get_endpoint(ep_id)
            if rec is not None:
                updated.append(rec)
        return updated

    @staticmethod
    def _evaluate_assign_window(
        stamps: list[int],
        *,
        ts: int,
        limit_1h: int,
        limit_24h: int,
        spacing_ms: int,
    ) -> tuple[str, int, int, int | None]:
        """Evaluate rolling half-open (ts - window, ts] assign limits consistently."""
        cutoff_24h = ts - 24 * 3_600_000
        cutoff_1h = ts - 3_600_000
        stamps_24h = [t for t in stamps if t > cutoff_24h]
        stamps_1h = [t for t in stamps_24h if t > cutoff_1h]
        count_24h = len(stamps_24h)
        count_1h = len(stamps_1h)

        violated: list[tuple[str, int]] = []
        if limit_24h > 0 and count_24h >= limit_24h:
            violated.append(("limit_24h", stamps_24h[count_24h - limit_24h] + 24 * 3_600_000))
        if limit_1h > 0 and count_1h >= limit_1h:
            violated.append(("limit_1h", stamps_1h[count_1h - limit_1h] + 3_600_000))
        if spacing_ms > 0 and stamps_24h:
            latest = stamps_24h[-1]
            if (ts - latest) < spacing_ms:
                violated.append(("min_spacing", latest + spacing_ms))

        if not violated:
            return ("allowed", count_1h, count_24h, None)
        # Advertise the latest release timestamp across ALL currently active constraints
        # so callers never retry at an instant where another cap is still exhausted.
        max_next_at = max(nxt for _, nxt in violated)
        # Prefer hard cap status over min_spacing when both are exceeded simultaneously
        primary_status = next(
            (st for st, _ in violated if st in ("limit_24h", "limit_1h")),
            violated[0][0],
        )
        return (primary_status, count_1h, count_24h, max_next_at)

    async def atomic_try_record_assign_attempt(
        self,
        account_id: str,
        *,
        endpoint_id: str | None,
        accelerator: str,
        limit_1h: int,
        limit_24h: int,
        min_spacing_seconds: int,
        now_ts: int | None = None,
    ) -> tuple[str, int, int, int | None]:
        """Atomically enforce per-account rolling 1h/24h assign caps and min spacing.

        Returns (status, count_1h, count_24h, next_available_at_ms) where status is one of
        'allowed', 'min_spacing', 'limit_1h', 'limit_24h'.
        """
        ts = now_ts if now_ts is not None else now_ms()
        cutoff_48h = ts - 48 * 3_600_000
        cutoff_24h = ts - 24 * 3_600_000
        spacing_ms = max(0, int(min_spacing_seconds)) * 1000
        async with self._write_tx() as conn:
            del_cur = await conn.execute(
                "DELETE FROM account_assign_events WHERE created_at < ?",
                (cutoff_48h,),
            )
            await del_cur.close()
            cur = await conn.execute(
                """
                SELECT created_at FROM account_assign_events
                WHERE account_id = ? AND created_at > ?
                ORDER BY created_at ASC
                """,
                (account_id, cutoff_24h),
            )
            rows = list(await cur.fetchall())
            await cur.close()
            stamps = [int(r[0]) for r in rows]
            status, count_1h, count_24h, next_at = self._evaluate_assign_window(
                stamps,
                ts=ts,
                limit_1h=limit_1h,
                limit_24h=limit_24h,
                spacing_ms=spacing_ms,
            )
            if status != "allowed":
                await conn.commit()
                return (status, count_1h, count_24h, next_at)

            ins_cur = await conn.execute(
                """
                INSERT INTO account_assign_events (account_id, endpoint_id, accelerator, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (account_id, endpoint_id, accelerator.upper(), ts),
            )
            await ins_cur.close()
            await conn.commit()
            return ("allowed", count_1h + 1, count_24h + 1, None)

    async def get_account_assign_usage(
        self,
        account_id: str,
        *,
        limit_1h: int,
        limit_24h: int,
        min_spacing_seconds: int,
        now_ts: int | None = None,
    ) -> tuple[int, int, int | None]:
        """Return read-only (attempts_1h, attempts_24h, next_available_at_ms) for an account."""
        ts = now_ts if now_ts is not None else now_ms()
        cutoff_24h = ts - 24 * 3_600_000
        spacing_ms = max(0, int(min_spacing_seconds)) * 1000
        conn = self._require_conn()
        cur = await conn.execute(
            """
            SELECT created_at FROM account_assign_events
            WHERE account_id = ? AND created_at > ?
            ORDER BY created_at ASC
            """,
            (account_id, cutoff_24h),
        )
        rows = list(await cur.fetchall())
        await cur.close()
        stamps = [int(r[0]) for r in rows]
        _, count_1h, count_24h, next_at = self._evaluate_assign_window(
            stamps,
            ts=ts,
            limit_1h=limit_1h,
            limit_24h=limit_24h,
            spacing_ms=spacing_ms,
        )
        return (count_1h, count_24h, next_at)

    async def get_accounts_assign_usage_batch(
        self,
        account_ids: list[str],
        *,
        limit_1h: int,
        limit_24h: int,
        min_spacing_seconds: int,
        now_ts: int | None = None,
    ) -> dict[str, tuple[int, int, int | None]]:
        """Batch-fetch assign usage for multiple accounts in a single static SQL query."""
        if not account_ids:
            return {}
        ts = now_ts if now_ts is not None else now_ms()
        cutoff_24h = ts - 24 * 3_600_000
        spacing_ms = max(0, int(min_spacing_seconds)) * 1000
        conn = self._require_conn()
        cur = await conn.execute(
            """
            SELECT account_id, created_at FROM account_assign_events
            WHERE created_at > ?
            ORDER BY created_at ASC
            """,
            (cutoff_24h,),
        )
        rows = list(await cur.fetchall())
        await cur.close()
        wanted = set(account_ids)
        by_acc: dict[str, list[int]] = {aid: [] for aid in wanted}
        for r in rows:
            aid = str(r[0])
            if aid in by_acc:
                by_acc[aid].append(int(r[1]))
        result: dict[str, tuple[int, int, int | None]] = {}
        for aid in account_ids:
            _, c1h, c24h, nxt = self._evaluate_assign_window(
                by_acc.get(aid, []),
                ts=ts,
                limit_1h=limit_1h,
                limit_24h=limit_24h,
                spacing_ms=spacing_ms,
            )
            result[aid] = (c1h, c24h, nxt)
        return result

    async def atomic_update_warming_tier_attempt(
        self,
        endpoint_id: str,
        *,
        lease_epoch: int,
        session_name: str,
        tier_min_cu: float,
        now_ts: int | None = None,
    ) -> tuple[str, ModelEndpointRecord | None]:
        """Atomically verify daily & monthly budget for a fallback tier, adjust wake reservation,
        and persist the tier's session_name BEFORE calling provider.create_runtime."""
        ts = now_ts if now_ts is not None else now_ms()
        reserve_key = f"{endpoint_id}:{lease_epoch}"
        async with self._write_tx() as conn:
            cur = await conn.execute(_SQL_GET_ENDPOINT_BY_ID, (endpoint_id,))
            ep_row = await cur.fetchone()
            await cur.close()
            if ep_row is None:
                return ("not_found", None)
            ep = self._row_to_endpoint(ep_row)
            if ep.state != "warming" or ep.lease_epoch != lease_epoch:
                return ("stale_epoch", ep)

            today = time.strftime("%Y-%m-%d", time.gmtime(ts / 1000.0))
            used_today = ep.daily_estimated_cu if ep.daily_cu_date >= today else 0.0
            if tier_min_cu > 0.0 and (used_today + tier_min_cu) > ep.max_daily_cu + 1e-9:
                return ("daily_budget", ep)

            acc_cur = await conn.execute(
                "SELECT status, max_monthly_cu FROM accounts WHERE id = ?",
                (ep.account_id,),
            )
            acc_row = await acc_cur.fetchone()
            await acc_cur.close()
            if acc_row is None or str(acc_row[0]) != AccountStatus.ACTIVE.value:
                return ("account_not_active", ep)

            cur_res_q = await conn.execute(
                """
                SELECT COALESCE(SUM(delta_cu), 0.0) FROM account_cu_ledger
                WHERE source_type = 'endpoint_wake_reserve' AND source_id = ?
                """,
                (reserve_key,),
            )
            cur_res_row = await cur_res_q.fetchone()
            await cur_res_q.close()
            existing_reserve = float(cur_res_row[0]) if cur_res_row is not None else 0.0

            if acc_row[1] is not None and tier_min_cu > 0.0:
                monthly_cap = float(acc_row[1])
                since_ms = ts - 30 * 86_400 * 1000
                monthly_used = await self._sum_account_monthly_cu_in_tx(
                    conn, ep.account_id, since_ms
                )
                projected_monthly = max(0.0, monthly_used - existing_reserve) + tier_min_cu
                if projected_monthly > monthly_cap + 1e-9:
                    return ("monthly_budget", ep)

            upd = await conn.execute(
                """
                UPDATE model_endpoints
                SET session_name = ?,
                    updated_at = ?
                WHERE id = ? AND lease_epoch = ?
                """,
                (session_name, ts, endpoint_id, lease_epoch),
            )
            await upd.close()

            if tier_min_cu <= 0.0:
                del_cur = await conn.execute(
                    """
                    DELETE FROM account_cu_ledger
                    WHERE source_type = 'endpoint_wake_reserve' AND source_id = ?
                    """,
                    (reserve_key,),
                )
                await del_cur.close()
            else:
                upd_res = await conn.execute(
                    """
                    UPDATE account_cu_ledger
                    SET delta_cu = ?, recorded_at = ?
                    WHERE source_type = 'endpoint_wake_reserve' AND source_id = ?
                    """,
                    (tier_min_cu, ts, reserve_key),
                )
                updated_rows = upd_res.rowcount
                await upd_res.close()
                if updated_rows == 0:
                    await self._record_cu_ledger(
                        conn,
                        account_id=ep.account_id,
                        source_type="endpoint_wake_reserve",
                        source_id=reserve_key,
                        delta_cu=tier_min_cu,
                        recorded_at=ts,
                    )
            await conn.commit()

        refreshed = await self.get_endpoint(endpoint_id)
        return ("ok", refreshed)

    async def find_endpoints_needing_cleanup(
        self, *, include_warming: bool = False
    ) -> list[ModelEndpointRecord]:
        """Return endpoints with unconfirmed runtime/session IDs requiring reconciliation."""
        conn = self._require_read_conn()
        sql = (
            _SQL_FIND_ENDPOINTS_CLEANUP_WITH_WARMING
            if include_warming
            else _SQL_FIND_ENDPOINTS_CLEANUP
        )
        cur = await conn.execute(sql)
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_endpoint(r) for r in rows]

    async def find_stale_endpoints(self, *, now: int | None = None) -> list[ModelEndpointRecord]:
        ts = now if now is not None else now_ms()
        conn = self._require_read_conn()
        cur = await conn.execute(_SQL_FIND_STALE_ENDPOINTS, (ts, ts, ts))
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_endpoint(r) for r in rows]

    @staticmethod
    def _row_to_endpoint(row: Any) -> ModelEndpointRecord:
        raw_cfg = row[35] if len(row) > 35 and row[35] is not None else None
        parsed_cfg: dict[str, Any] = {}
        if isinstance(raw_cfg, str) and raw_cfg.strip():
            try:
                loaded = json.loads(raw_cfg)
                if isinstance(loaded, dict):
                    parsed_cfg = loaded
            except ValueError:
                parsed_cfg = {}
        raw_fb = row[36] if len(row) > 36 and row[36] is not None else None
        parsed_fb: list[AcceleratorTierSpec] = []
        if isinstance(raw_fb, str) and raw_fb.strip():
            try:
                loaded_fb = json.loads(raw_fb)
                if isinstance(loaded_fb, list):
                    parsed_fb = [AcceleratorTierSpec.model_validate(x) for x in loaded_fb]
            except (ValueError, TypeError):
                parsed_fb = []
        raw_hunt = row[37] if len(row) > 37 and row[37] is not None else None
        parsed_hunt = HuntingConfig()
        if isinstance(raw_hunt, str) and raw_hunt.strip():
            try:
                loaded_h = json.loads(raw_hunt)
                if isinstance(loaded_h, dict):
                    parsed_hunt = clamp_legacy_hunting_config(loaded_h)
            except (ValueError, TypeError):
                parsed_hunt = HuntingConfig()
        raw_sched = row[44] if len(row) > 44 and row[44] is not None else None
        parsed_sched: StudioScheduleConfig | None = None
        if isinstance(raw_sched, str) and raw_sched.strip():
            try:
                loaded_s = json.loads(raw_sched)
                if isinstance(loaded_s, dict):
                    parsed_sched = StudioScheduleConfig.model_validate(loaded_s)
            except (ValueError, TypeError):
                parsed_sched = None
        studio_managed_val = bool(row[45]) if len(row) > 45 and row[45] is not None else False
        adopted_external_val = bool(row[46]) if len(row) > 46 and row[46] is not None else False
        return ModelEndpointRecord(
            id=str(row[0]),
            name=str(row[1]),
            capability=cast(EndpointCapability, str(row[2])),
            engine=cast(EndpointEngine, str(row[3])),
            account_id=str(row[4]),
            model_name=str(row[5]),
            model_revision=str(row[6]) if row[6] is not None else None,
            model_file=str(row[34]) if len(row) > 34 and row[34] is not None else None,
            quantization=str(row[7]),
            accelerator=str(row[8]),
            accelerator_fallback=parsed_fb,
            hunting_config=parsed_hunt,
            schedule_config=parsed_sched,
            studio_managed=studio_managed_val,
            active_accelerator=(
                str(row[38]) if len(row) > 38 and row[38] is not None else None
            ),
            active_high_mem=bool(row[39]) if len(row) > 39 and row[39] is not None else False,
            hunting_started_at=(
                int(row[40]) if len(row) > 40 and row[40] is not None else None
            ),
            hunting_attempts=int(row[41]) if len(row) > 41 and row[41] is not None else 0,
            next_hunt_at=int(row[42]) if len(row) > 42 and row[42] is not None else None,
            hunting_status_detail=(
                str(row[43]) if len(row) > 43 and row[43] is not None else None
            ),
            idle_ttl_seconds=int(row[9]),
            max_session_seconds=int(row[10]),
            max_daily_cu=float(row[11]),
            daily_estimated_cu=float(row[12]),
            daily_cu_date=str(row[13]),
            state=cast(EndpointState, str(row[14])),
            lease_epoch=int(row[15]),
            provider_runtime_id=str(row[16]) if row[16] is not None else None,
            session_name=str(row[17]) if row[17] is not None else None,
            adopted_external=adopted_external_val,
            provider_mode=str(row[26]) if len(row) > 26 and row[26] is not None else "live",
            lifecycle_mode=cast(
                EndpointLifecycleMode,
                str(row[27]) if len(row) > 27 and row[27] is not None else "scale_to_zero",
            ),
            keep_warm_active=bool(row[28]) if len(row) > 28 and row[28] is not None else False,
            pause_reason=(
                cast(EndpointPauseReason, str(row[29]))
                if len(row) > 29 and row[29] is not None
                else None
            ),
            max_model_len=int(row[30]) if len(row) > 30 and row[30] is not None else None,
            engine_config=parsed_cfg,
            worker_port=int(row[18]),
            warmed_at=int(row[19]) if row[19] is not None else None,
            last_invoked_at=int(row[20]) if row[20] is not None else None,
            last_health_at=int(row[21]) if row[21] is not None else None,
            last_keepalive_at=int(row[31]) if len(row) > 31 and row[31] is not None else None,
            health_failures=int(row[22]),
            rewake_attempts=int(row[32]) if len(row) > 32 and row[32] is not None else 0,
            next_rewake_at=int(row[33]) if len(row) > 33 and row[33] is not None else None,
            last_error=str(row[23]) if row[23] is not None else None,
            created_at=int(row[24]),
            updated_at=int(row[25]),
        )

    # --- Image Studio Gallery Persistence ---

    @staticmethod
    def _row_to_image_generation(row: Any) -> ImageGenerationRecord:
        try:
            raw_imgs = json.loads(str(row[15]))
            images = [ImageGenerationAssetRecord.model_validate(item) for item in raw_imgs]
        except (ValueError, TypeError):
            images = []
        try:
            raw_timings = json.loads(str(row[16]))
            timings = (
                {str(k): int(v) for k, v in raw_timings.items()}
                if isinstance(raw_timings, dict)
                else {}
            )
        except (ValueError, TypeError):
            timings = {}
        try:
            raw_loras = json.loads(str(row[18])) if len(row) > 18 and row[18] else []
            loras = raw_loras if isinstance(raw_loras, list) else []
        except (ValueError, TypeError):
            loras = []
        try:
            raw_refs = json.loads(str(row[19])) if len(row) > 19 and row[19] else []
            ref_shas = [str(x) for x in raw_refs] if isinstance(raw_refs, list) else []
        except (ValueError, TypeError):
            ref_shas = []
        primary_ref = str(row[14]) if row[14] is not None else None
        if not ref_shas and primary_ref:
            ref_shas = [primary_ref]
        return ImageGenerationRecord(
            id=str(row[0]),
            endpoint_id=str(row[1]),
            owner_id=str(row[2]) if row[2] is not None else None,
            preset_id=str(row[3]),
            mode=cast(ImageGenMode, str(row[4])),
            prompt=str(row[5]),
            negative_prompt=str(row[6]),
            width=int(row[7]),
            height=int(row[8]),
            steps=int(row[9]),
            cfg=float(row[10]),
            denoise=float(row[11]),
            batch_size=int(row[12]),
            active_accelerator=str(row[13]) if row[13] is not None else None,
            reference_sha256=primary_ref,
            reference_sha256s=ref_shas,
            loras=loras,
            images=images,
            timings_ms=timings,
            created_at=int(row[17]),
        )

    async def create_image_generation(
        self, record: ImageGenerationRecord
    ) -> ImageGenerationRecord:
        imgs_json = json.dumps([img.model_dump() for img in record.images], ensure_ascii=False)
        timings_json = json.dumps(record.timings_ms, ensure_ascii=False)
        loras_json = json.dumps(record.loras, ensure_ascii=False)
        ref_shas = list(record.reference_sha256s)
        if not ref_shas and record.reference_sha256:
            ref_shas = [record.reference_sha256]
        refs_json = json.dumps(ref_shas, ensure_ascii=False)
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                INSERT INTO image_generations (
                    id, endpoint_id, owner_id, preset_id, mode, prompt, negative_prompt,
                    width, height, steps, cfg, denoise, batch_size, active_accelerator,
                    reference_sha256, images_json, timings_json, created_at,
                    loras_json, reference_sha256s_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.endpoint_id,
                    record.owner_id,
                    record.preset_id,
                    record.mode,
                    record.prompt,
                    record.negative_prompt,
                    record.width,
                    record.height,
                    record.steps,
                    record.cfg,
                    record.denoise,
                    record.batch_size,
                    record.active_accelerator,
                    record.reference_sha256,
                    imgs_json,
                    timings_json,
                    record.created_at,
                    loras_json,
                    refs_json,
                ),
            )
            await cur.close()
            await conn.commit()
        return record

    async def get_image_generation(self, generation_id: str) -> ImageGenerationRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, endpoint_id, owner_id, preset_id, mode, prompt, negative_prompt,
                   width, height, steps, cfg, denoise, batch_size, active_accelerator,
                   reference_sha256, images_json, timings_json, created_at,
                   loras_json, reference_sha256s_json
            FROM image_generations
            WHERE id = ? AND deleted_at IS NULL
            """,
            (generation_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        return self._row_to_image_generation(row) if row is not None else None

    async def list_image_generations(
        self,
        *,
        endpoint_id: str | None = None,
        preset_id: str | None = None,
        mode: ImageGenMode | None = None,
        owner_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ImageGenerationRecord]:
        conn = self._require_read_conn()
        bounded_limit = max(1, min(limit, 200))
        bounded_offset = max(0, offset)
        # Use static owner- and endpoint-indexed query variants so SQLite seeks directly
        # into idx_image_generations_owner_* / idx_image_generations_endpoint with stable tie-break.
        if owner_id is not None and endpoint_id is not None:
            cur = await conn.execute(
                """
                SELECT id, endpoint_id, owner_id, preset_id, mode, prompt, negative_prompt,
                       width, height, steps, cfg, denoise, batch_size, active_accelerator,
                       reference_sha256, images_json, timings_json, created_at,
                       loras_json, reference_sha256s_json
                FROM image_generations
                WHERE owner_id = ? AND endpoint_id = ? AND deleted_at IS NULL
                  AND (? IS NULL OR preset_id = ?)
                  AND (? IS NULL OR mode = ?)
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (
                    owner_id,
                    endpoint_id,
                    preset_id,
                    preset_id,
                    mode,
                    mode,
                    bounded_limit,
                    bounded_offset,
                ),
            )
        elif owner_id is not None:
            cur = await conn.execute(
                """
                SELECT id, endpoint_id, owner_id, preset_id, mode, prompt, negative_prompt,
                       width, height, steps, cfg, denoise, batch_size, active_accelerator,
                       reference_sha256, images_json, timings_json, created_at,
                       loras_json, reference_sha256s_json
                FROM image_generations
                WHERE owner_id = ? AND deleted_at IS NULL
                  AND (? IS NULL OR preset_id = ?)
                  AND (? IS NULL OR mode = ?)
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (owner_id, preset_id, preset_id, mode, mode, bounded_limit, bounded_offset),
            )
        elif endpoint_id is not None:
            cur = await conn.execute(
                """
                SELECT id, endpoint_id, owner_id, preset_id, mode, prompt, negative_prompt,
                       width, height, steps, cfg, denoise, batch_size, active_accelerator,
                       reference_sha256, images_json, timings_json, created_at,
                       loras_json, reference_sha256s_json
                FROM image_generations
                WHERE endpoint_id = ? AND deleted_at IS NULL
                  AND (? IS NULL OR preset_id = ?)
                  AND (? IS NULL OR mode = ?)
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (endpoint_id, preset_id, preset_id, mode, mode, bounded_limit, bounded_offset),
            )
        else:
            cur = await conn.execute(
                """
                SELECT id, endpoint_id, owner_id, preset_id, mode, prompt, negative_prompt,
                       width, height, steps, cfg, denoise, batch_size, active_accelerator,
                       reference_sha256, images_json, timings_json, created_at,
                       loras_json, reference_sha256s_json
                FROM image_generations
                WHERE deleted_at IS NULL
                  AND (? IS NULL OR preset_id = ?)
                  AND (? IS NULL OR mode = ?)
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (preset_id, preset_id, mode, mode, bounded_limit, bounded_offset),
            )
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_image_generation(r) for r in rows]

    async def mark_image_generation_deleted(
        self, generation_id: str, *, now_ts: int | None = None
    ) -> ImageGenerationRecord | None:
        """Mark a generation tombstoned (hidden now while retaining object keys for retry)."""
        existing = await self.get_image_generation(generation_id)
        if existing is None:
            return None
        ts = now_ts if now_ts is not None else now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                "UPDATE image_generations SET deleted_at = ? WHERE id = ? AND deleted_at IS NULL",
                (ts, generation_id),
            )
            await cur.close()
            await conn.commit()
        return existing

    async def hard_delete_image_generation(self, generation_id: str) -> None:
        """Permanently delete a generation row once all backing objects are confirmed absent."""
        async with self._write_tx() as conn:
            cur = await conn.execute(
                "DELETE FROM image_generations WHERE id = ?",
                (generation_id,),
            )
            await cur.close()
            await conn.commit()

    async def list_tombstoned_image_generations(
        self, *, limit: int = 100
    ) -> list[ImageGenerationRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, endpoint_id, owner_id, preset_id, mode, prompt, negative_prompt,
                   width, height, steps, cfg, denoise, batch_size, active_accelerator,
                   reference_sha256, images_json, timings_json, created_at,
                   loras_json, reference_sha256s_json
            FROM image_generations
            WHERE deleted_at IS NOT NULL
            ORDER BY deleted_at ASC, id ASC
            LIMIT ?
            """,
            (max(1, min(limit, 500)),),
        )
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_image_generation(r) for r in rows]

    async def delete_image_generation(self, generation_id: str) -> ImageGenerationRecord | None:
        existing = await self.get_image_generation(generation_id)
        if existing is None:
            return None
        await self.hard_delete_image_generation(generation_id)
        return existing

    # --- Custom Media Models, LoRAs & Async Generation Tasks ---

    @staticmethod
    def _row_to_custom_media_model(row: Any) -> CustomMediaModelRecord:
        supported_modes: list[ImageGenMode]
        try:
            modes = json.loads(str(row[9]))
            supported_modes = (
                [cast(ImageGenMode, str(m)) for m in modes]
                if isinstance(modes, list)
                else ["txt2img", "img2img"]
            )
        except (ValueError, TypeError):
            supported_modes = ["txt2img", "img2img"]
        try:
            raw_defaults = json.loads(str(row[10]))
            defaults = raw_defaults if isinstance(raw_defaults, dict) else {}
        except (ValueError, TypeError):
            defaults = {}
        return CustomMediaModelRecord(
            id=str(row[0]),
            display_name=str(row[1]),
            media_kind=cast(MediaKind, str(row[2])),
            family=cast(MediaFamily, str(row[3])),
            primary_repo_id=str(row[4]),
            primary_repo_file=str(row[5]),
            primary_subdir=str(row[6]),
            primary_filename=str(row[7]),
            size_gib=float(row[8]),
            supported_modes=supported_modes,
            defaults=defaults,
            min_gpu_tier=str(row[11]),
            description=str(row[12]),
            owner_id=str(row[13]) if row[13] is not None else None,
            created_at=int(row[14]),
            updated_at=int(row[15]),
        )

    async def create_custom_media_model(
        self, record: CustomMediaModelRecord
    ) -> CustomMediaModelRecord:
        modes_json = json.dumps(record.supported_modes, ensure_ascii=False)
        defaults_json = json.dumps(record.defaults, ensure_ascii=False)
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                INSERT INTO media_custom_models (
                    id, display_name, media_kind, family, primary_repo_id, primary_repo_file,
                    primary_subdir, primary_filename, size_gib, supported_modes_json,
                    defaults_json, min_gpu_tier, description, owner_id, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.display_name,
                    record.media_kind,
                    record.family,
                    record.primary_repo_id,
                    record.primary_repo_file,
                    record.primary_subdir,
                    record.primary_filename,
                    record.size_gib,
                    modes_json,
                    defaults_json,
                    record.min_gpu_tier,
                    record.description,
                    record.owner_id,
                    record.created_at,
                    record.updated_at,
                ),
            )
            await cur.close()
            await conn.commit()
        return record

    async def get_custom_media_model(self, model_id: str) -> CustomMediaModelRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, display_name, media_kind, family, primary_repo_id, primary_repo_file,
                   primary_subdir, primary_filename, size_gib, supported_modes_json,
                   defaults_json, min_gpu_tier, description, owner_id, created_at, updated_at
            FROM media_custom_models
            WHERE id = ?
            """,
            (model_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        return self._row_to_custom_media_model(row) if row is not None else None

    async def list_custom_media_models(self) -> list[CustomMediaModelRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, display_name, media_kind, family, primary_repo_id, primary_repo_file,
                   primary_subdir, primary_filename, size_gib, supported_modes_json,
                   defaults_json, min_gpu_tier, description, owner_id, created_at, updated_at
            FROM media_custom_models
            ORDER BY created_at ASC, id ASC
            """
        )
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_custom_media_model(r) for r in rows]

    async def delete_custom_media_model(self, model_id: str) -> bool:
        async with self._write_tx() as conn:
            cur = await conn.execute(
                "DELETE FROM media_custom_models WHERE id = ?",
                (model_id,),
            )
            deleted = (cur.rowcount or 0) > 0
            await cur.close()
            await conn.commit()
        return deleted

    @staticmethod
    def _row_to_custom_media_lora(row: Any) -> CustomMediaLoraRecord:
        return CustomMediaLoraRecord(
            id=str(row[0]),
            display_name=str(row[1]),
            family=cast(MediaFamily, str(row[2])),
            source_type=cast(LoraSourceType, str(row[3] or "huggingface")),
            repo_id=str(row[4]),
            repo_file=str(row[5]),
            filename=str(row[6]),
            source_url=str(row[7]) if row[7] is not None else None,
            object_key=str(row[8]) if row[8] is not None else None,
            sha256=str(row[9]) if row[9] is not None else None,
            size_gib=float(row[10]),
            default_strength=float(row[11]),
            compatibility_note=str(row[12]),
            owner_id=str(row[13]) if row[13] is not None else None,
            created_at=int(row[14]),
            updated_at=int(row[15]),
        )

    async def create_custom_media_lora(
        self, record: CustomMediaLoraRecord
    ) -> CustomMediaLoraRecord:
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                INSERT INTO media_custom_loras (
                    id, display_name, family, source_type, repo_id, repo_file, filename,
                    source_url, object_key, sha256,
                    size_gib, default_strength, compatibility_note, owner_id,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.display_name,
                    record.family,
                    record.source_type,
                    record.repo_id,
                    record.repo_file,
                    record.filename,
                    record.source_url,
                    record.object_key,
                    record.sha256,
                    record.size_gib,
                    record.default_strength,
                    record.compatibility_note,
                    record.owner_id,
                    record.created_at,
                    record.updated_at,
                ),
            )
            await cur.close()
            await conn.commit()
        return record

    async def get_custom_media_lora(self, lora_id: str) -> CustomMediaLoraRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, display_name, family, source_type, repo_id, repo_file, filename,
                   source_url, object_key, sha256,
                   size_gib, default_strength, compatibility_note, owner_id,
                   created_at, updated_at
            FROM media_custom_loras
            WHERE id = ?
            """,
            (lora_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        return self._row_to_custom_media_lora(row) if row is not None else None

    async def list_custom_media_loras(
        self, *, family: MediaFamily | None = None
    ) -> list[CustomMediaLoraRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, display_name, family, source_type, repo_id, repo_file, filename,
                   source_url, object_key, sha256,
                   size_gib, default_strength, compatibility_note, owner_id,
                   created_at, updated_at
            FROM media_custom_loras
            WHERE (? IS NULL OR family = ?)
            ORDER BY created_at ASC, id ASC
            """,
            (family, family),
        )
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_custom_media_lora(r) for r in rows]

    async def delete_custom_media_lora(self, lora_id: str) -> tuple[bool, str | None]:
        async with self._write_tx() as conn:
            cur = await conn.execute(
                "DELETE FROM media_custom_loras WHERE id = ? RETURNING object_key",
                (lora_id,),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.commit()
        if row is None:
            return False, None
        return True, (str(row[0]) if row[0] is not None else None)

    @staticmethod
    def _row_to_media_generation_task(row: Any) -> MediaGenerationTaskRecord:
        try:
            raw_loras = json.loads(str(row[12])) if row[12] else []
            loras = raw_loras if isinstance(raw_loras, list) else []
        except (ValueError, TypeError):
            loras = []
        return MediaGenerationTaskRecord(
            id=str(row[0]),
            endpoint_id=str(row[1]),
            owner_id=str(row[2]) if row[2] is not None else None,
            media_kind=cast(MediaKind, str(row[3])),
            preset_id=str(row[4]),
            mode=cast(ImageGenMode, str(row[5])),
            status=cast(MediaTaskStatus, str(row[6])),
            progress_stage=str(row[7]),
            progress_step=int(row[8]),
            progress_total=int(row[9]),
            progress_detail=str(row[10]),
            prompt=str(row[11]),
            loras=loras,
            active_accelerator=str(row[13]) if row[13] is not None else None,
            generation_id=str(row[14]) if row[14] is not None else None,
            error_code=str(row[15]) if row[15] is not None else None,
            error_message=str(row[16]) if row[16] is not None else None,
            created_at=int(row[17]),
            started_at=int(row[18]) if row[18] is not None else None,
            updated_at=int(row[19]),
            finished_at=int(row[20]) if row[20] is not None else None,
        )

    async def create_media_generation_task(
        self, record: MediaGenerationTaskRecord
    ) -> MediaGenerationTaskRecord:
        loras_json = json.dumps(record.loras, ensure_ascii=False)
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                INSERT INTO media_generation_tasks (
                    id, endpoint_id, owner_id, media_kind, preset_id, mode, status,
                    progress_stage, progress_step, progress_total, progress_detail,
                    prompt, loras_json, active_accelerator, generation_id,
                    error_code, error_message, created_at, started_at, updated_at, finished_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.endpoint_id,
                    record.owner_id,
                    record.media_kind,
                    record.preset_id,
                    record.mode,
                    record.status,
                    record.progress_stage,
                    record.progress_step,
                    record.progress_total,
                    record.progress_detail,
                    record.prompt,
                    loras_json,
                    record.active_accelerator,
                    record.generation_id,
                    record.error_code,
                    record.error_message,
                    record.created_at,
                    record.started_at,
                    record.updated_at,
                    record.finished_at,
                ),
            )
            await cur.close()
            await conn.commit()
        return record

    async def get_media_generation_task(self, task_id: str) -> MediaGenerationTaskRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, endpoint_id, owner_id, media_kind, preset_id, mode, status,
                   progress_stage, progress_step, progress_total, progress_detail,
                   prompt, loras_json, active_accelerator, generation_id,
                   error_code, error_message, created_at, started_at, updated_at, finished_at
            FROM media_generation_tasks
            WHERE id = ?
            """,
            (task_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        return self._row_to_media_generation_task(row) if row is not None else None

    async def list_media_generation_tasks(
        self,
        *,
        endpoint_id: str | None = None,
        owner_id: str | None = None,
        active_only: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[MediaGenerationTaskRecord]:
        conn = self._require_read_conn()
        bounded_limit = max(1, min(limit, 200))
        bounded_offset = max(0, offset)
        if active_only:
            if owner_id is not None and endpoint_id is not None:
                cur = await conn.execute(
                    """
                    SELECT id, endpoint_id, owner_id, media_kind, preset_id, mode, status,
                           progress_stage, progress_step, progress_total, progress_detail,
                           prompt, loras_json, active_accelerator, generation_id,
                           error_code, error_message, created_at, started_at, updated_at,
                           finished_at
                    FROM media_generation_tasks
                    WHERE status IN ('queued','downloading','running','uploading')
                      AND owner_id = ? AND endpoint_id = ?
                    ORDER BY created_at ASC, id ASC
                    LIMIT ? OFFSET ?
                    """,
                    (owner_id, endpoint_id, bounded_limit, bounded_offset),
                )
            elif owner_id is not None:
                cur = await conn.execute(
                    """
                    SELECT id, endpoint_id, owner_id, media_kind, preset_id, mode, status,
                           progress_stage, progress_step, progress_total, progress_detail,
                           prompt, loras_json, active_accelerator, generation_id,
                           error_code, error_message, created_at, started_at, updated_at,
                           finished_at
                    FROM media_generation_tasks
                    WHERE status IN ('queued','downloading','running','uploading')
                      AND owner_id = ?
                    ORDER BY created_at ASC, id ASC
                    LIMIT ? OFFSET ?
                    """,
                    (owner_id, bounded_limit, bounded_offset),
                )
            elif endpoint_id is not None:
                cur = await conn.execute(
                    """
                    SELECT id, endpoint_id, owner_id, media_kind, preset_id, mode, status,
                           progress_stage, progress_step, progress_total, progress_detail,
                           prompt, loras_json, active_accelerator, generation_id,
                           error_code, error_message, created_at, started_at, updated_at,
                           finished_at
                    FROM media_generation_tasks
                    WHERE status IN ('queued','downloading','running','uploading')
                      AND endpoint_id = ?
                    ORDER BY created_at ASC, id ASC
                    LIMIT ? OFFSET ?
                    """,
                    (endpoint_id, bounded_limit, bounded_offset),
                )
            else:
                cur = await conn.execute(
                    """
                    SELECT id, endpoint_id, owner_id, media_kind, preset_id, mode, status,
                           progress_stage, progress_step, progress_total, progress_detail,
                           prompt, loras_json, active_accelerator, generation_id,
                           error_code, error_message, created_at, started_at, updated_at,
                           finished_at
                    FROM media_generation_tasks
                    WHERE status IN ('queued','downloading','running','uploading')
                    ORDER BY created_at ASC, id ASC
                    LIMIT ? OFFSET ?
                    """,
                    (bounded_limit, bounded_offset),
                )
        elif owner_id is not None and endpoint_id is not None:
            cur = await conn.execute(
                """
                SELECT id, endpoint_id, owner_id, media_kind, preset_id, mode, status,
                       progress_stage, progress_step, progress_total, progress_detail,
                       prompt, loras_json, active_accelerator, generation_id,
                       error_code, error_message, created_at, started_at, updated_at, finished_at
                FROM media_generation_tasks
                WHERE owner_id = ? AND endpoint_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (owner_id, endpoint_id, bounded_limit, bounded_offset),
            )
        elif owner_id is not None:
            cur = await conn.execute(
                """
                SELECT id, endpoint_id, owner_id, media_kind, preset_id, mode, status,
                       progress_stage, progress_step, progress_total, progress_detail,
                       prompt, loras_json, active_accelerator, generation_id,
                       error_code, error_message, created_at, started_at, updated_at, finished_at
                FROM media_generation_tasks
                WHERE owner_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (owner_id, bounded_limit, bounded_offset),
            )
        elif endpoint_id is not None:
            cur = await conn.execute(
                """
                SELECT id, endpoint_id, owner_id, media_kind, preset_id, mode, status,
                       progress_stage, progress_step, progress_total, progress_detail,
                       prompt, loras_json, active_accelerator, generation_id,
                       error_code, error_message, created_at, started_at, updated_at, finished_at
                FROM media_generation_tasks
                WHERE endpoint_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (endpoint_id, bounded_limit, bounded_offset),
            )
        else:
            cur = await conn.execute(
                """
                SELECT id, endpoint_id, owner_id, media_kind, preset_id, mode, status,
                       progress_stage, progress_step, progress_total, progress_detail,
                       prompt, loras_json, active_accelerator, generation_id,
                       error_code, error_message, created_at, started_at, updated_at, finished_at
                FROM media_generation_tasks
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (bounded_limit, bounded_offset),
            )
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_media_generation_task(r) for r in rows]

    async def count_active_media_tasks_for_endpoint(self, endpoint_id: str) -> int:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT COUNT(1)
            FROM media_generation_tasks
            WHERE endpoint_id = ?
              AND status IN ('queued','downloading','running','uploading')
            """,
            (endpoint_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        return int(row[0]) if row is not None else 0

    async def update_media_generation_task(
        self,
        task_id: str,
        *,
        status: MediaTaskStatus | None = None,
        progress_stage: str | None = None,
        progress_step: int | None = None,
        progress_total: int | None = None,
        progress_detail: str | None = None,
        active_accelerator: str | None = None,
        generation_id: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        started_at: int | None = None,
        finished_at: int | None = None,
        only_if_non_terminal: bool = False,
        only_if_status: MediaTaskStatus | None = None,
        now_ts: int | None = None,
    ) -> MediaGenerationTaskRecord | None:
        ts = now_ts if now_ts is not None else now_ms()
        async with self._write_tx() as conn:
            if only_if_status is not None:
                cur = await conn.execute(
                    """
                    UPDATE media_generation_tasks
                    SET status = COALESCE(?, status),
                        progress_stage = COALESCE(?, progress_stage),
                        progress_step = COALESCE(?, progress_step),
                        progress_total = COALESCE(?, progress_total),
                        progress_detail = COALESCE(?, progress_detail),
                        active_accelerator = COALESCE(?, active_accelerator),
                        generation_id = COALESCE(?, generation_id),
                        error_code = COALESCE(?, error_code),
                        error_message = COALESCE(?, error_message),
                        started_at = COALESCE(?, started_at),
                        finished_at = COALESCE(?, finished_at),
                        updated_at = ?
                    WHERE id = ? AND status = ?
                    """,
                    (
                        status,
                        progress_stage,
                        progress_step,
                        progress_total,
                        progress_detail,
                        active_accelerator,
                        generation_id,
                        error_code,
                        error_message,
                        started_at,
                        finished_at,
                        ts,
                        task_id,
                        only_if_status,
                    ),
                )
            elif only_if_non_terminal:
                cur = await conn.execute(
                    """
                    UPDATE media_generation_tasks
                    SET status = COALESCE(?, status),
                        progress_stage = COALESCE(?, progress_stage),
                        progress_step = COALESCE(?, progress_step),
                        progress_total = COALESCE(?, progress_total),
                        progress_detail = COALESCE(?, progress_detail),
                        active_accelerator = COALESCE(?, active_accelerator),
                        generation_id = COALESCE(?, generation_id),
                        error_code = COALESCE(?, error_code),
                        error_message = COALESCE(?, error_message),
                        started_at = COALESCE(?, started_at),
                        finished_at = COALESCE(?, finished_at),
                        updated_at = ?
                    WHERE id = ?
                      AND status NOT IN ('succeeded', 'failed', 'cancelled')
                    """,
                    (
                        status,
                        progress_stage,
                        progress_step,
                        progress_total,
                        progress_detail,
                        active_accelerator,
                        generation_id,
                        error_code,
                        error_message,
                        started_at,
                        finished_at,
                        ts,
                        task_id,
                    ),
                )
            else:
                cur = await conn.execute(
                    """
                    UPDATE media_generation_tasks
                    SET status = COALESCE(?, status),
                        progress_stage = COALESCE(?, progress_stage),
                        progress_step = COALESCE(?, progress_step),
                        progress_total = COALESCE(?, progress_total),
                        progress_detail = COALESCE(?, progress_detail),
                        active_accelerator = COALESCE(?, active_accelerator),
                        generation_id = COALESCE(?, generation_id),
                        error_code = COALESCE(?, error_code),
                        error_message = COALESCE(?, error_message),
                        started_at = COALESCE(?, started_at),
                        finished_at = COALESCE(?, finished_at),
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        status,
                        progress_stage,
                        progress_step,
                        progress_total,
                        progress_detail,
                        active_accelerator,
                        generation_id,
                        error_code,
                        error_message,
                        started_at,
                        finished_at,
                        ts,
                        task_id,
                    ),
                )
            changed = (cur.rowcount or 0) > 0
            await cur.close()
            await conn.commit()
        if (only_if_non_terminal or only_if_status is not None) and not changed:
            return None
        return await self.get_media_generation_task(task_id)

    async def complete_image_generation_with_task(
        self,
        record: ImageGenerationRecord,
        *,
        task_id: str,
        total_steps: int,
        done_ts: int,
    ) -> bool:
        """Atomically insert image_generations and mark media_generation_tasks succeeded."""
        imgs_json = json.dumps([img.model_dump() for img in record.images], ensure_ascii=False)
        timings_json = json.dumps(record.timings_ms, ensure_ascii=False)
        loras_json = json.dumps(record.loras, ensure_ascii=False)
        ref_shas = list(record.reference_sha256s)
        if not ref_shas and record.reference_sha256:
            ref_shas = [record.reference_sha256]
        refs_json = json.dumps(ref_shas, ensure_ascii=False)
        async with self._write_tx() as conn:
            cur_t = await conn.execute(
                """
                UPDATE media_generation_tasks
                SET status = 'succeeded',
                    progress_stage = 'succeeded',
                    progress_step = ?,
                    progress_total = ?,
                    progress_detail = 'Completed',
                    generation_id = ?,
                    finished_at = ?,
                    updated_at = ?
                WHERE id = ?
                  AND status NOT IN ('succeeded', 'failed', 'cancelled')
                """,
                (total_steps, total_steps, record.id, done_ts, done_ts, task_id),
            )
            claimed = (cur_t.rowcount or 0) > 0
            await cur_t.close()
            if not claimed:
                await conn.rollback()
                return False
            cur_g = await conn.execute(
                """
                INSERT INTO image_generations (
                    id, endpoint_id, owner_id, preset_id, mode, prompt, negative_prompt,
                    width, height, steps, cfg, denoise, batch_size, active_accelerator,
                    reference_sha256, images_json, timings_json, created_at,
                    loras_json, reference_sha256s_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.endpoint_id,
                    record.owner_id,
                    record.preset_id,
                    record.mode,
                    record.prompt,
                    record.negative_prompt,
                    record.width,
                    record.height,
                    record.steps,
                    record.cfg,
                    record.denoise,
                    record.batch_size,
                    record.active_accelerator,
                    record.reference_sha256,
                    imgs_json,
                    timings_json,
                    record.created_at,
                    loras_json,
                    refs_json,
                ),
            )
            await cur_g.close()
            await conn.commit()
        return True

    async def reconcile_orphaned_media_tasks(self, *, now_ts: int | None = None) -> int:
        """Mark in-flight async media tasks failed after a control-plane restart."""
        ts = now_ts if now_ts is not None else now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE media_generation_tasks
                SET status = 'failed',
                    progress_stage = 'failed',
                    error_code = 'CONTROL_PLANE_RESTARTED',
                    error_message = 'Control plane restarted while task was in progress.',
                    finished_at = ?,
                    updated_at = ?
                WHERE status IN ('queued', 'downloading', 'running', 'uploading')
                """,
                (ts, ts),
            )
            count = cur.rowcount or 0
            await cur.close()
            await conn.commit()
        return count

    # --- Row Mappers ---

    @staticmethod
    def _row_to_account(row: Any) -> AccountRecord:
        return AccountRecord(
            id=str(row[0]),
            provider=str(row[1]),
            label=str(row[2]),
            email=str(row[3]) if row[3] is not None else None,
            status=AccountStatus(str(row[4])),
            cu_balance=float(row[5]) if row[5] is not None else None,
            max_monthly_cu=float(row[6]) if row[6] is not None else None,
            created_at=int(row[7]),
            billing_unit=str(row[8]) if len(row) > 8 and row[8] is not None else None,
            voucher_balance=float(row[9]) if len(row) > 9 and row[9] is not None else None,
            frozen_provider_mode=(
                str(row[10]) if len(row) > 10 and row[10] is not None else None
            ),
            freeze_epoch=int(row[11]) if len(row) > 11 and row[11] is not None else 0,
        )

    @staticmethod
    def _row_to_job(row: Any) -> JobRecord:
        return JobRecord(
            id=str(row[0]),
            account_id=str(row[1]),
            idempotency_key=str(row[2]),
            payload_hash=str(row[3]),
            template_name=str(row[4]) if row[4] is not None else None,
            payload=dict(json.loads(str(row[5]))),
            status=JobStatus(str(row[6])),
            runtime_id=str(row[7]) if row[7] is not None else None,
            runtime_cleanup_state=CleanupState(str(row[8])),
            attempt=int(row[9]),
            max_attempts=int(row[10]),
            lease_owner=str(row[11]) if row[11] is not None else None,
            lease_epoch=int(row[12]),
            lease_expires_at=int(row[13]) if row[13] is not None else None,
            timeout_seconds=int(row[14]),
            max_cu_budget=float(row[15]),
            estimated_cu=float(row[16]),
            actual_cu=float(row[24]) if len(row) > 24 and row[24] is not None else None,
            provider_mode=str(row[25]) if len(row) > 25 and row[25] is not None else "live",
            error_code=str(row[17]) if row[17] is not None else None,
            error_message=str(row[18]) if row[18] is not None else None,
            created_at=int(row[19]),
            updated_at=int(row[20]),
            started_at=int(row[21]) if row[21] is not None else None,
            finished_at=int(row[22]) if row[22] is not None else None,
            owner_user_id=str(row[23]) if len(row) > 23 and row[23] is not None else None,
        )

    # --- Users, Sessions, ALTCHA Replay & Login Attempt Buckets ---

    @staticmethod
    def _row_to_user(row: Any) -> UserRecord:
        return UserRecord(
            id=str(row[0]),
            username=str(row[1]),
            display_name=str(row[2]),
            role=UserRole(str(row[3])),
            disabled=bool(int(row[4])),
            created_at=int(row[5]),
            updated_at=int(row[6]),
            last_login_at=int(row[7]) if row[7] is not None else None,
        )

    @staticmethod
    def _row_to_session(row: Any) -> UserSessionRecord:
        return UserSessionRecord(
            id=str(row[0]),
            user_id=str(row[1]),
            csrf_token=str(row[2]),
            ip_hint=str(row[3]) if row[3] is not None else None,
            user_agent=str(row[4]) if row[4] is not None else None,
            created_at=int(row[5]),
            expires_at=int(row[6]),
            revoked_at=int(row[7]) if row[7] is not None else None,
        )

    async def count_users(self) -> int:
        conn = self._require_read_conn()
        cur = await conn.execute("SELECT COUNT(*) FROM users")
        row = await cur.fetchone()
        await cur.close()
        return int(row[0]) if row is not None else 0

    async def atomic_create_initial_admin(
        self,
        *,
        username: str,
        display_name: str,
        password_hash: str,
    ) -> UserRecord:
        """Atomically create the very first admin user only if users table is empty."""
        ts = now_ms()
        user_id = new_uuid()
        async with self._write_tx() as conn:
            cur = await conn.execute("SELECT COUNT(*) FROM users")
            row = await cur.fetchone()
            await cur.close()
            if row is not None and int(row[0]) > 0:
                raise SetupAlreadyCompletedError("Initial administrator setup is already complete")
            try:
                cur_ins = await conn.execute(
                    """
                    INSERT INTO users (
                        id, username, display_name, password_hash, role,
                        disabled, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, 'admin', 0, ?, ?)
                    RETURNING id, username, display_name, role, disabled,
                              created_at, updated_at, last_login_at
                    """,
                    (user_id, username, display_name, password_hash, ts, ts),
                )
                created = await cur_ins.fetchone()
                await cur_ins.close()
                await conn.commit()
            except Exception as exc:
                if "UNIQUE constraint failed" in str(exc):
                    raise SetupAlreadyCompletedError(
                        "Initial administrator setup is already complete"
                    ) from exc
                raise
            assert created is not None
            return self._row_to_user(created)

    async def create_user(
        self,
        *,
        username: str,
        display_name: str,
        password_hash: str,
        role: UserRole = UserRole.MEMBER,
    ) -> UserRecord:
        ts = now_ms()
        user_id = new_uuid()
        async with self._write_tx() as conn:
            try:
                cur = await conn.execute(
                    """
                    INSERT INTO users (
                        id, username, display_name, password_hash, role,
                        disabled, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                    RETURNING id, username, display_name, role, disabled,
                              created_at, updated_at, last_login_at
                    """,
                    (user_id, username, display_name, password_hash, role.value, ts, ts),
                )
                row = await cur.fetchone()
                await cur.close()
                await conn.commit()
            except Exception as exc:
                if "UNIQUE constraint failed" in str(exc):
                    raise UserAlreadyExistsError(f"Username '{username}' already exists") from exc
                raise
            assert row is not None
            return self._row_to_user(row)

    async def get_user_by_id(self, user_id: str) -> UserRecord | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, username, display_name, role, disabled,
                   created_at, updated_at, last_login_at
            FROM users WHERE id = ?
            """,
            (user_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        return self._row_to_user(row) if row is not None else None

    async def get_user_auth_by_username(
        self, username: str
    ) -> tuple[UserRecord, str, int] | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, username, display_name, role, disabled,
                   created_at, updated_at, last_login_at, password_hash, credential_version
            FROM users WHERE username = ? COLLATE NOCASE
            """,
            (username,),
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return None
        return self._row_to_user(row), str(row[8]), int(row[9])

    async def get_user_auth_by_id(self, user_id: str) -> tuple[UserRecord, str, int] | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, username, display_name, role, disabled,
                   created_at, updated_at, last_login_at, password_hash, credential_version
            FROM users WHERE id = ?
            """,
            (user_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return None
        return self._row_to_user(row), str(row[8]), int(row[9])

    async def list_users(self) -> list[UserRecord]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, username, display_name, role, disabled,
                   created_at, updated_at, last_login_at
            FROM users ORDER BY created_at ASC
            """
        )
        rows = await cur.fetchall()
        await cur.close()
        return [self._row_to_user(r) for r in rows]

    async def update_user_atomic(
        self,
        user_id: str,
        *,
        display_name: str | None = None,
        role: UserRole | None = None,
        disabled: bool | None = None,
    ) -> UserRecord:
        """Atomically enforce last-active-admin protection, update user, and revoke sessions."""
        ts = now_ms()
        async with self._write_tx() as conn:
            cur_t = await conn.execute(
                """
                SELECT id, username, display_name, role, disabled,
                       created_at, updated_at, last_login_at
                FROM users WHERE id = ?
                """,
                (user_id,),
            )
            target_row = await cur_t.fetchone()
            await cur_t.close()
            if target_row is None:
                raise UserNotFoundError(f"User '{user_id}' not found")
            target = self._row_to_user(target_row)

            next_role = role if role is not None else target.role
            next_disabled = disabled if disabled is not None else target.disabled
            was_active_admin = target.role == UserRole.ADMIN and not target.disabled
            remains_active_admin = next_role == UserRole.ADMIN and not next_disabled

            if was_active_admin and not remains_active_admin:
                cur_cnt = await conn.execute(
                    "SELECT COUNT(*) FROM users WHERE role = 'admin' AND disabled = 0"
                )
                cnt_row = await cur_cnt.fetchone()
                await cur_cnt.close()
                active_admins = int(cnt_row[0]) if cnt_row is not None else 0
                if active_admins <= 1:
                    raise LastAdminProtectedError(
                        "Cannot disable or demote the last active administrator"
                    )

            bump_version = 1 if (next_disabled or next_role != target.role) else 0
            cur_u = await conn.execute(
                """
                UPDATE users
                SET display_name = COALESCE(?, display_name),
                    role = COALESCE(?, role),
                    disabled = COALESCE(?, disabled),
                    credential_version = credential_version + ?,
                    updated_at = ?
                WHERE id = ?
                RETURNING id, username, display_name, role, disabled,
                          created_at, updated_at, last_login_at
                """,
                (
                    display_name,
                    role.value if role is not None else None,
                    (1 if disabled else 0) if disabled is not None else None,
                    bump_version,
                    ts,
                    user_id,
                ),
            )
            updated_row = await cur_u.fetchone()
            await cur_u.close()
            if next_disabled:
                cur_rev = await conn.execute(
                    """
                    UPDATE user_sessions
                    SET revoked_at = COALESCE(revoked_at, ?)
                    WHERE user_id = ? AND revoked_at IS NULL
                    """,
                    (ts, user_id),
                )
                await cur_rev.close()
            await conn.commit()
            assert updated_row is not None
            return self._row_to_user(updated_row)

    async def change_password_atomic(
        self,
        user_id: str,
        *,
        expected_credential_version: int,
        expected_session_id: str,
        new_password_hash: str,
        new_token_hash: str,
        new_csrf_token: str,
        ip_hint: str | None,
        user_agent: str | None,
        expires_at: int,
    ) -> UserSessionRecord:
        """Atomically verify session + credential_version, update password, revoke old, rotate."""
        ts = now_ms()
        session_id = new_uuid()
        async with self._write_tx() as conn:
            cur_s = await conn.execute(
                """
                SELECT id FROM user_sessions
                WHERE id = ? AND user_id = ? AND revoked_at IS NULL AND expires_at > ?
                """,
                (expected_session_id, user_id, ts),
            )
            s_row = await cur_s.fetchone()
            await cur_s.close()
            if s_row is None:
                raise CredentialStaleError(
                    "Initiating session was revoked or expired during password change"
                )

            cur_u = await conn.execute(
                """
                UPDATE users
                SET password_hash = ?,
                    credential_version = credential_version + 1,
                    updated_at = ?
                WHERE id = ? AND disabled = 0 AND credential_version = ?
                RETURNING id
                """,
                (new_password_hash, ts, user_id, expected_credential_version),
            )
            u_row = await cur_u.fetchone()
            await cur_u.close()
            if u_row is None:
                raise CredentialStaleError(
                    "User credentials or status changed concurrently; retry password change"
                )

            cur_rev = await conn.execute(
                """
                UPDATE user_sessions
                SET revoked_at = COALESCE(revoked_at, ?)
                WHERE user_id = ? AND revoked_at IS NULL
                """,
                (ts, user_id),
            )
            await cur_rev.close()

            cur_ins = await conn.execute(
                """
                INSERT INTO user_sessions (
                    id, user_id, token_hash, csrf_token, ip_hint,
                    user_agent, created_at, expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING id, user_id, csrf_token, ip_hint, user_agent,
                          created_at, expires_at, revoked_at
                """,
                (
                    session_id,
                    user_id,
                    new_token_hash,
                    new_csrf_token,
                    ip_hint,
                    user_agent,
                    ts,
                    expires_at,
                ),
            )
            sess_row = await cur_ins.fetchone()
            await cur_ins.close()
            await conn.commit()
            assert sess_row is not None
            return self._row_to_session(sess_row)

    async def admin_reset_password_atomic(
        self,
        user_id: str,
        *,
        new_password_hash: str,
    ) -> UserRecord:
        """Atomically reset password, bump credential_version, and revoke ALL active sessions."""
        ts = now_ms()
        async with self._write_tx() as conn:
            cur_u = await conn.execute(
                """
                UPDATE users
                SET password_hash = ?,
                    credential_version = credential_version + 1,
                    updated_at = ?
                WHERE id = ?
                RETURNING id, username, display_name, role, disabled,
                          created_at, updated_at, last_login_at
                """,
                (new_password_hash, ts, user_id),
            )
            u_row = await cur_u.fetchone()
            await cur_u.close()
            if u_row is None:
                raise UserNotFoundError(f"User '{user_id}' not found")

            cur_rev = await conn.execute(
                """
                UPDATE user_sessions
                SET revoked_at = COALESCE(revoked_at, ?)
                WHERE user_id = ? AND revoked_at IS NULL
                """,
                (ts, user_id),
            )
            await cur_rev.close()
            await conn.commit()
            return self._row_to_user(u_row)

    async def create_session(
        self,
        *,
        user_id: str,
        token_hash: str,
        csrf_token: str,
        ip_hint: str | None,
        user_agent: str | None,
        expires_at: int,
        mark_last_login: bool = True,
        expected_credential_version: int | None = None,
    ) -> UserSessionRecord:
        ts = now_ms()
        session_id = new_uuid()
        async with self._write_tx() as conn:
            if expected_credential_version is not None:
                cur_chk = await conn.execute(
                    """
                    UPDATE users
                    SET last_login_at = CASE WHEN ? = 1 THEN ? ELSE last_login_at END,
                        updated_at = CASE WHEN ? = 1 THEN ? ELSE updated_at END
                    WHERE id = ? AND disabled = 0 AND credential_version = ?
                    RETURNING id
                    """,
                    (
                        1 if mark_last_login else 0,
                        ts,
                        1 if mark_last_login else 0,
                        ts,
                        user_id,
                        expected_credential_version,
                    ),
                )
                chk_row = await cur_chk.fetchone()
                await cur_chk.close()
                if chk_row is None:
                    raise CredentialStaleError(
                        "User credentials or status changed during login"
                    )
            elif mark_last_login:
                cur_u = await conn.execute(
                    "UPDATE users SET last_login_at = ?, updated_at = ? WHERE id = ?",
                    (ts, ts, user_id),
                )
                await cur_u.close()

            cur = await conn.execute(
                """
                INSERT INTO user_sessions (
                    id, user_id, token_hash, csrf_token, ip_hint,
                    user_agent, created_at, expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING id, user_id, csrf_token, ip_hint, user_agent,
                          created_at, expires_at, revoked_at
                """,
                (
                    session_id,
                    user_id,
                    token_hash,
                    csrf_token,
                    ip_hint,
                    user_agent,
                    ts,
                    expires_at,
                ),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.commit()
            assert row is not None
            return self._row_to_session(row)

    async def find_active_session_by_token_hash(
        self, token_hash: str, *, now_epoch_ms: int | None = None
    ) -> tuple[UserSessionRecord, UserRecord] | None:
        conn = self._require_read_conn()
        ts = now_ms() if now_epoch_ms is None else now_epoch_ms
        cur = await conn.execute(
            """
            SELECT s.id, s.user_id, s.csrf_token, s.ip_hint, s.user_agent,
                   s.created_at, s.expires_at, s.revoked_at,
                   u.id, u.username, u.display_name, u.role, u.disabled,
                   u.created_at, u.updated_at, u.last_login_at
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
              AND s.revoked_at IS NULL
              AND s.expires_at > ?
              AND u.disabled = 0
            """,
            (token_hash, ts),
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return None
        return self._row_to_session(row[:8]), self._row_to_user(row[8:])

    async def find_active_session_by_id(
        self, session_id: str, *, now_epoch_ms: int | None = None
    ) -> tuple[UserSessionRecord, UserRecord] | None:
        conn = self._require_read_conn()
        ts = now_ms() if now_epoch_ms is None else now_epoch_ms
        cur = await conn.execute(
            """
            SELECT s.id, s.user_id, s.csrf_token, s.ip_hint, s.user_agent,
                   s.created_at, s.expires_at, s.revoked_at,
                   u.id, u.username, u.display_name, u.role, u.disabled,
                   u.created_at, u.updated_at, u.last_login_at
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.id = ?
              AND s.revoked_at IS NULL
              AND s.expires_at > ?
              AND u.disabled = 0
            """,
            (session_id, ts),
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return None
        return self._row_to_session(row[:8]), self._row_to_user(row[8:])

    async def revoke_session(self, session_id: str) -> bool:
        ts = now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE user_sessions
                SET revoked_at = COALESCE(revoked_at, ?)
                WHERE id = ? AND revoked_at IS NULL
                RETURNING id
                """,
                (ts, session_id),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.commit()
            return row is not None

    async def revoke_all_user_sessions(self, user_id: str) -> int:
        ts = now_ms()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                UPDATE user_sessions
                SET revoked_at = COALESCE(revoked_at, ?)
                WHERE user_id = ? AND revoked_at IS NULL
                """,
                (ts, user_id),
            )
            count = max(0, cur.rowcount)
            await cur.close()
            cur_u = await conn.execute(
                """
                UPDATE users
                SET credential_version = credential_version + 1, updated_at = ?
                WHERE id = ?
                """,
                (ts, user_id),
            )
            await cur_u.close()
            await conn.commit()
            return count

    async def consume_altcha_challenge(
        self, challenge_hash: str, expires_at_unix: int
    ) -> bool:
        """Atomically record a verified ALTCHA challenge; returns False if already replayed."""
        async with self._write_tx() as conn:
            cur = await conn.execute(
                """
                INSERT INTO auth_used_challenges (challenge_hash, expires_at)
                VALUES (?, ?)
                ON CONFLICT(challenge_hash) DO NOTHING
                RETURNING challenge_hash
                """,
                (challenge_hash, expires_at_unix),
            )
            row = await cur.fetchone()
            await cur.close()
            await conn.commit()
            return row is not None

    async def record_login_attempts(
        self, bucket_keys: list[str], *, attempted_at_unix: int
    ) -> None:
        if not bucket_keys:
            return
        async with self._write_tx() as conn:
            for key in bucket_keys:
                cur = await conn.execute(
                    """
                    INSERT INTO auth_login_attempts (bucket_key, attempted_at)
                    VALUES (?, ?)
                    """,
                    (key, attempted_at_unix),
                )
                await cur.close()
            await conn.commit()

    async def count_recent_login_attempts(
        self, bucket_keys: list[str], *, since_unix: int
    ) -> dict[str, int]:
        conn = self._require_read_conn()
        counts: dict[str, int] = {}
        for key in bucket_keys:
            cur = await conn.execute(
                """
                SELECT COUNT(*) FROM auth_login_attempts
                WHERE bucket_key = ? AND attempted_at >= ?
                """,
                (key, since_unix),
            )
            row = await cur.fetchone()
            await cur.close()
            counts[key] = int(row[0]) if row is not None else 0
        return counts

    async def clear_login_attempts(self, bucket_keys: list[str]) -> None:
        if not bucket_keys:
            return
        async with self._write_tx() as conn:
            for key in bucket_keys:
                cur = await conn.execute(
                    "DELETE FROM auth_login_attempts WHERE bucket_key = ?",
                    (key,),
                )
                await cur.close()
            await conn.commit()

    async def prune_auth_tables(
        self,
        *,
        now_unix: int | None = None,
        now_epoch_ms: int | None = None,
        attempt_window_seconds: int = 900,
    ) -> dict[str, int]:
        """Prune expired replay markers (+60s safety buffer), old attempts, and stale sessions."""
        now_s = int(time.time()) if now_unix is None else now_unix
        now_m = now_ms() if now_epoch_ms is None else now_epoch_ms
        # Strict safety margin (P2-2): never prune any challenge that a verifier could still accept
        challenge_cutoff = now_s - 60
        attempt_cutoff = now_s - attempt_window_seconds - 60
        session_cutoff = now_m - 7 * 86_400 * 1000
        async with self._write_tx() as conn:
            c1 = await conn.execute(
                "DELETE FROM auth_used_challenges WHERE expires_at < ?",
                (challenge_cutoff,),
            )
            deleted_challenges = max(0, c1.rowcount)
            await c1.close()

            c2 = await conn.execute(
                "DELETE FROM auth_login_attempts WHERE attempted_at < ?",
                (attempt_cutoff,),
            )
            deleted_attempts = max(0, c2.rowcount)
            await c2.close()

            c3 = await conn.execute(
                """
                DELETE FROM user_sessions
                WHERE (revoked_at IS NOT NULL AND revoked_at < ?)
                   OR expires_at < ?
                """,
                (session_cutoff, session_cutoff),
            )
            deleted_sessions = max(0, c3.rowcount)
            await c3.close()

            await conn.commit()
        return {
            "challenges": deleted_challenges,
            "attempts": deleted_attempts,
            "sessions": deleted_sessions,
        }

    @staticmethod
    def _row_to_runtime(row: Any) -> RuntimeRecord:
        return RuntimeRecord(
            id=str(row[0]),
            account_id=str(row[1]),
            job_id=str(row[2]) if row[2] is not None else None,
            attempt_token=str(row[3]),
            provider_runtime_id=str(row[4]) if row[4] is not None else None,
            lease_epoch=int(row[5]),
            accelerator=str(row[6]),
            state=RuntimeState(str(row[7])),
            provider_mode=str(row[11]) if len(row) > 11 and row[11] is not None else "live",
            created_at=int(row[8]),
            last_seen_at=int(row[9]),
            stopped_at=int(row[10]) if row[10] is not None else None,
        )

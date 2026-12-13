"""Domain models, status enums, and API schemas for Colab.casa."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class JobStatus(StrEnum):
    QUEUED = "queued"
    PROVISIONING = "provisioning"
    UPLOADING = "uploading"
    RUNNING = "running"
    DOWNLOADING = "downloading"
    STOPPING = "stopping"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCEL_REQUESTED = "cancel_requested"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"
    UNKNOWN = "unknown"


TERMINAL_JOB_STATUSES: frozenset[str] = frozenset(
    {
        JobStatus.SUCCEEDED,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
        JobStatus.INTERRUPTED,
        JobStatus.UNKNOWN,
    }
)


class CleanupState(StrEnum):
    NONE = "none"
    ACTIVE = "active"
    CLEANUP_PENDING = "cleanup_pending"
    RELEASED = "released"
    CLEANUP_UNKNOWN = "cleanup_unknown"


class RuntimeState(StrEnum):
    CREATING = "creating"
    ACTIVE = "active"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ORPHAN = "orphan"
    UNKNOWN = "unknown"


class AccountStatus(StrEnum):
    ACTIVE = "active"
    FROZEN = "frozen"
    AUTH_EXPIRED = "auth_expired"
    DISABLED = "disabled"


class AccountRecord(BaseModel):
    id: str
    provider: str
    label: str
    email: str | None = None
    status: AccountStatus = AccountStatus.ACTIVE
    cu_balance: float | None = None
    max_monthly_cu: float | None = None
    created_at: int


class JobRecord(BaseModel):
    id: str
    account_id: str
    idempotency_key: str
    payload_hash: str
    template_name: str | None = None
    payload: dict[str, Any]
    status: JobStatus
    runtime_id: str | None = None
    runtime_cleanup_state: CleanupState
    attempt: int
    max_attempts: int
    lease_owner: str | None = None
    lease_epoch: int
    lease_expires_at: int | None = None
    timeout_seconds: int
    max_cu_budget: float
    estimated_cu: float
    error_code: str | None = None
    error_message: str | None = None
    created_at: int
    updated_at: int
    started_at: int | None = None
    finished_at: int | None = None


class RuntimeRecord(BaseModel):
    id: str
    account_id: str
    job_id: str | None = None
    attempt_token: str
    provider_runtime_id: str | None = None
    lease_epoch: int
    accelerator: str
    state: RuntimeState
    created_at: int
    last_seen_at: int
    stopped_at: int | None = None


class UsageSnapshot(BaseModel):
    id: int | None = None
    account_id: str
    cu_balance: float
    usage_rate_per_hr: float
    active_assignments: int
    sampled_at: int


class ApiKeyRecord(BaseModel):
    id: str
    name: str
    key_prefix: str
    scopes: list[str]
    revoked_at: int | None = None
    created_at: int


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    retryable: bool = False


class CreateAccountRequest(BaseModel):
    id: str = Field(min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    provider: Literal["colab", "mock", "ssh", "runpod"] = "colab"
    label: str = Field(min_length=1, max_length=128)
    max_monthly_cu: float | None = Field(default=None, gt=0)
    credentials: dict[str, Any] | None = Field(default=None)


_ACCELERATOR_PATTERN = r"^(CPU|T4|L4|G4|A40|L40S|A100|H100|H200|V5E1|V6E1|RTX3090|RTX4090|MPS)$"


class SubmitJobRequest(BaseModel):
    account_id: str = Field(min_length=2, max_length=64)
    idempotency_key: str = Field(min_length=1, max_length=128)
    accelerator: str = Field(default="CPU", pattern=_ACCELERATOR_PATTERN)
    script_content: str = Field(min_length=1, max_length=262_144)
    template_name: str | None = None
    env_vars: dict[str, str] = Field(default_factory=dict)
    timeout_seconds: int = Field(default=300, ge=10, le=7200)
    max_cu_budget: float = Field(default=2.0, gt=0, le=500.0)

    @field_validator("env_vars")
    @classmethod
    def _validate_env_vars(cls, v: dict[str, str]) -> dict[str, str]:
        if len(v) > 32:
            raise ValueError("env_vars cannot exceed 32 entries")
        for k, val in v.items():
            if not k or len(k) > 64 or "=" in k or "\n" in k or "\x00" in k:
                raise ValueError(f"Invalid env_var key: {k!r}")
            if len(val) > 1024 or "\x00" in val:
                raise ValueError(f"Invalid env_var value length for key {k!r}")
        return v


VALID_API_SCOPES: frozenset[str] = frozenset(
    {
        "admin",
        "jobs:read",
        "jobs:write",
        "endpoints:invoke",
        "endpoints:manage",
        "webhooks:manage",
    }
)


class CreateApiKeyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    scopes: list[str] = Field(default_factory=lambda: ["jobs:read", "endpoints:invoke"])

    @field_validator("scopes")
    @classmethod
    def _validate_scopes(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("scopes cannot be empty")
        invalid = [s for s in v if s not in VALID_API_SCOPES]
        if invalid:
            raise ValueError(f"Unsupported scopes: {invalid}")
        return list(dict.fromkeys(v))


class CreateApiKeyResponse(BaseModel):
    api_key: ApiKeyRecord
    plaintext_key: str


class TemplateInfo(BaseModel):
    name: str
    version: str
    description: str
    recommended_accelerators: list[str]
    default_timeout_seconds: int
    max_timeout_seconds: int
    estimated_cu_per_hour: dict[str, float]
    parameters_schema: dict[str, Any]
    expected_inputs: list[dict[str, str]] = Field(default_factory=list)
    expected_outputs: list[dict[str, str]] = Field(default_factory=list)
    content_sha256: str


class ArtifactRecord(BaseModel):
    id: str
    job_id: str
    direction: Literal["input", "output"]
    filename: str
    rel_path: str
    size_bytes: int
    sha256: str
    created_at: int
    expires_at: int | None = None


class CheckpointRecord(BaseModel):
    id: str
    job_id: str
    step: int
    rel_path: str
    sha256: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: int


class RunTemplateRequest(BaseModel):
    account_id: str = Field(min_length=2, max_length=64)
    idempotency_key: str = Field(min_length=1, max_length=128)
    accelerator: str = Field(default="T4", pattern=_ACCELERATOR_PATTERN)
    params: dict[str, Any] = Field(default_factory=dict)
    timeout_seconds: int | None = Field(default=None, ge=10, le=7200)
    max_cu_budget: float = Field(default=2.0, gt=0, le=500.0)
    input_artifact_ids: list[str] = Field(default_factory=list, max_length=16)


class ModelPresetInfo(BaseModel):
    id: str
    display_name: str
    category: Literal["rag", "llm", "audio", "document", "benchmark"]
    params_b: float
    default_quant: Literal["fp32", "fp16", "bf16", "fp8", "awq-4bit", "q4"]
    recommended_template: str
    notes: str


class EstimateFitRequest(BaseModel):
    model_id: str | None = Field(default=None, max_length=256)
    params_b: float | None = Field(default=None, gt=0.01, le=2000.0)
    quantization: Literal["fp32", "fp16", "bf16", "fp8", "awq-4bit", "q4"] = "awq-4bit"
    task_type: Literal["llm", "embedding", "rerank", "audio", "ocr"] = "llm"
    context_length: int = Field(default=4096, ge=128, le=131_072)
    batch_size: int = Field(default=1, ge=1, le=256)
    estimated_minutes: int = Field(default=30, ge=1, le=1440)
    fetch_hf: bool = True


class AcceleratorFit(BaseModel):
    accelerator: str
    vram_gb: float
    status: Literal["recommended", "fits", "incompatible_arch", "oom"]
    estimated_cu_per_hour: float
    estimated_job_cu: float
    runs_per_100_cu: int
    reason: str


class EstimateFitResponse(BaseModel):
    model_id: str | None = None
    source: Literal["preset", "hf_hub", "manual", "name_heuristic"]
    params_b: float
    quantization: Literal["fp32", "fp16", "bf16", "fp8", "awq-4bit", "q4"]
    weights_gb: float
    kv_cache_gb: float
    overhead_gb: float
    total_vram_gb: float
    recommended_accelerator: str | None = None
    detected_revision: str | None = None
    accelerators: list[AcceleratorFit]
    suggestion: str | None = None
    notes: list[str] = Field(default_factory=list)


WebhookEventType = Literal[
    "job.succeeded",
    "job.failed",
    "job.cancelled",
    "endpoint.state_changed",
    "webhook.test",
]

VALID_WEBHOOK_EVENTS: frozenset[str] = frozenset(
    {
        "job.succeeded",
        "job.failed",
        "job.cancelled",
        "endpoint.state_changed",
    }
)


class WebhookRecord(BaseModel):
    id: str
    name: str
    url: str
    events: list[str]
    enabled: bool = True
    created_at: int


class CreateWebhookRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    url: str = Field(min_length=8, max_length=512)
    events: list[str] = Field(
        default_factory=lambda: ["job.succeeded", "job.failed", "job.cancelled"]
    )

    @field_validator("events")
    @classmethod
    def _validate_events(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("events cannot be empty")
        invalid = [e for e in v if e not in VALID_WEBHOOK_EVENTS]
        if invalid:
            raise ValueError(f"Unsupported webhook events: {invalid}")
        return list(dict.fromkeys(v))


class CreateWebhookResponse(BaseModel):
    webhook: WebhookRecord
    signing_secret: str


class WebhookDeliveryRecord(BaseModel):
    id: str
    webhook_id: str
    event_type: str
    status: Literal["pending", "delivered", "failed"]
    attempts: int
    http_status: int | None = None
    error_message: str | None = None
    created_at: int
    delivered_at: int | None = None


class WebhookTestResponse(BaseModel):
    status: Literal["delivered", "failed"]
    http_status: int | None = None
    error_class: str | None = None

"""Domain models, status enums, and API schemas for GPU.Boats."""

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
    frozen_provider_mode: str | None = None
    freeze_epoch: int = 0
    cu_balance: float | None = None
    billing_unit: str | None = None
    voucher_balance: float | None = None
    max_monthly_cu: float | None = None
    created_at: int


class JobRecord(BaseModel):
    id: str
    account_id: str
    owner_user_id: str | None = None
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
    actual_cu: float | None = None
    provider_mode: str = "live"
    error_code: str | None = None
    error_message: str | None = None
    created_at: int
    updated_at: int
    started_at: int | None = None
    finished_at: int | None = None


class JobCancelResponse(BaseModel):
    """Minimal cancel response for jobs:write-only callers lacking jobs:read (P1-02)."""

    id: str
    status: JobStatus
    runtime_cleanup_state: CleanupState


class RuntimeRecord(BaseModel):
    id: str
    account_id: str
    job_id: str | None = None
    attempt_token: str
    provider_runtime_id: str | None = None
    lease_epoch: int
    accelerator: str
    state: RuntimeState
    provider_mode: str = "live"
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
    billing_unit: str = "CU"
    voucher_balance: float | None = None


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
    provider: Literal[
        "colab",
        "mock",
        "ssh",
        "runpod",
        "autodl",
        "compshare",
        "kaggle",
        "modal",
    ] = "colab"
    label: str = Field(min_length=1, max_length=128)
    max_monthly_cu: float | None = Field(default=None, gt=0)
    credentials: dict[str, Any] | None = Field(default=None)


_ACCELERATOR_PATTERN = (
    r"^(CPU|T4|L4|G4|A10G|A40|L40S|A100|H100|H200|V5E1|V6E1|"
    r"TPU_V5E8|TPU_V6E8|RTX3090|RTX4090|PRO6000|RTXPRO6000|MPS)$"
)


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
        "templates:run",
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
            raise ValueError("One or more requested scopes are not supported")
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
    owner_user_id: str | None = None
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
    category: Literal["rag", "llm", "audio", "document", "benchmark", "realtime_omni"]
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


# --- On-Demand & Always-On Model Endpoints ---

EndpointCapability = Literal["embedding", "rerank", "llm"]
EndpointEngine = Literal["auto", "vllm", "strata", "magnitude"]
EndpointState = Literal["sleeping", "warming", "warm", "draining", "stopping", "error"]
EndpointLifecycleMode = Literal["scale_to_zero", "always_on"]
EndpointQuantization = Literal["auto", "fp16", "bf16", "awq", "gptq", "fp8"]
EndpointPauseReason = Literal[
    "manual",
    "daily_budget",
    "monthly_budget",
    "kill_switch",
    "self_heal_exhausted",
    "account_inactive",
]

_HF_MODEL_NAME_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}/[a-zA-Z0-9._-]{1,128}$"


def _validate_hf_model_name(value: str) -> str:
    cleaned = value.strip()
    if ".." in cleaned or not cleaned:
        raise ValueError("model_name must be a valid Hugging Face 'org/model' repository ID")
    import re

    if not re.match(_HF_MODEL_NAME_PATTERN, cleaned):
        raise ValueError(
            "model_name must be a valid Hugging Face 'org/model' repository ID "
            "(e.g. 'Qwen/Qwen2.5-7B-Instruct-AWQ')"
        )
    return cleaned


class ModelEndpointRecord(BaseModel):
    id: str
    name: str
    capability: EndpointCapability
    engine: EndpointEngine = "auto"
    account_id: str
    model_name: str
    model_revision: str | None = None
    quantization: str = "auto"
    accelerator: str = "T4"
    lifecycle_mode: EndpointLifecycleMode = "scale_to_zero"
    keep_warm_active: bool = False
    pause_reason: EndpointPauseReason | None = None
    idle_ttl_seconds: int = 300
    max_session_seconds: int = 3600
    max_daily_cu: float = 5.0
    max_model_len: int | None = None
    daily_estimated_cu: float = 0.0
    daily_cu_date: str = ""
    state: EndpointState = "sleeping"
    lease_epoch: int = 0
    provider_runtime_id: str | None = None
    session_name: str | None = None
    provider_mode: str = "live"
    worker_port: int = 18491
    warmed_at: int | None = None
    last_invoked_at: int | None = None
    last_health_at: int | None = None
    last_keepalive_at: int | None = None
    health_failures: int = 0
    rewake_attempts: int = 0
    next_rewake_at: int | None = None
    last_error: str | None = None
    created_at: int
    updated_at: int


class CreateEndpointRequest(BaseModel):
    id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    name: str = Field(min_length=1, max_length=80)
    capability: EndpointCapability
    engine: EndpointEngine = "auto"
    account_id: str = Field(min_length=2, max_length=64)
    model_name: str = Field(min_length=3, max_length=256)
    model_revision: str | None = Field(default=None, max_length=128)
    quantization: EndpointQuantization = "auto"
    accelerator: str = Field(default="T4", pattern=_ACCELERATOR_PATTERN)
    lifecycle_mode: EndpointLifecycleMode = "scale_to_zero"
    idle_ttl_seconds: int = Field(default=300, ge=60, le=7200)
    max_session_seconds: int = Field(default=3600, ge=300, le=7200)
    max_daily_cu: float = Field(default=5.0, gt=0, le=500.0)
    max_model_len: int | None = Field(default=None, ge=512, le=131_072)

    @field_validator("model_name")
    @classmethod
    def _validate_model_name(cls, v: str) -> str:
        return _validate_hf_model_name(v)


class UpdateEndpointRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    lifecycle_mode: EndpointLifecycleMode | None = None
    keep_warm_active: bool | None = None
    idle_ttl_seconds: int | None = Field(default=None, ge=60, le=7200)
    max_session_seconds: int | None = Field(default=None, ge=300, le=7200)
    max_daily_cu: float | None = Field(default=None, gt=0, le=500.0)
    model_name: str | None = Field(default=None, min_length=3, max_length=256)
    model_revision: str | None = Field(default=None, max_length=128)
    quantization: EndpointQuantization | None = None
    accelerator: str | None = Field(default=None, pattern=_ACCELERATOR_PATTERN)
    engine: EndpointEngine | None = None
    max_model_len: int | None = Field(default=None, ge=512, le=131_072)

    @field_validator("model_name")
    @classmethod
    def _validate_optional_model_name(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return _validate_hf_model_name(v)


class EndpointPreflightRequest(BaseModel):
    model_name: str = Field(min_length=3, max_length=256)
    model_revision: str | None = Field(default=None, max_length=128)
    capability: EndpointCapability = "llm"
    accelerator: str = Field(default="T4", pattern=_ACCELERATOR_PATTERN)
    quantization: EndpointQuantization = "auto"
    engine: EndpointEngine = "auto"
    max_model_len: int | None = Field(default=None, ge=512, le=131_072)
    fetch_hf: bool = True

    @field_validator("model_name")
    @classmethod
    def _validate_preflight_model_name(cls, v: str) -> str:
        return _validate_hf_model_name(v)

    @field_validator("model_revision")
    @classmethod
    def _validate_preflight_revision(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            return None
        import re

        if ".." in cleaned or not re.match(r"^[a-zA-Z0-9._-]{1,128}$", cleaned):
            raise ValueError("model_revision must be a safe branch/tag/commit ref")
        return cleaned


class EndpointPreflightFinding(BaseModel):
    code: str
    message: str
    suggestion: str | None = None


class EndpointPreflightResponse(BaseModel):
    status: Literal["compatible", "warning", "incompatible"]
    model_name: str
    canonical_model_name: str | None = None
    capability: EndpointCapability
    accelerator: str
    requested_quantization: EndpointQuantization
    detected_quantization: str | None = None
    recommended_quantization: EndpointQuantization
    params_b: float | None = None
    estimated_weights_gb: float | None = None
    estimated_total_vram_gb: float | None = None
    usable_vram_gb: float
    native_max_position_embeddings: int | None = None
    recommended_max_model_len: int | None = None
    gated: bool = False
    requires_trust_remote_code: bool = False
    detected_revision: str | None = None
    hf_reachable: bool = True
    blockers: list[EndpointPreflightFinding] = Field(default_factory=list)
    warnings: list[EndpointPreflightFinding] = Field(default_factory=list)


class EndpointModelItem(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "gpu-boats"


class EndpointModelsResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[EndpointModelItem]


class EndpointEmbeddingsRequest(BaseModel):
    input: str | list[str]
    model: str | None = Field(default=None, max_length=200)
    normalize: bool = True
    wait: bool = True

    @field_validator("input")
    @classmethod
    def _validate_input_bounds(cls, v: str | list[str]) -> str | list[str]:
        if isinstance(v, str):
            if not v or len(v) > 32_768:
                raise ValueError("input string length must be between 1 and 32768 characters")
            return v
        if not (1 <= len(v) <= 256):
            raise ValueError("input list must contain between 1 and 256 texts")
        total = 0
        for item in v:
            if len(item) > 16_384:
                raise ValueError("each embedding input text must be at most 16384 characters")
            total += len(item)
            if total > 524_288:
                raise ValueError("total embedding input characters must not exceed 524288")
        return v


class EndpointEmbeddingItem(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: list[float]


class EndpointEmbeddingsResponse(BaseModel):
    object: Literal["list"] = "list"
    model: str
    data: list[EndpointEmbeddingItem]
    usage: dict[str, Any] = Field(default_factory=dict)


class EndpointRerankRequest(BaseModel):
    query: str = Field(min_length=1, max_length=8192)
    documents: list[str] = Field(min_length=1, max_length=256)
    top_n: int | None = Field(default=None, ge=1, le=256)
    return_documents: bool = False
    wait: bool = True

    @field_validator("documents")
    @classmethod
    def _validate_documents_bounds(cls, v: list[str]) -> list[str]:
        total = 0
        for doc in v:
            if len(doc) > 32_768:
                raise ValueError("each rerank document must be at most 32768 characters")
            total += len(doc)
            if total > 1_048_576:
                raise ValueError("total rerank document characters must not exceed 1048576")
        return v


class EndpointRerankResult(BaseModel):
    index: int
    relevance_score: float
    document: dict[str, str] | None = None


class EndpointRerankResponse(BaseModel):
    model: str
    results: list[EndpointRerankResult]


class ChatMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str = Field(default="", max_length=32_768)

    @field_validator("content", mode="before")
    @classmethod
    def _normalize_content(cls, v: Any) -> str:
        if v is None:
            return ""
        if isinstance(v, str):
            return v
        if isinstance(v, list):
            parts: list[str] = []
            for item in v:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    text_val = item.get("text")
                    if not isinstance(text_val, str):
                        raise ValueError("text content part must include string 'text'")
                    parts.append(text_val)
                else:
                    raise ValueError(
                        "Only text content parts ({'type': 'text', 'text': '...'}) are supported"
                    )
            return "\n".join(parts)
        raise ValueError("message content must be a string or list of text content parts")


class EndpointChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=64)
    model: str | None = None
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=8192)
    temperature: float | None = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    stop: str | list[str] | None = None
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    stream: bool = False
    enable_thinking: bool | None = None
    wait: bool = True

    @field_validator("stop")
    @classmethod
    def _validate_stop(cls, v: str | list[str] | None) -> str | list[str] | None:
        if v is None:
            return None
        if isinstance(v, str):
            if len(v) > 256:
                raise ValueError("stop sequence cannot exceed 256 characters")
            return v
        if len(v) > 16:
            raise ValueError("stop list cannot exceed 16 sequences")
        for seq in v:
            if len(seq) > 256:
                raise ValueError("each stop sequence cannot exceed 256 characters")
        return v

    def resolved_max_tokens(self) -> int:
        if self.max_completion_tokens is not None:
            return self.max_completion_tokens
        if self.max_tokens is not None:
            return self.max_tokens
        return 512

    def resolved_temperature(self) -> float:
        return 0.7 if self.temperature is None else self.temperature


class EndpointChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str | None = "stop"


class EndpointChatResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[EndpointChatChoice]
    usage: dict[str, Any] = Field(default_factory=dict)


# --- Web Authentication, Team Users & Self-Hosted ALTCHA ---


class UserRole(StrEnum):
    ADMIN = "admin"
    MEMBER = "member"


ROLE_SCOPES: dict[UserRole, list[str]] = {
    UserRole.ADMIN: [
        "admin",
        "jobs:read",
        "jobs:write",
        "templates:run",
        "endpoints:invoke",
        "endpoints:manage",
        "webhooks:manage",
    ],
    UserRole.MEMBER: [
        "jobs:read",
        "templates:run",
        "endpoints:invoke",
    ],
}


class UserRecord(BaseModel):
    id: str
    username: str
    display_name: str
    role: UserRole
    disabled: bool = False
    created_at: int
    updated_at: int
    last_login_at: int | None = None


class UserSessionRecord(BaseModel):
    id: str
    user_id: str
    csrf_token: str
    ip_hint: str | None = None
    user_agent: str | None = None
    created_at: int
    expires_at: int
    revoked_at: int | None = None


class AuthPrincipal(BaseModel):
    kind: Literal["api_key", "session"]
    scopes: list[str]
    api_key_id: str | None = None
    session_id: str | None = None
    user: UserRecord | None = None
    csrf_token: str | None = None

    def has_scope(self, scope: str | None) -> bool:
        if scope is None:
            return True
        if "admin" in self.scopes or scope in self.scopes:
            return True
        return scope == "templates:run" and "jobs:write" in self.scopes

    @property
    def is_admin(self) -> bool:
        return "admin" in self.scopes

    @property
    def is_owner_restricted(self) -> bool:
        return (
            self.kind == "session"
            and self.user is not None
            and not self.is_admin
            and "jobs:write" not in self.scopes
        )

    @property
    def user_id(self) -> str | None:
        return self.user.id if self.user is not None else None


class AltchaChallengeResponse(BaseModel):
    algorithm: Literal["SHA-256"] = "SHA-256"
    challenge: str
    maxnumber: int
    salt: str
    signature: str


class AuthStatusResponse(BaseModel):
    needs_setup: bool
    authenticated: bool = False
    altcha_enabled: bool
    transport_secure: bool
    setup_requires_token: bool
    has_existing_api_keys: bool
    allow_insecure_http_auth: bool


class AuthMeResponse(BaseModel):
    user: UserRecord
    csrf_token: str
    scopes: list[str]


class AuthSetupRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    display_name: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=10, max_length=128)
    setup_token: str | None = Field(default=None, max_length=256)
    altcha_payload: str | None = Field(default=None, max_length=4096)


class AuthLoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)
    remember_me: bool = True
    altcha_payload: str | None = Field(default=None, max_length=4096)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=10, max_length=128)


class CreateUserRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    display_name: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=10, max_length=128)
    role: UserRole = UserRole.MEMBER


class UpdateUserRequest(BaseModel):
    display_name: str | None = Field(default=None, min_length=1, max_length=64)
    role: UserRole | None = None
    disabled: bool | None = None


class AdminResetPasswordRequest(BaseModel):
    new_password: str = Field(min_length=10, max_length=128)

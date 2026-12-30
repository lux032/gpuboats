"""Domain models, status enums, and API schemas for GPU.Boats."""

from __future__ import annotations

import ipaddress
import json
import re
import struct
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qsl, urlsplit

from pydantic import BaseModel, Field, field_validator, model_validator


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
    assign_proxy_configured: bool = False
    assign_proxy_hint: str | None = None
    assign_attempts_1h: int = 0
    assign_limit_1h: int | None = None
    assign_attempts_24h: int = 0
    assign_limit_24h: int | None = None
    assign_next_available_at: int | None = None
    created_at: int


_ALLOWED_PROXY_SCHEMES: frozenset[str] = frozenset({"http", "https", "socks5", "socks5h"})


def validate_proxy_url(raw: str) -> str:
    """Validate an outbound HTTP/HTTPS/SOCKS5 proxy URL and reject unsafe syntax."""
    if not raw:
        raise ValueError("Proxy URL must not be empty")
    if len(raw) > 512:
        raise ValueError("Proxy URL exceeds maximum length (512)")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError("Proxy URL must not contain whitespace or control characters")
    parsed = urlsplit(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in _ALLOWED_PROXY_SCHEMES:
        raise ValueError(
            f"Unsupported proxy scheme {parsed.scheme!r}; allowed: http, https, socks5, socks5h"
        )
    if not parsed.hostname:
        raise ValueError("Proxy URL must include a valid hostname")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Proxy URL contains an invalid port") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("Proxy URL port must be between 1 and 65535")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("Proxy URL must not contain a path, query, or fragment")
    return raw


def mask_proxy_url(raw: str | None) -> str | None:
    """Return a credential-free scheme://host[:port] hint for UI/API display."""
    if not raw or not raw.strip():
        return None
    try:
        parsed = urlsplit(raw.strip())
        scheme = (parsed.scheme or "").lower()
        host = parsed.hostname
        if not scheme or not host:
            return None
        port = parsed.port
    except ValueError:
        return None
    host_fmt = f"[{host}]" if ":" in host else host
    return f"{scheme}://{host_fmt}:{port}" if port is not None else f"{scheme}://{host_fmt}"


class UpdateAccountProxyRequest(BaseModel):
    assign_proxy_url: str | None = Field(..., max_length=512)

    @field_validator("assign_proxy_url")
    @classmethod
    def _validate_proxy(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in v):
            raise ValueError("Proxy URL must not contain whitespace or control characters")
        return validate_proxy_url(v)


class RemoteSessionInfo(BaseModel):
    """Read-only summary of a live remote Colab runtime session for browser adoption."""

    endpoint_id: str
    local_name: str | None = None
    hardware: str
    accelerator: str
    shape: str
    high_mem: bool = False
    external: bool = True
    bound_endpoint_id: str | None = None
    bound_endpoint_name: str | None = None
    bound_job_id: str | None = None
    adoptable: bool = True
    compatible: bool | None = None
    recommended_max_model_len: int | None = None
    incompatibility_reason: str | None = None
    estimated_vram_gb: float | None = None
    usable_vram_gb: float | None = None
    estimated_cu_per_hour: float | None = None
    live_gpu_name: str | None = None
    live_vram_total_mb: int | None = None
    live_vram_used_mb: int | None = None
    live_vram_free_mb: int | None = None
    live_system_ram_total_mb: int | None = None
    live_system_ram_available_mb: int | None = None
    live_free_disk_gb: float | None = None


class RemoteSessionHardwareProbeResponse(BaseModel):
    """Measured (or fallback estimated) hardware inventory for a live remote runtime."""

    account_id: str
    remote_endpoint_id: str
    hardware: str
    accelerator: str
    shape: str
    high_mem: bool = False
    gpu_name: str | None = None
    gpu_count: int = 1
    vram_total_mb: int | None = None
    vram_used_mb: int | None = None
    vram_free_mb: int | None = None
    usable_vram_gb: float
    system_ram_total_mb: int | None = None
    system_ram_available_mb: int | None = None
    host_ram_gb: float | None = None
    free_disk_gb: float | None = None
    compute_capability: str | None = None
    supports_bf16: bool = True
    supports_fp8: bool = False
    estimated_cu_per_hour: float | None = None
    probed_live: bool = False
    bound_endpoint_id: str | None = None
    adoptable: bool = True
    probed_at: int
    notes: list[str] = Field(default_factory=list)


class AdoptEndpointRequest(BaseModel):
    remote_endpoint_id: str = Field(
        min_length=3,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*-[a-zA-Z0-9-]+$",
    )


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

EndpointCapability = Literal["embedding", "rerank", "llm", "image", "audio"]
EndpointEngine = Literal["auto", "vllm", "llamacpp", "strata", "magnitude", "comfyui"]
EndpointState = Literal[
    "sleeping", "hunting", "warming", "warm", "draining", "stopping", "error"
]
EndpointLifecycleMode = Literal["scale_to_zero", "always_on"]
EndpointQuantization = Literal["auto", "fp16", "bf16", "awq", "gptq", "fp8"]
KvCacheType = Literal["f16", "q8_0", "q4_0"]
VerificationStatus = Literal["verified", "theoretical", "risky", "incompatible"]
T4StrategyTier = Literal["speed", "balanced", "quality", "extreme"]
ImageGenMode = Literal["txt2img", "img2img", "edit"]
EndpointPauseReason = Literal[
    "manual",
    "daily_budget",
    "monthly_budget",
    "kill_switch",
    "self_heal_exhausted",
    "account_inactive",
    "hunt_timeout",
    "anti_abuse_guard",
    "hunt_rate_limited",
]

_HF_MODEL_NAME_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}/[a-zA-Z0-9._-]{1,128}$"
_CURATED_IMAGE_PRESET_IDS: frozenset[str] = frozenset(
    {"wai-anima", "anima-turbo", "wai-illustrious", "qwen-image-2.1", "minimax-h3-image"}
)
_SAFE_MODEL_FILE_SEG_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9._@+-]{0,200}$"


def _validate_hf_model_name(value: str) -> str:
    cleaned = value.strip()
    if ".." in cleaned or not cleaned:
        raise ValueError("model_name must be a valid Hugging Face 'org/model' repository ID")
    if cleaned.lower() in _CURATED_IMAGE_PRESET_IDS:
        return cleaned.lower()
    import re

    if not re.match(_HF_MODEL_NAME_PATTERN, cleaned):
        raise ValueError(
            "model_name must be a valid Hugging Face 'org/model' repository ID "
            "(e.g. 'Qwen/Qwen2.5-7B-Instruct-AWQ')"
        )
    return cleaned


class AcceleratorTierSpec(BaseModel):
    """Single accelerator candidate inside an endpoint fallback ladder."""

    accelerator: str = Field(pattern=_ACCELERATOR_PATTERN)
    high_mem: bool = False

    @field_validator("accelerator", mode="before")
    @classmethod
    def _normalize_accelerator(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().upper()
        return v

    @field_validator("high_mem")
    @classmethod
    def _validate_high_mem(cls, v: bool, info: Any) -> bool:
        acc = str(info.data.get("accelerator") or "").upper()
        if v and acc in {"CPU", "V5E1", "V6E1"}:
            raise ValueError(f"high_mem is only supported for GPU accelerators, not {acc}")
        return v


class HuntingConfig(BaseModel):
    """Anti-abuse bounded background GPU hunting policy."""

    enabled: bool = False
    inter_tier_cooldown_seconds: int = Field(default=15, ge=10, le=120)
    round_backoff_seconds: list[int] = Field(default_factory=lambda: [90, 180, 300, 600])
    max_duration_seconds: int = Field(default=1800, ge=60, le=14400)

    @field_validator("round_backoff_seconds")
    @classmethod
    def _validate_round_backoff(cls, v: list[int]) -> list[int]:
        if not (1 <= len(v) <= 8):
            raise ValueError("round_backoff_seconds must contain between 1 and 8 entries")
        for step in v:
            if not (60 <= step <= 3600):
                raise ValueError("each round_backoff_seconds entry must be between 60 and 3600")
        return v


def clamp_legacy_hunting_config(raw: dict[str, Any] | HuntingConfig) -> HuntingConfig:
    """Safely clamp persisted legacy hunting configs to current anti-abuse floor bounds."""
    data = raw.model_dump() if isinstance(raw, HuntingConfig) else dict(raw)
    enabled = bool(data.get("enabled", False))
    try:
        inter_raw = int(data.get("inter_tier_cooldown_seconds", 15))
    except (TypeError, ValueError):
        inter_raw = 15
    inter_clamped = max(10, min(120, inter_raw))
    raw_steps = data.get("round_backoff_seconds")
    clamped_steps: list[int] = []
    if isinstance(raw_steps, list):
        for item in raw_steps[:8]:
            try:
                val = int(item)
            except (TypeError, ValueError):
                continue
            clamped_steps.append(max(60, min(3600, val)))
    if not clamped_steps:
        clamped_steps = [90, 180, 300, 600]
    try:
        max_dur_raw = int(data.get("max_duration_seconds", 1800))
    except (TypeError, ValueError):
        max_dur_raw = 1800
    max_dur = max(60, min(14400, max_dur_raw))
    return HuntingConfig(
        enabled=enabled,
        inter_tier_cooldown_seconds=inter_clamped,
        round_backoff_seconds=clamped_steps,
        max_duration_seconds=max_dur,
    )


class UpdateHuntingConfigRequest(BaseModel):
    """Partial PATCH model for hunting policy so toggling `enabled` preserves custom timings."""

    enabled: bool | None = None
    inter_tier_cooldown_seconds: int | None = Field(default=None, ge=10, le=120)
    round_backoff_seconds: list[int] | None = None
    max_duration_seconds: int | None = Field(default=None, ge=60, le=14400)

    @field_validator("round_backoff_seconds")
    @classmethod
    def _validate_optional_round_backoff(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return None
        if not (1 <= len(v) <= 8):
            raise ValueError("round_backoff_seconds must contain between 1 and 8 entries")
        for step in v:
            if not (60 <= step <= 3600):
                raise ValueError("each round_backoff_seconds entry must be between 60 and 3600")
        return v

    def merge_into(self, current: HuntingConfig) -> HuntingConfig:
        data = clamp_legacy_hunting_config(current).model_dump()
        for field_name in self.model_fields_set:
            val = getattr(self, field_name)
            if val is not None:
                data[field_name] = val
        return HuntingConfig.model_validate(data)


def _validate_optional_revision(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    import re

    if ".." in cleaned or not re.match(r"^[a-zA-Z0-9._-]{1,128}$", cleaned):
        raise ValueError("model_revision must be a safe branch/tag/commit ref")
    return cleaned


def _validate_optional_model_file(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) > 256 or cleaned.startswith(("/", "-", "~")) or "\\" in cleaned:
        raise ValueError("model_file must be a safe relative repository path")
    if "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
        raise ValueError("model_file contains invalid control characters")
    import re

    parts = cleaned.split("/")
    if any(
        not p or p in {".", ".."} or not re.match(_SAFE_MODEL_FILE_SEG_PATTERN, p) for p in parts
    ):
        raise ValueError("model_file contains invalid path segments")
    return cleaned


class LlamaCppEngineConfig(BaseModel):
    """Validated runtime parameters for the CUDA llama-server backend."""

    n_gpu_layers: int = Field(default=-1, ge=-1, le=512)
    parallel_slots: int = Field(default=2, ge=1, le=16)
    batch_size: int = Field(default=512, ge=64, le=4096)
    ubatch_size: int = Field(default=256, ge=32, le=2048)
    kv_cache_type: KvCacheType = "f16"
    flash_attn: bool = True
    # Optional anti-loop sampling & reasoning budget controls (None -> safe worker defaults)
    top_k: int | None = Field(default=None, ge=0, le=500)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repeat_penalty: float | None = Field(default=None, ge=0.5, le=2.0)
    dry_multiplier: float | None = Field(default=None, ge=0.0, le=4.0)
    dry_base: float | None = Field(default=None, ge=1.0, le=4.0)
    dry_allowed_length: int | None = Field(default=None, ge=1, le=64)
    dry_penalty_last_n: int | None = Field(default=None, ge=-1, le=131_072)
    reasoning_budget: int | None = Field(default=None, ge=-1, le=32_768)
    reasoning_budget_message: str | None = Field(default=None, max_length=512)
    reasoning_preserve: bool | None = None

    @field_validator("ubatch_size")
    @classmethod
    def _validate_ubatch(cls, v: int, info: Any) -> int:
        batch = info.data.get("batch_size")
        if isinstance(batch, int) and v > batch:
            return batch
        return v

    @field_validator("reasoning_budget_message")
    @classmethod
    def _validate_reasoning_budget_message(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if "\x00" in v or "\r" in v or "\n" in v:
            raise ValueError("reasoning_budget_message must not contain control/newline characters")
        cleaned = v.strip()
        return cleaned or None


MAX_GGUF_SHARDS = 64
LLAMACPP_INTEGRITY_KEYS: frozenset[str] = frozenset(
    {
        "shard_files",
        "shard_sizes",
        "shard_sha256s",
        "expected_size_bytes",
        "expected_sha256",
    }
)
SERVER_OWNED_ENGINE_CONFIG_KEYS: frozenset[str] = LLAMACPP_INTEGRITY_KEYS | frozenset(
    {"tier_max_model_lens"}
)


def strip_server_integrity_keys(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Remove server-owned metadata (GGUF integrity & per-tier context caps) from operator input."""
    if not raw:
        return {}
    return {k: v for k, v in raw.items() if k not in SERVER_OWNED_ENGINE_CONFIG_KEYS}


def _normalize_tier_max_model_lens(raw_map: Any) -> dict[str, int]:
    """Validate server-computed per-accelerator safe context cap mapping."""
    if not isinstance(raw_map, dict):
        return {}
    out: dict[str, int] = {}
    for acc_k, ctx_v in raw_map.items():
        if not isinstance(acc_k, str) or isinstance(ctx_v, bool) or not isinstance(ctx_v, int):
            continue
        norm_acc = acc_k.strip().upper()
        if re.match(_ACCELERATOR_PATTERN, norm_acc) and 512 <= ctx_v <= 131_072:
            out[norm_acc] = ctx_v
    return out


def normalize_engine_config(
    raw: dict[str, Any] | None, *, engine: str | None = None
) -> dict[str, Any]:
    """Validate and normalize engine_config payload (strict bounds, no arbitrary bloat)."""
    if not raw:
        return {}
    op_field_count = sum(1 for k in raw if k not in SERVER_OWNED_ENGINE_CONFIG_KEYS)
    if op_field_count > 24:
        raise ValueError("engine_config cannot exceed 24 fields")
    _llama_core_keys = {
        "n_gpu_layers",
        "parallel_slots",
        "batch_size",
        "ubatch_size",
        "kv_cache_type",
        "flash_attn",
    }
    _llama_opt_keys = {
        "top_k",
        "min_p",
        "repeat_penalty",
        "dry_multiplier",
        "dry_base",
        "dry_allowed_length",
        "dry_penalty_last_n",
        "reasoning_budget",
        "reasoning_budget_message",
        "reasoning_preserve",
    }
    _llama_all_op_keys = _llama_core_keys | _llama_opt_keys
    if engine == "llamacpp" or (
        engine in (None, "auto") and any(k in raw for k in _llama_all_op_keys)
    ):
        allowed = {
            k: v
            for k, v in raw.items()
            if k in (_llama_all_op_keys | SERVER_OWNED_ENGINE_CONFIG_KEYS)
        }
        validated_llama = LlamaCppEngineConfig.model_validate(
            {k: v for k, v in allowed.items() if k in _llama_all_op_keys}
        )
        dumped_llama = validated_llama.model_dump()
        core: dict[str, Any] = {
            k: dumped_llama[k]
            for k in dumped_llama
            if k in _llama_core_keys or dumped_llama[k] is not None
        }
        if "shard_files" in allowed and isinstance(allowed["shard_files"], list):
            if len(allowed["shard_files"]) > MAX_GGUF_SHARDS:
                raise ValueError(
                    f"GGUF shard_files count ({len(allowed['shard_files'])}) exceeds "
                    f"maximum supported {MAX_GGUF_SHARDS}"
                )
            shards = [
                _validate_optional_model_file(str(s))
                for s in allowed["shard_files"]
                if isinstance(s, str) and s.strip()
            ]
            clean_shards = [s for s in shards if s is not None]
            if clean_shards:
                core["shard_files"] = clean_shards
        if "shard_sizes" in allowed and isinstance(allowed["shard_sizes"], dict):
            clean_sizes: dict[str, int] = {}
            for sk, sv in allowed["shard_sizes"].items():
                if not isinstance(sk, str) or not isinstance(sv, int) or sv <= 0:
                    continue
                vk = _validate_optional_model_file(sk)
                if vk is not None:
                    clean_sizes[vk] = sv
            if clean_sizes:
                core["shard_sizes"] = clean_sizes
        if "shard_sha256s" in allowed and isinstance(allowed["shard_sha256s"], dict):
            clean_shas: dict[str, str] = {}
            for sk, sv in allowed["shard_sha256s"].items():
                if not isinstance(sk, str) or not isinstance(sv, str):
                    continue
                vk = _validate_optional_model_file(sk)
                sha_v = sv.strip().lower()
                if (
                    vk is not None
                    and len(sha_v) == 64
                    and all(c in "0123456789abcdef" for c in sha_v)
                ):
                    clean_shas[vk] = sha_v
            if clean_shas:
                core["shard_sha256s"] = clean_shas
        if (
            "expected_size_bytes" in allowed
            and isinstance(allowed["expected_size_bytes"], int)
            and allowed["expected_size_bytes"] > 0
        ):
            core["expected_size_bytes"] = allowed["expected_size_bytes"]
        if "expected_sha256" in allowed and isinstance(allowed["expected_sha256"], str):
            sha = allowed["expected_sha256"].strip().lower()
            if len(sha) == 64 and all(c in "0123456789abcdef" for c in sha):
                core["expected_sha256"] = sha
        if "tier_max_model_lens" in allowed:
            clean_tiers = _normalize_tier_max_model_lens(allowed["tier_max_model_lens"])
            if clean_tiers:
                core["tier_max_model_lens"] = clean_tiers
        return core
    cleaned: dict[str, Any] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or len(k) > 64:
            raise ValueError("Invalid engine_config key")
        if k == "tier_max_model_lens":
            clean_tiers = _normalize_tier_max_model_lens(v)
            if clean_tiers:
                cleaned[k] = clean_tiers
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            cleaned[k] = v
        else:
            raise ValueError(f"Unsupported value type for engine_config[{k!r}]")
    return cleaned


STUDIO_RUNTIME_MODEL_SENTINEL = "studio/comfyui"
StudioScheduleTimezone = Literal["Asia/Singapore", "Asia/Tokyo"]
StudioScheduleRepeat = Literal["daily", "weekdays", "once"]
StudioScheduleBehavior = Literal["hunt", "once"]


def _validate_idle_ttl_seconds(v: int) -> int:
    if v == 0:
        return 0
    if not (60 <= v <= 43_200):
        raise ValueError(
            "idle_ttl_seconds must be 0 (manual/guardrail only) or between 60 and 43200"
        )
    return v


class StudioScheduleConfig(BaseModel):
    """Scheduled service wake/hunting configuration with explicit Asia-Pacific timezone."""

    enabled: bool = False
    timezone: StudioScheduleTimezone = "Asia/Singapore"
    repeat: StudioScheduleRepeat = "daily"
    time_hhmm: str = Field(default="07:30", pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    once_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    behavior: StudioScheduleBehavior = "hunt"
    last_triggered_key: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _validate_once_date(self) -> StudioScheduleConfig:
        if self.enabled and self.repeat == "once" and not self.once_date:
            raise ValueError("once_date (YYYY-MM-DD) is required when repeat='once' and enabled")
        return self


class ModelEndpointRecord(BaseModel):
    id: str
    name: str
    capability: EndpointCapability
    engine: EndpointEngine = "auto"
    account_id: str
    model_name: str
    model_revision: str | None = None
    model_file: str | None = None
    quantization: str = "auto"
    accelerator: str = "T4"
    accelerator_fallback: list[AcceleratorTierSpec] = Field(default_factory=list)
    hunting_config: HuntingConfig = Field(default_factory=HuntingConfig)
    schedule_config: StudioScheduleConfig | None = None
    studio_managed: bool = False
    active_accelerator: str | None = None
    active_high_mem: bool = False
    hunting_started_at: int | None = None
    hunting_attempts: int = 0
    next_hunt_at: int | None = None
    hunting_status_detail: str | None = None
    lifecycle_mode: EndpointLifecycleMode = "scale_to_zero"
    keep_warm_active: bool = False
    pause_reason: EndpointPauseReason | None = None
    idle_ttl_seconds: int = 300
    max_session_seconds: int = 3600
    max_daily_cu: float = 5.0
    max_model_len: int | None = None
    engine_config: dict[str, Any] = Field(default_factory=dict)
    daily_estimated_cu: float = 0.0
    daily_cu_date: str = ""
    state: EndpointState = "sleeping"
    lease_epoch: int = 0
    provider_runtime_id: str | None = None
    session_name: str | None = None
    adopted_external: bool = False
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
    model_file: str | None = Field(default=None, max_length=256)
    quantization: EndpointQuantization = "auto"
    accelerator: str = Field(default="T4", pattern=_ACCELERATOR_PATTERN)
    accelerator_fallback: list[AcceleratorTierSpec] | None = Field(default=None, max_length=8)
    hunting_config: HuntingConfig | None = None
    schedule_config: StudioScheduleConfig | None = None
    studio_managed: bool = False
    lifecycle_mode: EndpointLifecycleMode = "scale_to_zero"
    idle_ttl_seconds: int = Field(default=300, ge=0, le=43_200)
    max_session_seconds: int = Field(default=3600, ge=300, le=43_200)
    max_daily_cu: float = Field(default=5.0, gt=0, le=1000.0)
    max_model_len: int | None = Field(default=None, ge=512, le=131_072)
    engine_config: dict[str, Any] | None = None
    allow_risky_deploy: bool = False

    @field_validator("idle_ttl_seconds")
    @classmethod
    def _validate_create_idle_ttl(cls, v: int) -> int:
        return _validate_idle_ttl_seconds(v)

    @field_validator("model_name")
    @classmethod
    def _validate_model_name(cls, v: str, info: Any) -> str:
        cleaned = v.strip()
        if info.data.get("capability") == "image":
            if cleaned.lower() == STUDIO_RUNTIME_MODEL_SENTINEL:
                return STUDIO_RUNTIME_MODEL_SENTINEL
            if re.match(r"^[a-z0-9][a-z0-9_-]{1,63}$", cleaned.lower()):
                return cleaned.lower()
        return _validate_hf_model_name(v)

    @field_validator("model_revision")
    @classmethod
    def _validate_create_revision(cls, v: str | None) -> str | None:
        return _validate_optional_revision(v)

    @field_validator("model_file")
    @classmethod
    def _validate_create_model_file(cls, v: str | None) -> str | None:
        return _validate_optional_model_file(v)

    @field_validator("engine_config")
    @classmethod
    def _validate_create_engine_config(
        cls, v: dict[str, Any] | None, info: Any
    ) -> dict[str, Any] | None:
        if v is None:
            return None
        stripped = strip_server_integrity_keys(v)
        return normalize_engine_config(stripped, engine=info.data.get("engine")) if stripped else {}


class UpdateEndpointRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    lifecycle_mode: EndpointLifecycleMode | None = None
    keep_warm_active: bool | None = None
    idle_ttl_seconds: int | None = Field(default=None, ge=0, le=43_200)
    max_session_seconds: int | None = Field(default=None, ge=300, le=43_200)
    max_daily_cu: float | None = Field(default=None, gt=0, le=1000.0)
    model_name: str | None = Field(default=None, min_length=3, max_length=256)
    model_revision: str | None = Field(default=None, max_length=128)
    model_file: str | None = Field(default=None, max_length=256)
    quantization: EndpointQuantization | None = None
    accelerator: str | None = Field(default=None, pattern=_ACCELERATOR_PATTERN)
    accelerator_fallback: list[AcceleratorTierSpec] | None = Field(default=None, max_length=8)
    hunting_config: UpdateHuntingConfigRequest | None = None
    schedule_config: StudioScheduleConfig | None = None
    engine: EndpointEngine | None = None
    max_model_len: int | None = Field(default=None, ge=512, le=131_072)
    engine_config: dict[str, Any] | None = None
    allow_risky_deploy: bool = False

    @field_validator("idle_ttl_seconds")
    @classmethod
    def _validate_update_idle_ttl(cls, v: int | None) -> int | None:
        if v is None:
            return None
        return _validate_idle_ttl_seconds(v)

    @field_validator("model_name")
    @classmethod
    def _validate_optional_model_name(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip().lower()
        if cleaned == STUDIO_RUNTIME_MODEL_SENTINEL:
            return STUDIO_RUNTIME_MODEL_SENTINEL
        if re.match(r"^[a-z0-9][a-z0-9_-]{1,63}$", cleaned):
            return cleaned
        return _validate_hf_model_name(v)

    @field_validator("model_revision")
    @classmethod
    def _validate_update_revision(cls, v: str | None) -> str | None:
        return _validate_optional_revision(v)

    @field_validator("model_file")
    @classmethod
    def _validate_update_model_file(cls, v: str | None) -> str | None:
        return _validate_optional_model_file(v)

    @field_validator("engine_config")
    @classmethod
    def _validate_update_engine_config(
        cls, v: dict[str, Any] | None, info: Any
    ) -> dict[str, Any] | None:
        if v is None:
            return None
        stripped = strip_server_integrity_keys(v)
        return normalize_engine_config(stripped, engine=info.data.get("engine")) if stripped else {}


class EndpointPreflightRequest(BaseModel):
    model_name: str = Field(min_length=3, max_length=256)
    model_revision: str | None = Field(default=None, max_length=128)
    model_file: str | None = Field(default=None, max_length=256)
    capability: EndpointCapability = "llm"
    accelerator: str = Field(default="T4", pattern=_ACCELERATOR_PATTERN)
    candidate_accelerators: list[str] | None = Field(default=None, max_length=12)
    high_mem: bool = False
    quantization: EndpointQuantization = "auto"
    engine: EndpointEngine = "auto"
    max_model_len: int | None = Field(default=None, ge=512, le=131_072)
    usable_vram_gb: float | None = Field(default=None, ge=1.0, le=512.0)
    host_ram_gb: float | None = Field(default=None, ge=2.0, le=2048.0)
    engine_config: dict[str, Any] | None = None
    fetch_hf: bool = True

    @field_validator("accelerator", mode="before")
    @classmethod
    def _normalize_preflight_accelerator(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().upper()
        return v

    @field_validator("candidate_accelerators", mode="before")
    @classmethod
    def _normalize_candidate_accelerators(cls, v: Any) -> Any:
        if v is None:
            return None
        if not isinstance(v, list):
            raise ValueError("candidate_accelerators must be a list of accelerator names")
        out: list[str] = []
        for item in v:
            if not isinstance(item, str):
                raise ValueError("candidate_accelerators entries must be strings")
            norm = item.strip().upper()
            if not norm:
                continue
            if not re.match(_ACCELERATOR_PATTERN, norm):
                raise ValueError(f"Unsupported accelerator '{norm}' in candidate_accelerators")
            if norm not in out:
                out.append(norm)
        return out or None

    @field_validator("model_name")
    @classmethod
    def _validate_preflight_model_name(cls, v: str, info: Any) -> str:
        cleaned = v.strip()
        if info.data.get("capability") == "image":
            if cleaned.lower() == STUDIO_RUNTIME_MODEL_SENTINEL:
                return STUDIO_RUNTIME_MODEL_SENTINEL
            if re.match(r"^[a-z0-9][a-z0-9_-]{1,63}$", cleaned.lower()):
                return cleaned.lower()
        return _validate_hf_model_name(v)

    @field_validator("model_revision")
    @classmethod
    def _validate_preflight_revision(cls, v: str | None) -> str | None:
        return _validate_optional_revision(v)

    @field_validator("model_file")
    @classmethod
    def _validate_preflight_model_file(cls, v: str | None) -> str | None:
        return _validate_optional_model_file(v)

    @field_validator("engine_config")
    @classmethod
    def _validate_preflight_engine_config(
        cls, v: dict[str, Any] | None, info: Any
    ) -> dict[str, Any] | None:
        if v is None:
            return None
        stripped = strip_server_integrity_keys(v)
        return normalize_engine_config(stripped, engine=info.data.get("engine")) if stripped else {}


class UpsertMediaStudioRuntimeRequest(BaseModel):
    """Decoupled Media Studio compute engine configuration (model-agnostic)."""

    account_id: str | None = Field(default=None, min_length=2, max_length=64)
    name: str | None = Field(default=None, min_length=1, max_length=80)
    accelerator_fallback: list[AcceleratorTierSpec] = Field(min_length=1, max_length=8)
    hunting_config: HuntingConfig = Field(default_factory=HuntingConfig)
    max_daily_cu: float = Field(default=35.0, gt=0, le=1000.0)
    idle_ttl_seconds: int = Field(default=7200, ge=0, le=43_200)
    max_session_seconds: int = Field(default=43_200, ge=300, le=43_200)
    schedule_config: StudioScheduleConfig | None = None
    prewarm_model_id: str | None = Field(default=None, max_length=128)
    prewarm_load_vram: bool = False

    @field_validator("prewarm_model_id")
    @classmethod
    def _validate_prewarm_model_id(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip().lower()
        if not cleaned:
            return None
        if not re.match(r"^[a-z0-9][a-z0-9._-]{0,127}$", cleaned):
            raise ValueError("Invalid prewarm_model_id")
        return cleaned

    @field_validator("idle_ttl_seconds")
    @classmethod
    def _validate_studio_idle_ttl(cls, v: int) -> int:
        return _validate_idle_ttl_seconds(v)


class PrewarmProgressSnapshot(BaseModel):
    """Structured real-time progress for ComfyUI background model prewarm."""

    status: Literal["idle", "downloading", "loading", "ready", "yielded", "error"] = "idle"
    model_id: str | None = None
    detail: str = ""
    current_file: str | None = None
    file_index: int = 0
    file_total: int = 0
    downloaded_bytes: int = 0
    total_bytes: int = 0
    percent: int | None = None
    speed_mb_s: float | None = None
    eta_seconds: int | None = None
    updated_at: int | None = None


class MediaStudioRuntimeLogsResponse(BaseModel):
    """Live sanitized deployment, hunting, and remote worker logs for any endpoint."""

    configured: bool = False
    runtime_id: str | None = None
    state: EndpointState = "sleeping"
    engine: str | None = None
    active_accelerator: str | None = None
    active_high_mem: bool = False
    active_max_model_len: int | None = None
    deploy_stage: str = "sleeping"
    deploy_stage_detail: str = ""
    prewarm_status: PrewarmProgressSnapshot | None = None
    free_disk_gb: float | None = None
    downloaded_assets: list[str] = Field(default_factory=list)
    control_plane_logs: list[str] = Field(default_factory=list)
    remote_worker_logs: list[str] = Field(default_factory=list)
    updated_at: int | None = None


EndpointRuntimeLogsResponse = MediaStudioRuntimeLogsResponse


class TelegramNotificationConfig(BaseModel):
    """Global Telegram notification settings (bot token stored encrypted in Vault)."""

    enabled: bool = False
    chat_id: str = ""
    bot_token_configured: bool = False
    bot_token_hint: str | None = None
    notify_on_warm: bool = True
    notify_on_prewarm_ready: bool = True
    notify_on_error: bool = True
    notify_on_sleep: bool = False


class UpdateTelegramNotificationRequest(BaseModel):
    """Update global Telegram notification config. Omit bot_token to preserve existing."""

    enabled: bool = False
    chat_id: str = Field(default="", max_length=64)
    bot_token: str | None = Field(default=None, max_length=256)
    notify_on_warm: bool = True
    notify_on_prewarm_ready: bool = True
    notify_on_error: bool = True
    notify_on_sleep: bool = False

    @field_validator("chat_id")
    @classmethod
    def _validate_chat_id(cls, v: str) -> str:
        cleaned = v.strip()
        if cleaned and not re.match(r"^-?[0-9]{1,32}$|^@[A-Za-z0-9_]{3,64}$", cleaned):
            raise ValueError("Invalid Telegram chat_id (use numeric ID or @channel)")
        return cleaned

    @field_validator("bot_token")
    @classmethod
    def _validate_bot_token(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            return ""
        if ":" not in cleaned or any(ch.isspace() for ch in cleaned):
            raise ValueError("Invalid Telegram bot token format")
        return cleaned


class TelegramTestResponse(BaseModel):
    ok: bool
    detail: str


class MediaStudioRuntimeResponse(BaseModel):
    """Decoupled studio compute engine status & configuration view."""

    configured: bool = False
    runtime_id: str | None = None
    name: str = "创意工坊算力引擎"
    account_id: str | None = None
    state: EndpointState = "sleeping"
    accelerator: str = "G4"
    active_accelerator: str | None = None
    active_high_mem: bool = False
    adopted_external: bool = False
    accelerator_fallback: list[AcceleratorTierSpec] = Field(default_factory=list)
    hunting_config: HuntingConfig = Field(default_factory=HuntingConfig)
    hunting_started_at: int | None = None
    hunting_attempts: int = 0
    next_hunt_at: int | None = None
    hunting_status_detail: str | None = None
    pause_reason: EndpointPauseReason | None = None
    last_error: str | None = None
    daily_estimated_cu: float = 0.0
    max_daily_cu: float = 35.0
    idle_ttl_seconds: int = 7200
    max_session_seconds: int = 43_200
    warmed_at: int | None = None
    last_invoked_at: int | None = None
    schedule_config: StudioScheduleConfig | None = None
    next_schedule_run_at: int | None = None
    next_schedule_label: str | None = None
    prewarm_model_id: str | None = None
    prewarm_load_vram: bool = False
    deploy_stage: str | None = None
    deploy_stage_detail: str | None = None
    prewarm_status: PrewarmProgressSnapshot | None = None


StudioExternalApiRotationReason = Literal["initial", "service_boot", "runtime_warm", "manual"]


class StudioExternalApiResponse(BaseModel):
    """External OpenAI-compatible Image API configuration & per-deploy ephemeral key view."""

    enabled: bool = True
    rotate_on_deploy: bool = True
    revoke_on_sleep: bool = False
    base_url: str = ""
    key_active: bool = False
    key_id: str | None = None
    key_prefix: str | None = None
    plaintext_key: str | None = None
    rotated_at: int | None = None
    rotation_reason: StudioExternalApiRotationReason | None = None
    bound_runtime_id: str | None = None
    runtime_configured: bool = False
    runtime_state: EndpointState = "sleeping"
    active_accelerator: str | None = None
    default_model: str = "minimax-h3-image"


class UpdateStudioExternalApiRequest(BaseModel):
    """Update external Image API settings (omitted fields stay unchanged)."""

    enabled: bool | None = None
    rotate_on_deploy: bool | None = None
    revoke_on_sleep: bool | None = None


class ExternalImageModelItem(BaseModel):
    """OpenAI-compatible /v1/models entry for Media Studio image presets & custom models."""

    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "gpu-boats"
    display_name: str
    family: str
    supported_modes: list[str] = Field(default_factory=list)
    default_width: int
    default_height: int
    default_steps: int
    default_cfg: float
    supports_loras: bool = True
    supports_expand_prompt: bool = False
    is_custom: bool = False


class ExternalImageModelsResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ExternalImageModelItem] = Field(default_factory=list)


class ExternalImageLoraItem(BaseModel):
    id: str
    display_name: str
    family: str
    source_type: str
    default_strength: float
    compatibility_note: str = ""


class ExternalImageLorasResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ExternalImageLoraItem] = Field(default_factory=list)


class ExternalImageStatusResponse(BaseModel):
    """Read-only runtime status for external AI agents before calling /v1/images/*."""

    configured: bool = False
    state: EndpointState = "sleeping"
    ready: bool = False
    active_accelerator: str | None = None
    active_high_mem: bool = False
    default_model: str = "minimax-h3-image"
    prewarm_model_id: str | None = None
    prewarm_ready: bool = False
    deploy_stage: str | None = None
    deploy_stage_detail: str | None = None
    active_tasks: int = 0
    queued_tasks: int = 0


class EndpointPreflightFinding(BaseModel):
    code: str
    message: str
    suggestion: str | None = None


class VramBreakdown(BaseModel):
    weights_total_gb: float
    weights_gpu_gb: float
    weights_ram_gb: float = 0.0
    kv_cache_gb: float
    cuda_runtime_gb: float
    compute_buffer_gb: float
    safety_margin_gb: float
    total_vram_gb: float
    usable_vram_gb: float
    headroom_gb: float
    offload_ratio: float = 1.0


class GgufVariantInfo(BaseModel):
    model_file: str
    quant_type: str
    total_size_bytes: int
    size_gb: float
    shard_count: int = 1
    shard_files: list[str] = Field(default_factory=list)
    shards_complete: bool = True
    missing_shards: list[int] = Field(default_factory=list)
    missing_shard_count: int = 0
    sizes_complete: bool = True
    shard_sizes: dict[str, int] = Field(default_factory=dict)
    shard_sha256s: dict[str, str] = Field(default_factory=dict)
    sha256: str | None = None
    estimated_total_vram_gb: float | None = None
    estimated_ram_gb: float | None = None
    headroom_gb: float | None = None
    recommended_max_model_len: int | None = None
    verification_status: VerificationStatus = "theoretical"
    compatible: bool = True
    note: str | None = None


class AuxiliaryFileInfo(BaseModel):
    path: str
    kind: Literal["mmproj", "imatrix", "adapter", "auxiliary"]
    size_bytes: int


class T4RecommendationProfile(BaseModel):
    tier: T4StrategyTier
    label: str
    model_file: str
    quant_type: str
    max_model_len: int
    engine_config: dict[str, Any] = Field(default_factory=dict)
    estimated_total_vram_gb: float
    headroom_gb: float
    performance_note: str
    requires_risky_override: bool = False


class AcceleratorPreflightItem(BaseModel):
    """Per-GPU compatibility & VRAM projection inside a single pre-flight probe."""

    accelerator: str
    usable_vram_gb: float
    status: Literal["compatible", "risky", "incompatible"]
    primary_issue_code: str | None = None
    primary_issue_message: str | None = None
    estimated_total_vram_gb: float | None = None
    estimated_ram_gb: float | None = None
    headroom_gb: float | None = None
    recommended_max_model_len: int | None = None
    cu_per_hour: float | None = None
    estimated_daily_cu: float | None = None


class EndpointPreflightResponse(BaseModel):
    status: Literal["compatible", "warning", "incompatible"]
    verification_status: VerificationStatus = "theoretical"
    model_name: str
    canonical_model_name: str | None = None
    capability: EndpointCapability
    accelerator: str
    requested_engine: EndpointEngine = "auto"
    resolved_engine: str = "vllm"
    routing_reason: str | None = None
    requested_quantization: EndpointQuantization
    detected_quantization: str | None = None
    recommended_quantization: EndpointQuantization
    detected_formats: list[str] = Field(default_factory=list)
    selected_model_file: str | None = None
    recommended_model_file: str | None = None
    gguf_variants: list[GgufVariantInfo] = Field(default_factory=list)
    auxiliary_files: list[AuxiliaryFileInfo] = Field(default_factory=list)
    gguf_architecture: str | None = None
    has_chat_template: bool | None = None
    params_b: float | None = None
    estimated_weights_gb: float | None = None
    estimated_total_vram_gb: float | None = None
    usable_vram_gb: float
    vram_breakdown: VramBreakdown | None = None
    native_max_position_embeddings: int | None = None
    recommended_max_model_len: int | None = None
    recommended_engine_config: dict[str, Any] | None = None
    t4_recommendations: list[T4RecommendationProfile] = Field(default_factory=list)
    target_recommendations: list[T4RecommendationProfile] = Field(default_factory=list)
    accelerator_matrix: list[AcceleratorPreflightItem] = Field(default_factory=list)
    gated: bool = False
    requires_trust_remote_code: bool = False
    detected_revision: str | None = None
    hf_reachable: bool = True
    can_trial_deploy: bool = False
    blockers: list[EndpointPreflightFinding] = Field(default_factory=list)
    risks: list[EndpointPreflightFinding] = Field(default_factory=list)
    warnings: list[EndpointPreflightFinding] = Field(default_factory=list)
    oom_suggestions: list[str] = Field(default_factory=list)


class EndpointHardwarePlanRequest(BaseModel):
    """Hardware-aware deployment planner request for external AI assistants & CLI."""

    account_id: str | None = Field(default=None, min_length=1, max_length=64)
    remote_endpoint_id: str | None = Field(
        default=None,
        min_length=3,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*-[a-zA-Z0-9-]+$",
    )
    probe_if_needed: bool = False
    accelerator: str | None = Field(default=None, pattern=_ACCELERATOR_PATTERN)
    high_mem: bool = False
    usable_vram_gb: float | None = Field(default=None, ge=1.0, le=512.0)
    host_ram_gb: float | None = Field(default=None, ge=2.0, le=2048.0)
    free_disk_gb: float | None = Field(default=None, ge=1.0, le=10_000.0)
    capability: EndpointCapability = "llm"
    candidate_models: list[str] = Field(default_factory=list, max_length=8)
    target_context_length: int = Field(default=131_072, ge=1024, le=131_072)
    parallel_slots: int = Field(default=1, ge=1, le=8)
    kv_cache_type: Literal["f16", "q8_0", "q4_0"] = "q8_0"
    idle_ttl_seconds: int = Field(default=7200, ge=0, le=43_200)
    max_daily_cu: float = Field(default=120.0, ge=0.5, le=1000.0)
    fetch_hf: bool = True

    @field_validator("accelerator", mode="before")
    @classmethod
    def _normalize_plan_accelerator(cls, v: Any) -> Any:
        if isinstance(v, str):
            cleaned = v.strip().upper()
            return cleaned or None
        return v

    @field_validator("candidate_models")
    @classmethod
    def _validate_candidate_models(cls, v: list[str]) -> list[str]:
        out: list[str] = []
        for raw in v:
            cleaned = _validate_hf_model_name(raw)
            if cleaned not in out:
                out.append(cleaned)
        return out

    @model_validator(mode="after")
    def _require_hardware_source(self) -> EndpointHardwarePlanRequest:
        if self.remote_endpoint_id and not self.account_id:
            raise ValueError("account_id is required when remote_endpoint_id is specified")
        if not self.remote_endpoint_id and not self.accelerator:
            raise ValueError(
                "Either accelerator or (account_id + remote_endpoint_id) must be provided"
            )
        return self


class EndpointHardwarePlanCandidate(BaseModel):
    """Ranked hardware-fit deployment plan for one candidate model."""

    model_name: str
    canonical_model_name: str | None = None
    fit_status: Literal["compatible", "warning", "risky", "incompatible"]
    resolved_engine: str
    recommended_model_file: str | None = None
    recommended_quant: str | None = None
    recommended_max_model_len: int | None = None
    meets_target_context: bool = False
    estimated_download_gb: float | None = None
    disk_fit: bool | None = None
    vram_breakdown: VramBreakdown | None = None
    recommended_engine_config: dict[str, Any] = Field(default_factory=dict)
    blockers: list[EndpointPreflightFinding] = Field(default_factory=list)
    risks: list[EndpointPreflightFinding] = Field(default_factory=list)
    warnings: list[EndpointPreflightFinding] = Field(default_factory=list)
    ready_create_payload: dict[str, Any] | None = None
    summary: str


class EndpointHardwarePlanResponse(BaseModel):
    """Complete hardware-aware recommendation response for external AI agents."""

    hardware_summary: dict[str, Any]
    target_context_length: int
    parallel_slots: int
    kv_cache_type: str
    candidates: list[EndpointHardwarePlanCandidate] = Field(default_factory=list)
    existing_matching_endpoints: list[dict[str, Any]] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)


class EndpointModelItem(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "gpu-boats"
    max_model_len: int | None = None
    active_accelerator: str | None = None
    state: EndpointState | None = None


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
    content: str = Field(default="", max_length=262_144)
    name: str | None = Field(default=None, max_length=128)
    tool_call_id: str | None = Field(default=None, max_length=128)
    tool_calls: list[dict[str, Any]] | None = Field(default=None, max_length=64)
    reasoning_content: str | None = Field(default=None, max_length=131_072)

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
    messages: list[ChatMessage] = Field(min_length=1, max_length=2048)
    model: str | None = None
    max_tokens: int | None = Field(default=None, ge=1, le=32_768)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=32_768)
    temperature: float | None = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=500)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repeat_penalty: float | None = Field(default=None, ge=0.5, le=2.0)
    dry_multiplier: float | None = Field(default=None, ge=0.0, le=4.0)
    dry_base: float | None = Field(default=None, ge=1.0, le=4.0)
    dry_allowed_length: int | None = Field(default=None, ge=1, le=64)
    dry_penalty_last_n: int | None = Field(default=None, ge=-1, le=131_072)
    stop: str | list[str] | None = None
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    stream: bool = False
    enable_thinking: bool | None = None
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = None
    reasoning_budget_tokens: int | None = Field(default=None, ge=-1, le=32_768)
    reasoning_budget_message: str | None = Field(default=None, max_length=512)
    tools: list[dict[str, Any]] | None = Field(default=None, max_length=128)
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    wait: bool = True

    @field_validator("reasoning_budget_message")
    @classmethod
    def _validate_chat_reasoning_budget_message(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if "\x00" in v or "\r" in v or "\n" in v:
            raise ValueError("reasoning_budget_message must not contain control/newline characters")
        cleaned = v.strip()
        return cleaned or None

    @field_validator("tools")
    @classmethod
    def _validate_tools_size(cls, v: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if v is None:
            return None
        import json

        if len(json.dumps(v, ensure_ascii=False)) > 512_000:
            raise ValueError("tools definition payload exceeds 512000-byte limit")
        return v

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


class EndpointChatResponseMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool"] = "assistant"
    content: str = ""
    reasoning_content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None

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
                    if isinstance(text_val, str):
                        parts.append(text_val)
            return "\n".join(parts)
        return str(v)


class EndpointChatChoice(BaseModel):
    index: int = 0
    message: EndpointChatResponseMessage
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


# --- Image / Media Studio & OpenAI-Compatible Image API Schemas ---

MAX_SAFE_SEED = (2**53) - 1  # IEEE-754 JS Number.MAX_SAFE_INTEGER for lossless browser round-trips
MediaKind = Literal["image", "video"]
MediaFamily = Literal["anima", "sdxl", "qwen_image", "minimax_h3_image", "moss_image"]
MediaTaskStatus = Literal[
    "queued",
    "downloading",
    "running",
    "uploading",
    "succeeded",
    "failed",
    "cancelled",
]

LoraSourceType = Literal["huggingface", "url", "upload"]

_SAFE_MEDIA_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_SAFE_HF_REPO_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}/[a-zA-Z0-9._-]{1,128}$")
_SAFE_SAFETENSORS_SEG_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_HTML_MODEL_PAGE_RE = re.compile(r"^/models/\d+/?$", re.IGNORECASE)


_MAX_SAFETENSORS_HEADER_BYTES = 8 * 1024 * 1024  # 8 MiB metadata cap
_SAFETENSORS_DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "token",
        "api_key",
        "apikey",
        "key",
        "auth",
        "access_token",
        "sig",
        "signature",
        "x-amz-signature",
        "x-amz-credential",
        "x-amz-security-token",
        "x-goog-signature",
        "x-goog-credential",
        "secret",
        "password",
    }
)


def validate_safetensors_file(path: Path) -> int:
    """Validate bounded safetensors header, tensor descriptors, and full payload coverage."""
    size = path.stat().st_size
    if size < 16:
        raise ValueError("File is too small to be a valid .safetensors weight file")
    with path.open("rb") as fp:
        raw_len = fp.read(8)
        if len(raw_len) != 8:
            raise ValueError("Truncated .safetensors header")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len < 2 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > size:
            raise ValueError(
                "Invalid .safetensors header (file may be an HTML error page, archive, or corrupt)"
            )
        raw_header = fp.read(header_len)
    if len(raw_header) != header_len:
        raise ValueError("Truncated .safetensors JSON metadata header")
    try:
        parsed = json.loads(raw_header.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid .safetensors JSON metadata header: {exc}") from exc
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("Invalid .safetensors header: expected non-empty JSON object")

    data_len = size - 8 - header_len
    tensor_count = 0
    max_end = 0
    for key, entry in parsed.items():
        if key == "__metadata__":
            if not isinstance(entry, dict):
                raise ValueError("Invalid .safetensors __metadata__ block")
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid tensor entry in .safetensors header: {key!r}")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in _SAFETENSORS_DTYPE_SIZES:
            raise ValueError(f"Unsupported safetensors dtype {dtype!r} for tensor {key!r}")
        if (
            not isinstance(shape, list)
            or len(shape) > 16
            or any(not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in shape)
        ):
            raise ValueError(f"Invalid tensor shape for {key!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(o, int) or isinstance(o, bool) for o in offsets)
        ):
            raise ValueError(f"Invalid data_offsets for {key!r}")
        start, end = offsets[0], offsets[1]
        if start < 0 or end < start or end > data_len:
            raise ValueError(f"Tensor {key!r} offsets [{start}, {end}] exceed payload length")
        elem_count = 1
        for dim in shape:
            elem_count *= dim
            if elem_count > data_len:
                break
        expected_bytes = elem_count * _SAFETENSORS_DTYPE_SIZES[dtype]
        if end - start != expected_bytes:
            raise ValueError(
                f"Tensor {key!r} byte length mismatch ({end - start} != {expected_bytes})"
            )
        tensor_count += 1
        if end > max_end:
            max_end = end

    if tensor_count == 0:
        raise ValueError("Invalid .safetensors file: header contains no tensors")
    if max_end != data_len:
        raise ValueError(
            f"Truncated or mismatched .safetensors payload ({data_len} bytes != {max_end})"
        )
    return size


def sanitize_safetensors_filename(raw: str, *, fallback_stem: str = "lora") -> str:
    """Normalize a user/URL filename into a strict single-segment *.safetensors name."""
    base = raw.strip().replace("\\", "/").rsplit("/", 1)[-1]
    stem = base[:-12] if base.lower().endswith(".safetensors") else base
    cleaned_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not cleaned_stem:
        cleaned_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", fallback_stem).strip("_-") or "lora"
    cleaned_stem = cleaned_stem[:100]
    candidate = f"{cleaned_stem}.safetensors"
    if not _SAFE_SAFETENSORS_SEG_RE.match(candidate) or ".." in candidate:
        return "lora.safetensors"
    return candidate


def validate_public_https_lora_url(raw: str) -> str:
    """Validate a public HTTPS direct-download LoRA URL (SSRF-hardened)."""
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 2048 or any(ch.isspace() for ch in cleaned):
        raise ValueError("Invalid LoRA download URL")
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() != "https":
        raise ValueError("LoRA download URL must use https://")
    if parsed.username or parsed.password:
        raise ValueError("LoRA download URL must not embed credentials")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("LoRA download URL contains an invalid port") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("LoRA download URL port must be in 1..65535")
    if parsed.query:
        for qk, _qv in parse_qsl(parsed.query, keep_blank_values=True):
            if qk.strip().lower() in _SENSITIVE_QUERY_KEYS:
                raise ValueError(
                    "Credential-bearing or pre-signed download URLs cannot be stored; "
                    "download the file locally and use Local Upload instead."
                )
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError("LoRA download URL must include a valid hostname")
    if host in {
        "localhost",
        "metadata.google.internal",
        "metadata",
    } or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError("Private or internal hostnames are not allowed for LoRA URLs")
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None and not ip_obj.is_global:
        raise ValueError("Private, loopback, or link-local IP addresses are not allowed")
    if host in {"civarchive.com", "www.civarchive.com", "civitai.com", "www.civitai.com"} and (
        _HTML_MODEL_PAGE_RE.match(parsed.path or "")
    ):
        raise ValueError(
            "This is a model detail webpage, not a direct .safetensors download URL. "
            "Copy the direct download link (e.g. /api/download/models/...) or download the "
            "file locally and use Local Upload."
        )
    return cleaned


def _validate_hf_repo_id(raw: str) -> str:
    cleaned = raw.strip()
    if not _SAFE_HF_REPO_ID_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid Hugging Face repo_id: {raw!r}")
    return cleaned


def _validate_safetensors_repo_file(raw: str) -> str:
    cleaned = raw.strip()
    if (
        not cleaned
        or cleaned.startswith("/")
        or "\\" in cleaned
        or "\x00" in cleaned
        or ".." in cleaned
    ):
        raise ValueError(f"Invalid safetensors file path: {raw!r}")
    parts = cleaned.split("/")
    if any(not p or p in {".", ".."} or not _SAFE_SAFETENSORS_SEG_RE.match(p) for p in parts):
        raise ValueError(f"Unsafe path segment in repo_file: {raw!r}")
    if not parts[-1].lower().endswith(".safetensors"):
        raise ValueError("Custom model/LoRA weight files must end with .safetensors")
    return "/".join(parts)


_FAMILY_ALLOWED_MODES: dict[str, frozenset[str]] = {
    "sdxl": frozenset({"txt2img", "img2img"}),
    "anima": frozenset({"txt2img", "img2img"}),
    "qwen_image": frozenset({"txt2img", "img2img", "edit"}),
    "minimax_h3_image": frozenset({"txt2img", "edit"}),
    "moss_image": frozenset({"txt2img", "img2img"}),
}


class MediaLoraAttachment(BaseModel):
    lora_id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    strength: float = Field(default=1.0, ge=-2.0, le=2.0)


class CreateCustomMediaModelRequest(BaseModel):
    id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    display_name: str = Field(min_length=1, max_length=128)
    media_kind: Literal["image"] = "image"
    family: MediaFamily
    primary_repo_id: str = Field(min_length=3, max_length=225)
    primary_repo_file: str = Field(min_length=13, max_length=256)
    size_gib: float = Field(default=6.5, gt=0.05, le=120.0)
    supported_modes: list[ImageGenMode] | None = None
    default_width: int | None = Field(default=None, ge=256, le=4096)
    default_height: int | None = Field(default=None, ge=256, le=4096)
    default_steps: int | None = Field(default=None, ge=1, le=80)
    default_cfg: float | None = Field(default=None, ge=0.0, le=20.0)
    default_sampler: str | None = Field(default=None, min_length=1, max_length=64)
    default_scheduler: str | None = Field(default=None, min_length=1, max_length=64)
    default_negative_prompt: str | None = Field(default=None, max_length=4096)
    min_gpu_tier: str | None = Field(default=None, pattern=_ACCELERATOR_PATTERN)
    description: str = Field(default="", max_length=512)

    @field_validator("primary_repo_id")
    @classmethod
    def _check_repo_id(cls, v: str) -> str:
        return _validate_hf_repo_id(v)

    @field_validator("primary_repo_file")
    @classmethod
    def _check_repo_file(cls, v: str) -> str:
        return _validate_safetensors_repo_file(v)

    @field_validator("supported_modes")
    @classmethod
    def _check_supported_modes(
        cls, v: list[ImageGenMode] | None, info: Any
    ) -> list[ImageGenMode] | None:
        if v is None:
            return None
        deduped = list(dict.fromkeys(v))
        if not deduped:
            raise ValueError("supported_modes cannot be empty when provided")
        family = info.data.get("family")
        allowed = _FAMILY_ALLOWED_MODES.get(str(family))
        if allowed is not None:
            invalid = [m for m in deduped if m not in allowed]
            if invalid:
                raise ValueError(
                    f"Modes {invalid} are not supported by family '{family}' "
                    f"(allowed: {sorted(allowed)})"
                )
        return deduped


class CustomMediaModelRecord(BaseModel):
    id: str
    display_name: str
    media_kind: MediaKind = "image"
    family: MediaFamily
    primary_repo_id: str
    primary_repo_file: str
    primary_subdir: str
    primary_filename: str
    size_gib: float
    supported_modes: list[ImageGenMode] = Field(default_factory=list)
    defaults: dict[str, Any] = Field(default_factory=dict)
    min_gpu_tier: str = "T4"
    description: str = ""
    owner_id: str | None = None
    created_at: int
    updated_at: int


class CreateCustomMediaLoraRequest(BaseModel):
    id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    display_name: str = Field(min_length=1, max_length=128)
    family: MediaFamily
    source_type: Literal["huggingface", "url"] = "huggingface"
    repo_id: str | None = Field(default=None, max_length=225)
    repo_file: str | None = Field(default=None, max_length=256)
    source_url: str | None = Field(default=None, max_length=2048)
    filename: str | None = Field(default=None, max_length=128)
    size_gib: float = Field(default=0.25, gt=0.001, le=20.0)
    default_strength: float = Field(default=0.8, ge=-2.0, le=2.0)
    compatibility_note: str = Field(default="", max_length=256)

    @model_validator(mode="after")
    def _validate_lora_source(self) -> CreateCustomMediaLoraRequest:
        if self.source_type == "huggingface":
            if not self.repo_id or not self.repo_file:
                raise ValueError("repo_id and repo_file are required for Hugging Face LoRAs")
            self.repo_id = _validate_hf_repo_id(self.repo_id)
            self.repo_file = _validate_safetensors_repo_file(self.repo_file)
            self.source_url = None
        else:
            if not self.source_url:
                raise ValueError("source_url is required for direct URL LoRAs")
            self.source_url = validate_public_https_lora_url(self.source_url)
            if self.filename:
                self.filename = sanitize_safetensors_filename(self.filename, fallback_stem=self.id)
            else:
                url_tail = urlsplit(self.source_url).path.rsplit("/", 1)[-1]
                self.filename = sanitize_safetensors_filename(
                    url_tail if url_tail.lower().endswith(".safetensors") else self.id,
                    fallback_stem=self.id,
                )
        return self


class CustomMediaLoraRecord(BaseModel):
    id: str
    display_name: str
    family: MediaFamily
    source_type: LoraSourceType = "huggingface"
    repo_id: str
    repo_file: str
    filename: str
    source_url: str | None = None
    object_key: str | None = None
    sha256: str | None = None
    size_gib: float = 0.25
    default_strength: float = 0.8
    compatibility_note: str = ""
    owner_id: str | None = None
    created_at: int
    updated_at: int


class MediaGenerationTaskRecord(BaseModel):
    id: str
    endpoint_id: str
    owner_id: str | None = None
    media_kind: MediaKind = "image"
    preset_id: str
    mode: ImageGenMode
    status: MediaTaskStatus = "queued"
    progress_stage: str = "queued"
    progress_step: int = 0
    progress_total: int = 0
    progress_detail: str = ""
    prompt: str = ""
    loras: list[dict[str, Any]] = Field(default_factory=list)
    active_accelerator: str | None = None
    generation_id: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: int
    started_at: int | None = None
    updated_at: int
    finished_at: int | None = None


class EndpointImageGenerationRequest(BaseModel):
    model: str | None = Field(default=None, max_length=128)
    prompt: str = Field(min_length=1, max_length=8192)
    negative_prompt: str | None = Field(default=None, max_length=4096)
    n: int = Field(default=1, ge=1, le=4)
    size: str | None = Field(default=None, pattern=r"^[0-9]{3,4}x[0-9]{3,4}$")
    width: int | None = Field(default=None, ge=256, le=6272)
    height: int | None = Field(default=None, ge=256, le=6272)
    steps: int | None = Field(default=None, ge=1, le=80)
    cfg: float | None = Field(default=None, ge=0.0, le=20.0)
    seed: int | None = Field(default=None, ge=0, le=MAX_SAFE_SEED)
    loras: list[MediaLoraAttachment] = Field(default_factory=list, max_length=4)
    expand_prompt: bool = False
    response_format: Literal["url", "b64_json"] = "url"
    wait: bool = True

    def resolved_dimensions(self, default_w: int, default_h: int) -> tuple[int, int]:
        if self.width is not None and self.height is not None:
            w, h = self.width, self.height
        elif self.size:
            raw_w, raw_h = self.size.lower().split("x", 1)
            w, h = int(raw_w), int(raw_h)
        else:
            w, h = default_w, default_h
        if not (256 <= w <= 6272 and 256 <= h <= 6272):
            raise ValueError("Image width and height must be between 256 and 6272")
        if w * h > 20_000_000:
            raise ValueError("Image pixel area must not exceed 20 megapixels")
        # ComfyUI latent dimensions must be multiples of 8
        return (w // 8) * 8, (h // 8) * 8


class EndpointImageDataItem(BaseModel):
    url: str | None = None
    b64_json: str | None = None
    seed: int | None = None
    revised_prompt: str | None = None


class EndpointImageGenerationResponse(BaseModel):
    created: int
    generation_id: str
    endpoint_id: str
    preset_id: str
    mode: ImageGenMode
    seeds: list[int] = Field(default_factory=list)
    data: list[EndpointImageDataItem]


class ExternalImageTaskResponse(BaseModel):
    """External /v1/images/tasks/{task_id} poll response with signed output asset URLs."""

    id: str
    endpoint_id: str
    media_kind: MediaKind = "image"
    preset_id: str
    mode: ImageGenMode
    status: MediaTaskStatus = "queued"
    progress_stage: str = "queued"
    progress_step: int = 0
    progress_total: int = 0
    progress_detail: str = ""
    prompt: str = ""
    active_accelerator: str | None = None
    generation_id: str | None = None
    images: list[EndpointImageDataItem] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    created_at: int
    started_at: int | None = None
    updated_at: int
    finished_at: int | None = None


class ImageGenerationAssetRecord(BaseModel):
    index: int
    object_key: str
    sha256: str
    size_bytes: int
    width: int
    height: int
    seed: int
    url: str


class ImageGenerationRecord(BaseModel):
    id: str
    endpoint_id: str
    owner_id: str | None = None
    preset_id: str
    mode: ImageGenMode
    prompt: str
    negative_prompt: str = ""
    width: int
    height: int
    steps: int
    cfg: float
    denoise: float = 1.0
    batch_size: int = 1
    active_accelerator: str | None = None
    reference_sha256: str | None = None
    reference_sha256s: list[str] = Field(default_factory=list)
    loras: list[dict[str, Any]] = Field(default_factory=list)
    images: list[ImageGenerationAssetRecord] = Field(default_factory=list)
    timings_ms: dict[str, int] = Field(default_factory=dict)
    created_at: int

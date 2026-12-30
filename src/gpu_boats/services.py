"""Unified Domain Services layer (invoked by REST API, CLI, and future FastMCP)."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import sqlite3
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gpu_boats.config import Settings
from gpu_boats.endpoints import (
    EndpointError,
    EndpointManager,
    compute_next_schedule_run,
    resolve_effective_max_model_len,
)
from gpu_boats.estimator import (
    estimate_model_fit,
    get_cu_rate_per_hour,
    list_model_presets,
    preflight_endpoint_model,
    validate_accelerator_quantization,
)
from gpu_boats.image_presets import (
    ImageMode,
    get_image_preset,
    list_image_presets,
    serialize_image_preset,
)
from gpu_boats.models import (
    ROLE_SCOPES,
    STUDIO_RUNTIME_MODEL_SENTINEL,
    AccountRecord,
    AccountStatus,
    AdminResetPasswordRequest,
    AdoptEndpointRequest,
    AltchaChallengeResponse,
    ApiKeyRecord,
    ArtifactRecord,
    AuthLoginRequest,
    AuthMeResponse,
    AuthPrincipal,
    AuthSetupRequest,
    AuthStatusResponse,
    ChangePasswordRequest,
    CheckpointRecord,
    CleanupState,
    CreateAccountRequest,
    CreateApiKeyRequest,
    CreateApiKeyResponse,
    CreateCustomMediaLoraRequest,
    CreateCustomMediaModelRequest,
    CreateEndpointRequest,
    CreateUserRequest,
    CreateWebhookRequest,
    CreateWebhookResponse,
    CustomMediaLoraRecord,
    CustomMediaModelRecord,
    EndpointChatRequest,
    EndpointChatResponse,
    EndpointEmbeddingsRequest,
    EndpointEmbeddingsResponse,
    EndpointHardwarePlanRequest,
    EndpointHardwarePlanResponse,
    EndpointImageDataItem,
    EndpointImageGenerationRequest,
    EndpointImageGenerationResponse,
    EndpointModelItem,
    EndpointModelsResponse,
    EndpointPreflightRequest,
    EndpointPreflightResponse,
    EndpointRerankRequest,
    EndpointRerankResponse,
    EndpointRuntimeLogsResponse,
    EstimateFitRequest,
    EstimateFitResponse,
    ExternalImageLoraItem,
    ExternalImageLorasResponse,
    ExternalImageModelItem,
    ExternalImageModelsResponse,
    ExternalImageStatusResponse,
    ExternalImageTaskResponse,
    ImageGenerationRecord,
    ImageGenMode,
    JobRecord,
    JobStatus,
    MediaFamily,
    MediaGenerationTaskRecord,
    MediaLoraAttachment,
    MediaStudioRuntimeLogsResponse,
    MediaStudioRuntimeResponse,
    ModelEndpointRecord,
    ModelPresetInfo,
    PrewarmProgressSnapshot,
    RemoteSessionHardwareProbeResponse,
    RemoteSessionInfo,
    RunTemplateRequest,
    RuntimeRecord,
    RuntimeState,
    StudioExternalApiResponse,
    StudioExternalApiRotationReason,
    SubmitJobRequest,
    TelegramNotificationConfig,
    TelegramTestResponse,
    TemplateInfo,
    UpdateAccountProxyRequest,
    UpdateEndpointRequest,
    UpdateStudioExternalApiRequest,
    UpdateTelegramNotificationRequest,
    UpdateUserRequest,
    UpsertMediaStudioRuntimeRequest,
    UsageSnapshot,
    UserRecord,
    WebhookDeliveryRecord,
    WebhookRecord,
    WebhookTestResponse,
    mask_proxy_url,
    sanitize_safetensors_filename,
    validate_safetensors_file,
)
from gpu_boats.notifications import TelegramNotifier
from gpu_boats.object_store import ArtifactObjectStore, LocalArtifactStore
from gpu_boats.providers import (
    ComputeProvider,
    ProviderCapabilities,
    ProviderRegistry,
    ensure_runpod_ssh_keypair,
    validate_autodl_credentials,
    validate_compshare_credentials,
    validate_kaggle_credentials,
    validate_modal_credentials,
    validate_runpod_credentials,
    validate_ssh_credentials,
)
from gpu_boats.scheduler import Scheduler
from gpu_boats.security import (
    AltchaCrypto,
    AltchaError,
    AuthCrypto,
    CredentialVault,
    LogSanitizer,
    PasswordPoolBusyError,
    PasswordWorkerPool,
    safe_resolve_under,
)
from gpu_boats.storage import (
    CredentialStaleError,
    IdempotencyConflictError,
    LastAdminProtectedError,
    MonthlyBudgetExceededError,
    SetupAlreadyCompletedError,
    StagedUploadExpiredError,
    StagedUploadQuotaError,
    Storage,
    UserAlreadyExistsError,
    UserNotFoundError,
    now_ms,
)
from gpu_boats.templates import (
    TemplateBudgetError,
    TemplateRegistry,
    TemplateValidationError,
)
from gpu_boats.webhooks import WebhookDispatcher, WebhookValidationError

logger = logging.getLogger(__name__)
JOB_ENV_VAULT_NAMESPACE = "job_env"
STUDIO_EXTERNAL_API_META_KEY = "studio_external_api_config"
STUDIO_EXTERNAL_API_VAULT_ACCOUNT = "global"
STUDIO_EXTERNAL_API_VAULT_NAMESPACE = "studio_external_api_key"
STUDIO_EXTERNAL_API_KEY_NAME = "studio-external-ephemeral"
STUDIO_EXTERNAL_API_SCOPES: tuple[str, ...] = ("endpoints:invoke", "jobs:read")

_CREDENTIAL_REQUIRED_PROVIDERS: frozenset[str] = frozenset(
    {"ssh", "runpod", "autodl", "compshare", "kaggle", "modal"}
)

_CREDENTIAL_VALIDATORS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "ssh": validate_ssh_credentials,
    "runpod": validate_runpod_credentials,
    "autodl": validate_autodl_credentials,
    "compshare": validate_compshare_credentials,
    "kaggle": validate_kaggle_credentials,
    "modal": validate_modal_credentials,
}


class _SlidingWindowLimiter:
    """Bounded in-memory per-key and global sliding window rate limiter."""

    def __init__(
        self,
        *,
        window_seconds: float,
        per_key_limit: int,
        global_limit: int,
        max_keys: int = 10_000,
    ) -> None:
        self.window_seconds = window_seconds
        self.per_key_limit = per_key_limit
        self.global_limit = global_limit
        self.max_keys = max_keys
        self._buckets: dict[str, deque[float]] = {}
        self._global: deque[float] = deque()

    def _evict(self, dq: deque[float], cutoff: float) -> None:
        while dq and dq[0] <= cutoff:
            dq.popleft()

    def allow(self, key: str, *, now_mono: float | None = None) -> tuple[bool, int]:
        now = time.monotonic() if now_mono is None else now_mono
        cutoff = now - self.window_seconds
        self._evict(self._global, cutoff)
        if len(self._global) >= self.global_limit:
            retry_after = max(1, int(self._global[0] + self.window_seconds - now) + 1)
            return False, retry_after

        if len(self._buckets) >= self.max_keys and key not in self._buckets:
            stale_keys = [
                k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff
            ]
            for sk in stale_keys:
                del self._buckets[sk]
            if len(self._buckets) >= self.max_keys:
                oldest_key = next(iter(self._buckets))
                del self._buckets[oldest_key]

        dq = self._buckets.setdefault(key, deque())
        self._evict(dq, cutoff)
        if len(dq) >= self.per_key_limit:
            retry_after = max(1, int(dq[0] + self.window_seconds - now) + 1)
            return False, retry_after

        dq.append(now)
        self._global.append(now)
        return True, 0


class ServiceError(Exception):
    """Domain error mapped cleanly to structured REST error responses."""

    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        status_code: int = 400,
        retryable: bool = False,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.headers = headers or {}


class ControlPlaneServices:
    """Single source of truth for all business operations."""

    def __init__(
        self,
        settings: Settings,
        storage: Storage,
        provider: ComputeProvider | ProviderRegistry,
        scheduler: Scheduler,
        templates: TemplateRegistry,
        *,
        artifact_store: ArtifactObjectStore | None = None,
        vault: CredentialVault | None = None,
        webhooks: WebhookDispatcher | None = None,
        endpoints: EndpointManager | None = None,
        telegram: TelegramNotifier | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self._lora_validate_sem = asyncio.Semaphore(2)
        if isinstance(provider, ProviderRegistry):
            self.providers = provider
        else:
            reg = ProviderRegistry({provider.capabilities().name: provider})
            if not reg.has("colab"):
                reg.register("colab", provider)
            self.providers = reg
        self.scheduler = scheduler
        self.templates = templates
        self.artifact_store: ArtifactObjectStore = (
            artifact_store or LocalArtifactStore(settings.artifact_dir)
        )
        self.vault = vault
        self.webhooks = webhooks
        self.endpoints = endpoints
        self.telegram = telegram or TelegramNotifier(settings, storage, vault)
        self._password_pool = PasswordWorkerPool(max_workers=2, max_queued=4)
        self._altcha_key_cache: bytes | None = None
        self._setup_token: str | None = None
        self._challenge_limiter = _SlidingWindowLimiter(
            window_seconds=60.0, per_key_limit=20, global_limit=120
        )
        self._auth_submit_limiter = _SlidingWindowLimiter(
            window_seconds=60.0, per_key_limit=15, global_limit=60
        )
        self._inflight_lock = asyncio.Lock()
        self._inflight_by_ip: dict[str, int] = {}
        self._inflight_by_user: dict[str, int] = {}
        self._inflight_by_pair: dict[str, int] = {}
        self._inflight_global: int = 0
        self._in_flight_vault_refs: set[str] = set()
        self._hf_transport: Any = None
        self._studio_key_lock = asyncio.Lock()
        self._studio_key_tasks: set[asyncio.Task[None]] = set()
        self._ephemeral_studio_key_mem: tuple[str, str] | None = None

    def _get_altcha_hmac_key(self) -> bytes:
        if self._altcha_key_cache is None:
            vault = self.vault or CredentialVault(
                self.settings.vault_dir,
                self.settings.master_key_path,
                self.settings.run_root,
            )
            self._altcha_key_cache = AltchaCrypto.derive_hmac_key(vault.ensure_master_key())
        return self._altcha_key_cache

    @staticmethod
    def _delete_setup_token_file(token_path: Path) -> None:
        try:
            if token_path.exists() and not token_path.is_symlink():
                size = token_path.stat().st_size
                if size > 0:
                    with token_path.open("r+b") as fp:
                        fp.write(b"\x00" * size)
                        fp.flush()
            token_path.unlink(missing_ok=True)
        except OSError:
            pass

    @staticmethod
    def _load_or_create_setup_token(token_path: Path) -> tuple[str, bool]:
        token_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(token_path.parent, 0o700)
        if token_path.is_symlink():
            raise RuntimeError(f"Refusing symlink for setup token file: {token_path}")
        new_token = AuthCrypto.generate_setup_token()
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            fd = os.open(token_path, flags, 0o600)
        except FileExistsError:
            read_flags = os.O_RDONLY | (os.O_NOFOLLOW if hasattr(os, "O_NOFOLLOW") else 0)
            rfd = os.open(token_path, read_flags)
            st = os.fstat(rfd)
            if (st.st_mode & 0o170000) != 0o100000:
                os.close(rfd)
                msg = f"Setup token path is not a regular file: {token_path}"
                raise RuntimeError(msg) from None
            with os.fdopen(rfd, "r", encoding="utf-8") as fp:
                existing = fp.read().strip()
            if not existing:
                raise RuntimeError(f"Setup token file is empty: {token_path}") from None
            os.chmod(token_path, 0o600)
            return existing, False
        try:
            os.write(fd, (new_token + "\n").encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        return new_token, True

    async def ensure_auth_bootstrap(self) -> None:
        """Apply optional one-time env admin bootstrap and manage one-time setup token."""
        env_user = (self.settings.admin_username or "").strip()
        env_pass = self.settings.admin_password or ""
        if bool(env_user) != bool(env_pass):
            raise ValueError(
                "Incomplete admin bootstrap configuration: both GPU_BOATS_ADMIN_USERNAME "
                "and GPU_BOATS_ADMIN_PASSWORD must be provided together"
            )

        user_count = await self.storage.count_users()
        if user_count == 0 and env_user and env_pass:
            clean_user = AuthCrypto.validate_username(env_user)
            AuthCrypto.validate_password(env_pass)
            pw_hash = await AuthCrypto.hash_password_async(env_pass, pool=self._password_pool)
            try:
                await self.storage.atomic_create_initial_admin(
                    username=clean_user,
                    display_name=clean_user,
                    password_hash=pw_hash,
                )
                logger.info(
                    "Created initial administrator '%s' from one-time environment bootstrap",
                    clean_user,
                )
            except SetupAlreadyCompletedError:
                pass
            self._setup_token = None
            self._delete_setup_token_file(self.settings.setup_token_path)
            return

        if user_count > 0:
            if env_user and env_pass:
                logger.info(
                    "Users already exist; ignoring GPU_BOATS_ADMIN_* bootstrap environment values"
                )
            self._setup_token = None
            self._delete_setup_token_file(self.settings.setup_token_path)
            return

        token, created = self._load_or_create_setup_token(self.settings.setup_token_path)
        self._setup_token = token
        logger.warning(
            "Initial admin setup required (%s). One-time setup token saved (mode 0600) at %s. "
            "Read this file directly on the host/container to complete initial setup.",
            "new token generated" if created else "reusing existing token",
            self.settings.setup_token_path,
        )

    @property
    def active_setup_token(self) -> str | None:
        return self._setup_token

    def shutdown_auth_resources(self) -> None:
        for task in list(self._studio_key_tasks):
            task.cancel()
        self._studio_key_tasks.clear()
        self._password_pool.shutdown()

    def _require_endpoints(self) -> EndpointManager:
        if self.endpoints is None:
            raise ServiceError(
                "ENDPOINTS_UNAVAILABLE",
                "Model endpoint manager is not initialized",
                status_code=503,
            )
        return self.endpoints

    async def _assert_endpoint_allowed(self, ep: ModelEndpointRecord) -> None:
        if self.settings.gpu_kill_switch and ep.accelerator != "CPU":
            raise ServiceError(
                "GPU_KILL_SWITCH_ACTIVE",
                "GPU kill switch is enabled; endpoint cannot provision GPU",
                status_code=503,
            )
        acc = await self.storage.get_account(ep.account_id)
        if acc is None:
            raise ServiceError("NOT_FOUND", f"Account '{ep.account_id}' not found", status_code=404)
        if acc.status != AccountStatus.ACTIVE:
            raise ServiceError(
                "ACCOUNT_NOT_ACTIVE",
                f"Account '{acc.id}' is in status '{acc.status.value}'",
                status_code=409,
            )
        prov = self._resolve_provider(acc.provider)
        caps = prov.capabilities()
        if not (caps.supports_endpoints and caps.supports_persistent_background_process):
            raise ServiceError(
                "PROVIDER_ENDPOINTS_UNSUPPORTED",
                f"Provider '{acc.provider}' does not support Scale-to-Zero model endpoints",
                status_code=400,
            )
        import time as _time

        today = _time.strftime("%Y-%m-%d", _time.gmtime())
        used_today = ep.daily_estimated_cu if ep.daily_cu_date >= today else 0.0
        if ep.state != "warm" and used_today >= ep.max_daily_cu:
            raise ServiceError(
                "BUDGET_EXCEEDED",
                f"Endpoint '{ep.id}' reached daily CU cap "
                f"({used_today:.2f}/{ep.max_daily_cu:.2f} CU)",
                status_code=422,
            )

    async def preflight_endpoint(
        self, req: EndpointPreflightRequest
    ) -> EndpointPreflightResponse:
        hf_transport = getattr(self, "_hf_transport", None)
        return await preflight_endpoint_model(req, transport=hf_transport)

    async def plan_endpoint_for_hardware(
        self, req: EndpointHardwarePlanRequest
    ) -> EndpointHardwarePlanResponse:
        hf_transport = getattr(self, "_hf_transport", None)
        try:
            return await self._require_endpoints().plan_endpoint_for_hardware(
                req, transport=hf_transport
            )
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def list_endpoints(self) -> list[ModelEndpointRecord]:
        return await self.storage.list_endpoints()

    async def get_endpoint(self, endpoint_id: str) -> ModelEndpointRecord:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        return ep

    @staticmethod
    def _principal_owner_id(principal: AuthPrincipal | None) -> str | None:
        if principal is None:
            return None
        if principal.user is not None:
            return principal.user.id
        if principal.kind == "api_key":
            return f"api_key:{principal.api_key_id or 'bootstrap'}"
        return f"session:{principal.session_id or 'unknown'}"

    @staticmethod
    def _validate_endpoint_tiers(
        *,
        provider_name: str,
        caps: Any,
        capability: str,
        target_engine: str,
        target_acc: str,
        target_quant: str,
        fallback_tiers: list[Any],
    ) -> list[str]:
        """Validate primary + every fallback tier against provider caps, capability, and quant."""
        from gpu_boats.models import AcceleratorTierSpec

        selectable: list[AcceleratorTierSpec] = (
            list(fallback_tiers)
            if fallback_tiers
            else [AcceleratorTierSpec(accelerator=target_acc, high_mem=False)]
        )
        # Always validate primary accelerator as well (even when fallback overrides order)
        all_checks: list[AcceleratorTierSpec] = [
            AcceleratorTierSpec(accelerator=target_acc, high_mem=False),
            *selectable,
        ]
        distinct_accs: list[str] = []
        for tier in all_checks:
            acc = tier.accelerator.upper()
            if acc not in caps.accelerators:
                raise ServiceError(
                    "UNSUPPORTED_ACCELERATOR",
                    f"Accelerator '{acc}' is not supported by provider '{provider_name}'",
                    status_code=422,
                )
            if capability == "image" and acc == "CPU":
                raise ServiceError(
                    "UNSUPPORTED_ACCELERATOR",
                    "Image endpoints require a GPU accelerator and cannot use CPU",
                    status_code=422,
                )
            if tier.high_mem and not getattr(caps, "supports_high_mem", False):
                raise ServiceError(
                    "UNSUPPORTED_HIGH_MEM",
                    f"Provider '{provider_name}' does not support high-memory GPU allocation "
                    f"for tier '{acc}'",
                    status_code=422,
                )
            try:
                get_cu_rate_per_hour(acc)
            except ValueError as exc:
                raise ServiceError("UNSUPPORTED_ACCELERATOR", str(exc), status_code=422) from exc
            if target_engine not in ("llamacpp", "comfyui") and capability != "image":
                try:
                    validate_accelerator_quantization(acc, target_quant)
                except ValueError as exc:
                    raise ServiceError(
                        "UNSUPPORTED_QUANTIZATION", str(exc), status_code=422
                    ) from exc
            if acc not in distinct_accs:
                distinct_accs.append(acc)
        return distinct_accs

    async def create_endpoint(self, req: CreateEndpointRequest) -> ModelEndpointRecord:
        acc = await self.storage.get_account(req.account_id)
        if acc is None:
            raise ServiceError(
                "NOT_FOUND", f"Account '{req.account_id}' not found", status_code=404
            )
        prov = self._resolve_provider(acc.provider)
        caps = prov.capabilities()
        if not (caps.supports_endpoints and caps.supports_persistent_background_process):
            raise ServiceError(
                "PROVIDER_ENDPOINTS_UNSUPPORTED",
                f"Provider '{acc.provider}' does not support model endpoints "
                "(requires persistent background process support)",
                status_code=400,
            )
        distinct_accs = self._validate_endpoint_tiers(
            provider_name=acc.provider,
            caps=caps,
            capability=req.capability,
            target_engine=req.engine,
            target_acc=req.accelerator,
            target_quant=req.quantization,
            fallback_tiers=req.accelerator_fallback or [],
        )

        from typing import cast

        from gpu_boats.models import (
            EndpointEngine,
            normalize_engine_config,
            strip_server_integrity_keys,
        )

        resolved_engine: EndpointEngine = (
            "comfyui" if req.capability == "image" and req.engine == "auto" else req.engine
        )
        resolved_model_file = req.model_file
        resolved_revision = req.model_revision
        resolved_max_model_len = req.max_model_len
        resolved_engine_config = normalize_engine_config(req.engine_config, engine=req.engine)

        hf_transport = getattr(self, "_hf_transport", None)
        tier_hm_map = {
            t.accelerator.upper(): t.high_mem for t in (req.accelerator_fallback or [])
        }
        is_studio_sentinel = (
            req.capability == "image"
            and req.model_name.strip().lower() == STUDIO_RUNTIME_MODEL_SENTINEL
        )
        if not is_studio_sentinel and (
            self.settings.provider_mode != "mock" or hf_transport is not None
        ):
            pf = await preflight_endpoint_model(
                EndpointPreflightRequest(
                    model_name=req.model_name,
                    model_revision=req.model_revision,
                    model_file=req.model_file,
                    capability=req.capability,
                    accelerator=req.accelerator,
                    candidate_accelerators=distinct_accs,
                    high_mem=tier_hm_map.get(req.accelerator.upper(), False),
                    quantization=req.quantization,
                    engine=req.engine,
                    max_model_len=req.max_model_len,
                    engine_config=req.engine_config,
                    fetch_hf=True,
                ),
                transport=hf_transport,
            )
            matrix_by_acc = {item.accelerator.upper(): item for item in pf.accelerator_matrix}
            primary_acc = req.accelerator.upper()
            primary_entry = matrix_by_acc.get(primary_acc)
            # Strategy 2A: on multi-GPU ladders, context-only overflow on the primary tier is
            # handled via adaptive clamping when the matrix confirms weights + min_ctx fit.
            allow_primary_ctx_clamp = bool(
                req.capability == "llm"
                and len(distinct_accs) > 1
                and primary_entry is not None
                and primary_entry.status != "incompatible"
                and primary_entry.primary_issue_code == "CONTEXT_ADAPTIVE_CLAMP"
            )
            effective_blockers = [
                b for b in pf.blockers if not (allow_primary_ctx_clamp and b.code == "OOM")
            ]
            if effective_blockers:
                first = effective_blockers[0]
                detail = "; ".join(b.message for b in effective_blockers)
                raise ServiceError(first.code, detail, status_code=422)
            if pf.risks and not req.allow_risky_deploy:
                detail = "; ".join(r.message for r in pf.risks)
                raise ServiceError(
                    "RISKY_DEPLOYMENT_CONFIRMATION_REQUIRED",
                    f"{detail} (Pass allow_risky_deploy=true to opt into trial deployment.)",
                    status_code=422,
                )
            if req.engine == "auto" and pf.resolved_engine in (
                "vllm",
                "llamacpp",
                "strata",
                "magnitude",
                "comfyui",
            ):
                resolved_engine = cast(EndpointEngine, pf.resolved_engine)

            # Validate EVERY tier (including primary) using the single-probe matrix (Strategy 2A:
            # reject hard blockers, record per-tier safe max_model_len caps for offline clamp).
            tier_max_model_lens: dict[str, int] = {}
            if matrix_by_acc and all(acc_k in matrix_by_acc for acc_k in distinct_accs):
                for fb_acc in distinct_accs:
                    entry = matrix_by_acc[fb_acc]
                    tier_prefix = "" if fb_acc == primary_acc else f"Fallback tier '{fb_acc}': "
                    if entry.status == "incompatible":
                        raise ServiceError(
                            entry.primary_issue_code or "OOM",
                            f"{tier_prefix}"
                            f"{entry.primary_issue_message or 'Incompatible GPU tier'}",
                            status_code=422,
                        )
                    if entry.status == "risky" and not req.allow_risky_deploy:
                        raise ServiceError(
                            "RISKY_DEPLOYMENT_CONFIRMATION_REQUIRED",
                            f"{tier_prefix}"
                            f"{entry.primary_issue_message or 'Trial deploy risk'} "
                            "(Pass allow_risky_deploy=true to opt into trial deployment.)",
                            status_code=422,
                        )
                    if req.capability == "llm" and entry.recommended_max_model_len is not None:
                        tier_max_model_lens[fb_acc] = entry.recommended_max_model_len
            else:
                for fb_acc in distinct_accs:
                    if fb_acc == req.accelerator.upper():
                        continue
                    fb_pf = await preflight_endpoint_model(
                        EndpointPreflightRequest(
                            model_name=req.model_name,
                            model_revision=req.model_revision,
                            model_file=req.model_file,
                            capability=req.capability,
                            accelerator=fb_acc,
                            high_mem=tier_hm_map.get(fb_acc, False),
                            quantization=req.quantization,
                            engine=resolved_engine,
                            max_model_len=req.max_model_len,
                            engine_config=req.engine_config,
                            fetch_hf=True,
                        ),
                        transport=hf_transport,
                    )
                    if fb_pf.blockers:
                        first = fb_pf.blockers[0]
                        detail = "; ".join(b.message for b in fb_pf.blockers)
                        raise ServiceError(
                            first.code, f"Fallback tier '{fb_acc}': {detail}", status_code=422
                        )
                    if fb_pf.risks and not req.allow_risky_deploy:
                        detail = "; ".join(r.message for r in fb_pf.risks)
                        raise ServiceError(
                            "RISKY_DEPLOYMENT_CONFIRMATION_REQUIRED",
                            f"Fallback tier '{fb_acc}': {detail} "
                            "(Pass allow_risky_deploy=true to opt into trial deployment.)",
                            status_code=422,
                        )
            if resolved_engine == "llamacpp":
                if pf.selected_model_file or pf.recommended_model_file:
                    resolved_model_file = pf.selected_model_file or pf.recommended_model_file
                if pf.detected_revision:
                    resolved_revision = pf.detected_revision
                op_cfg = strip_server_integrity_keys(req.engine_config)
                merged_cfg = {**op_cfg, **(pf.recommended_engine_config or {})}
                if tier_max_model_lens:
                    merged_cfg["tier_max_model_lens"] = tier_max_model_lens
                resolved_engine_config = normalize_engine_config(
                    merged_cfg, engine="llamacpp"
                )
            else:
                resolved_model_file = None
                op_cfg = strip_server_integrity_keys(req.engine_config)
                if tier_max_model_lens:
                    op_cfg["tier_max_model_lens"] = tier_max_model_lens
                resolved_engine_config = normalize_engine_config(
                    op_cfg, engine=resolved_engine
                )
            if resolved_max_model_len is None and pf.recommended_max_model_len is not None:
                resolved_max_model_len = pf.recommended_max_model_len

        existing = await self.storage.get_endpoint(req.id)
        if existing is not None:
            raise ServiceError("CONFLICT", f"Endpoint '{req.id}' already exists", status_code=409)
        return await self.storage.create_endpoint(
            endpoint_id=req.id,
            name=req.name,
            capability=req.capability,
            engine=resolved_engine,
            account_id=req.account_id,
            model_name=req.model_name,
            model_revision=resolved_revision,
            model_file=resolved_model_file,
            quantization=req.quantization,
            accelerator=req.accelerator,
            accelerator_fallback=req.accelerator_fallback,
            hunting_config=req.hunting_config,
            schedule_config=req.schedule_config,
            studio_managed=req.studio_managed,
            idle_ttl_seconds=req.idle_ttl_seconds,
            max_session_seconds=req.max_session_seconds,
            max_daily_cu=req.max_daily_cu,
            lifecycle_mode=req.lifecycle_mode,
            max_model_len=resolved_max_model_len,
            engine_config=resolved_engine_config or None,
        )

    @staticmethod
    def _service_error_from_endpoint(exc: EndpointError) -> ServiceError:
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after is not None else None
        return ServiceError(
            exc.error_code,
            exc.message,
            status_code=exc.status_code,
            retryable=exc.retry_after is not None or exc.status_code >= 500,
            headers=headers,
        )

    async def update_endpoint(
        self, endpoint_id: str, req: UpdateEndpointRequest
    ) -> ModelEndpointRecord:
        runtime_bound_fields = {
            "model_name",
            "model_revision",
            "model_file",
            "quantization",
            "accelerator",
            "accelerator_fallback",
            "hunting_config",
            "engine",
            "max_model_len",
            "engine_config",
        }
        runtime_changed = bool(req.model_fields_set & runtime_bound_fields)
        hf_transport = getattr(self, "_hf_transport", None)

        async def _validate_under_lock(ep: ModelEndpointRecord) -> dict[str, Any]:
            from typing import cast

            from gpu_boats.models import (
                EndpointEngine,
                EndpointQuantization,
                normalize_engine_config,
                strip_server_integrity_keys,
            )

            target_acc = req.accelerator or ep.accelerator
            target_quant = req.quantization or ep.quantization
            model_changed = (
                "model_name" in req.model_fields_set
                and req.model_name is not None
                and req.model_name != ep.model_name
            )
            target_model = req.model_name or ep.model_name
            target_engine: EndpointEngine = req.engine or ep.engine
            switching_away_from_llama = (
                ep.engine == "llamacpp" and target_engine != "llamacpp"
            )
            if "model_revision" in req.model_fields_set:
                target_rev = req.model_revision
            elif model_changed or switching_away_from_llama:
                target_rev = None
            else:
                target_rev = ep.model_revision
            if "model_file" in req.model_fields_set:
                target_file = req.model_file
            elif model_changed or switching_away_from_llama:
                target_file = None
            else:
                target_file = ep.model_file
            target_max_len = (
                req.max_model_len if "max_model_len" in req.model_fields_set else ep.max_model_len
            )
            if "engine_config" in req.model_fields_set:
                target_cfg = (
                    strip_server_integrity_keys(req.engine_config)
                    if req.engine_config is not None
                    else None
                )
            elif switching_away_from_llama or model_changed:
                target_cfg = None
            else:
                target_cfg = (
                    strip_server_integrity_keys(ep.engine_config)
                    if ep.engine_config
                    else None
                )

            acc = await self.storage.get_account(ep.account_id)
            if acc is None:
                raise ServiceError(
                    "NOT_FOUND", f"Account '{ep.account_id}' not found", status_code=404
                )
            prov = self._resolve_provider(acc.provider)
            caps = prov.capabilities()
            effective_fallback = (
                req.accelerator_fallback
                if "accelerator_fallback" in req.model_fields_set
                else ep.accelerator_fallback
            ) or []
            distinct_accs = self._validate_endpoint_tiers(
                provider_name=acc.provider,
                caps=caps,
                capability=ep.capability,
                target_engine=target_engine,
                target_acc=target_acc,
                target_quant=target_quant,
                fallback_tiers=effective_fallback,
            )

            overrides: dict[str, Any] = {}
            if switching_away_from_llama or model_changed:
                if "model_file" not in req.model_fields_set and ep.model_file is not None:
                    overrides["model_file"] = None
                    overrides["set_model_file"] = True
                if "model_revision" not in req.model_fields_set and ep.model_revision is not None:
                    overrides["model_revision"] = None
                    overrides["set_model_revision"] = True
                if "engine_config" not in req.model_fields_set and ep.engine_config:
                    overrides["engine_config"] = {}
                    overrides["set_engine_config"] = True
            is_update_studio_sentinel = (
                ep.capability == "image"
                and target_model.strip().lower() == STUDIO_RUNTIME_MODEL_SENTINEL
            )
            fb_hm_map = {t.accelerator.upper(): t.high_mem for t in effective_fallback}
            if (
                runtime_changed
                and not is_update_studio_sentinel
                and (self.settings.provider_mode != "mock" or hf_transport is not None)
            ):
                try:
                    pf_req = EndpointPreflightRequest(
                        model_name=target_model,
                        model_revision=target_rev,
                        model_file=target_file,
                        capability=ep.capability,
                        accelerator=target_acc,
                        candidate_accelerators=distinct_accs,
                        high_mem=fb_hm_map.get(target_acc.upper(), False),
                        quantization=cast(EndpointQuantization, target_quant),
                        engine=target_engine,
                        max_model_len=target_max_len,
                        engine_config=target_cfg,
                        fetch_hf=True,
                    )
                except ValueError as exc:
                    raise ServiceError("INVALID_REQUEST", str(exc), status_code=422) from exc
                pf = await preflight_endpoint_model(pf_req, transport=hf_transport)
                matrix_by_acc = {item.accelerator.upper(): item for item in pf.accelerator_matrix}
                primary_acc = target_acc.upper()
                primary_entry = matrix_by_acc.get(primary_acc)
                allow_primary_ctx_clamp = bool(
                    ep.capability == "llm"
                    and len(distinct_accs) > 1
                    and primary_entry is not None
                    and primary_entry.status != "incompatible"
                    and primary_entry.primary_issue_code == "CONTEXT_ADAPTIVE_CLAMP"
                )
                effective_blockers = [
                    b for b in pf.blockers if not (allow_primary_ctx_clamp and b.code == "OOM")
                ]
                if effective_blockers:
                    first = effective_blockers[0]
                    detail = "; ".join(b.message for b in effective_blockers)
                    raise ServiceError(first.code, detail, status_code=422)
                if pf.risks and not req.allow_risky_deploy:
                    detail = "; ".join(r.message for r in pf.risks)
                    raise ServiceError(
                        "RISKY_DEPLOYMENT_CONFIRMATION_REQUIRED",
                        f"{detail} (Pass allow_risky_deploy=true to opt into trial deployment.)",
                        status_code=422,
                    )
                if target_engine == "auto" and pf.resolved_engine in (
                    "vllm",
                    "llamacpp",
                    "strata",
                    "magnitude",
                    "comfyui",
                ):
                    overrides["engine"] = cast(EndpointEngine, pf.resolved_engine)
                    target_engine = cast(EndpointEngine, pf.resolved_engine)

                tier_max_model_lens: dict[str, int] = {}
                if matrix_by_acc and all(acc_k in matrix_by_acc for acc_k in distinct_accs):
                    for fb_acc in distinct_accs:
                        entry = matrix_by_acc[fb_acc]
                        tier_prefix = "" if fb_acc == primary_acc else f"Fallback tier '{fb_acc}': "
                        if entry.status == "incompatible":
                            raise ServiceError(
                                entry.primary_issue_code or "OOM",
                                f"{tier_prefix}"
                                f"{entry.primary_issue_message or 'Incompatible GPU tier'}",
                                status_code=422,
                            )
                        if entry.status == "risky" and not req.allow_risky_deploy:
                            raise ServiceError(
                                "RISKY_DEPLOYMENT_CONFIRMATION_REQUIRED",
                                f"{tier_prefix}"
                                f"{entry.primary_issue_message or 'Trial deploy risk'} "
                                "(Pass allow_risky_deploy=true to opt into trial deployment.)",
                                status_code=422,
                            )
                        if ep.capability == "llm" and entry.recommended_max_model_len is not None:
                            tier_max_model_lens[fb_acc] = entry.recommended_max_model_len
                else:
                    for fb_acc in distinct_accs:
                        if fb_acc == target_acc.upper():
                            continue
                        try:
                            fb_req = EndpointPreflightRequest(
                                model_name=target_model,
                                model_revision=target_rev,
                                model_file=target_file,
                                capability=ep.capability,
                                accelerator=fb_acc,
                                high_mem=fb_hm_map.get(fb_acc, False),
                                quantization=cast(EndpointQuantization, target_quant),
                                engine=target_engine,
                                max_model_len=target_max_len,
                                engine_config=target_cfg,
                                fetch_hf=True,
                            )
                        except ValueError as exc:
                            raise ServiceError(
                                "INVALID_REQUEST", str(exc), status_code=422
                            ) from exc
                        fb_pf = await preflight_endpoint_model(fb_req, transport=hf_transport)
                        if fb_pf.blockers:
                            first = fb_pf.blockers[0]
                            detail = "; ".join(b.message for b in fb_pf.blockers)
                            raise ServiceError(
                                first.code,
                                f"Fallback tier '{fb_acc}': {detail}",
                                status_code=422,
                            )
                        if fb_pf.risks and not req.allow_risky_deploy:
                            detail = "; ".join(r.message for r in fb_pf.risks)
                            raise ServiceError(
                                "RISKY_DEPLOYMENT_CONFIRMATION_REQUIRED",
                                f"Fallback tier '{fb_acc}': {detail} "
                                "(Pass allow_risky_deploy=true to opt into trial deployment.)",
                                status_code=422,
                            )
                existing_caps_raw = (ep.engine_config or {}).get("tier_max_model_lens")
                existing_tier_caps: dict[str, int] = (
                    {
                        str(k).upper(): int(v)
                        for k, v in existing_caps_raw.items()
                        if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
                    }
                    if isinstance(existing_caps_raw, dict)
                    else {}
                )
                model_sizing_unchanged = (
                    target_model == ep.model_name
                    and target_rev == ep.model_revision
                    and target_file == ep.model_file
                    and target_quant == ep.quantization
                    and target_engine == ep.engine
                    and target_max_len == ep.max_model_len
                    and strip_server_integrity_keys(target_cfg)
                    == strip_server_integrity_keys(ep.engine_config)
                )
                effective_tier_caps = dict(tier_max_model_lens)
                if not effective_tier_caps and existing_tier_caps and model_sizing_unchanged:
                    effective_tier_caps = {
                        k: v for k, v in existing_tier_caps.items() if k in set(distinct_accs)
                    }

                if target_engine == "llamacpp":
                    canon_file = pf.selected_model_file or pf.recommended_model_file
                    if canon_file:
                        overrides["model_file"] = canon_file
                        overrides["set_model_file"] = True
                    if pf.detected_revision:
                        overrides["model_revision"] = pf.detected_revision
                        overrides["set_model_revision"] = True
                    if pf.recommended_engine_config or effective_tier_caps:
                        op_cfg = strip_server_integrity_keys(target_cfg)
                        merged = {**op_cfg, **(pf.recommended_engine_config or {})}
                        if effective_tier_caps:
                            merged["tier_max_model_lens"] = effective_tier_caps
                        overrides["engine_config"] = normalize_engine_config(
                            merged, engine="llamacpp"
                        )
                        overrides["set_engine_config"] = True
                else:
                    if ep.model_file is not None or target_file is not None:
                        overrides["model_file"] = None
                        overrides["set_model_file"] = True
                    op_cfg = strip_server_integrity_keys(target_cfg)
                    if effective_tier_caps:
                        op_cfg["tier_max_model_lens"] = effective_tier_caps
                        overrides["engine_config"] = normalize_engine_config(
                            op_cfg, engine=target_engine
                        )
                        overrides["set_engine_config"] = True
                    elif switching_away_from_llama or (
                        "engine_config" in req.model_fields_set and target_cfg is None
                    ):
                        overrides["engine_config"] = {}
                        overrides["set_engine_config"] = True
                # Preserve explicit operator max_model_len across unrelated PATCHes;
                # auto-populate recommendation only when no explicit cap is set or cleared to None.
                if "max_model_len" in req.model_fields_set:
                    if req.max_model_len is None and pf.recommended_max_model_len is not None:
                        overrides["max_model_len"] = pf.recommended_max_model_len
                        overrides["set_max_model_len"] = True
                elif ep.max_model_len is None and pf.recommended_max_model_len is not None:
                    overrides["max_model_len"] = pf.recommended_max_model_len
                    overrides["set_max_model_len"] = True
            return overrides

        try:
            return await self._require_endpoints().update_endpoint(
                endpoint_id,
                req,
                validator=_validate_under_lock,
            )
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def delete_endpoint(self, endpoint_id: str) -> None:
        mgr = self._require_endpoints()
        try:
            await mgr.delete_endpoint(endpoint_id)
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def wake_endpoint(
        self, endpoint_id: str, *, wait: bool = True
    ) -> ModelEndpointRecord:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        await self._assert_endpoint_allowed(ep)
        try:
            return await self._require_endpoints().wake(endpoint_id, wait=wait)
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def get_endpoint_runtime_logs(
        self, endpoint_id: str, *, tail: int = 120, refresh_remote: bool = False
    ) -> EndpointRuntimeLogsResponse:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        return await self._require_endpoints().get_endpoint_runtime_logs(
            ep, tail=tail, refresh_remote=refresh_remote
        )

    async def sleep_endpoint(
        self, endpoint_id: str, *, detach_only: bool = False
    ) -> ModelEndpointRecord:
        try:
            return await self._require_endpoints().sleep(endpoint_id, detach_only=detach_only)
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def list_account_remote_sessions(
        self, account_id: str, *, endpoint_id: str | None = None
    ) -> list[RemoteSessionInfo]:
        try:
            return await self._require_endpoints().list_remote_sessions(
                account_id, endpoint_id=endpoint_id
            )
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def probe_account_remote_session_hardware(
        self, account_id: str, remote_endpoint_id: str
    ) -> RemoteSessionHardwareProbeResponse:
        try:
            return await self._require_endpoints().probe_remote_session_hardware(
                account_id, remote_endpoint_id
            )
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def adopt_endpoint(
        self,
        endpoint_id: str,
        req: AdoptEndpointRequest,
        *,
        wait: bool = False,
    ) -> ModelEndpointRecord:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        try:
            return await self._require_endpoints().adopt_endpoint(
                endpoint_id, req.remote_endpoint_id, wait=wait
            )
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def confirm_endpoint_stopped(
        self,
        endpoint_id: str,
        *,
        note: str,
        principal: AuthPrincipal | None = None,
    ) -> ModelEndpointRecord:
        """Admin-audited escape hatch for an endpoint stuck in error/stopping (Pi P1-1)."""
        if principal is not None and not principal.has_scope("admin"):
            raise ServiceError(
                "FORBIDDEN",
                "Manually acknowledging a stopped endpoint requires admin scope",
                status_code=403,
            )
        try:
            return await self._require_endpoints().acknowledge_stopped(
                endpoint_id, note=note
            )
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def get_endpoint_models(self, endpoint_id: str) -> EndpointModelsResponse:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        if ep.capability == "image":
            acc_hint = ep.active_accelerator or ep.accelerator
            catalog = await self.list_media_models(accelerator=acc_hint)
            created_s = max(0, ep.created_at // 1000)
            return EndpointModelsResponse(
                data=[
                    EndpointModelItem(id=str(item["id"]), created=created_s)
                    for item in catalog
                    if item.get("accelerator_fit") != "incompatible"
                ]
            )
        eff_ctx = resolve_effective_max_model_len(ep)
        return EndpointModelsResponse(
            data=[
                EndpointModelItem(
                    id=ep.model_name,
                    created=max(0, ep.created_at // 1000),
                    max_model_len=eff_ctx,
                    active_accelerator=ep.active_accelerator,
                    state=ep.state,
                )
            ]
        )

    # --- Decoupled Media Studio Compute Engine Runtime ---

    async def _resolve_studio_runtime_endpoint(self) -> ModelEndpointRecord | None:
        all_eps = await self.storage.list_endpoints()
        managed = [e for e in all_eps if e.capability == "image" and e.studio_managed]
        if managed:
            return managed[0]
        image_eps = [e for e in all_eps if e.capability == "image"]
        if image_eps:
            return image_eps[0]
        return None

    def _endpoint_to_studio_runtime(
        self, ep: ModelEndpointRecord | None
    ) -> MediaStudioRuntimeResponse:
        if ep is None:
            return MediaStudioRuntimeResponse(configured=False)
        next_ts, next_label = compute_next_schedule_run(ep.schedule_config)
        eng_cfg = ep.engine_config or {}
        raw_pw = eng_cfg.get("prewarm_model_id")
        pw_model_id = (
            str(raw_pw).strip().lower()
            if isinstance(raw_pw, str) and raw_pw.strip()
            else None
        )
        pw_load_vram = bool(eng_cfg.get("prewarm_load_vram", False)) and pw_model_id is not None
        deploy_stage: str | None = None
        deploy_stage_detail: str | None = None
        prewarm_status: PrewarmProgressSnapshot | None = None
        if self.endpoints is not None:
            deploy_stage, deploy_stage_detail, prewarm_status = (
                self.endpoints.get_endpoint_live_status(ep)
            )
        return MediaStudioRuntimeResponse(
            configured=True,
            runtime_id=ep.id,
            name=ep.name,
            account_id=ep.account_id,
            state=ep.state,
            accelerator=ep.accelerator,
            active_accelerator=ep.active_accelerator,
            active_high_mem=ep.active_high_mem,
            adopted_external=ep.adopted_external,
            accelerator_fallback=list(ep.accelerator_fallback),
            hunting_config=ep.hunting_config,
            hunting_started_at=ep.hunting_started_at,
            hunting_attempts=ep.hunting_attempts,
            next_hunt_at=ep.next_hunt_at,
            hunting_status_detail=ep.hunting_status_detail,
            pause_reason=ep.pause_reason,
            last_error=ep.last_error,
            daily_estimated_cu=ep.daily_estimated_cu,
            max_daily_cu=ep.max_daily_cu,
            idle_ttl_seconds=ep.idle_ttl_seconds,
            max_session_seconds=ep.max_session_seconds,
            warmed_at=ep.warmed_at,
            last_invoked_at=ep.last_invoked_at,
            schedule_config=ep.schedule_config,
            next_schedule_run_at=next_ts,
            next_schedule_label=next_label,
            prewarm_model_id=pw_model_id,
            prewarm_load_vram=pw_load_vram,
            deploy_stage=deploy_stage,
            deploy_stage_detail=deploy_stage_detail,
            prewarm_status=prewarm_status,
        )

    async def get_media_studio_runtime(self) -> MediaStudioRuntimeResponse:
        ep = await self._resolve_studio_runtime_endpoint()
        return self._endpoint_to_studio_runtime(ep)

    async def get_media_studio_runtime_logs(
        self, *, tail: int = 120, refresh_remote: bool = False
    ) -> MediaStudioRuntimeLogsResponse:
        ep = await self._resolve_studio_runtime_endpoint()
        if self.endpoints is None or ep is None:
            return MediaStudioRuntimeLogsResponse(configured=False)
        return await self.endpoints.get_endpoint_runtime_logs(
            ep, tail=tail, refresh_remote=refresh_remote
        )

    async def get_telegram_notification_config(self) -> TelegramNotificationConfig:
        return await self.telegram.get_config()

    async def update_telegram_notification_config(
        self, req: UpdateTelegramNotificationRequest
    ) -> TelegramNotificationConfig:
        if req.bot_token and self.vault is None:
            raise ServiceError(
                "VAULT_UNAVAILABLE",
                "Credential vault is unavailable; cannot encrypt Telegram bot token",
                status_code=503,
            )
        return await self.telegram.update_config(req)

    async def test_telegram_notification(self) -> TelegramTestResponse:
        return await self.telegram.send_test()

    async def upsert_media_studio_runtime(
        self, req: UpsertMediaStudioRuntimeRequest
    ) -> MediaStudioRuntimeResponse:
        ep = await self._resolve_studio_runtime_endpoint()
        primary_acc = req.accelerator_fallback[0].accelerator.upper()
        target_account_id = req.account_id or (ep.account_id if ep is not None else None)
        if not target_account_id:
            accounts = await self.storage.list_accounts()
            for candidate in accounts:
                if candidate.status != AccountStatus.ACTIVE:
                    continue
                if not self.providers.has(candidate.provider):
                    continue
                caps = self.providers.get(candidate.provider).capabilities()
                gpu_accs = [a for a in caps.accelerators if a.upper() != "CPU"]
                if (
                    caps.supports_endpoints
                    and caps.supports_persistent_background_process
                    and gpu_accs
                ):
                    target_account_id = candidate.id
                    break
        if not target_account_id:
            raise ServiceError(
                "NO_GPU_ACCOUNT",
                "No active GPU endpoint-capable account available; connect an account first",
                status_code=400,
            )

        acc = await self.storage.get_account(target_account_id)
        if acc is None:
            raise ServiceError(
                "NOT_FOUND", f"Account '{target_account_id}' not found", status_code=404
            )
        prov = self._resolve_provider(acc.provider)
        caps = prov.capabilities()
        if not (caps.supports_endpoints and caps.supports_persistent_background_process):
            raise ServiceError(
                "PROVIDER_ENDPOINTS_UNSUPPORTED",
                f"Provider '{acc.provider}' does not support persistent GPU runtimes",
                status_code=400,
            )
        self._validate_endpoint_tiers(
            provider_name=acc.provider,
            caps=caps,
            capability="image",
            target_engine="comfyui",
            target_acc=primary_acc,
            target_quant="auto",
            fallback_tiers=req.accelerator_fallback,
        )

        # Validate optional auto-prewarm model ID against built-in presets or custom catalog
        resolved_prewarm_id: str | None = None
        if req.prewarm_model_id:
            mgr = self._require_endpoints()
            if await mgr.resolve_media_preset(req.prewarm_model_id) is None:
                raise ServiceError(
                    "INVALID_PREWARM_MODEL",
                    f"Prewarm model '{req.prewarm_model_id}' not found in catalog",
                    status_code=422,
                )
            resolved_prewarm_id = req.prewarm_model_id

        # Ensure max_session_seconds is at least idle_ttl_seconds when idle_ttl_seconds > 0
        eff_max_session = max(req.max_session_seconds, req.idle_ttl_seconds)
        if ep is None:
            runtime_id = "media-studio-runtime"
            if await self.storage.get_endpoint(runtime_id) is not None:
                runtime_id = f"media-studio-{secrets.token_hex(3)}"
            init_engine_cfg: dict[str, Any] = {}
            if resolved_prewarm_id:
                init_engine_cfg["prewarm_model_id"] = resolved_prewarm_id
                init_engine_cfg["prewarm_load_vram"] = bool(req.prewarm_load_vram)
            created = await self.storage.create_endpoint(
                endpoint_id=runtime_id,
                name=(req.name or "创意工坊算力引擎").strip(),
                capability="image",
                engine="comfyui",
                account_id=target_account_id,
                model_name=STUDIO_RUNTIME_MODEL_SENTINEL,
                model_revision=None,
                model_file=None,
                quantization="auto",
                accelerator=primary_acc,
                accelerator_fallback=req.accelerator_fallback,
                hunting_config=req.hunting_config,
                schedule_config=req.schedule_config,
                studio_managed=True,
                engine_config=init_engine_cfg or None,
                idle_ttl_seconds=req.idle_ttl_seconds,
                max_session_seconds=eff_max_session,
                max_daily_cu=req.max_daily_cu,
                lifecycle_mode="scale_to_zero",
            )
            return self._endpoint_to_studio_runtime(created)

        mgr = self._require_endpoints()
        async with mgr._lock_for(ep.id):
            fresh = await self.storage.get_endpoint(ep.id)
            if fresh is None:
                raise ServiceError("NOT_FOUND", "Studio runtime no longer exists", status_code=404)
            is_sleeping = fresh.state == "sleeping"
            changing_hw = (
                target_account_id != fresh.account_id
                or primary_acc != fresh.accelerator.upper()
                or [t.model_dump() for t in req.accelerator_fallback]
                != [t.model_dump() for t in fresh.accelerator_fallback]
                or req.hunting_config.model_dump() != fresh.hunting_config.model_dump()
            )
            if changing_hw and not is_sleeping:
                raise ServiceError(
                    "ENDPOINT_NOT_SLEEPING",
                    "Sleep or cancel hunting before changing account, GPU ladder, or hunting rules",
                    status_code=409,
                )
            # Preserve existing last_triggered_key if time/tz/repeat unchanged
            eff_sched = req.schedule_config
            if (
                eff_sched is not None
                and fresh.schedule_config is not None
                and eff_sched.last_triggered_key is None
                and eff_sched.timezone == fresh.schedule_config.timezone
                and eff_sched.time_hhmm == fresh.schedule_config.time_hhmm
                and eff_sched.repeat == fresh.schedule_config.repeat
                and eff_sched.once_date == fresh.schedule_config.once_date
            ):
                eff_sched = eff_sched.model_copy(
                    update={"last_triggered_key": fresh.schedule_config.last_triggered_key}
                )
            next_engine_cfg = dict(fresh.engine_config or {})
            if resolved_prewarm_id:
                next_engine_cfg["prewarm_model_id"] = resolved_prewarm_id
                next_engine_cfg["prewarm_load_vram"] = bool(req.prewarm_load_vram)
            else:
                next_engine_cfg.pop("prewarm_model_id", None)
                next_engine_cfg.pop("prewarm_load_vram", None)
            updated = await self.storage.update_endpoint_config(
                fresh.id,
                name=req.name.strip() if req.name else None,
                account_id=target_account_id if is_sleeping else None,
                accelerator=primary_acc if is_sleeping else None,
                accelerator_fallback=req.accelerator_fallback if is_sleeping else None,
                set_accelerator_fallback=is_sleeping,
                hunting_config=req.hunting_config if is_sleeping else None,
                set_hunting_config=is_sleeping,
                schedule_config=eff_sched,
                set_schedule_config=True,
                studio_managed=True,
                model_name=STUDIO_RUNTIME_MODEL_SENTINEL if is_sleeping else None,
                engine_config=next_engine_cfg or None,
                set_engine_config=True,
                max_daily_cu=req.max_daily_cu,
                idle_ttl_seconds=req.idle_ttl_seconds,
                max_session_seconds=eff_max_session,
            )
            assert updated is not None
            return self._endpoint_to_studio_runtime(updated)

    async def wake_media_studio_runtime(self) -> MediaStudioRuntimeResponse:
        ep = await self._resolve_studio_runtime_endpoint()
        if ep is None:
            raise ServiceError(
                "STUDIO_RUNTIME_NOT_CONFIGURED",
                "Configure the Media Studio compute engine before waking a GPU",
                status_code=400,
            )
        woken = await self.wake_endpoint(ep.id)
        return self._endpoint_to_studio_runtime(woken)

    async def sleep_media_studio_runtime(
        self, *, detach_only: bool = False
    ) -> MediaStudioRuntimeResponse:
        ep = await self._resolve_studio_runtime_endpoint()
        if ep is None:
            return MediaStudioRuntimeResponse(configured=False)
        slept = await self.sleep_endpoint(ep.id, detach_only=detach_only)
        return self._endpoint_to_studio_runtime(slept)

    async def adopt_media_studio_runtime(
        self, req: AdoptEndpointRequest, *, wait: bool = False
    ) -> MediaStudioRuntimeResponse:
        ep = await self._resolve_studio_runtime_endpoint()
        if ep is None:
            raise ServiceError(
                "STUDIO_RUNTIME_NOT_CONFIGURED",
                "Configure the Media Studio compute engine before adopting a browser GPU",
                status_code=400,
            )
        adopted = await self.adopt_endpoint(ep.id, req, wait=wait)
        return self._endpoint_to_studio_runtime(adopted)

    # --- External OpenAI-Compatible Image API & Per-Deploy Random API Key ---

    def _studio_external_base_url(self, request_origin: str | None = None) -> str:
        origin = (self.settings.public_origin or request_origin or "").strip().rstrip("/")
        if not origin:
            origin = f"http://{self.settings.host}:{self.settings.port}"
        return f"{origin}/v1"

    async def _load_studio_external_api_meta(self) -> dict[str, Any]:
        raw = await self.storage.get_meta(STUDIO_EXTERNAL_API_META_KEY)
        data: dict[str, Any] = {}
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    data = parsed
            except json.JSONDecodeError:
                data = {}
        return {
            "enabled": bool(data.get("enabled", True)),
            "rotate_on_deploy": bool(data.get("rotate_on_deploy", True)),
            "revoke_on_sleep": bool(data.get("revoke_on_sleep", False)),
            "active_key_id": (
                str(data["active_key_id"]) if data.get("active_key_id") else None
            ),
            "active_key_prefix": (
                str(data["active_key_prefix"]) if data.get("active_key_prefix") else None
            ),
            "active_key_hash": (
                str(data["active_key_hash"]) if data.get("active_key_hash") else None
            ),
            "rotated_at": int(data["rotated_at"]) if data.get("rotated_at") else None,
            "rotation_reason": (
                str(data["rotation_reason"])
                if data.get("rotation_reason")
                in ("initial", "service_boot", "runtime_warm", "manual")
                else None
            ),
            "bound_runtime_id": (
                str(data["bound_runtime_id"]) if data.get("bound_runtime_id") else None
            ),
        }

    async def _save_studio_external_api_meta(self, meta: dict[str, Any]) -> None:
        await self.storage.set_meta(
            STUDIO_EXTERNAL_API_META_KEY, json.dumps(meta, sort_keys=True)
        )

    def _save_studio_external_key_secret(self, key_id: str, plaintext_key: str) -> None:
        self._ephemeral_studio_key_mem = (key_id, plaintext_key)
        if self.vault is None:
            return
        self.vault.save_account_secret_json(
            STUDIO_EXTERNAL_API_VAULT_ACCOUNT,
            STUDIO_EXTERNAL_API_VAULT_NAMESPACE,
            {"key_id": key_id, "plaintext_key": plaintext_key},
            overwrite=True,
        )

    def _load_studio_external_key_secret(self, expected_key_id: str | None) -> str | None:
        if not expected_key_id:
            return None
        if self.vault is not None:
            try:
                payload = self.vault.load_account_secret_json(
                    STUDIO_EXTERNAL_API_VAULT_ACCOUNT,
                    STUDIO_EXTERNAL_API_VAULT_NAMESPACE,
                )
            except FileNotFoundError:
                payload = None
            except Exception:
                logger.warning("Failed to decrypt studio external API key from vault")
                payload = None
            if (
                isinstance(payload, dict)
                and payload.get("key_id") == expected_key_id
                and isinstance(payload.get("plaintext_key"), str)
                and payload["plaintext_key"].strip()
            ):
                return str(payload["plaintext_key"]).strip()
        if (
            self._ephemeral_studio_key_mem is not None
            and self._ephemeral_studio_key_mem[0] == expected_key_id
        ):
            return self._ephemeral_studio_key_mem[1]
        return None

    def _delete_studio_external_key_secret(self) -> None:
        self._ephemeral_studio_key_mem = None
        if self.vault is None:
            return
        self.vault.delete_account_secret_json(
            STUDIO_EXTERNAL_API_VAULT_ACCOUNT,
            STUDIO_EXTERNAL_API_VAULT_NAMESPACE,
        )

    async def _revoke_studio_external_keys_unlocked(self, meta: dict[str, Any]) -> None:
        self._delete_studio_external_key_secret()
        meta["active_key_id"] = None
        meta["active_key_prefix"] = None
        meta["active_key_hash"] = None

    async def _mint_studio_external_key_unlocked(
        self,
        meta: dict[str, Any],
        *,
        reason: StudioExternalApiRotationReason,
        bound_runtime_id: str | None,
    ) -> tuple[str, str]:
        await self._revoke_studio_external_keys_unlocked(meta)
        plaintext, prefix, key_hash = AuthCrypto.generate_api_key()
        key_id = f"studio-ext-{secrets.token_hex(6)}"
        self._save_studio_external_key_secret(key_id, plaintext)
        meta["active_key_id"] = key_id
        meta["active_key_prefix"] = prefix
        meta["active_key_hash"] = key_hash
        meta["rotated_at"] = now_ms()
        meta["rotation_reason"] = reason
        meta["bound_runtime_id"] = bound_runtime_id
        await self._save_studio_external_api_meta(meta)
        logger.info(
            "Rotated ephemeral studio external API key (prefix=%s, reason=%s, runtime=%s)",
            prefix,
            reason,
            bound_runtime_id or "-",
        )
        return key_id, plaintext

    async def authenticate_external_image_api_principal(
        self,
        plaintext: str,
        *,
        required_scopes: tuple[str, ...],
    ) -> AuthPrincipal:
        """Authenticate /v1/* Bearer token against ephemeral studio key or static API keys."""
        meta = await self._load_studio_external_api_meta()
        ephem_id = meta.get("active_key_id")
        ephem_hash = meta.get("active_key_hash")
        if (
            meta.get("enabled", True)
            and isinstance(ephem_id, str)
            and ephem_id
            and isinstance(ephem_hash, str)
            and ephem_hash
            and AuthCrypto.verify_api_key(plaintext, ephem_hash)
        ):
            principal = AuthPrincipal(
                kind="api_key",
                scopes=list(STUDIO_EXTERNAL_API_SCOPES),
                api_key_id=ephem_id,
            )
            if not any(principal.has_scope(s) for s in required_scopes):
                raise ServiceError(
                    "FORBIDDEN",
                    f"API key lacks required scope ({' or '.join(required_scopes)})",
                    status_code=403,
                )
            return principal
        principal = await self.authenticate_api_key_principal(plaintext, required_scope=None)
        if not any(principal.has_scope(s) for s in required_scopes):
            raise ServiceError(
                "FORBIDDEN",
                f"API key lacks required scope ({' or '.join(required_scopes)})",
                status_code=403,
            )
        return principal

    @staticmethod
    def _has_active_ephemeral_key(meta: dict[str, Any]) -> bool:
        return bool(meta.get("active_key_id") and meta.get("active_key_hash"))

    @staticmethod
    def _default_studio_model_id(ep: ModelEndpointRecord | None) -> str:
        if ep is not None:
            pw = str((ep.engine_config or {}).get("prewarm_model_id") or "").strip()
            if pw:
                return pw
            if ep.model_name and ep.model_name != STUDIO_RUNTIME_MODEL_SENTINEL:
                return ep.model_name
        return "minimax-h3-image"

    async def _build_studio_external_api_response(
        self,
        meta: dict[str, Any],
        *,
        reveal: bool = False,
        request_origin: str | None = None,
    ) -> StudioExternalApiResponse:
        ep = await self._resolve_studio_runtime_endpoint()
        key_active = self._has_active_ephemeral_key(meta)
        key_id = str(meta["active_key_id"]) if key_active and meta.get("active_key_id") else None
        key_prefix = (
            str(meta["active_key_prefix"])
            if key_active and meta.get("active_key_prefix")
            else None
        )
        plaintext: str | None = None
        if reveal and key_active and key_id is not None:
            plaintext = self._load_studio_external_key_secret(key_id)
        reason_raw = meta.get("rotation_reason")
        reason: StudioExternalApiRotationReason | None = (
            reason_raw
            if reason_raw in ("initial", "service_boot", "runtime_warm", "manual")
            else None
        )
        return StudioExternalApiResponse(
            enabled=bool(meta.get("enabled", True)),
            rotate_on_deploy=bool(meta.get("rotate_on_deploy", True)),
            revoke_on_sleep=bool(meta.get("revoke_on_sleep", False)),
            base_url=self._studio_external_base_url(request_origin),
            key_active=key_active,
            key_id=key_id,
            key_prefix=key_prefix,
            plaintext_key=plaintext,
            rotated_at=int(meta["rotated_at"]) if meta.get("rotated_at") else None,
            rotation_reason=reason,
            bound_runtime_id=(
                str(meta["bound_runtime_id"]) if meta.get("bound_runtime_id") else None
            ),
            runtime_configured=ep is not None,
            runtime_state=ep.state if ep is not None else "sleeping",
            active_accelerator=ep.active_accelerator if ep is not None else None,
            default_model=self._default_studio_model_id(ep),
        )

    async def sync_studio_external_api_on_boot(self) -> None:
        """Rotate or reconcile the ephemeral Studio External API key on Control Plane startup."""
        async with self._studio_key_lock:
            meta = await self._load_studio_external_api_meta()
            ep = await self._resolve_studio_runtime_endpoint()
            if not meta["enabled"]:
                await self._revoke_studio_external_keys_unlocked(meta)
                await self._save_studio_external_api_meta(meta)
                return
            is_warm = ep is not None and ep.state == "warm"
            if meta["revoke_on_sleep"] and not is_warm:
                await self._revoke_studio_external_keys_unlocked(meta)
                meta["bound_runtime_id"] = None
                await self._save_studio_external_api_meta(meta)
                return
            rt_id = ep.provider_runtime_id if is_warm and ep is not None else None
            if meta["rotate_on_deploy"]:
                await self._mint_studio_external_key_unlocked(
                    meta, reason="service_boot", bound_runtime_id=rt_id
                )
                return
            if not self._has_active_ephemeral_key(meta):
                await self._mint_studio_external_key_unlocked(
                    meta, reason="initial", bound_runtime_id=rt_id
                )

    def schedule_studio_runtime_key_sync(self, ep: ModelEndpointRecord) -> None:
        """Fire-and-forget safe hook triggered on EndpointManager state transitions."""
        if ep.capability != "image":
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self.handle_studio_runtime_state_change(ep))
        self._studio_key_tasks.add(task)
        task.add_done_callback(self._studio_key_tasks.discard)

    async def handle_studio_runtime_state_change(self, ep: ModelEndpointRecord) -> None:
        """Rotate ephemeral API key when a fresh Studio GPU deployment becomes warm."""
        try:
            studio_ep = await self._resolve_studio_runtime_endpoint()
            if studio_ep is None or studio_ep.id != ep.id:
                return
            async with self._studio_key_lock:
                meta = await self._load_studio_external_api_meta()
                if not meta["enabled"]:
                    return
                if ep.state == "warm":
                    rt_id = ep.provider_runtime_id
                    has_active = self._has_active_ephemeral_key(meta)
                    if meta["rotate_on_deploy"]:
                        if not has_active or (rt_id and rt_id != meta.get("bound_runtime_id")):
                            await self._mint_studio_external_key_unlocked(
                                meta, reason="runtime_warm", bound_runtime_id=rt_id
                            )
                    elif not has_active:
                        await self._mint_studio_external_key_unlocked(
                            meta, reason="initial", bound_runtime_id=rt_id
                        )
                elif ep.state in ("sleeping", "error") and meta["revoke_on_sleep"]:
                    await self._revoke_studio_external_keys_unlocked(meta)
                    meta["bound_runtime_id"] = None
                    await self._save_studio_external_api_meta(meta)
        except Exception:
            logger.exception("Studio external API key sync failed for endpoint %s", ep.id)

    async def get_studio_external_api_status(
        self, *, reveal: bool = False, request_origin: str | None = None
    ) -> StudioExternalApiResponse:
        async with self._studio_key_lock:
            meta = await self._load_studio_external_api_meta()
            return await self._build_studio_external_api_response(
                meta, reveal=reveal, request_origin=request_origin
            )

    async def update_studio_external_api_config(
        self,
        req: UpdateStudioExternalApiRequest,
        *,
        reveal: bool = False,
        request_origin: str | None = None,
    ) -> StudioExternalApiResponse:
        async with self._studio_key_lock:
            meta = await self._load_studio_external_api_meta()
            if req.enabled is not None:
                meta["enabled"] = bool(req.enabled)
            if req.rotate_on_deploy is not None:
                meta["rotate_on_deploy"] = bool(req.rotate_on_deploy)
            if req.revoke_on_sleep is not None:
                meta["revoke_on_sleep"] = bool(req.revoke_on_sleep)

            ep = await self._resolve_studio_runtime_endpoint()
            is_warm = ep is not None and ep.state == "warm"
            if not meta["enabled"]:
                await self._revoke_studio_external_keys_unlocked(meta)
                await self._save_studio_external_api_meta(meta)
            elif meta["revoke_on_sleep"] and not is_warm:
                await self._revoke_studio_external_keys_unlocked(meta)
                meta["bound_runtime_id"] = None
                await self._save_studio_external_api_meta(meta)
            else:
                if not self._has_active_ephemeral_key(meta):
                    await self._mint_studio_external_key_unlocked(
                        meta,
                        reason="manual",
                        bound_runtime_id=ep.provider_runtime_id if is_warm and ep else None,
                    )
                else:
                    await self._save_studio_external_api_meta(meta)
            return await self._build_studio_external_api_response(
                meta, reveal=reveal, request_origin=request_origin
            )

    async def rotate_studio_external_api_key(
        self, *, request_origin: str | None = None
    ) -> StudioExternalApiResponse:
        async with self._studio_key_lock:
            meta = await self._load_studio_external_api_meta()
            if not meta["enabled"]:
                raise ServiceError(
                    "EXTERNAL_API_DISABLED",
                    "Enable the External Image API before rotating its API key",
                    status_code=409,
                )
            ep = await self._resolve_studio_runtime_endpoint()
            is_warm = ep is not None and ep.state == "warm"
            await self._mint_studio_external_key_unlocked(
                meta,
                reason="manual",
                bound_runtime_id=ep.provider_runtime_id if is_warm and ep else None,
            )
            return await self._build_studio_external_api_response(
                meta, reveal=True, request_origin=request_origin
            )

    async def _assert_studio_external_api_enabled(self) -> None:
        meta = await self._load_studio_external_api_meta()
        if not meta["enabled"]:
            raise ServiceError(
                "EXTERNAL_API_DISABLED",
                "External Media Studio Image API is currently disabled by administrator",
                status_code=403,
            )

    async def list_external_image_models(self) -> ExternalImageModelsResponse:
        await self._assert_studio_external_api_enabled()
        raw_models = await self.list_media_models()
        created_s = int(time.time())
        items = [
            ExternalImageModelItem(
                id=str(m["id"]),
                created=created_s,
                owned_by="custom" if m.get("is_custom") else "gpu-boats",
                display_name=str(m.get("display_name") or m["id"]),
                family=str(m.get("family") or "custom"),
                supported_modes=[str(x) for x in (m.get("supported_modes") or ["txt2img"])],
                default_width=int(m.get("default_width") or 1024),
                default_height=int(m.get("default_height") or 1024),
                default_steps=int(m.get("default_steps") or 10),
                default_cfg=float(m.get("default_cfg") or 1.0),
                supports_loras=bool(m.get("supports_loras", True)),
                supports_expand_prompt=str(m.get("family") or "") == "minimax_h3_image",
                is_custom=bool(m.get("is_custom", False)),
            )
            for m in raw_models
        ]
        return ExternalImageModelsResponse(data=items)

    async def list_external_image_loras(
        self, *, family: MediaFamily | None = None
    ) -> ExternalImageLorasResponse:
        await self._assert_studio_external_api_enabled()
        loras = await self.list_custom_media_loras(family=family)
        return ExternalImageLorasResponse(
            data=[
                ExternalImageLoraItem(
                    id=item.id,
                    display_name=item.display_name,
                    family=item.family,
                    source_type=item.source_type,
                    default_strength=item.default_strength,
                    compatibility_note=item.compatibility_note,
                )
                for item in loras
            ]
        )

    async def get_external_image_status(self) -> ExternalImageStatusResponse:
        await self._assert_studio_external_api_enabled()
        rt = await self.get_media_studio_runtime()
        active_tasks = 0
        queued_tasks = 0
        if rt.configured and rt.runtime_id:
            tasks = await self.storage.list_media_generation_tasks(
                endpoint_id=rt.runtime_id, active_only=True, limit=100
            )
            for t in tasks:
                if t.status == "queued":
                    queued_tasks += 1
                elif t.status in ("running", "downloading"):
                    active_tasks += 1
        prewarm_ready = bool(rt.prewarm_status and rt.prewarm_status.status == "ready")
        ep = await self._resolve_studio_runtime_endpoint()
        return ExternalImageStatusResponse(
            configured=rt.configured,
            state=rt.state,
            ready=rt.state == "warm",
            active_accelerator=rt.active_accelerator,
            active_high_mem=rt.active_high_mem,
            default_model=self._default_studio_model_id(ep),
            prewarm_model_id=rt.prewarm_model_id,
            prewarm_ready=prewarm_ready,
            deploy_stage=rt.deploy_stage,
            deploy_stage_detail=rt.deploy_stage_detail,
            active_tasks=active_tasks,
            queued_tasks=queued_tasks,
        )

    async def invoke_external_image_generation(
        self,
        req: EndpointImageGenerationRequest,
        *,
        principal: AuthPrincipal,
        public_origin: str | None = None,
    ) -> EndpointImageGenerationResponse:
        await self._assert_studio_external_api_enabled()
        ep = await self._resolve_studio_runtime_endpoint()
        if ep is None:
            raise ServiceError(
                "STUDIO_RUNTIME_NOT_CONFIGURED",
                "Configure the Media Studio compute engine before calling /v1/images/generations",
                status_code=503,
            )
        await self._assert_endpoint_allowed(ep)
        owner_id = self._principal_owner_id(principal)
        try:
            return await self._require_endpoints().invoke_image_generation(
                ep.id,
                req,
                owner_id=owner_id,
                external_asset_urls=True,
                public_origin=public_origin,
            )
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def invoke_external_image_edit(
        self,
        *,
        reference_images: list[bytes],
        prompt: str,
        mode: ImageMode | None = None,
        model: str | None = None,
        negative_prompt: str | None = None,
        n: int = 1,
        size: str | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        seed: int | None = None,
        denoise: float = 0.65,
        loras: list[MediaLoraAttachment] | None = None,
        expand_prompt: bool = False,
        response_format: str = "url",
        wait: bool = True,
        principal: AuthPrincipal,
        public_origin: str | None = None,
    ) -> EndpointImageGenerationResponse:
        await self._assert_studio_external_api_enabled()
        ep = await self._resolve_studio_runtime_endpoint()
        if ep is None:
            raise ServiceError(
                "STUDIO_RUNTIME_NOT_CONFIGURED",
                "Configure the Media Studio compute engine before calling /v1/images/edits",
                status_code=503,
            )
        await self._assert_endpoint_allowed(ep)
        mgr = self._require_endpoints()
        eff_mode: ImageMode
        if mode is not None:
            eff_mode = mode
        else:
            raw_m = (model or "").strip()
            target_id = (
                self._default_studio_model_id(ep)
                if (not raw_m or raw_m.lower() in ("default", "auto"))
                else raw_m
            )
            preset = await mgr.resolve_media_preset(target_id)
            eff_mode = "edit" if (preset and "edit" in preset.supported_modes) else "img2img"
        owner_id = self._principal_owner_id(principal)
        try:
            return await mgr.invoke_image_edit(
                ep.id,
                reference_images=reference_images,
                prompt=prompt,
                mode=eff_mode,
                model=model,
                negative_prompt=negative_prompt,
                n=n,
                size=size,
                width=width,
                height=height,
                steps=steps,
                cfg=cfg,
                seed=seed,
                denoise=denoise,
                loras=loras,
                expand_prompt=expand_prompt,
                response_format=response_format,
                wait=wait,
                owner_id=owner_id,
                external_asset_urls=True,
                public_origin=public_origin,
            )
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def submit_external_image_task(
        self,
        *,
        mode: ImageMode,
        model: str | None,
        prompt: str,
        negative_prompt: str | None = None,
        n: int = 1,
        size: str | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        seed: int | None = None,
        denoise: float = 0.65,
        loras: list[MediaLoraAttachment] | None = None,
        expand_prompt: bool = False,
        reference_images: list[bytes] | None = None,
        principal: AuthPrincipal,
    ) -> MediaGenerationTaskRecord:
        await self._assert_studio_external_api_enabled()
        return await self.submit_media_studio_runtime_task(
            mode=mode,
            model=model,
            prompt=prompt,
            negative_prompt=negative_prompt,
            n=n,
            size=size,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            denoise=denoise,
            loras=loras,
            expand_prompt=expand_prompt,
            reference_images=reference_images,
            principal=principal,
        )

    async def get_external_image_task(
        self,
        task_id: str,
        *,
        principal: AuthPrincipal,
        public_origin: str | None = None,
    ) -> ExternalImageTaskResponse:
        await self._assert_studio_external_api_enabled()
        task = await self.get_media_studio_task(task_id, principal=principal)
        images_out: list[EndpointImageDataItem] = []
        if task.generation_id and self.endpoints is not None:
            gen = await self.storage.get_image_generation(task.generation_id)
            if gen is not None:
                images_out = [
                    EndpointImageDataItem(
                        url=self.endpoints.sign_image_asset_url(
                            gen.id,
                            img.index,
                            external_path=True,
                            base_origin=public_origin,
                        ),
                        seed=img.seed,
                    )
                    for img in gen.images
                ]
        return ExternalImageTaskResponse(
            id=task.id,
            endpoint_id=task.endpoint_id,
            media_kind=task.media_kind,
            preset_id=task.preset_id,
            mode=task.mode,
            status=task.status,
            progress_stage=task.progress_stage,
            progress_step=task.progress_step,
            progress_total=task.progress_total,
            progress_detail=task.progress_detail,
            prompt=task.prompt,
            active_accelerator=task.active_accelerator,
            generation_id=task.generation_id,
            images=images_out,
            error_code=task.error_code,
            error_message=task.error_message,
            created_at=task.created_at,
            started_at=task.started_at,
            updated_at=task.updated_at,
            finished_at=task.finished_at,
        )

    async def cancel_external_image_task(
        self,
        task_id: str,
        *,
        principal: AuthPrincipal,
    ) -> MediaGenerationTaskRecord:
        await self._assert_studio_external_api_enabled()
        return await self.cancel_media_studio_task(task_id, principal=principal)

    async def get_external_image_asset_bytes(
        self,
        generation_id: str,
        index: int,
        *,
        principal: AuthPrincipal | None = None,
        signed_exp: int | None = None,
        signed_sig: str | None = None,
    ) -> bytes:
        await self._assert_studio_external_api_enabled()
        return await self.get_image_studio_asset_bytes(
            generation_id,
            index,
            principal=principal,
            signed_exp=signed_exp,
            signed_sig=signed_sig,
        )

    async def submit_media_studio_runtime_task(
        self,
        *,
        mode: ImageMode,
        model: str | None,
        prompt: str,
        negative_prompt: str | None = None,
        n: int = 1,
        size: str | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        seed: int | None = None,
        denoise: float = 0.65,
        loras: list[MediaLoraAttachment] | None = None,
        expand_prompt: bool = False,
        reference_images: list[bytes] | None = None,
        principal: AuthPrincipal | None = None,
    ) -> MediaGenerationTaskRecord:
        ep = await self._resolve_studio_runtime_endpoint()
        if ep is None:
            raise ServiceError(
                "STUDIO_RUNTIME_NOT_CONFIGURED",
                "Configure the Media Studio compute engine before generating",
                status_code=400,
            )
        return await self.submit_media_studio_task(
            ep.id,
            mode=mode,
            model=model,
            prompt=prompt,
            negative_prompt=negative_prompt,
            n=n,
            size=size,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            denoise=denoise,
            loras=loras,
            expand_prompt=expand_prompt,
            reference_images=reference_images,
            principal=principal,
        )

    async def invoke_endpoint_audio(
        self, endpoint_id: str, model: str, wav: bytes
    ) -> tuple[bytes, dict[str, str]]:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", "Endpoint not found", status_code=404)
        await self._assert_endpoint_allowed(ep)
        try:
            return await self._require_endpoints().invoke_audio(endpoint_id, model, wav)
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def invoke_endpoint_embeddings(
        self, endpoint_id: str, req: EndpointEmbeddingsRequest
    ) -> EndpointEmbeddingsResponse:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        await self._assert_endpoint_allowed(ep)
        try:
            return await self._require_endpoints().invoke_embeddings(endpoint_id, req)
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def invoke_endpoint_rerank(
        self, endpoint_id: str, req: EndpointRerankRequest
    ) -> EndpointRerankResponse:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        await self._assert_endpoint_allowed(ep)
        try:
            return await self._require_endpoints().invoke_rerank(endpoint_id, req)
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def invoke_endpoint_chat(
        self,
        endpoint_id: str,
        req: EndpointChatRequest,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> EndpointChatResponse:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        await self._assert_endpoint_allowed(ep)
        try:
            return await self._require_endpoints().invoke_chat(
                endpoint_id, req, cancel_event=cancel_event
            )
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def invoke_endpoint_chat_stream(
        self,
        endpoint_id: str,
        req: EndpointChatRequest,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> Any:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        await self._assert_endpoint_allowed(ep)
        try:
            return await self._require_endpoints().open_chat_stream(
                endpoint_id, req, cancel_event=cancel_event
            )
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    def list_curated_image_presets(self) -> list[dict[str, Any]]:
        return [serialize_image_preset(p) for p in list_image_presets()]

    async def list_media_models(
        self, *, accelerator: str | None = None
    ) -> list[dict[str, Any]]:
        return await self._require_endpoints().list_media_models(accelerator=accelerator)

    async def create_custom_media_model(
        self,
        req: CreateCustomMediaModelRequest,
        *,
        principal: AuthPrincipal | None = None,
    ) -> CustomMediaModelRecord:
        if get_image_preset(req.id) is not None:
            raise ServiceError(
                "ALREADY_EXISTS",
                f"Model ID '{req.id}' conflicts with a built-in preset",
                status_code=409,
            )
        if await self.storage.get_custom_media_model(req.id) is not None:
            raise ServiceError(
                "ALREADY_EXISTS",
                f"Custom model '{req.id}' already exists",
                status_code=409,
            )
        defaults: dict[str, Any] = {}
        if req.default_width is not None:
            defaults["width"] = req.default_width
        if req.default_height is not None:
            defaults["height"] = req.default_height
        if req.default_steps is not None:
            defaults["steps"] = req.default_steps
        if req.default_cfg is not None:
            defaults["cfg"] = req.default_cfg
        if req.default_sampler is not None:
            defaults["sampler"] = req.default_sampler
        if req.default_scheduler is not None:
            defaults["scheduler"] = req.default_scheduler
        if req.default_negative_prompt is not None:
            defaults["negative_prompt"] = req.default_negative_prompt
        subdir = "checkpoints" if req.family == "sdxl" else "diffusion_models"
        filename = req.primary_repo_file.rsplit("/", 1)[-1]
        default_modes: list[ImageGenMode]
        if req.supported_modes:
            default_modes = list(req.supported_modes)
        elif req.family == "minimax_h3_image":
            default_modes = ["txt2img", "edit"]
        elif req.family == "qwen_image":
            default_modes = ["txt2img", "img2img", "edit"]
        else:
            default_modes = ["txt2img", "img2img"]
        default_tier = req.min_gpu_tier or (
            "L4" if req.family in ("minimax_h3_image", "qwen_image", "moss_image") else "T4"
        )
        ts = now_ms()
        record = CustomMediaModelRecord(
            id=req.id,
            display_name=req.display_name,
            media_kind=req.media_kind,
            family=req.family,
            primary_repo_id=req.primary_repo_id,
            primary_repo_file=req.primary_repo_file,
            primary_subdir=subdir,
            primary_filename=filename,
            size_gib=req.size_gib,
            supported_modes=default_modes,
            defaults=defaults,
            min_gpu_tier=default_tier,
            description=req.description,
            owner_id=self._principal_owner_id(principal),
            created_at=ts,
            updated_at=ts,
        )
        try:
            return await self.storage.create_custom_media_model(record)
        except sqlite3.IntegrityError as exc:
            raise ServiceError(
                "ALREADY_EXISTS",
                f"Custom model '{req.id}' already exists",
                status_code=409,
            ) from exc

    async def delete_custom_media_model(self, model_id: str) -> None:
        if get_image_preset(model_id) is not None:
            raise ServiceError(
                "CANNOT_DELETE_BUILTIN_MODEL",
                f"Built-in preset '{model_id}' cannot be deleted",
                status_code=400,
            )
        deleted = await self.storage.delete_custom_media_model(model_id.strip().lower())
        if not deleted:
            raise ServiceError(
                "NOT_FOUND",
                f"Custom media model '{model_id}' not found",
                status_code=404,
            )

    async def list_custom_media_loras(
        self, *, family: MediaFamily | None = None
    ) -> list[CustomMediaLoraRecord]:
        return await self.storage.list_custom_media_loras(family=family)

    async def create_custom_media_lora(
        self,
        req: CreateCustomMediaLoraRequest,
        *,
        principal: AuthPrincipal | None = None,
    ) -> CustomMediaLoraRecord:
        if await self.storage.get_custom_media_lora(req.id) is not None:
            raise ServiceError(
                "ALREADY_EXISTS",
                f"Custom LoRA '{req.id}' already exists",
                status_code=409,
            )
        if req.source_type == "url":
            assert req.source_url is not None
            filename = req.filename or sanitize_safetensors_filename(req.id, fallback_stem=req.id)
            url_tag = hashlib.sha256(req.source_url.encode("utf-8")).hexdigest()[:12]
            repo_id = "url/direct"
            repo_file = f"{url_tag}_{filename}"
            source_url: str | None = req.source_url
        else:
            assert req.repo_id is not None and req.repo_file is not None
            repo_id = req.repo_id
            repo_file = req.repo_file
            filename = repo_file.rsplit("/", 1)[-1]
            source_url = None
        ts = now_ms()
        record = CustomMediaLoraRecord(
            id=req.id,
            display_name=req.display_name,
            family=req.family,
            source_type=req.source_type,
            repo_id=repo_id,
            repo_file=repo_file,
            filename=filename,
            source_url=source_url,
            size_gib=req.size_gib,
            default_strength=req.default_strength,
            compatibility_note=req.compatibility_note,
            owner_id=self._principal_owner_id(principal),
            created_at=ts,
            updated_at=ts,
        )
        try:
            return await self.storage.create_custom_media_lora(record)
        except sqlite3.IntegrityError as exc:
            raise ServiceError(
                "ALREADY_EXISTS",
                f"Custom LoRA '{req.id}' already exists",
                status_code=409,
            ) from exc

    async def upload_custom_media_lora(
        self,
        *,
        lora_id: str,
        display_name: str,
        family: MediaFamily,
        original_filename: str,
        temp_file_path: Path,
        default_strength: float = 0.8,
        compatibility_note: str = "",
        principal: AuthPrincipal | None = None,
    ) -> CustomMediaLoraRecord:
        cleaned_id = lora_id.strip().lower()
        if not re.match(r"^[a-z0-9][a-z0-9_-]{1,63}$", cleaned_id):
            raise ServiceError(
                "INVALID_LORA_CONFIG",
                "LoRA id must be 2-64 lowercase alphanumeric/dash/underscore characters",
                status_code=422,
            )
        cleaned_name = display_name.strip()
        if not (1 <= len(cleaned_name) <= 128):
            raise ServiceError(
                "INVALID_LORA_CONFIG",
                "display_name must be 1-128 characters",
                status_code=422,
            )
        if not (-2.0 <= float(default_strength) <= 2.0):
            raise ServiceError(
                "INVALID_LORA_CONFIG",
                "default_strength must be between -2.0 and 2.0",
                status_code=422,
            )
        if await self.storage.get_custom_media_lora(cleaned_id) is not None:
            raise ServiceError(
                "ALREADY_EXISTS",
                f"Custom LoRA '{cleaned_id}' already exists",
                status_code=409,
            )
        try:
            async with self._lora_validate_sem:
                size_bytes = await asyncio.to_thread(validate_safetensors_file, temp_file_path)
        except ValueError as exc:
            raise ServiceError("INVALID_LORA_FILE", str(exc), status_code=422) from exc

        unique_suffix = secrets.token_hex(6)

        def _hash_and_store() -> tuple[str, str, Path]:
            h = hashlib.sha256()
            with temp_file_path.open("rb") as fp:
                while True:
                    chunk = fp.read(1024 * 1024)
                    if not chunk:
                        break
                    h.update(chunk)
            digest = h.hexdigest()
            lora_dir = self.settings.data_dir / "media_loras"
            lora_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(lora_dir, 0o700)
            obj_key = f"{cleaned_id}_{digest[:12]}_{unique_suffix}.safetensors"
            dst = safe_resolve_under(lora_dir, obj_key)
            tmp_dst = lora_dir / f".tmp_{cleaned_id}_{unique_suffix}.safetensors"
            try:
                shutil.copyfile(temp_file_path, tmp_dst)
                os.chmod(tmp_dst, 0o600)
                os.replace(tmp_dst, dst)
            finally:
                tmp_dst.unlink(missing_ok=True)
            return digest, obj_key, dst

        store_task = asyncio.create_task(asyncio.to_thread(_hash_and_store))
        try:
            sha, obj_key, stored_path = await asyncio.shield(store_task)
        except BaseException:
            # Ensure worker thread settles and remove any published uncommitted file
            with contextlib.suppress(BaseException):
                _d, _k, orphan_path = await store_task
                await asyncio.to_thread(orphan_path.unlink, True)
            raise

        safe_fname = sanitize_safetensors_filename(original_filename, fallback_stem=cleaned_id)
        ts = now_ms()
        record = CustomMediaLoraRecord(
            id=cleaned_id,
            display_name=cleaned_name,
            family=family,
            source_type="upload",
            repo_id="local/uploads",
            repo_file=f"{sha[:12]}_{safe_fname}",
            filename=safe_fname,
            source_url=None,
            object_key=obj_key,
            sha256=sha,
            size_gib=max(0.001, round(size_bytes / (1024**3), 4)),
            default_strength=float(default_strength),
            compatibility_note=compatibility_note.strip()[:256],
            owner_id=self._principal_owner_id(principal),
            created_at=ts,
            updated_at=ts,
        )
        try:
            return await self.storage.create_custom_media_lora(record)
        except sqlite3.IntegrityError as exc:
            await asyncio.to_thread(stored_path.unlink, True)
            raise ServiceError(
                "ALREADY_EXISTS",
                f"Custom LoRA '{cleaned_id}' already exists",
                status_code=409,
            ) from exc
        except BaseException:
            await asyncio.to_thread(stored_path.unlink, True)
            raise

    async def delete_custom_media_lora(self, lora_id: str) -> None:
        cleaned_id = lora_id.strip().lower()
        deleted, deleted_obj_key = await self.storage.delete_custom_media_lora(cleaned_id)
        if not deleted:
            raise ServiceError(
                "NOT_FOUND",
                f"Custom LoRA '{lora_id}' not found",
                status_code=404,
            )
        if deleted_obj_key:
            lora_dir = self.settings.data_dir / "media_loras"
            with contextlib.suppress(Exception):
                target = safe_resolve_under(lora_dir, deleted_obj_key)
                await asyncio.to_thread(target.unlink, True)

    async def submit_media_studio_task(
        self,
        endpoint_id: str,
        *,
        mode: ImageMode,
        model: str | None,
        prompt: str,
        negative_prompt: str | None = None,
        n: int = 1,
        size: str | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        seed: int | None = None,
        denoise: float = 0.65,
        loras: list[MediaLoraAttachment] | None = None,
        expand_prompt: bool = False,
        reference_images: list[bytes] | None = None,
        principal: AuthPrincipal | None = None,
    ) -> MediaGenerationTaskRecord:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        await self._assert_endpoint_allowed(ep)
        owner_id = self._principal_owner_id(principal)
        try:
            return await self._require_endpoints().submit_media_task(
                endpoint_id,
                mode=mode,
                model_or_preset=model,
                prompt=prompt,
                negative_prompt=negative_prompt,
                n=n,
                size=size,
                width=width,
                height=height,
                steps=steps,
                cfg=cfg,
                seed=seed,
                denoise=denoise,
                loras=loras,
                expand_prompt=expand_prompt,
                reference_images=reference_images,
                owner_id=owner_id,
            )
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def list_media_studio_tasks(
        self,
        *,
        endpoint_id: str | None = None,
        active_only: bool = False,
        limit: int = 50,
        offset: int = 0,
        principal: AuthPrincipal | None = None,
    ) -> list[MediaGenerationTaskRecord]:
        owner_filter: str | None = None
        if principal is not None and not principal.is_admin:
            owner_filter = self._principal_owner_id(principal)
            if owner_filter is None:
                return []
        return await self._require_endpoints().list_media_tasks(
            endpoint_id=endpoint_id,
            owner_id=owner_filter,
            active_only=active_only,
            limit=limit,
            offset=offset,
        )

    async def get_media_studio_task(
        self,
        task_id: str,
        *,
        principal: AuthPrincipal | None = None,
    ) -> MediaGenerationTaskRecord:
        task = await self._require_endpoints().get_media_task(task_id)
        if task is None:
            raise ServiceError("NOT_FOUND", f"Media task '{task_id}' not found", status_code=404)
        if principal is not None and not principal.is_admin:
            caller_owner = self._principal_owner_id(principal)
            if task.owner_id is None or caller_owner is None or task.owner_id != caller_owner:
                raise ServiceError(
                    "FORBIDDEN", "Not allowed to access this media task", status_code=403
                )
        return task

    async def cancel_media_studio_task(
        self,
        task_id: str,
        *,
        principal: AuthPrincipal | None = None,
    ) -> MediaGenerationTaskRecord:
        await self.get_media_studio_task(task_id, principal=principal)
        try:
            return await self._require_endpoints().cancel_media_task(task_id)
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def invoke_endpoint_image_generation(
        self,
        endpoint_id: str,
        req: EndpointImageGenerationRequest,
        *,
        principal: AuthPrincipal | None = None,
    ) -> EndpointImageGenerationResponse:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        await self._assert_endpoint_allowed(ep)
        owner_id = self._principal_owner_id(principal)
        try:
            return await self._require_endpoints().invoke_image_generation(
                endpoint_id, req, owner_id=owner_id
            )
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def invoke_endpoint_image_edit(
        self,
        endpoint_id: str,
        *,
        reference_bytes: bytes | None = None,
        reference_images: list[bytes] | None = None,
        prompt: str,
        mode: ImageMode = "img2img",
        model: str | None = None,
        negative_prompt: str | None = None,
        n: int = 1,
        size: str | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        seed: int | None = None,
        denoise: float = 0.65,
        loras: list[MediaLoraAttachment] | None = None,
        response_format: str = "url",
        wait: bool = True,
        principal: AuthPrincipal | None = None,
    ) -> EndpointImageGenerationResponse:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        await self._assert_endpoint_allowed(ep)
        owner_id = self._principal_owner_id(principal)
        try:
            return await self._require_endpoints().invoke_image_edit(
                endpoint_id,
                reference_bytes=reference_bytes,
                reference_images=reference_images,
                prompt=prompt,
                mode=mode,
                model=model,
                negative_prompt=negative_prompt,
                n=n,
                size=size,
                width=width,
                height=height,
                steps=steps,
                cfg=cfg,
                seed=seed,
                denoise=denoise,
                loras=loras,
                response_format=response_format,
                wait=wait,
                owner_id=owner_id,
            )
        except EndpointError as exc:
            raise self._service_error_from_endpoint(exc) from exc

    async def list_image_studio_generations(
        self,
        *,
        endpoint_id: str | None = None,
        preset_id: str | None = None,
        mode: ImageGenMode | None = None,
        limit: int = 50,
        offset: int = 0,
        principal: AuthPrincipal | None = None,
    ) -> list[ImageGenerationRecord]:
        owner_filter: str | None = None
        if principal is not None and not principal.is_admin:
            owner_filter = self._principal_owner_id(principal)
            if owner_filter is None:
                return []
        return await self.storage.list_image_generations(
            endpoint_id=endpoint_id,
            preset_id=preset_id,
            mode=mode,
            owner_id=owner_filter,
            limit=limit,
            offset=offset,
        )

    async def get_image_studio_asset_bytes(
        self,
        generation_id: str,
        index: int,
        *,
        principal: AuthPrincipal | None = None,
        signed_exp: int | None = None,
        signed_sig: str | None = None,
    ) -> bytes:
        gen = await self.storage.get_image_generation(generation_id)
        if gen is None:
            raise ServiceError(
                "NOT_FOUND", f"Image generation '{generation_id}' not found", status_code=404
            )
        if signed_exp is not None and signed_sig is not None:
            if not self._require_endpoints().verify_image_asset_signature(
                generation_id, index, exp=signed_exp, sig=signed_sig
            ):
                raise ServiceError(
                    "FORBIDDEN", "Invalid or expired signed image URL", status_code=403
                )
        else:
            if principal is None:
                raise ServiceError("UNAUTHORIZED", "Authentication required", status_code=401)
            if not principal.is_admin:
                caller_owner = self._principal_owner_id(principal)
                if gen.owner_id is None or caller_owner is None or gen.owner_id != caller_owner:
                    raise ServiceError(
                        "FORBIDDEN", "Not allowed to access this image", status_code=403
                    )
        asset = next((img for img in gen.images if img.index == index), None)
        if asset is None:
            raise ServiceError(
                "NOT_FOUND",
                f"Image index {index} not found in generation '{generation_id}'",
                status_code=404,
            )
        if self.artifact_store is None:
            raise ServiceError(
                "ARTIFACT_STORE_UNAVAILABLE",
                "Artifact object store is not configured",
                status_code=503,
            )
        try:
            return await self.artifact_store.get_bytes(
                asset.object_key, max_bytes=32 * 1024 * 1024
            )
        except FileNotFoundError as exc:
            raise ServiceError(
                "ARTIFACT_MISSING", "Persisted image object was not found", status_code=404
            ) from exc

    async def delete_image_studio_generation(
        self,
        generation_id: str,
        *,
        principal: AuthPrincipal | None = None,
    ) -> None:
        gen = await self.storage.get_image_generation(generation_id)
        if gen is None:
            raise ServiceError(
                "NOT_FOUND", f"Image generation '{generation_id}' not found", status_code=404
            )
        if principal is None:
            raise ServiceError("UNAUTHORIZED", "Authentication required", status_code=401)
        caller_owner = self._principal_owner_id(principal)
        is_owner = bool(gen.owner_id and caller_owner and gen.owner_id == caller_owner)
        if not (is_owner or principal.is_admin):
            raise ServiceError(
                "FORBIDDEN", "Not allowed to delete this generation", status_code=403
            )
        # Tombstone first so the generation disappears immediately while preserving object keys
        # for recovery/retry if any object-store deletion fails.
        tombstoned = await self.storage.mark_image_generation_deleted(generation_id)
        if tombstoned is None:
            return
        if self.artifact_store is None:
            if tombstoned.images:
                raise ServiceError(
                    "ARTIFACT_STORE_UNAVAILABLE",
                    "Artifact object store is unavailable; deletion queued for cleanup",
                    status_code=503,
                    retryable=True,
                )
            await self.storage.hard_delete_image_generation(generation_id)
            return

        delete_errors: list[str] = []
        for img in tombstoned.images:
            try:
                await self.artifact_store.delete(img.object_key)
            except FileNotFoundError:
                continue
            except Exception as exc:
                delete_errors.append(f"{img.object_key}: {exc}")
        if delete_errors:
            raise ServiceError(
                "ARTIFACT_DELETE_FAILED",
                "Failed to delete one or more persisted image objects; "
                "tombstone retained for automatic retry",
                status_code=502,
                retryable=True,
            )
        await self.storage.hard_delete_image_generation(generation_id)

    def _require_webhooks(self) -> WebhookDispatcher:
        if self.webhooks is None:
            raise ServiceError(
                "WEBHOOKS_UNAVAILABLE",
                "Webhook dispatcher is not initialized",
                status_code=503,
            )
        return self.webhooks

    async def list_webhooks(self) -> list[WebhookRecord]:
        return await self._require_webhooks().list_webhooks()

    async def create_webhook(self, req: CreateWebhookRequest) -> CreateWebhookResponse:
        try:
            return await self._require_webhooks().create_webhook(
                name=req.name, url=req.url, events=req.events
            )
        except WebhookValidationError as exc:
            raise ServiceError("INVALID_WEBHOOK_URL", str(exc), status_code=400) from exc

    async def delete_webhook(self, webhook_id: str) -> None:
        deleted = await self._require_webhooks().delete_webhook(webhook_id)
        if not deleted:
            raise ServiceError("NOT_FOUND", f"Webhook '{webhook_id}' not found", status_code=404)

    async def test_webhook(self, webhook_id: str) -> WebhookTestResponse:
        try:
            return await self._require_webhooks().test_webhook(webhook_id)
        except LookupError as exc:
            raise ServiceError("NOT_FOUND", str(exc), status_code=404) from exc

    async def list_webhook_deliveries(
        self, webhook_id: str, *, limit: int = 50
    ) -> list[WebhookDeliveryRecord]:
        wh = await self.storage.get_webhook(webhook_id)
        if wh is None:
            raise ServiceError("NOT_FOUND", f"Webhook '{webhook_id}' not found", status_code=404)
        return await self._require_webhooks().list_deliveries(webhook_id, limit=limit)

    def _resolve_provider(self, provider_name: str) -> ComputeProvider:
        if self.providers.has(provider_name):
            return self.providers.get(provider_name)
        raise ServiceError(
            "PROVIDER_NOT_AVAILABLE",
            f"Compute provider '{provider_name}' is not enabled",
            status_code=400,
        )

    # --- Providers ---

    def list_providers(self) -> list[ProviderCapabilities]:
        seen: dict[str, ProviderCapabilities] = {}
        for cap in self.providers.list_capabilities():
            seen.setdefault(cap.name, cap)
        return list(seen.values())

    # --- VRAM & CU Estimator ---

    def list_model_presets(self) -> list[ModelPresetInfo]:
        return list_model_presets()

    async def estimate_model_fit(self, req: EstimateFitRequest) -> EstimateFitResponse:
        try:
            return await estimate_model_fit(req)
        except ValueError as exc:
            raise ServiceError("INVALID_ESTIMATE_REQUEST", str(exc), status_code=422) from exc

    # --- Auth & API Keys ---

    async def create_api_key(self, req: CreateApiKeyRequest) -> CreateApiKeyResponse:
        plaintext, prefix, key_hash = AuthCrypto.generate_api_key()
        rec = await self.storage.create_api_key(
            name=req.name, key_prefix=prefix, key_hash=key_hash, scopes=req.scopes
        )
        return CreateApiKeyResponse(api_key=rec, plaintext_key=plaintext)

    async def list_api_keys(self) -> list[ApiKeyRecord]:
        return await self.storage.list_api_keys()

    async def revoke_api_key(self, key_id: str) -> ApiKeyRecord:
        revoked = await self.storage.revoke_api_key(key_id)
        if revoked is None:
            raise ServiceError(
                "API_KEY_NOT_FOUND", f"API key '{key_id}' not found", status_code=404
            )
        return revoked

    @staticmethod
    def _redact_job(
        job: JobRecord, *, strip_script: bool = False, minimal: bool = False
    ) -> JobRecord:
        if minimal:
            # Minimal redacted JobRecord for jobs:write-only callers lacking jobs:read (P1-02)
            return job.model_copy(
                update={
                    "idempotency_key": "[REDACTED]",
                    "payload_hash": "[REDACTED]",
                    "payload": {"script_content": "[REDACTED]"},
                    "lease_owner": None,
                    "error_message": None,
                }
            )
        payload = dict(job.payload)
        raw_env = payload.get("env_vars")
        if isinstance(raw_env, dict) and raw_env:
            payload["env_vars"] = {str(k): "[REDACTED]" for k in raw_env}
        elif isinstance(payload.get("env_var_keys"), list) and payload["env_var_keys"]:
            payload["env_vars"] = {str(k): "[REDACTED]" for k in payload["env_var_keys"]}
        payload.pop("env_vault_ref", None)
        payload.pop("env_var_keys", None)
        payload.pop("env_vars_digest", None)
        if strip_script and "script_content" in payload:
            payload["script_content"] = "[REDACTED]"
        return job.model_copy(update={"payload": payload})

    async def authenticate_api_key(
        self, plaintext: str, required_scope: str | None = None
    ) -> ApiKeyRecord:
        key_hash = AuthCrypto.hash_api_key(plaintext)
        rec = await self.storage.find_active_api_key_by_hash(key_hash)
        if rec is None:
            raise ServiceError("UNAUTHORIZED", "Invalid or revoked API key", status_code=401)
        principal = AuthPrincipal(kind="api_key", scopes=list(rec.scopes), api_key_id=rec.id)
        if not principal.has_scope(required_scope):
            raise ServiceError(
                "FORBIDDEN",
                f"API key lacks required scope '{required_scope}'",
                status_code=403,
            )
        return rec

    async def authenticate_api_key_principal(
        self, plaintext: str, required_scope: str | None = None
    ) -> AuthPrincipal:
        rec = await self.authenticate_api_key(plaintext, required_scope=required_scope)
        return AuthPrincipal(kind="api_key", scopes=list(rec.scopes), api_key_id=rec.id)

    async def authenticate_session(
        self, raw_token: str, required_scope: str | None = None
    ) -> AuthPrincipal:
        if not raw_token or len(raw_token) > 256:
            raise ServiceError("UNAUTHORIZED", "Invalid session", status_code=401)
        token_hash = AuthCrypto.hash_session_token(raw_token)
        found = await self.storage.find_active_session_by_token_hash(token_hash)
        if found is None:
            raise ServiceError("UNAUTHORIZED", "Session expired or revoked", status_code=401)
        session, user = found
        scopes = list(ROLE_SCOPES[user.role])
        principal = AuthPrincipal(
            kind="session",
            scopes=scopes,
            session_id=session.id,
            user=user,
            csrf_token=session.csrf_token,
        )
        if not principal.has_scope(required_scope):
            raise ServiceError(
                "FORBIDDEN",
                f"Role '{user.role.value}' lacks required scope '{required_scope}'",
                status_code=403,
            )
        return principal

    async def revalidate_auth_principal(
        self, principal: AuthPrincipal, *, required_scope: str | None = None
    ) -> AuthPrincipal:
        """Re-check live session/user/API-key status (used by long-lived SSE streams)."""
        if principal.kind == "session":
            if not principal.session_id:
                raise ServiceError(
                    "SESSION_REVOKED", "Session is no longer active", status_code=401
                )
            found = await self.storage.find_active_session_by_id(principal.session_id)
            if found is None:
                raise ServiceError(
                    "SESSION_REVOKED", "Session is no longer active", status_code=401
                )
            session, user = found
            refreshed = AuthPrincipal(
                kind="session",
                scopes=list(ROLE_SCOPES[user.role]),
                session_id=session.id,
                user=user,
                csrf_token=session.csrf_token,
            )
            if not refreshed.has_scope(required_scope):
                raise ServiceError("FORBIDDEN", "Permissions changed or revoked", status_code=403)
            return refreshed
        if not principal.api_key_id:
            raise ServiceError("UNAUTHORIZED", "Invalid API key principal", status_code=401)
        rec = await self.storage.find_active_api_key_by_id(principal.api_key_id)
        if rec is None:
            raise ServiceError("UNAUTHORIZED", "API key has been revoked", status_code=401)
        refreshed = AuthPrincipal(kind="api_key", scopes=list(rec.scopes), api_key_id=rec.id)
        if not refreshed.has_scope(required_scope):
            raise ServiceError("FORBIDDEN", "API key scope no longer granted", status_code=403)
        return refreshed

    @staticmethod
    def _compute_adaptive_tier(
        ip_count: int, user_count: int, pair_count: int
    ) -> tuple[bool, int]:
        if pair_count >= 8 or user_count >= 10 or ip_count >= 15:
            return True, 3
        peak = max(ip_count, user_count, pair_count)
        if peak <= 2:
            return False, 0
        if peak <= 5:
            return False, 1
        return False, 2

    async def _verify_altcha_and_consume(
        self, payload_b64: str | None, *, min_tier: int
    ) -> None:
        if not self.settings.altcha_enabled:
            return
        try:
            challenge_hash, expires_unix = AltchaCrypto.verify_payload(
                payload_b64 or "",
                self._get_altcha_hmac_key(),
                min_tier=min_tier,
            )
        except AltchaError as exc:
            raise ServiceError(exc.error_code, exc.message, status_code=400) from exc
        try:
            consumed = await self.storage.consume_altcha_challenge(challenge_hash, expires_unix)
        except Exception as exc:
            logger.exception("Failed to record ALTCHA challenge consumption")
            raise ServiceError(
                "AUTH_STORAGE_UNAVAILABLE",
                "Authentication storage temporarily unavailable",
                status_code=503,
                retryable=True,
                headers={"Retry-After": "5"},
            ) from exc
        if not consumed:
            raise ServiceError(
                "CHALLENGE_REPLAYED",
                "Verification challenge has already been used; please refresh and retry",
                status_code=400,
            )

    async def auth_status(
        self,
        *,
        transport_secure: bool,
        session_cookie: str | None = None,
    ) -> AuthStatusResponse:
        user_count = await self.storage.count_users()
        active_keys = await self.storage.count_active_api_keys()
        needs_setup = user_count == 0
        authenticated = False
        if not needs_setup and session_cookie and len(session_cookie) <= 256:
            token_hash = AuthCrypto.hash_session_token(session_cookie)
            authenticated = (
                await self.storage.find_active_session_by_token_hash(token_hash) is not None
            )
        return AuthStatusResponse(
            needs_setup=needs_setup,
            authenticated=authenticated,
            altcha_enabled=self.settings.altcha_enabled,
            transport_secure=transport_secure,
            setup_requires_token=needs_setup and self._setup_token is not None,
            has_existing_api_keys=active_keys > 0,
            allow_insecure_http_auth=self.settings.allow_insecure_http_auth,
        )

    async def auth_challenge(
        self, *, client_ip: str, username: str | None = None
    ) -> AltchaChallengeResponse:
        allowed, retry_after = self._challenge_limiter.allow(client_ip)
        if not allowed:
            raise ServiceError(
                "CHALLENGE_RATE_LIMITED",
                "Too many challenge requests; please slow down",
                status_code=429,
                retryable=True,
                headers={"Retry-After": str(retry_after)},
            )
        since_unix = int(time.time()) - 900
        ip_key = f"ip:{client_ip}"
        keys = [ip_key]
        norm_user = AuthCrypto.normalize_username(username) if username else ""
        if norm_user:
            keys.extend([f"user:{norm_user}", f"pair:{client_ip}:{norm_user}"])
        counts = await self.storage.count_recent_login_attempts(keys, since_unix=since_unix)
        async with self._inflight_lock:
            eff_ip = counts.get(ip_key, 0) + self._inflight_by_ip.get(client_ip, 0)
            eff_user = (
                counts.get(f"user:{norm_user}", 0) + self._inflight_by_user.get(norm_user, 0)
                if norm_user
                else 0
            )
            eff_pair = (
                counts.get(f"pair:{client_ip}:{norm_user}", 0)
                + self._inflight_by_pair.get(f"{client_ip}:{norm_user}", 0)
                if norm_user
                else 0
            )
        _locked, tier = self._compute_adaptive_tier(eff_ip, eff_user, eff_pair)
        # Issue tier 2 even when locked so challenge endpoint never leaks account lockout status
        data = AltchaCrypto.create_challenge(self._get_altcha_hmac_key(), tier=min(tier, 2))
        return AltchaChallengeResponse.model_validate(data)

    async def auth_setup(
        self,
        req: AuthSetupRequest,
        *,
        client_ip: str,
        user_agent: str | None,
        bearer_token: str | None = None,
    ) -> tuple[AuthMeResponse, str, int]:
        allowed, retry_after = self._auth_submit_limiter.allow(f"setup:{client_ip}")
        if not allowed:
            raise ServiceError(
                "AUTH_RATE_LIMITED",
                "Too many setup requests; retry shortly",
                status_code=429,
                retryable=True,
                headers={"Retry-After": str(retry_after)},
            )

        if await self.storage.count_users() > 0:
            raise ServiceError(
                "SETUP_ALREADY_COMPLETED",
                "Initial administrator account has already been configured",
                status_code=409,
            )

        setup_bucket = f"setup:{client_ip}"
        since_unix = int(time.time()) - 900
        setup_counts = await self.storage.count_recent_login_attempts(
            [setup_bucket], since_unix=since_unix
        )
        if setup_counts.get(setup_bucket, 0) >= 5:
            raise ServiceError(
                "AUTH_RATE_LIMITED",
                "Too many failed setup attempts; please wait 15 minutes",
                status_code=429,
                retryable=True,
                headers={"Retry-After": "900"},
            )

        # Proof-of-authority verification (P0-1): existing admin Bearer OR one-time Setup Token
        authorized = False
        if bearer_token is not None:
            try:
                await self.authenticate_api_key(bearer_token, required_scope="admin")
                authorized = True
            except ServiceError:
                authorized = False
        elif self._setup_token is not None and req.setup_token is not None:
            authorized = hmac.compare_digest(
                req.setup_token.strip().encode("utf-8"), self._setup_token.encode("utf-8")
            )

        if not authorized:
            await self.storage.record_login_attempts(
                [setup_bucket], attempted_at_unix=int(time.time())
            )
            raise ServiceError(
                "SETUP_TOKEN_INVALID",
                "Valid one-time Setup Token (from $DATA_DIR/.setup_token) "
                "or an existing admin Bearer API key is required for initial setup",
                status_code=403,
            )

        await self._verify_altcha_and_consume(req.altcha_payload, min_tier=0)

        try:
            clean_username = AuthCrypto.validate_username(req.username)
            AuthCrypto.validate_password(req.password)
        except ValueError as exc:
            raise ServiceError("INVALID_USER_INPUT", str(exc), status_code=422) from exc

        clean_display = req.display_name.strip()
        if not clean_display:
            raise ServiceError(
                "INVALID_USER_INPUT", "Display name cannot be empty", status_code=422
            )

        try:
            pw_hash = await AuthCrypto.hash_password_async(req.password, pool=self._password_pool)
        except PasswordPoolBusyError as exc:
            raise ServiceError(
                "AUTH_BUSY",
                str(exc),
                status_code=503,
                retryable=True,
                headers={"Retry-After": "2"},
            ) from exc

        try:
            user = await self.storage.atomic_create_initial_admin(
                username=clean_username,
                display_name=clean_display,
                password_hash=pw_hash,
            )
        except SetupAlreadyCompletedError as exc:
            raise ServiceError(
                "SETUP_ALREADY_COMPLETED", str(exc), status_code=409
            ) from exc

        self._setup_token = None
        self._delete_setup_token_file(self.settings.setup_token_path)
        await self.storage.clear_login_attempts([setup_bucket])

        ttl_seconds = max(3600, self.settings.session_ttl_hours * 3600)
        raw_token, token_hash = AuthCrypto.generate_session_token()
        csrf_token = AuthCrypto.generate_csrf_token()
        await self.storage.create_session(
            user_id=user.id,
            token_hash=token_hash,
            csrf_token=csrf_token,
            ip_hint=client_ip[:64],
            user_agent=(user_agent or "")[:256] or None,
            expires_at=now_ms() + ttl_seconds * 1000,
        )
        refreshed_user = await self.storage.get_user_by_id(user.id) or user
        me = AuthMeResponse(
            user=refreshed_user,
            csrf_token=csrf_token,
            scopes=list(ROLE_SCOPES[refreshed_user.role]),
        )
        return me, raw_token, ttl_seconds

    async def auth_login(
        self,
        req: AuthLoginRequest,
        *,
        client_ip: str,
        user_agent: str | None,
    ) -> tuple[AuthMeResponse, str, int | None]:
        allowed, retry_after = self._auth_submit_limiter.allow(f"login:{client_ip}")
        if not allowed:
            raise ServiceError(
                "AUTH_RATE_LIMITED",
                "Too many login requests; retry shortly",
                status_code=429,
                retryable=True,
                headers={"Retry-After": str(retry_after)},
            )

        norm_user = AuthCrypto.normalize_username(req.username)
        if not norm_user:
            raise ServiceError(
                "INVALID_CREDENTIALS", "Invalid username or password", status_code=401
            )

        ip_key = f"ip:{client_ip}"
        user_key = f"user:{norm_user}"
        pair_key = f"pair:{client_ip}:{norm_user}"
        pair_mem_key = f"{client_ip}:{norm_user}"
        since_unix = int(time.time()) - 900

        # Read recent failure counts BEFORE entering the in-memory reservation lock
        # so SQLite I/O never serializes concurrent login evaluations (Pi P2-4).
        counts = await self.storage.count_recent_login_attempts(
            [ip_key, user_key, pair_key], since_unix=since_unix
        )
        # Atomic in-flight reservation + adaptive tier evaluation (P1-1)
        async with self._inflight_lock:
            cur_ip_inf = self._inflight_by_ip.get(client_ip, 0)
            cur_user_inf = self._inflight_by_user.get(norm_user, 0)
            cur_pair_inf = self._inflight_by_pair.get(pair_mem_key, 0)
            if self._inflight_global >= 6 or cur_ip_inf >= 3 or cur_user_inf >= 2:
                raise ServiceError(
                    "AUTH_RATE_LIMITED",
                    "Too many concurrent login attempts; retry shortly",
                    status_code=429,
                    retryable=True,
                    headers={"Retry-After": "5"},
                )
            eff_ip = counts.get(ip_key, 0) + cur_ip_inf
            eff_user = counts.get(user_key, 0) + cur_user_inf
            eff_pair = counts.get(pair_key, 0) + cur_pair_inf
            locked, required_tier = self._compute_adaptive_tier(eff_ip, eff_user, eff_pair)
            if locked:
                raise ServiceError(
                    "AUTH_RATE_LIMITED",
                    "Too many failed login attempts; temporarily locked for 15 minutes",
                    status_code=429,
                    retryable=True,
                    headers={"Retry-After": "900"},
                )
            self._inflight_global += 1
            self._inflight_by_ip[client_ip] = cur_ip_inf + 1
            self._inflight_by_user[norm_user] = cur_user_inf + 1
            self._inflight_by_pair[pair_mem_key] = cur_pair_inf + 1

        try:
            await self._verify_altcha_and_consume(req.altcha_payload, min_tier=required_tier)
            found = await self.storage.get_user_auth_by_username(req.username.strip())
            cred_version: int | None = None
            try:
                if found is not None:
                    user_rec, pw_hash, cred_version = found
                    pw_ok = await AuthCrypto.verify_password_async(
                        req.password, pw_hash, pool=self._password_pool
                    )
                else:
                    user_rec = None
                    pw_ok = await AuthCrypto.verify_dummy_password_async(
                        req.password, pool=self._password_pool
                    )
            except PasswordPoolBusyError as exc:
                raise ServiceError(
                    "AUTH_BUSY",
                    str(exc),
                    status_code=503,
                    retryable=True,
                    headers={"Retry-After": "2"},
                ) from exc

            if user_rec is None or not pw_ok or user_rec.disabled:
                # Commit failure counts BEFORE releasing in-flight reservation slot
                await self.storage.record_login_attempts(
                    [ip_key, user_key, pair_key], attempted_at_unix=int(time.time())
                )
                raise ServiceError(
                    "INVALID_CREDENTIALS",
                    "Invalid username or password",
                    status_code=401,
                )

            server_ttl_s = (
                max(3600, self.settings.session_ttl_hours * 3600)
                if req.remember_me
                else 24 * 3600
            )
            cookie_max_age: int | None = server_ttl_s if req.remember_me else None
            raw_token, token_hash = AuthCrypto.generate_session_token()
            csrf_token = AuthCrypto.generate_csrf_token()
            try:
                await self.storage.create_session(
                    user_id=user_rec.id,
                    token_hash=token_hash,
                    csrf_token=csrf_token,
                    ip_hint=client_ip[:64],
                    user_agent=(user_agent or "")[:256] or None,
                    expires_at=now_ms() + server_ttl_s * 1000,
                    mark_last_login=True,
                    expected_credential_version=cred_version,
                )
            except CredentialStaleError as exc:
                raise ServiceError(
                    "INVALID_CREDENTIALS",
                    "Credentials changed or account was disabled during sign-in; please retry",
                    status_code=401,
                ) from exc

            # Clear user & pair counters only after session creation succeeds
            await self.storage.clear_login_attempts([user_key, pair_key])

            refreshed_user = await self.storage.get_user_by_id(user_rec.id) or user_rec
            me = AuthMeResponse(
                user=refreshed_user,
                csrf_token=csrf_token,
                scopes=list(ROLE_SCOPES[refreshed_user.role]),
            )
            return me, raw_token, cookie_max_age
        finally:
            async with self._inflight_lock:
                self._inflight_global = max(0, self._inflight_global - 1)
                rem_ip = self._inflight_by_ip.get(client_ip, 1) - 1
                if rem_ip <= 0:
                    self._inflight_by_ip.pop(client_ip, None)
                else:
                    self._inflight_by_ip[client_ip] = rem_ip
                rem_u = self._inflight_by_user.get(norm_user, 1) - 1
                if rem_u <= 0:
                    self._inflight_by_user.pop(norm_user, None)
                else:
                    self._inflight_by_user[norm_user] = rem_u
                rem_p = self._inflight_by_pair.get(pair_mem_key, 1) - 1
                if rem_p <= 0:
                    self._inflight_by_pair.pop(pair_mem_key, None)
                else:
                    self._inflight_by_pair[pair_mem_key] = rem_p

    async def auth_logout(self, principal: AuthPrincipal) -> None:
        if principal.session_id:
            await self.storage.revoke_session(principal.session_id)

    async def auth_logout_all(self, principal: AuthPrincipal) -> int:
        if principal.user is None:
            return 0
        return await self.storage.revoke_all_user_sessions(principal.user.id)

    async def auth_change_password(
        self,
        principal: AuthPrincipal,
        req: ChangePasswordRequest,
        *,
        client_ip: str,
        user_agent: str | None,
    ) -> tuple[AuthMeResponse, str, int]:
        if principal.kind != "session" or principal.user is None or not principal.session_id:
            raise ServiceError(
                "SESSION_REQUIRED",
                "Password change requires an active web session",
                status_code=403,
            )
        found = await self.storage.get_user_auth_by_id(principal.user.id)
        if found is None:
            raise ServiceError("UNAUTHORIZED", "User not found", status_code=401)
        user_rec, current_hash, cred_version = found
        if user_rec.disabled:
            raise ServiceError("UNAUTHORIZED", "Account is disabled", status_code=401)

        try:
            AuthCrypto.validate_password(req.new_password)
        except ValueError as exc:
            raise ServiceError("INVALID_USER_INPUT", str(exc), status_code=422) from exc

        try:
            ok = await AuthCrypto.verify_password_async(
                req.current_password, current_hash, pool=self._password_pool
            )
            if not ok:
                raise ServiceError(
                    "INVALID_CURRENT_PASSWORD",
                    "Current password is incorrect",
                    status_code=401,
                )
            new_hash = await AuthCrypto.hash_password_async(
                req.new_password, pool=self._password_pool
            )
        except PasswordPoolBusyError as exc:
            raise ServiceError(
                "AUTH_BUSY",
                str(exc),
                status_code=503,
                retryable=True,
                headers={"Retry-After": "2"},
            ) from exc

        ttl_seconds = max(3600, self.settings.session_ttl_hours * 3600)
        raw_token, token_hash = AuthCrypto.generate_session_token()
        csrf_token = AuthCrypto.generate_csrf_token()
        try:
            await self.storage.change_password_atomic(
                user_rec.id,
                expected_credential_version=cred_version,
                expected_session_id=principal.session_id,
                new_password_hash=new_hash,
                new_token_hash=token_hash,
                new_csrf_token=csrf_token,
                ip_hint=client_ip[:64],
                user_agent=(user_agent or "")[:256] or None,
                expires_at=now_ms() + ttl_seconds * 1000,
            )
        except (UserNotFoundError, CredentialStaleError) as exc:
            raise ServiceError("SESSION_REVOKED", str(exc), status_code=401) from exc

        refreshed = await self.storage.get_user_by_id(user_rec.id) or user_rec
        me = AuthMeResponse(
            user=refreshed,
            csrf_token=csrf_token,
            scopes=list(ROLE_SCOPES[refreshed.role]),
        )
        return me, raw_token, ttl_seconds

    # --- Team User Management (Admin Only) ---

    async def list_users(self) -> list[UserRecord]:
        return await self.storage.list_users()

    async def create_user(self, req: CreateUserRequest) -> UserRecord:
        try:
            clean_username = AuthCrypto.validate_username(req.username)
            AuthCrypto.validate_password(req.password)
        except ValueError as exc:
            raise ServiceError("INVALID_USER_INPUT", str(exc), status_code=422) from exc
        clean_display = req.display_name.strip()
        if not clean_display:
            raise ServiceError(
                "INVALID_USER_INPUT", "Display name cannot be empty", status_code=422
            )
        try:
            pw_hash = await AuthCrypto.hash_password_async(req.password, pool=self._password_pool)
        except PasswordPoolBusyError as exc:
            raise ServiceError(
                "AUTH_BUSY",
                str(exc),
                status_code=503,
                retryable=True,
                headers={"Retry-After": "2"},
            ) from exc
        try:
            return await self.storage.create_user(
                username=clean_username,
                display_name=clean_display,
                password_hash=pw_hash,
                role=req.role,
            )
        except UserAlreadyExistsError as exc:
            raise ServiceError("USER_EXISTS", str(exc), status_code=409) from exc

    async def update_user(self, user_id: str, req: UpdateUserRequest) -> UserRecord:
        clean_display: str | None = None
        if req.display_name is not None:
            clean_display = req.display_name.strip()
            if not clean_display:
                raise ServiceError(
                    "INVALID_USER_INPUT", "Display name cannot be empty", status_code=422
                )
        try:
            return await self.storage.update_user_atomic(
                user_id,
                display_name=clean_display,
                role=req.role,
                disabled=req.disabled,
            )
        except UserNotFoundError as exc:
            raise ServiceError("USER_NOT_FOUND", str(exc), status_code=404) from exc
        except LastAdminProtectedError as exc:
            raise ServiceError("LAST_ADMIN_PROTECTED", str(exc), status_code=409) from exc

    async def admin_reset_user_password(
        self, user_id: str, req: AdminResetPasswordRequest
    ) -> UserRecord:
        try:
            AuthCrypto.validate_password(req.new_password)
        except ValueError as exc:
            raise ServiceError("INVALID_USER_INPUT", str(exc), status_code=422) from exc
        try:
            new_hash = await AuthCrypto.hash_password_async(
                req.new_password, pool=self._password_pool
            )
        except PasswordPoolBusyError as exc:
            raise ServiceError(
                "AUTH_BUSY",
                str(exc),
                status_code=503,
                retryable=True,
                headers={"Retry-After": "2"},
            ) from exc
        try:
            return await self.storage.admin_reset_password_atomic(
                user_id, new_password_hash=new_hash
            )
        except UserNotFoundError as exc:
            raise ServiceError("USER_NOT_FOUND", str(exc), status_code=404) from exc

    # --- Owner-Scoped Resource Authorization Helpers (P1-5) ---

    @staticmethod
    def _idempotency_namespace(principal: AuthPrincipal | None) -> str:
        if principal is None:
            return ""
        if principal.kind == "session" and principal.user_id:
            return f"user:{principal.user_id}"
        if principal.kind == "api_key" and principal.api_key_id:
            return f"apikey:{principal.api_key_id}"
        return ""

    @staticmethod
    def _assert_job_access(job: JobRecord, principal: AuthPrincipal | None) -> None:
        if principal is None or not principal.is_owner_restricted:
            return
        if job.owner_user_id != principal.user_id:
            raise ServiceError(
                "FORBIDDEN",
                "You do not have permission to access this job",
                status_code=403,
            )

    async def _assert_artifact_access(
        self, art: ArtifactRecord, principal: AuthPrincipal | None
    ) -> None:
        if principal is None or not principal.is_owner_restricted:
            return
        if art.owner_user_id == principal.user_id:
            return
        if art.job_id and art.job_id != "staged":
            job = await self.storage.get_job(art.job_id)
            if job is not None and job.owner_user_id == principal.user_id:
                return
        raise ServiceError(
            "FORBIDDEN",
            "You do not have permission to access this artifact",
            status_code=403,
        )

    # --- Accounts ---

    @staticmethod
    def _sanitize_credential_error(
        exc: Exception, raw_creds: dict[str, Any] | None
    ) -> str:
        """Strip raw credential values and quoted inputs from HTTP 422 validation errors (P2-04)."""
        secrets_list: list[str] = []
        short_secrets: list[str] = []
        if isinstance(raw_creds, dict):
            for val in raw_creds.values():
                if isinstance(val, str):
                    if len(val) >= 6:
                        secrets_list.append(val)
                    elif len(val) >= 4:
                        short_secrets.append(val)
        msg = LogSanitizer(secrets_list).sanitize_line(str(exc))
        for short_val in sorted(short_secrets, key=len, reverse=True):
            if short_val in msg:
                msg = msg.replace(short_val, "[REDACTED]")
        # Redact Python int()/float() literal echoes like "base 10: '...'"
        msg = re.sub(r"base 10:\s*'.*'", "base 10: '[REDACTED]'", msg)
        return msg[:300]

    def _encrypt_job_env_payload(
        self, base_payload: dict[str, Any], env_vars: dict[str, str]
    ) -> tuple[dict[str, Any], str | None]:
        """Encrypt job env_vars into AES-256-GCM Vault under a per-attempt unique random key.

        Unique keys eliminate concurrent idempotent Vault delete races (P1-06, F-08).
        """
        if not env_vars:
            payload = dict(base_payload)
            payload["env_vars"] = {}
            return payload, None
        if self.vault is None:
            raise ServiceError(
                "VAULT_UNAVAILABLE",
                "Credential vault is required to submit encrypted job env_vars",
                status_code=503,
            )
        clean_env = {str(k): str(v) for k, v in env_vars.items()}
        env_digest = hashlib.sha256(
            json.dumps(clean_env, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        env_vault_ref = f"je_{secrets.token_hex(16)}"
        self._in_flight_vault_refs.add(env_vault_ref)
        try:
            self.vault.save_account_secret_json(
                env_vault_ref,
                JOB_ENV_VAULT_NAMESPACE,
                clean_env,
                overwrite=False,
            )
        except BaseException:
            self._in_flight_vault_refs.discard(env_vault_ref)
            raise
        payload = dict(base_payload)
        payload.pop("env_vars", None)
        payload["env_var_keys"] = sorted(clean_env.keys())
        payload["env_vars_digest"] = env_digest
        payload["env_vault_ref"] = env_vault_ref
        return payload, env_vault_ref

    async def _cleanup_uncommitted_job_vault_ref(self, env_vault_ref: str | None) -> None:
        """Delete a per-attempt Vault ref ONLY if SQLite does not reference it (P1-06)."""
        if env_vault_ref is None or self.vault is None:
            return
        try:
            still_referenced = await asyncio.shield(
                self.storage.has_job_referencing_env_vault(env_vault_ref)
            )
        except BaseException:
            still_referenced = True
        if not still_referenced:
            with contextlib.suppress(Exception):
                self.vault.delete_account_secret_json(env_vault_ref, JOB_ENV_VAULT_NAMESPACE)

    async def create_account(self, req: CreateAccountRequest) -> AccountRecord:
        existing = await self.storage.get_account(req.id)
        if existing is not None:
            raise ServiceError(
                "ACCOUNT_EXISTS", f"Account '{req.id}' already exists", status_code=409
            )
        if not self.providers.has(req.provider):
            raise ServiceError(
                "PROVIDER_NOT_AVAILABLE",
                f"Compute provider '{req.provider}' is not enabled",
                status_code=400,
            )
        if req.provider in _CREDENTIAL_REQUIRED_PROVIDERS and req.credentials is None:
            raise ServiceError(
                "INVALID_CREDENTIALS",
                f"Provider '{req.provider}' requires credentials on account creation",
                status_code=422,
            )
        creds_to_store: dict[str, Any] | None = req.credentials
        if creds_to_store is not None:
            if req.provider == "runpod":
                try:
                    creds_to_store = ensure_runpod_ssh_keypair(creds_to_store)
                except (TypeError, ValueError) as exc:
                    raise ServiceError(
                        "INVALID_CREDENTIALS",
                        self._sanitize_credential_error(exc, req.credentials),
                        status_code=422,
                    ) from exc
            validator = _CREDENTIAL_VALIDATORS.get(req.provider)
            if validator is not None:
                try:
                    validator(creds_to_store)
                except (TypeError, ValueError) as exc:
                    raise ServiceError(
                        "INVALID_CREDENTIALS",
                        self._sanitize_credential_error(exc, req.credentials),
                        status_code=422,
                    ) from exc
            if self.vault is None:
                raise ServiceError(
                    "VAULT_NOT_CONFIGURED",
                    "CredentialVault is required to store encrypted provider credentials",
                    status_code=500,
                )
        try:
            account = await self.storage.create_account(
                account_id=req.id,
                provider=req.provider,
                label=req.label,
                max_monthly_cu=req.max_monthly_cu,
            )
        except Exception as exc:
            if "UNIQUE constraint failed" in str(exc):
                raise ServiceError(
                    "ACCOUNT_EXISTS", f"Account '{req.id}' already exists", status_code=409
                ) from exc
            raise
        if creds_to_store is not None and self.vault is not None:
            try:
                self.vault.save_account_secret_json(
                    req.id, req.provider, creds_to_store, overwrite=False
                )
            except Exception:
                await self.storage.delete_account(req.id)
                raise
        return account

    async def _read_proxy_status(self, account_id: str) -> tuple[bool, str | None]:
        """Load proxy configured/hint off-loop, isolating corrupt Vault entries per account."""
        if self.vault is None:
            return (False, None)
        vault = self.vault

        def _load() -> tuple[bool, str | None]:
            try:
                proxy_url = vault.load_account_egress_proxy(account_id)
            except Exception as exc:
                logger.warning(
                    "Failed to decrypt Colab egress proxy for account '%s': %s",
                    account_id,
                    LogSanitizer().sanitize_line(str(exc)),
                )
                return (vault.has_account_egress_proxy(account_id), "[vault error]")
            return (bool(proxy_url), mask_proxy_url(proxy_url))

        return await asyncio.to_thread(_load)

    async def _enrich_account(
        self,
        acc: AccountRecord,
        *,
        usage_override: tuple[int, int, int | None] | None = None,
    ) -> AccountRecord:
        if acc.provider != "colab":
            return acc
        proxy_configured, proxy_hint = await self._read_proxy_status(acc.id)
        if usage_override is not None:
            c1h, c24h, next_avail = usage_override
        else:
            c1h, c24h, next_avail = await self.storage.get_account_assign_usage(
                acc.id,
                limit_1h=self.settings.colab_assign_limit_1h,
                limit_24h=self.settings.colab_assign_limit_24h,
                min_spacing_seconds=self.settings.colab_assign_min_spacing_seconds,
            )
        return acc.model_copy(
            update={
                "assign_proxy_configured": proxy_configured,
                "assign_proxy_hint": proxy_hint,
                "assign_attempts_1h": c1h,
                "assign_limit_1h": self.settings.colab_assign_limit_1h,
                "assign_attempts_24h": c24h,
                "assign_limit_24h": self.settings.colab_assign_limit_24h,
                "assign_next_available_at": next_avail,
            }
        )

    async def list_accounts(self) -> list[AccountRecord]:
        accounts = await self.storage.list_accounts()
        colab_ids = [a.id for a in accounts if a.provider == "colab"]
        usage_map = await self.storage.get_accounts_assign_usage_batch(
            colab_ids,
            limit_1h=self.settings.colab_assign_limit_1h,
            limit_24h=self.settings.colab_assign_limit_24h,
            min_spacing_seconds=self.settings.colab_assign_min_spacing_seconds,
        )
        return [
            await self._enrich_account(a, usage_override=usage_map.get(a.id))
            for a in accounts
        ]

    async def update_account_proxy(
        self, account_id: str, req: UpdateAccountProxyRequest
    ) -> AccountRecord:
        acc = await self.storage.get_account(account_id)
        if acc is None:
            raise ServiceError(
                "ACCOUNT_NOT_FOUND", f"Account '{account_id}' not found", status_code=404
            )
        if acc.provider != "colab":
            raise ServiceError(
                "PROVIDER_PROXY_UNSUPPORTED",
                f"Egress proxy configuration is only supported for Colab accounts, "
                f"not '{acc.provider}'",
                status_code=400,
            )
        if self.vault is None:
            raise ServiceError(
                "VAULT_UNAVAILABLE",
                "Credential vault is unavailable; cannot persist encrypted proxy URL",
                status_code=503,
            )
        if req.assign_proxy_url:
            self.vault.save_account_egress_proxy(account_id, req.assign_proxy_url)
        else:
            self.vault.delete_account_egress_proxy(account_id)
        return await self._enrich_account(acc)

    async def sync_account_usage(self, account_id: str) -> UsageSnapshot:
        acc = await self.storage.get_account(account_id)
        if acc is None:
            raise ServiceError(
                "ACCOUNT_NOT_FOUND", f"Account '{account_id}' not found", status_code=404
            )
        prov = self._resolve_provider(acc.provider)
        caps = prov.capabilities()
        if not caps.supports_usage_query:
            # Verify connectivity & active sessions WITHOUT persisting a bogus 0.0 balance
            try:
                await prov.whoami(account_id)
                active = (
                    len(await prov.list_sessions(account_id))
                    if caps.supports_session_list
                    else 0
                )
            except Exception as exc:
                clean_msg = LogSanitizer().sanitize_line(str(exc))[:300]
                raise ServiceError(
                    "PROVIDER_USAGE_ERROR",
                    f"Failed to verify status for '{account_id}': {clean_msg}",
                    status_code=502,
                    retryable=True,
                ) from exc
            await self.storage.update_account_status(account_id, billing_unit=caps.billing_unit)
            return UsageSnapshot(
                account_id=account_id,
                cu_balance=0.0,
                usage_rate_per_hr=0.0,
                active_assignments=active,
                sampled_at=now_ms(),
                billing_unit=caps.billing_unit,
                voucher_balance=None,
            )

        try:
            usage = await prov.get_usage(account_id)
        except Exception as exc:
            clean_msg = LogSanitizer().sanitize_line(str(exc))[:300]
            raise ServiceError(
                "PROVIDER_USAGE_ERROR",
                f"Failed to query usage for '{account_id}': {clean_msg}",
                status_code=502,
                retryable=True,
            ) from exc
        return await self.storage.record_usage_snapshot(
            account_id=account_id,
            cu_balance=usage.cu_balance,
            usage_rate_per_hr=usage.usage_rate_per_hr,
            active_assignments=usage.active_assignments,
            billing_unit=usage.billing_unit,
            voucher_balance=usage.voucher_balance,
        )

    async def unfreeze_account(self, account_id: str) -> AccountRecord:
        acc = await self.storage.get_account(account_id)
        if acc is None:
            raise ServiceError(
                "ACCOUNT_NOT_FOUND", f"Account '{account_id}' not found", status_code=404
            )
        current_mode = "mock" if self.settings.provider_mode == "mock" else "live"
        # Block cross-mode unfreeze so Mock mode can NEVER unfreeze a live-frozen account (R-05)
        if acc.frozen_provider_mode is not None and acc.frozen_provider_mode != current_mode:
            raise ServiceError(
                "CROSS_MODE_UNFREEZE_BLOCKED",
                f"Account '{account_id}' was frozen in '{acc.frozen_provider_mode}' mode; "
                f"refusing to unfreeze in '{current_mode}' mode",
                status_code=502,
            )
        active_rts = await self.storage.list_runtimes(active_only=True)
        unconfirmed_rts: list[str] = []
        for rt in active_rts:
            if rt.account_id != account_id:
                continue
            if rt.provider_mode != current_mode:
                raise ServiceError(
                    "CROSS_MODE_UNFREEZE_BLOCKED",
                    f"Account '{account_id}' has unreleased '{rt.provider_mode}' runtime "
                    f"'{rt.id}'; refusing to unfreeze in '{current_mode}' mode",
                    status_code=502,
                )
            if rt.state in (RuntimeState.UNKNOWN, RuntimeState.STOPPING, RuntimeState.ORPHAN):
                unconfirmed_rts.append(rt.id)
        unconfirmed_eps: list[str] = []
        for ep in await self.storage.list_endpoints():
            if ep.account_id != account_id or not (ep.provider_runtime_id or ep.session_name):
                continue
            if ep.provider_mode != current_mode:
                raise ServiceError(
                    "CROSS_MODE_UNFREEZE_BLOCKED",
                    f"Account '{account_id}' has unreleased '{ep.provider_mode}' endpoint "
                    f"'{ep.id}'; refusing to unfreeze in '{current_mode}' mode",
                    status_code=502,
                )
            if ep.state in ("error", "stopping"):
                unconfirmed_eps.append(ep.id)
        if unconfirmed_rts or unconfirmed_eps:
            raise ServiceError(
                "UNCONFIRMED_RUNTIMES_PENDING",
                f"Account '{account_id}' still has unconfirmed release tracking "
                f"(runtimes={len(unconfirmed_rts)}, endpoints={len(unconfirmed_eps)}); "
                "reconcile/confirm remote release before unfreezing",
                status_code=409,
            )
        prov = self._resolve_provider(acc.provider)
        if not prov.capabilities().supports_session_list:
            raise ServiceError(
                "PROVIDER_CHECK_FAILED",
                f"Provider '{acc.provider}' cannot verify remote session absence before unfreeze",
                status_code=502,
            )
        try:
            remote_sessions = await prov.list_sessions(account_id)
        except Exception as exc:
            clean_msg = LogSanitizer().sanitize_line(str(exc))[:300]
            raise ServiceError(
                "PROVIDER_CHECK_FAILED",
                f"Cannot verify remote sessions before unfreeze: {clean_msg}",
                status_code=502,
                retryable=True,
            ) from exc
        if remote_sessions:
            raise ServiceError(
                "ACCOUNT_HAS_ACTIVE_SESSIONS",
                f"Account '{account_id}' still has {len(remote_sessions)} active remote "
                "session(s); stop them before unfreezing",
                status_code=409,
            )
        # CAS unfreeze: re-verify freeze_epoch AND zero unconfirmed resources inside _write_tx
        # so a new freeze/UNKNOWN runtime arriving during list_sessions() is NEVER clobbered (P1-03)
        status_code_res, updated = await self.storage.atomic_unfreeze_account_if_clean(
            account_id,
            expected_freeze_epoch=acc.freeze_epoch,
            current_mode=current_mode,
        )
        if status_code_res == "mode_mismatch":
            raise ServiceError(
                "CROSS_MODE_UNFREEZE_BLOCKED",
                f"Account '{account_id}' cannot be unfrozen in '{current_mode}' mode",
                status_code=502,
            )
        if status_code_res in ("freeze_epoch_changed", "unconfirmed_resources_pending"):
            raise ServiceError(
                "UNCONFIRMED_RUNTIMES_PENDING",
                f"Account '{account_id}' received a new freeze or unconfirmed runtime while "
                "checking remote sessions; verify release and retry unfreeze",
                status_code=409,
                retryable=True,
            )
        if updated is None:
            raise ServiceError(
                "ACCOUNT_NOT_FOUND", f"Account '{account_id}' not found", status_code=404
            )
        return updated

    # --- Templates ---

    def list_templates(self) -> list[TemplateInfo]:
        return self.templates.list_templates()

    def get_template(self, name: str) -> TemplateInfo:
        tpl = self.templates.get(name)
        if tpl is None:
            raise ServiceError(
                "TEMPLATE_NOT_FOUND", f"Template '{name}' not found", status_code=404
            )
        return tpl.info

    async def run_template(
        self,
        name: str,
        req: RunTemplateRequest,
        *,
        principal: AuthPrincipal | None = None,
    ) -> tuple[JobRecord, bool]:
        tpl = self.templates.get(name)
        if tpl is None:
            raise ServiceError(
                "TEMPLATE_NOT_FOUND", f"Template '{name}' not found", status_code=404
            )
        if self.settings.gpu_kill_switch and req.accelerator != "CPU":
            raise ServiceError(
                "GPU_KILL_SWITCH_ACTIVE",
                "Global GPU kill switch is active; new GPU jobs are blocked",
                status_code=503,
            )

        acc = await self.storage.get_account(req.account_id)
        if acc is None:
            raise ServiceError(
                "ACCOUNT_NOT_FOUND", f"Account '{req.account_id}' not found", status_code=404
            )
        if acc.status != AccountStatus.ACTIVE:
            raise ServiceError(
                "ACCOUNT_NOT_ACTIVE",
                f"Account '{req.account_id}' is '{acc.status.value}'; new jobs blocked",
                status_code=409,
            )

        prov = self._resolve_provider(acc.provider)
        if req.accelerator not in prov.capabilities().accelerators:
            raise ServiceError(
                "UNSUPPORTED_ACCELERATOR",
                f"Accelerator '{req.accelerator}' is not supported by provider '{acc.provider}'",
                status_code=422,
            )

        timeout_s = (
            req.timeout_seconds
            if req.timeout_seconds is not None
            else tpl.info.default_timeout_seconds
        )
        try:
            validated_params = tpl.validate_params(req.params)
            quant_param = validated_params.get("quantization") or validated_params.get("dtype")
            if isinstance(quant_param, str):
                validate_accelerator_quantization(req.accelerator, quant_param)
            estimated_cu = tpl.estimate_cu(req.accelerator, timeout_s, req.max_cu_budget)
        except TemplateBudgetError as exc:
            raise ServiceError("BUDGET_EXCEEDED", str(exc), status_code=422) from exc
        except TemplateValidationError as exc:
            raise ServiceError("TEMPLATE_INVALID_PARAMS", str(exc), status_code=422) from exc
        except ValueError as exc:
            raise ServiceError("UNSUPPORTED_QUANTIZATION", str(exc), status_code=422) from exc

        # Strict template input whitelist (P0-01): reject undeclared, duplicate, or extra files,
        # and ALWAYS derive remote_path exclusively from trusted template.yaml declarations.
        if len(set(req.input_artifact_ids)) != len(req.input_artifact_ids):
            raise ServiceError(
                "DUPLICATE_INPUT_FILE",
                "Duplicate input_artifact_ids are not allowed",
                status_code=422,
            )
        expected_inputs = tpl.info.expected_inputs
        if not expected_inputs and req.input_artifact_ids:
            raise ServiceError(
                "UNEXPECTED_INPUT_FILE",
                f"Template '{tpl.info.name}' does not accept input files",
                status_code=422,
            )
        if len(req.input_artifact_ids) > len(expected_inputs):
            raise ServiceError(
                "UNEXPECTED_INPUT_FILE",
                f"Template '{tpl.info.name}' accepts at most {len(expected_inputs)} input file(s)",
                status_code=422,
            )

        expected_by_name = {
            str(e["filename"]): str(e["remote_path"]) for e in expected_inputs
        }
        input_bindings: list[dict[str, str]] = []
        staged_ids: list[str] = []
        matched_expected_names: set[str] = set()
        for art_id in req.input_artifact_ids:
            art = await self.storage.get_artifact(art_id)
            from_staged = False
            if art is None:
                art = await self.storage.get_staged_upload(art_id)
                from_staged = art is not None
            if art is None:
                raise ServiceError(
                    "ARTIFACT_NOT_FOUND", f"Input artifact '{art_id}' not found", status_code=404
                )
            if from_staged:
                staged_ids.append(art_id)
            await self._assert_artifact_access(art, principal)
            if art.filename in expected_by_name:
                if art.filename in matched_expected_names:
                    raise ServiceError(
                        "DUPLICATE_INPUT_FILE",
                        f"Input '{art.filename}' was bound more than once",
                        status_code=422,
                    )
                expected_name = art.filename
                remote_path = expected_by_name[art.filename]
                matched_expected_names.add(expected_name)
            elif len(expected_inputs) == 1 and len(req.input_artifact_ids) == 1:
                only_expected = expected_inputs[0]
                expected_name = str(only_expected["filename"])
                remote_path = str(only_expected["remote_path"])
                matched_expected_names.add(expected_name)
            else:
                raise ServiceError(
                    "UNEXPECTED_INPUT_FILE",
                    f"Input file '{art.filename}' is not declared by template '{tpl.info.name}'",
                    status_code=422,
                )
            input_bindings.append(
                {
                    "filename": expected_name,
                    "rel_path": art.rel_path,
                    "remote_path": remote_path,
                    "sha256": art.sha256,
                }
            )

        required_names = {str(e["filename"]) for e in expected_inputs}
        missing_inputs = sorted(required_names - matched_expected_names)
        if missing_inputs:
            raise ServiceError(
                "MISSING_REQUIRED_INPUT",
                f"Template '{tpl.info.name}' requires input file(s): {', '.join(missing_inputs)}",
                status_code=422,
            )

        env_vars = tpl.render_env_vars(validated_params, timeout_s)
        base_payload: dict[str, Any] = {
            "accelerator": req.accelerator,
            "script_content": tpl.script_content,
            "template_version": tpl.info.version,
            "template_sha256": tpl.info.content_sha256,
            "input_artifacts": input_bindings,
            "expected_outputs": tpl.info.expected_outputs,
        }
        payload, env_vault_ref = self._encrypt_job_env_payload(base_payload, env_vars)
        current_mode = "mock" if self.settings.provider_mode == "mock" else "live"
        try:
            job, created = await self.storage.submit_job(
                account_id=req.account_id,
                idempotency_key=req.idempotency_key,
                payload=payload,
                template_name=tpl.info.name,
                timeout_seconds=timeout_s,
                max_cu_budget=req.max_cu_budget,
                estimated_cu=estimated_cu,
                owner_user_id=principal.user_id if principal is not None else None,
                idempotency_namespace=self._idempotency_namespace(principal),
                provider_mode=current_mode,
                staged_upload_ids=staged_ids,
            )
        except IdempotencyConflictError as exc:
            await self._cleanup_uncommitted_job_vault_ref(env_vault_ref)
            raise ServiceError("IDEMPOTENCY_CONFLICT", str(exc), status_code=409) from exc
        except MonthlyBudgetExceededError as exc:
            await self._cleanup_uncommitted_job_vault_ref(env_vault_ref)
            raise ServiceError("MONTHLY_BUDGET_EXCEEDED", str(exc), status_code=422) from exc
        except StagedUploadExpiredError as exc:
            await self._cleanup_uncommitted_job_vault_ref(env_vault_ref)
            raise ServiceError("STAGED_UPLOAD_EXPIRED", str(exc), status_code=422) from exc
        except BaseException:
            await self._cleanup_uncommitted_job_vault_ref(env_vault_ref)
            raise
        finally:
            if env_vault_ref is not None:
                self._in_flight_vault_refs.discard(env_vault_ref)

        if not created:
            if env_vault_ref is not None and self.vault is not None:
                with contextlib.suppress(Exception):
                    self.vault.delete_account_secret_json(
                        env_vault_ref, JOB_ENV_VAULT_NAMESPACE
                    )
            self._assert_job_access(job, principal)

        if created:
            await self.storage.append_event(
                job.id,
                "template_job_submitted",
                {"template": tpl.info.name, "accelerator": req.accelerator, "est_cu": estimated_cu},
            )
        return self._redact_job(job), created

    # --- Artifacts & Staged Uploads ---

    async def upload_staged_input(
        self,
        filename: str,
        data: bytes,
        *,
        principal: AuthPrincipal | None = None,
    ) -> ArtifactRecord:
        if len(data) > self.settings.max_artifact_bytes:
            raise ServiceError(
                "ARTIFACT_TOO_LARGE",
                f"Upload exceeds max size of {self.settings.max_artifact_bytes} bytes",
                status_code=413,
            )
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ".." in filename
            or '"' in filename
            or "\r" in filename
            or "\n" in filename
        ):
            raise ServiceError("INVALID_FILENAME", "Invalid upload filename", status_code=400)
        # Atomically reserve quota slot in SQLite BEFORE writing bytes (R-08)
        owner_id = principal.user_id if principal is not None else None
        max_user_bytes = self.settings.max_artifact_bytes * 10
        max_global_bytes = self.settings.max_artifact_bytes * 40
        rel_path = f"_staged/{secrets.token_hex(12)}_{filename}"
        try:
            up_id = await self.storage.reserve_staged_upload(
                filename=filename,
                rel_path=rel_path,
                size_bytes=len(data),
                owner_user_id=owner_id,
                max_user_count=50,
                max_user_bytes=max_user_bytes,
                max_global_count=200,
                max_global_bytes=max_global_bytes,
            )
        except StagedUploadQuotaError as exc:
            raise ServiceError("UPLOAD_QUOTA_EXCEEDED", str(exc), status_code=413) from exc

        put_task: asyncio.Task[tuple[int, str]] | None = None
        try:
            put_task = asyncio.create_task(self.artifact_store.put_bytes(rel_path, data))
            try:
                # Shield from the VERY FIRST await so outer CancelledError NEVER cancels
                # put_task prematurely while the background to_thread write is still running
                # before os.replace() / S3 put_object() (P1-05, F-07).
                size_bytes, digest = await asyncio.shield(put_task)
            except ValueError as exc:
                raise ServiceError("INVALID_FILENAME", str(exc), status_code=400) from exc
            return await self.storage.confirm_staged_upload(
                up_id, size_bytes=size_bytes, sha256=digest
            )
        except BaseException:
            # Wait UNINTERRUPTIBLY (surviving repeated CancelledError) until the real worker
            # thread finishes (including final os.replace / S3 commit), THEN delete backing object.
            if put_task is not None:
                while not put_task.done():
                    try:
                        await asyncio.shield(put_task)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
            object_deleted = False
            del_task = asyncio.create_task(self.artifact_store.delete(rel_path))
            while not del_task.done():
                try:
                    await asyncio.shield(del_task)
                    object_deleted = True
                except asyncio.CancelledError:
                    continue
                except Exception as del_exc:
                    logger.warning(
                        "Failed to clean staged upload object %s (retaining deleting row): %r",
                        rel_path,
                        del_exc,
                    )
                    break
            db_coro = (
                self.storage.delete_staged_upload(up_id)
                if object_deleted
                else self.storage.mark_staged_upload_deleting(up_id)
            )
            db_task = asyncio.create_task(db_coro)
            while not db_task.done():
                try:
                    await asyncio.shield(db_task)
                except asyncio.CancelledError:
                    continue
                except Exception as db_exc:
                    logger.warning("Failed to reconcile pending upload row %s: %r", up_id, db_exc)
                    break
            raise

    async def upload_job_artifact(
        self,
        job_id: str,
        filename: str,
        data: bytes,
        *,
        principal: AuthPrincipal | None = None,
    ) -> ArtifactRecord:
        job = await self.get_job(job_id, principal=principal)
        if len(data) > self.settings.max_artifact_bytes:
            raise ServiceError(
                "ARTIFACT_TOO_LARGE",
                f"Artifact exceeds max size of {self.settings.max_artifact_bytes} bytes",
                status_code=413,
            )
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ".." in filename
            or '"' in filename
            or "\r" in filename
            or "\n" in filename
        ):
            raise ServiceError("INVALID_FILENAME", "Invalid artifact filename", status_code=400)
        # Immutable path keyed by random token so repeated uploads never overwrite prior artifacts
        rel_path = f"{job_id}/inputs/{secrets.token_hex(8)}_{filename}"
        try:
            size_bytes, digest = await self.artifact_store.put_bytes(rel_path, data)
        except ValueError as exc:
            raise ServiceError("INVALID_FILENAME", str(exc), status_code=400) from exc

        return await self.storage.create_artifact(
            job_id=job_id,
            direction="input",
            filename=filename,
            rel_path=rel_path,
            size_bytes=size_bytes,
            sha256=digest,
            owner_user_id=(
                principal.user_id if principal is not None else job.owner_user_id
            ),
        )

    async def list_job_artifacts(
        self, job_id: str, *, principal: AuthPrincipal | None = None
    ) -> list[ArtifactRecord]:
        await self.get_job(job_id, principal=principal)
        return await self.storage.list_job_artifacts(job_id)

    async def list_job_checkpoints(
        self, job_id: str, *, principal: AuthPrincipal | None = None
    ) -> list[CheckpointRecord]:
        await self.get_job(job_id, principal=principal)
        return await self.storage.list_job_checkpoints(job_id)

    async def upload_job_checkpoint(
        self,
        job_id: str,
        step: int,
        filename: str,
        data: bytes,
        *,
        principal: AuthPrincipal | None = None,
    ) -> CheckpointRecord:
        await self.get_job(job_id, principal=principal)
        if step < 0 or step > 9_223_372_036_854_775_807:
            raise ServiceError(
                "INVALID_CHECKPOINT_STEP",
                "step must be between 0 and 9223372036854775807",
                status_code=400,
            )
        if len(data) > self.settings.max_artifact_bytes:
            raise ServiceError(
                "ARTIFACT_TOO_LARGE",
                f"Checkpoint exceeds max size of {self.settings.max_artifact_bytes} bytes",
                status_code=413,
            )
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ".." in filename
            or '"' in filename
            or "\r" in filename
            or "\n" in filename
        ):
            raise ServiceError("INVALID_FILENAME", "Invalid checkpoint filename", status_code=400)
        rel_path = f"{job_id}/checkpoints/step_{step}_{secrets.token_hex(8)}_{filename}"
        try:
            size_bytes, digest = await self.artifact_store.put_bytes(rel_path, data)
        except ValueError as exc:
            raise ServiceError("INVALID_FILENAME", str(exc), status_code=400) from exc
        try:
            return await self.storage.create_checkpoint(
                job_id=job_id,
                step=step,
                rel_path=rel_path,
                sha256=digest,
                metadata={"size_bytes": size_bytes, "filename": filename},
            )
        except Exception:
            await self.artifact_store.delete(rel_path)
            raise

    async def get_checkpoint_bytes(
        self, checkpoint_id: str, *, principal: AuthPrincipal | None = None
    ) -> tuple[CheckpointRecord, bytes]:
        ckpt = await self.storage.get_checkpoint(checkpoint_id)
        if ckpt is None:
            raise ServiceError(
                "CHECKPOINT_NOT_FOUND",
                f"Checkpoint '{checkpoint_id}' not found",
                status_code=404,
            )
        await self.get_job(ckpt.job_id, principal=principal)
        try:
            data = await self.artifact_store.get_bytes(
                ckpt.rel_path, max_bytes=self.settings.max_artifact_bytes
            )
        except FileNotFoundError as exc:
            raise ServiceError(
                "CHECKPOINT_MISSING",
                "Checkpoint payload missing from storage",
                status_code=404,
            ) from exc
        except ValueError as exc:
            raise ServiceError("INVALID_CHECKPOINT_PATH", str(exc), status_code=400) from exc
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != ckpt.sha256:
            raise ServiceError(
                "CHECKPOINT_INTEGRITY_ERROR",
                "Checkpoint SHA256 verification failed",
                status_code=500,
            )
        return ckpt, data

    async def get_artifact_bytes(
        self, artifact_id: str, *, principal: AuthPrincipal | None = None
    ) -> tuple[ArtifactRecord, bytes]:
        art = await self.storage.get_artifact(artifact_id)
        if art is None:
            art = await self.storage.get_staged_upload(artifact_id)
        if art is None:
            raise ServiceError(
                "ARTIFACT_NOT_FOUND", f"Artifact '{artifact_id}' not found", status_code=404
            )
        await self._assert_artifact_access(art, principal)
        try:
            data = await self.artifact_store.get_bytes(
                art.rel_path, max_bytes=self.settings.max_artifact_bytes
            )
        except FileNotFoundError as exc:
            raise ServiceError(
                "ARTIFACT_MISSING_ON_DISK", "Artifact file missing from storage", status_code=404
            ) from exc
        except ValueError as exc:
            raise ServiceError("INVALID_ARTIFACT_PATH", str(exc), status_code=400) from exc
        if hashlib.sha256(data).hexdigest() != art.sha256:
            raise ServiceError(
                "ARTIFACT_INTEGRITY_ERROR",
                "Artifact SHA256 verification failed",
                status_code=500,
            )
        return art, data

    async def get_artifact_file(
        self, artifact_id: str, *, principal: AuthPrincipal | None = None
    ) -> tuple[ArtifactRecord, Path]:
        art = await self.storage.get_artifact(artifact_id)
        if art is None:
            art = await self.storage.get_staged_upload(artifact_id)
        if art is None:
            raise ServiceError(
                "ARTIFACT_NOT_FOUND", f"Artifact '{artifact_id}' not found", status_code=404
            )
        await self._assert_artifact_access(art, principal)
        try:
            path = safe_resolve_under(self.settings.artifact_dir, art.rel_path)
        except ValueError as exc:
            raise ServiceError("INVALID_ARTIFACT_PATH", str(exc), status_code=400) from exc
        if not path.exists():
            raise ServiceError(
                "ARTIFACT_MISSING_ON_DISK", "Artifact file missing on disk", status_code=404
            )

        def _sha256_file(p: Path) -> str:
            h = hashlib.sha256()
            with p.open("rb") as fp:
                while True:
                    chunk = fp.read(65_536)
                    if not chunk:
                        break
                    h.update(chunk)
            return h.hexdigest()

        actual_sha = await asyncio.to_thread(_sha256_file, path)
        if actual_sha != art.sha256:
            raise ServiceError(
                "ARTIFACT_INTEGRITY_ERROR",
                "Artifact SHA256 verification failed on disk",
                status_code=500,
            )
        return art, path

    # --- Jobs ---

    async def submit_job(
        self,
        req: SubmitJobRequest,
        *,
        principal: AuthPrincipal | None = None,
    ) -> tuple[JobRecord, bool]:
        if self.settings.gpu_kill_switch and req.accelerator != "CPU":
            raise ServiceError(
                "GPU_KILL_SWITCH_ACTIVE",
                "Global GPU kill switch is active; new GPU jobs are blocked",
                status_code=503,
            )

        acc = await self.storage.get_account(req.account_id)
        if acc is None:
            raise ServiceError(
                "ACCOUNT_NOT_FOUND", f"Account '{req.account_id}' not found", status_code=404
            )
        if acc.status != AccountStatus.ACTIVE:
            raise ServiceError(
                "ACCOUNT_NOT_ACTIVE",
                f"Account '{req.account_id}' is '{acc.status.value}'; new jobs blocked",
                status_code=409,
            )

        prov = self._resolve_provider(acc.provider)
        if req.accelerator not in prov.capabilities().accelerators:
            raise ServiceError(
                "UNSUPPORTED_ACCELERATOR",
                f"Accelerator '{req.accelerator}' is not supported by provider '{acc.provider}'",
                status_code=422,
            )

        try:
            rate = get_cu_rate_per_hour(req.accelerator)
        except ValueError as exc:
            raise ServiceError("UNSUPPORTED_ACCELERATOR", str(exc), status_code=422) from exc
        estimated_cu = round(rate * (req.timeout_seconds / 3600.0), 4)
        if estimated_cu > req.max_cu_budget:
            raise ServiceError(
                "BUDGET_EXCEEDED",
                f"Estimated CU ({estimated_cu}) exceeds max_cu_budget ({req.max_cu_budget})",
                status_code=422,
            )

        # Encrypt raw job env_vars in AES-256-GCM Vault under a per-attempt unique key (P1-06)
        ns = self._idempotency_namespace(principal)
        current_mode = "mock" if self.settings.provider_mode == "mock" else "live"
        base_payload: dict[str, Any] = {
            "accelerator": req.accelerator,
            "script_content": req.script_content,
        }
        payload, env_vault_ref = self._encrypt_job_env_payload(base_payload, dict(req.env_vars))
        try:
            job, created = await self.storage.submit_job(
                account_id=req.account_id,
                idempotency_key=req.idempotency_key,
                payload=payload,
                template_name=req.template_name,
                timeout_seconds=req.timeout_seconds,
                max_cu_budget=req.max_cu_budget,
                estimated_cu=estimated_cu,
                owner_user_id=principal.user_id if principal is not None else None,
                idempotency_namespace=ns,
                provider_mode=current_mode,
            )
        except IdempotencyConflictError as exc:
            await self._cleanup_uncommitted_job_vault_ref(env_vault_ref)
            raise ServiceError("IDEMPOTENCY_CONFLICT", str(exc), status_code=409) from exc
        except MonthlyBudgetExceededError as exc:
            await self._cleanup_uncommitted_job_vault_ref(env_vault_ref)
            raise ServiceError("MONTHLY_BUDGET_EXCEEDED", str(exc), status_code=422) from exc
        except BaseException:
            await self._cleanup_uncommitted_job_vault_ref(env_vault_ref)
            raise
        finally:
            if env_vault_ref is not None:
                self._in_flight_vault_refs.discard(env_vault_ref)

        if not created:
            if env_vault_ref is not None and self.vault is not None:
                with contextlib.suppress(Exception):
                    self.vault.delete_account_secret_json(
                        env_vault_ref, JOB_ENV_VAULT_NAMESPACE
                    )
            self._assert_job_access(job, principal)

        if created:
            await self.storage.append_event(
                job.id, "job_submitted", {"accelerator": req.accelerator, "est_cu": estimated_cu}
            )
        return self._redact_job(job), created

    async def get_job(
        self, job_id: str, *, principal: AuthPrincipal | None = None
    ) -> JobRecord:
        job = await self.storage.get_job(job_id)
        if job is None:
            raise ServiceError("JOB_NOT_FOUND", f"Job '{job_id}' not found", status_code=404)
        self._assert_job_access(job, principal)
        return self._redact_job(job)

    @staticmethod
    def _clean_optional_filter(value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    async def list_jobs(
        self,
        limit: int = 50,
        *,
        offset: int = 0,
        status: str | None = None,
        account_id: str | None = None,
        template_name: str | None = None,
        q: str | None = None,
        principal: AuthPrincipal | None = None,
    ) -> list[JobRecord]:
        items, _total = await self.list_jobs_page(
            limit=limit,
            offset=offset,
            status=status,
            account_id=account_id,
            template_name=template_name,
            q=q,
            principal=principal,
        )
        return items

    async def list_jobs_page(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        status: str | None = None,
        account_id: str | None = None,
        template_name: str | None = None,
        q: str | None = None,
        principal: AuthPrincipal | None = None,
    ) -> tuple[list[JobRecord], int]:
        clamped_limit = min(max(limit, 1), 200)
        clamped_offset = max(offset, 0)
        st = self._clean_optional_filter(status)
        acc = self._clean_optional_filter(account_id)
        tpl = self._clean_optional_filter(template_name)
        query = self._clean_optional_filter(q)
        owner_filter = (
            principal.user_id
            if principal is not None and principal.is_owner_restricted
            else None
        )
        total = await self.storage.count_jobs(
            status=st,
            account_id=acc,
            template_name=tpl,
            q=query,
            owner_user_id=owner_filter,
        )
        jobs = await self.storage.list_jobs(
            limit=clamped_limit,
            offset=clamped_offset,
            status=st,
            account_id=acc,
            template_name=tpl,
            q=query,
            owner_user_id=owner_filter,
        )
        return [self._redact_job(j, strip_script=True) for j in jobs], total

    async def cancel_job(
        self, job_id: str, *, principal: AuthPrincipal | None = None
    ) -> JobRecord:
        existing = await self.get_job(job_id, principal=principal)
        current_mode = "mock" if self.settings.provider_mode == "mock" else "live"
        if existing.provider_mode != current_mode and not (
            existing.provider_mode == "legacy_unknown" and existing.status == JobStatus.QUEUED
        ):
            raise ServiceError(
                "CROSS_MODE_CANCEL_BLOCKED",
                f"Refusing to cancel '{existing.provider_mode}' job while Control Plane "
                f"is in '{current_mode}' mode",
                status_code=409,
            )
        minimal = principal is not None and not principal.has_scope("jobs:read")
        updated = await self.storage.request_cancel(job_id)
        if updated is None:
            return self._redact_job(existing, minimal=minimal)
        self.scheduler.notify_cancel(job_id)
        await self.storage.append_event(job_id, "cancel_requested", {})
        # Emit job.cancelled and delete vault-stored env_vars immediately on queued cancel
        if updated.status == JobStatus.CANCELLED:
            env_ref = updated.payload.get("env_vault_ref")
            if isinstance(env_ref, str) and env_ref and self.vault is not None:
                self.vault.delete_account_secret_json(env_ref, JOB_ENV_VAULT_NAMESPACE)
            if self.webhooks is not None:
                self.webhooks.dispatch_job_event(updated, "job.cancelled")
        return self._redact_job(updated, minimal=minimal)

    async def confirm_legacy_job_mode(
        self,
        job_id: str,
        *,
        target_mode: str,
        note: str = "",
        principal: AuthPrincipal | None = None,
    ) -> JobRecord:
        """Admin-audited confirmation of execution mode for a quarantined legacy_unknown job."""
        if principal is not None and not principal.has_scope("admin"):
            raise ServiceError(
                "FORBIDDEN", "Confirming legacy job mode requires admin scope", status_code=403
            )
        if target_mode not in ("live", "mock"):
            raise ServiceError(
                "INVALID_MODE", "target_mode must be 'live' or 'mock'", status_code=422
            )
        updated = await self.storage.confirm_legacy_job_mode(
            job_id, target_mode=target_mode, note=note
        )
        if updated is None:
            raise ServiceError(
                "JOB_NOT_LEGACY_QUEUED",
                f"Job '{job_id}' is not a queued 'legacy_unknown' job",
                status_code=409,
            )
        return self._redact_job(updated)

    def read_job_logs(
        self, job_id: str, offset: int = 0, limit_bytes: int = 65_536
    ) -> tuple[str, int]:
        log_path = safe_resolve_under(self.settings.log_dir, f"{job_id}.log")
        if not log_path.exists():
            return "", 0
        size = log_path.stat().st_size
        start = min(max(offset, 0), size)
        cap = min(max(limit_bytes, 1), 262_144)
        with log_path.open("rb") as f:
            f.seek(start)
            chunk = f.read(cap)
        return chunk.decode("utf-8", errors="replace"), start + len(chunk)

    # --- Runtimes ---

    async def list_runtimes(
        self, active_only: bool = False, *, principal: AuthPrincipal | None = None
    ) -> list[RuntimeRecord]:
        runtimes = await self.storage.list_runtimes(active_only=active_only)
        if principal is None or not principal.is_owner_restricted:
            return runtimes
        visible: list[RuntimeRecord] = []
        for rt in runtimes:
            if not rt.job_id:
                continue
            job = await self.storage.get_job(rt.job_id)
            if job is not None and job.owner_user_id == principal.user_id:
                visible.append(rt)
        return visible

    async def stop_runtime(
        self, runtime_id: str, *, principal: AuthPrincipal | None = None
    ) -> RuntimeRecord:
        rt = await self.storage.get_runtime(runtime_id)
        if rt is None:
            raise ServiceError(
                "RUNTIME_NOT_FOUND", f"Runtime '{runtime_id}' not found", status_code=404
            )
        # Explicit fail-closed authorization (BUG-006 / Codex P1-4):
        # Only admins or an authenticated user who owns the runtime's job may stop it.
        if principal is not None and not principal.has_scope("admin"):
            is_owner = False
            if principal.user_id is not None and rt.job_id is not None:
                job = await self.storage.get_job(rt.job_id)
                is_owner = job is not None and job.owner_user_id == principal.user_id
            if not is_owner:
                raise ServiceError(
                    "FORBIDDEN",
                    "Stopping this runtime requires admin scope or ownership of the associated job",
                    status_code=403,
                )
        if rt.state == RuntimeState.STOPPED:
            return rt
        current_mode = "mock" if self.settings.provider_mode == "mock" else "live"
        if rt.provider_mode != current_mode:
            await self.storage.update_runtime_state(rt.id, RuntimeState.UNKNOWN)
            raise ServiceError(
                "CROSS_MODE_RELEASE_BLOCKED",
                f"Refusing to stop '{rt.provider_mode}' runtime while Control Plane is in "
                f"'{current_mode}' mode",
                status_code=502,
            )

        # Unify manual stop with scheduler job cancellation & single release ownership (R-06/P1-02)
        assoc_job: JobRecord | None = None
        if rt.job_id is not None:
            assoc_job = await self.storage.get_job(rt.job_id)
            await self.storage.request_cancel(rt.job_id)
            self.scheduler.notify_cancel(rt.job_id)

        active_job_statuses = (
            JobStatus.PROVISIONING,
            JobStatus.UPLOADING,
            JobStatus.RUNNING,
            JobStatus.DOWNLOADING,
            JobStatus.STOPPING,
            JobStatus.CANCEL_REQUESTED,
        )
        lease_active = (
            assoc_job is not None
            and assoc_job.status in active_job_statuses
            and assoc_job.lease_expires_at is not None
            and assoc_job.lease_expires_at > now_ms()
        )
        if lease_active:
            if rt.state in (RuntimeState.CREATING, RuntimeState.ACTIVE):
                await self.storage.update_runtime_state(rt.id, RuntimeState.STOPPING)
            updated_pending = await self.storage.get_runtime(runtime_id)
            assert updated_pending is not None
            return updated_pending

        # Acquire persistent exclusive release ownership BEFORE calling Provider API (P1-02, F-02)
        rel_owner = f"manual:{secrets.token_hex(8)}"
        claim_status, claimed_rt = await self.storage.claim_runtime_release(
            rt.id, owner=rel_owner
        )
        if claim_status == "already_stopped":
            assert claimed_rt is not None
            return claimed_rt
        if claim_status == "release_in_progress":
            assert claimed_rt is not None
            return claimed_rt
        if claim_status != "claimed" or claimed_rt is None:
            raise ServiceError(
                "RUNTIME_NOT_FOUND", f"Runtime '{runtime_id}' not found", status_code=404
            )
        rt = claimed_rt

        acc = await self.storage.get_account(rt.account_id)
        prov = self._resolve_provider(acc.provider if acc is not None else "colab")

        try:
            # Fail closed on unknown creation outcome (no provider_runtime_id & no active lease):
            # never mark 'stopped' solely because list_sessions() returned empty (R-03/R-06).
            if rt.provider_runtime_id is None:
                if not prov.capabilities().supports_session_list:
                    await self.storage.release_runtime_claim(
                        rt.id, owner=rel_owner, new_state=RuntimeState.UNKNOWN
                    )
                    raise ServiceError(
                        "RUNTIME_RELEASE_UNCONFIRMED",
                        f"Creation outcome unknown for '{rt.attempt_token}' "
                        "and provider cannot list",
                        status_code=502,
                        retryable=True,
                    )
                try:
                    sessions = await prov.list_sessions(rt.account_id)
                except Exception as exc:
                    await self.storage.release_runtime_claim(
                        rt.id, owner=rel_owner, new_state=RuntimeState.UNKNOWN
                    )
                    raise ServiceError(
                        "RUNTIME_RELEASE_UNCONFIRMED",
                        f"Unable to inspect remote sessions for '{rt.attempt_token}': {exc}",
                        status_code=502,
                        retryable=True,
                    ) from exc
                matched = [s for s in sessions if s.local_name == rt.attempt_token]
                if not matched:
                    await self.storage.release_runtime_claim(
                        rt.id, owner=rel_owner, new_state=RuntimeState.UNKNOWN
                    )
                    raise ServiceError(
                        "RUNTIME_RELEASE_UNCONFIRMED",
                        f"Creation outcome unknown; session '{rt.attempt_token}' "
                        "not observed remotely",
                        status_code=502,
                        retryable=True,
                    )
                target = matched[0].endpoint_id
                await self.storage.record_late_provider_runtime_id(rt.id, target)
            else:
                target = rt.provider_runtime_id

            try:
                res = await prov.stop_runtime(rt.account_id, target, job_id=rt.job_id)
            except Exception as exc:
                await self.storage.release_runtime_claim(
                    rt.id, owner=rel_owner, new_state=RuntimeState.UNKNOWN
                )
                raise ServiceError(
                    "STOP_RUNTIME_FAILED",
                    f"Failed to stop runtime '{target}': {exc}",
                    status_code=502,
                    retryable=True,
                ) from exc
            if res.returncode != 0:
                await self.storage.release_runtime_claim(
                    rt.id, owner=rel_owner, new_state=RuntimeState.UNKNOWN
                )
                raise ServiceError(
                    "STOP_RUNTIME_FAILED",
                    f"Failed to stop runtime '{target}': {res.stderr}",
                    status_code=502,
                    retryable=True,
                )
            # Fail-closed remote absence verification identical to scheduler cleanup (P1-09)
            if prov.capabilities().supports_session_list:
                try:
                    sessions = await prov.list_sessions(rt.account_id)
                except Exception as exc:
                    await self.storage.release_runtime_claim(
                        rt.id, owner=rel_owner, new_state=RuntimeState.UNKNOWN
                    )
                    raise ServiceError(
                        "RUNTIME_RELEASE_UNCONFIRMED",
                        f"stop_runtime succeeded but list_sessions verification failed: {exc}",
                        status_code=502,
                        retryable=True,
                    ) from exc
                still_present = any(
                    (rt.provider_runtime_id and s.endpoint_id == rt.provider_runtime_id)
                    or s.endpoint_id == target
                    or s.local_name == rt.attempt_token
                    for s in sessions
                )
                if still_present:
                    await self.storage.release_runtime_claim(
                        rt.id, owner=rel_owner, new_state=RuntimeState.UNKNOWN
                    )
                    raise ServiceError(
                        "RUNTIME_RELEASE_UNCONFIRMED",
                        f"Remote runtime '{target}' still reported active after stop_runtime",
                        status_code=502,
                        retryable=True,
                    )

            # Atomically confirm Runtime STOPPED + Job cleanup_state RELEASED + actual_cu +
            # settled_at in ONE SQLite commit (P1-02 Race B/C, P2-07).
            settled_cu: float | None = None
            if assoc_job is not None:
                settled_cu = Scheduler._compute_elapsed_cu(
                    accelerator=rt.accelerator,
                    start_ts=assoc_job.started_at or assoc_job.created_at,
                    estimated_cu=assoc_job.estimated_cu,
                    cleanup_state=CleanupState.RELEASED,
                )
            updated = await self.storage.atomic_confirm_runtime_released(
                rt.id,
                release_owner=rel_owner,
                actual_cu=settled_cu,
            )
            if updated is None:
                updated = await self.storage.get_runtime(runtime_id)
            assert updated is not None
            return updated
        except BaseException:
            with contextlib.suppress(Exception):
                await self.storage.release_runtime_claim(rt.id, owner=rel_owner)
            raise

    async def confirm_unknown_runtime_stopped(
        self,
        runtime_id: str,
        *,
        note: str,
        principal: AuthPrincipal | None = None,
    ) -> RuntimeRecord:
        """Admin-audited resolution for a genuinely UNKNOWN runtime after operator verifies
        absence in the cloud provider console (P1-03)."""
        if principal is not None and not principal.has_scope("admin"):
            raise ServiceError(
                "FORBIDDEN",
                "Manually acknowledging an unknown runtime requires admin scope",
                status_code=403,
            )
        rt = await self.storage.get_runtime(runtime_id)
        if rt is None:
            raise ServiceError(
                "RUNTIME_NOT_FOUND", f"Runtime '{runtime_id}' not found", status_code=404
            )
        if rt.state == RuntimeState.STOPPED:
            return rt
        current_mode = "mock" if self.settings.provider_mode == "mock" else "live"
        if rt.provider_mode not in (current_mode, "legacy_unknown"):
            raise ServiceError(
                "CROSS_MODE_RELEASE_BLOCKED",
                f"Refusing to acknowledge '{rt.provider_mode}' runtime in '{current_mode}' mode",
                status_code=502,
            )
        if rt.state not in (RuntimeState.UNKNOWN, RuntimeState.STOPPING, RuntimeState.ORPHAN):
            raise ServiceError(
                "RUNTIME_STATE_INVALID",
                f"Runtime '{runtime_id}' is in state '{rt.state.value}'; stop it normally first",
                status_code=409,
            )
        if rt.provider_mode == current_mode:
            acc = await self.storage.get_account(rt.account_id)
            prov = self._resolve_provider(acc.provider if acc is not None else "colab")
            if prov.capabilities().supports_session_list:
                try:
                    sessions = await prov.list_sessions(rt.account_id)
                except Exception as exc:
                    raise ServiceError(
                        "PROVIDER_CHECK_FAILED",
                        f"Cannot verify absence before manual acknowledgement: {exc}",
                        status_code=502,
                        retryable=True,
                    ) from exc
                if any(
                    (rt.provider_runtime_id and s.endpoint_id == rt.provider_runtime_id)
                    or s.local_name == rt.attempt_token
                    for s in sessions
                ):
                    raise ServiceError(
                        "RUNTIME_STILL_ACTIVE",
                        "Remote runtime is still reported active; stop it before acknowledging",
                        status_code=409,
                    )
        assoc_job = await self.storage.get_job(rt.job_id) if rt.job_id else None
        settled_cu = (
            Scheduler._compute_elapsed_cu(
                accelerator=rt.accelerator,
                start_ts=assoc_job.started_at or assoc_job.created_at,
                estimated_cu=assoc_job.estimated_cu,
                cleanup_state=CleanupState.RELEASED,
            )
            if assoc_job is not None
            else None
        )
        updated = await self.storage.atomic_confirm_runtime_released(
            rt.id,
            actual_cu=settled_cu,
            audit_note=note,
        )
        assert updated is not None
        return updated

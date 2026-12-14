"""Unified Domain Services layer (invoked by REST API, CLI, and future FastMCP)."""

from __future__ import annotations

import asyncio
import hashlib
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import Any

from colab_casa.config import Settings
from colab_casa.endpoints import EndpointError, EndpointManager
from colab_casa.estimator import estimate_model_fit, list_model_presets
from colab_casa.models import (
    AccountRecord,
    AccountStatus,
    ApiKeyRecord,
    ArtifactRecord,
    CheckpointRecord,
    CreateAccountRequest,
    CreateApiKeyRequest,
    CreateApiKeyResponse,
    CreateEndpointRequest,
    CreateWebhookRequest,
    CreateWebhookResponse,
    EndpointChatRequest,
    EndpointChatResponse,
    EndpointEmbeddingsRequest,
    EndpointEmbeddingsResponse,
    EndpointRerankRequest,
    EndpointRerankResponse,
    EstimateFitRequest,
    EstimateFitResponse,
    JobRecord,
    ModelEndpointRecord,
    ModelPresetInfo,
    RunTemplateRequest,
    RuntimeRecord,
    RuntimeState,
    SubmitJobRequest,
    TemplateInfo,
    UsageSnapshot,
    WebhookDeliveryRecord,
    WebhookRecord,
    WebhookTestResponse,
)
from colab_casa.object_store import ArtifactObjectStore, LocalArtifactStore
from colab_casa.providers import (
    ComputeProvider,
    ProviderCapabilities,
    ProviderRegistry,
    validate_autodl_credentials,
    validate_compshare_credentials,
    validate_kaggle_credentials,
    validate_modal_credentials,
    validate_runpod_credentials,
    validate_ssh_credentials,
)
from colab_casa.scheduler import Scheduler
from colab_casa.security import (
    AuthCrypto,
    CredentialVault,
    LogSanitizer,
    safe_resolve_under,
)
from colab_casa.storage import (
    IdempotencyConflictError,
    MonthlyBudgetExceededError,
    Storage,
    now_ms,
)
from colab_casa.templates import (
    TemplateBudgetError,
    TemplateRegistry,
    TemplateValidationError,
)
from colab_casa.webhooks import WebhookDispatcher, WebhookValidationError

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

ESTIMATED_CU_PER_HOUR: dict[str, float] = {
    "CPU": 0.10,
    "T4": 1.96,
    "L4": 4.82,
    "G4": 5.50,
    "A100": 11.77,
    "H100": 22.00,
    "V5E1": 3.50,
    "V6E1": 6.00,
}


class ServiceError(Exception):
    """Domain error mapped cleanly to structured REST error responses."""

    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        status_code: int = 400,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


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
    ) -> None:
        self.settings = settings
        self.storage = storage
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
        used_today = ep.daily_estimated_cu if ep.daily_cu_date == today else 0.0
        if used_today >= ep.max_daily_cu:
            raise ServiceError(
                "BUDGET_EXCEEDED",
                f"Endpoint '{ep.id}' reached daily CU cap "
                f"({used_today:.2f}/{ep.max_daily_cu:.2f} CU)",
                status_code=422,
            )

    async def list_endpoints(self) -> list[ModelEndpointRecord]:
        return await self.storage.list_endpoints()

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
                f"Provider '{acc.provider}' does not support Scale-to-Zero model endpoints "
                "(requires persistent background process support)",
                status_code=400,
            )
        if req.accelerator not in caps.accelerators:
            raise ServiceError(
                "UNSUPPORTED_ACCELERATOR",
                f"Accelerator '{req.accelerator}' is not supported by provider '{acc.provider}'",
                status_code=422,
            )
        existing = await self.storage.get_endpoint(req.id)
        if existing is not None:
            raise ServiceError("CONFLICT", f"Endpoint '{req.id}' already exists", status_code=409)
        return await self.storage.create_endpoint(
            endpoint_id=req.id,
            name=req.name,
            capability=req.capability,
            engine=req.engine,
            account_id=req.account_id,
            model_name=req.model_name,
            model_revision=req.model_revision,
            quantization=req.quantization,
            accelerator=req.accelerator,
            idle_ttl_seconds=req.idle_ttl_seconds,
            max_session_seconds=req.max_session_seconds,
            max_daily_cu=req.max_daily_cu,
        )

    async def delete_endpoint(self, endpoint_id: str) -> None:
        mgr = self._require_endpoints()
        try:
            await mgr.delete_endpoint(endpoint_id)
        except EndpointError as exc:
            raise ServiceError(
                exc.error_code, exc.message, status_code=exc.status_code, retryable=True
            ) from exc

    async def wake_endpoint(self, endpoint_id: str) -> ModelEndpointRecord:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        await self._assert_endpoint_allowed(ep)
        try:
            return await self._require_endpoints().wake(endpoint_id)
        except EndpointError as exc:
            raise ServiceError(exc.error_code, exc.message, status_code=exc.status_code) from exc

    async def sleep_endpoint(self, endpoint_id: str) -> ModelEndpointRecord:
        try:
            return await self._require_endpoints().sleep(endpoint_id)
        except EndpointError as exc:
            raise ServiceError(exc.error_code, exc.message, status_code=exc.status_code) from exc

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
            raise ServiceError(exc.error_code, exc.message, status_code=exc.status_code) from exc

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
            raise ServiceError(exc.error_code, exc.message, status_code=exc.status_code) from exc

    async def invoke_endpoint_chat(
        self, endpoint_id: str, req: EndpointChatRequest
    ) -> EndpointChatResponse:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise ServiceError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        await self._assert_endpoint_allowed(ep)
        try:
            return await self._require_endpoints().invoke_chat(endpoint_id, req)
        except EndpointError as exc:
            raise ServiceError(exc.error_code, exc.message, status_code=exc.status_code) from exc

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
    def _redact_job(job: JobRecord) -> JobRecord:
        payload = dict(job.payload)
        raw_env = payload.get("env_vars")
        if isinstance(raw_env, dict) and raw_env:
            payload["env_vars"] = {str(k): "[REDACTED]" for k in raw_env}
        return job.model_copy(update={"payload": payload})

    async def _check_monthly_budget(self, acc: AccountRecord, estimated_cu: float) -> None:
        if acc.max_monthly_cu is None:
            return
        used = await self.storage.sum_account_monthly_estimated_cu(acc.id)
        if used + estimated_cu > acc.max_monthly_cu:
            raise ServiceError(
                "MONTHLY_BUDGET_EXCEEDED",
                f"Account '{acc.id}' monthly estimated CU ({used:.2f} + {estimated_cu:.2f}) "
                f"exceeds max_monthly_cu ({acc.max_monthly_cu:.2f})",
                status_code=422,
            )

    async def authenticate_api_key(
        self, plaintext: str, required_scope: str | None = None
    ) -> ApiKeyRecord:
        key_hash = AuthCrypto.hash_api_key(plaintext)
        rec = await self.storage.find_active_api_key_by_hash(key_hash)
        if rec is None:
            raise ServiceError("UNAUTHORIZED", "Invalid or revoked API key", status_code=401)
        if (
            required_scope is not None
            and "admin" not in rec.scopes
            and required_scope not in rec.scopes
        ):
            raise ServiceError(
                "FORBIDDEN",
                f"API key lacks required scope '{required_scope}'",
                status_code=403,
            )
        return rec

    # --- Accounts ---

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
        if req.credentials is not None:
            validator = _CREDENTIAL_VALIDATORS.get(req.provider)
            if validator is not None:
                try:
                    validator(req.credentials)
                except (TypeError, ValueError) as exc:
                    raise ServiceError("INVALID_CREDENTIALS", str(exc), status_code=422) from exc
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
        if req.credentials is not None and self.vault is not None:
            try:
                self.vault.save_account_secret_json(
                    req.id, req.provider, req.credentials, overwrite=False
                )
            except Exception:
                await self.storage.delete_account(req.id)
                raise
        return account

    async def list_accounts(self) -> list[AccountRecord]:
        return await self.storage.list_accounts()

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
        prov = self._resolve_provider(acc.provider)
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
        await self.storage.update_account_status(account_id, status=AccountStatus.ACTIVE)
        updated = await self.storage.get_account(account_id)
        assert updated is not None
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

    async def run_template(self, name: str, req: RunTemplateRequest) -> tuple[JobRecord, bool]:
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
            estimated_cu = tpl.estimate_cu(req.accelerator, timeout_s, req.max_cu_budget)
        except TemplateBudgetError as exc:
            raise ServiceError("BUDGET_EXCEEDED", str(exc), status_code=422) from exc
        except TemplateValidationError as exc:
            raise ServiceError("TEMPLATE_INVALID_PARAMS", str(exc), status_code=422) from exc

        await self._check_monthly_budget(acc, estimated_cu)

        input_bindings: list[dict[str, str]] = []
        matched_expected_names: set[str] = set()
        for art_id in req.input_artifact_ids:
            art = await self.storage.get_artifact(art_id)
            if art is None:
                art = await self.storage.get_staged_upload(art_id)
            if art is None:
                raise ServiceError(
                    "ARTIFACT_NOT_FOUND", f"Input artifact '{art_id}' not found", status_code=404
                )
            remote_path = f"/content/{art.filename}"
            for expected in tpl.info.expected_inputs:
                if expected.get("filename") == art.filename:
                    remote_path = expected["remote_path"]
                    matched_expected_names.add(art.filename)
                    break
            else:
                if len(tpl.info.expected_inputs) == 1 and len(req.input_artifact_ids) == 1:
                    only_expected = tpl.info.expected_inputs[0]
                    remote_path = only_expected["remote_path"]
                    matched_expected_names.add(str(only_expected["filename"]))
            input_bindings.append(
                {
                    "filename": art.filename,
                    "rel_path": art.rel_path,
                    "remote_path": remote_path,
                    "sha256": art.sha256,
                }
            )

        required_names = {str(e["filename"]) for e in tpl.info.expected_inputs}
        missing_inputs = sorted(required_names - matched_expected_names)
        if missing_inputs:
            raise ServiceError(
                "MISSING_REQUIRED_INPUT",
                f"Template '{tpl.info.name}' requires input file(s): {', '.join(missing_inputs)}",
                status_code=422,
            )

        env_vars = tpl.render_env_vars(validated_params, timeout_s)
        payload = {
            "accelerator": req.accelerator,
            "script_content": tpl.script_content,
            "env_vars": env_vars,
            "template_version": tpl.info.version,
            "template_sha256": tpl.info.content_sha256,
            "input_artifacts": input_bindings,
            "expected_outputs": tpl.info.expected_outputs,
        }
        try:
            job, created = await self.storage.submit_job(
                account_id=req.account_id,
                idempotency_key=req.idempotency_key,
                payload=payload,
                template_name=tpl.info.name,
                timeout_seconds=timeout_s,
                max_cu_budget=req.max_cu_budget,
                estimated_cu=estimated_cu,
            )
        except IdempotencyConflictError as exc:
            raise ServiceError("IDEMPOTENCY_CONFLICT", str(exc), status_code=409) from exc
        except MonthlyBudgetExceededError as exc:
            raise ServiceError("MONTHLY_BUDGET_EXCEEDED", str(exc), status_code=422) from exc

        if created:
            await self.storage.append_event(
                job.id,
                "template_job_submitted",
                {"template": tpl.info.name, "accelerator": req.accelerator, "est_cu": estimated_cu},
            )
        return self._redact_job(job), created

    # --- Artifacts & Staged Uploads ---

    async def upload_staged_input(self, filename: str, data: bytes) -> ArtifactRecord:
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
        rel_path = f"_staged/{secrets.token_hex(12)}_{filename}"
        try:
            size_bytes, digest = await self.artifact_store.put_bytes(rel_path, data)
        except ValueError as exc:
            raise ServiceError("INVALID_FILENAME", str(exc), status_code=400) from exc
        try:
            return await self.storage.create_staged_upload(
                filename=filename,
                rel_path=rel_path,
                size_bytes=size_bytes,
                sha256=digest,
            )
        except Exception:
            await self.artifact_store.delete(rel_path)
            raise

    async def upload_job_artifact(
        self, job_id: str, filename: str, data: bytes
    ) -> ArtifactRecord:
        await self.get_job(job_id)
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
        )

    async def list_job_artifacts(self, job_id: str) -> list[ArtifactRecord]:
        await self.get_job(job_id)
        return await self.storage.list_job_artifacts(job_id)

    async def list_job_checkpoints(self, job_id: str) -> list[CheckpointRecord]:
        await self.get_job(job_id)
        return await self.storage.list_job_checkpoints(job_id)

    async def upload_job_checkpoint(
        self, job_id: str, step: int, filename: str, data: bytes
    ) -> CheckpointRecord:
        await self.get_job(job_id)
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

    async def get_checkpoint_bytes(self, checkpoint_id: str) -> tuple[CheckpointRecord, bytes]:
        ckpt = await self.storage.get_checkpoint(checkpoint_id)
        if ckpt is None:
            raise ServiceError(
                "CHECKPOINT_NOT_FOUND",
                f"Checkpoint '{checkpoint_id}' not found",
                status_code=404,
            )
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

    async def get_artifact_bytes(self, artifact_id: str) -> tuple[ArtifactRecord, bytes]:
        art = await self.storage.get_artifact(artifact_id)
        if art is None:
            art = await self.storage.get_staged_upload(artifact_id)
        if art is None:
            raise ServiceError(
                "ARTIFACT_NOT_FOUND", f"Artifact '{artifact_id}' not found", status_code=404
            )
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

    async def get_artifact_file(self, artifact_id: str) -> tuple[ArtifactRecord, Path]:
        art = await self.storage.get_artifact(artifact_id)
        if art is None:
            art = await self.storage.get_staged_upload(artifact_id)
        if art is None:
            raise ServiceError(
                "ARTIFACT_NOT_FOUND", f"Artifact '{artifact_id}' not found", status_code=404
            )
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

    async def submit_job(self, req: SubmitJobRequest) -> tuple[JobRecord, bool]:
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

        rate = ESTIMATED_CU_PER_HOUR.get(req.accelerator, 2.0)
        estimated_cu = round(rate * (req.timeout_seconds / 3600.0), 4)
        if estimated_cu > req.max_cu_budget:
            raise ServiceError(
                "BUDGET_EXCEEDED",
                f"Estimated CU ({estimated_cu}) exceeds max_cu_budget ({req.max_cu_budget})",
                status_code=422,
            )
        await self._check_monthly_budget(acc, estimated_cu)

        payload = {
            "accelerator": req.accelerator,
            "script_content": req.script_content,
            "env_vars": req.env_vars,
        }
        try:
            job, created = await self.storage.submit_job(
                account_id=req.account_id,
                idempotency_key=req.idempotency_key,
                payload=payload,
                template_name=req.template_name,
                timeout_seconds=req.timeout_seconds,
                max_cu_budget=req.max_cu_budget,
                estimated_cu=estimated_cu,
            )
        except IdempotencyConflictError as exc:
            raise ServiceError("IDEMPOTENCY_CONFLICT", str(exc), status_code=409) from exc
        except MonthlyBudgetExceededError as exc:
            raise ServiceError("MONTHLY_BUDGET_EXCEEDED", str(exc), status_code=422) from exc

        if created:
            await self.storage.append_event(
                job.id, "job_submitted", {"accelerator": req.accelerator, "est_cu": estimated_cu}
            )
        return self._redact_job(job), created

    async def get_job(self, job_id: str) -> JobRecord:
        job = await self.storage.get_job(job_id)
        if job is None:
            raise ServiceError("JOB_NOT_FOUND", f"Job '{job_id}' not found", status_code=404)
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
    ) -> list[JobRecord]:
        items, _total = await self.list_jobs_page(
            limit=limit,
            offset=offset,
            status=status,
            account_id=account_id,
            template_name=template_name,
            q=q,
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
    ) -> tuple[list[JobRecord], int]:
        clamped_limit = min(max(limit, 1), 200)
        clamped_offset = max(offset, 0)
        st = self._clean_optional_filter(status)
        acc = self._clean_optional_filter(account_id)
        tpl = self._clean_optional_filter(template_name)
        query = self._clean_optional_filter(q)
        total = await self.storage.count_jobs(
            status=st,
            account_id=acc,
            template_name=tpl,
            q=query,
        )
        jobs = await self.storage.list_jobs(
            limit=clamped_limit,
            offset=clamped_offset,
            status=st,
            account_id=acc,
            template_name=tpl,
            q=query,
        )
        return [self._redact_job(j) for j in jobs], total

    async def cancel_job(self, job_id: str) -> JobRecord:
        existing = await self.get_job(job_id)
        updated = await self.storage.request_cancel(job_id)
        if updated is None:
            return existing
        self.scheduler.notify_cancel(job_id)
        await self.storage.append_event(job_id, "cancel_requested", {})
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

    async def list_runtimes(self, active_only: bool = False) -> list[RuntimeRecord]:
        return await self.storage.list_runtimes(active_only=active_only)

    async def stop_runtime(self, runtime_id: str) -> RuntimeRecord:
        rt = await self.storage.get_runtime(runtime_id)
        if rt is None:
            raise ServiceError(
                "RUNTIME_NOT_FOUND", f"Runtime '{runtime_id}' not found", status_code=404
            )
        acc = await self.storage.get_account(rt.account_id)
        prov = self._resolve_provider(acc.provider if acc is not None else "colab")
        target = rt.provider_runtime_id or rt.attempt_token
        res = await prov.stop_runtime(rt.account_id, target, job_id=rt.job_id)
        if res.returncode != 0:
            raise ServiceError(
                "STOP_RUNTIME_FAILED",
                f"Failed to stop runtime '{target}': {res.stderr}",
                status_code=502,
                retryable=True,
            )
        await self.storage.update_runtime_state(rt.id, RuntimeState.STOPPED, stopped=True)
        updated = await self.storage.get_runtime(runtime_id)
        assert updated is not None
        return updated

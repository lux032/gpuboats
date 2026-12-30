"""ASGI application factory and single-writer Control Plane lifespan."""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import logging
import math
import re
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles

from gpu_boats.api import request_validation_error_handler, router, service_error_handler
from gpu_boats.config import Settings
from gpu_boats.endpoints import EndpointManager
from gpu_boats.notifications import TelegramNotifier
from gpu_boats.object_store import build_artifact_store
from gpu_boats.providers import (
    AutoDLProvider,
    ColabProvider,
    CompShareProvider,
    ComputeProvider,
    KaggleProvider,
    MockIsolatedProvider,
    MockProvider,
    ModalProvider,
    PreCreateValidationError,
    ProviderRateLimitError,
    ProviderRegistry,
    RunPodProvider,
    SSHProvider,
)
from gpu_boats.scheduler import Scheduler
from gpu_boats.security import AuthCrypto, CredentialVault, SingleInstanceLock
from gpu_boats.services import ControlPlaneServices, ServiceError
from gpu_boats.storage import Storage, now_ms
from gpu_boats.templates import TemplateRegistry
from gpu_boats.webhooks import WebhookDispatcher


def _app_version() -> str:
    try:
        return importlib.metadata.version("gpu-boats")
    except importlib.metadata.PackageNotFoundError:
        return "0.2.1"


class _BodyTooLargeError(Exception):
    """Internal sentinel raised by _BodySizeLimitMiddleware when streaming body exceeds cap."""


class _BodySizeLimitMiddleware:
    """Pure-ASGI request body cap preventing unbounded JSON/multipart buffering (Shard 1 P1-2/3)."""

    def __init__(
        self,
        app: Any,
        *,
        max_json_bytes: int,
        max_upload_bytes: int,
        max_chat_json_bytes: int = 8 * 1024 * 1024,
        max_image_edit_bytes: int = 4 * 16 * 1024 * 1024 + 512 * 1024,
        max_lora_upload_bytes: int = 600 * 1024 * 1024 + 2 * 1024 * 1024,
    ) -> None:
        self.app = app
        self.max_json_bytes = max_json_bytes
        self.max_upload_bytes = max_upload_bytes
        self.max_chat_json_bytes = max_chat_json_bytes
        self.max_image_edit_bytes = max_image_edit_bytes
        self.max_lora_upload_bytes = max_lora_upload_bytes

    async def __call__(self, scope: Mapping[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path", ""))
        if not (path.startswith("/api/v1/") or path.startswith("/v1/")):
            await self.app(scope, receive, send)
            return
        content_type = ""
        for raw_name, raw_val in scope.get("headers") or ():
            if raw_name.lower() == b"content-type":
                content_type = raw_val.decode("latin1").strip().lower()
                break
        is_multipart = content_type.startswith("multipart/form-data")
        is_image_edit = (
            (
                path.startswith("/api/v1/endpoints/")
                and (
                    path.endswith("/images/edits")
                    or (path.endswith("/studio/tasks") and is_multipart)
                )
            )
            or (path == "/api/v1/media-studio/tasks" and is_multipart)
            or path == "/v1/images/edits"
            or (path == "/v1/images/tasks" and is_multipart)
        )
        is_lora_upload = path == "/api/v1/media-studio/loras/upload" and is_multipart
        is_upload = (
            path == "/api/v1/uploads"
            or path.endswith("/artifacts")
            or path.endswith("/checkpoints")
        )
        is_chat_inference = (
            (path.startswith("/api/v1/endpoints/") and path.endswith("/chat/completions"))
            or path == "/v1/chat/completions"
        )
        is_audio = (
            scope.get("method") == "POST"
            and content_type.partition(";")[0].strip() == "audio/wav"
            and re.fullmatch(
                r"/api/v1/endpoints/[^/]+/audio/(stem-fission|cleaninvert)", path
            ) is not None
        )
        if is_audio:
            limit = 128 * 1024**2
        elif is_lora_upload:
            limit = self.max_lora_upload_bytes
        elif is_image_edit:
            limit = self.max_image_edit_bytes
        elif is_upload:
            limit = self.max_upload_bytes
        elif is_chat_inference:
            limit = self.max_chat_json_bytes
        else:
            limit = self.max_json_bytes

        # Fast-reject via Content-Length before Starlette parses JSON or spools multipart to disk
        for raw_name, raw_val in scope.get("headers") or ():
            if raw_name.lower() == b"content-length":
                try:
                    if int(raw_val.decode("ascii")) > limit:
                        await self._send_413(send, limit)
                        return
                except ValueError:
                    break

        received = 0
        too_large = False
        response_started = False

        async def _limited_receive() -> dict[str, Any]:
            nonlocal received, too_large
            msg: dict[str, Any] = await receive()
            if msg.get("type") == "http.request":
                chunk = msg.get("body") or b""
                received += len(chunk)
                if received > limit:
                    too_large = True
                    raise _BodyTooLargeError
            return msg

        async def _tracking_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if too_large:
                # Downstream parsers (FastAPI/Starlette/multipart) may catch _BodyTooLargeError
                # and emit a generic 400/500; suppress it so we always emit an exact 413 (§4.3).
                return
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        with suppress(_BodyTooLargeError):
            await self.app(scope, _limited_receive, _tracking_send)
        if too_large and not response_started:
            await self._send_413(send, limit)

    @staticmethod
    async def _send_413(send: Any, limit: int) -> None:
        body = json.dumps(
            {
                "error_code": "PAYLOAD_TOO_LARGE",
                "message": f"Request body exceeds maximum allowed size of {limit} bytes",
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


logger = logging.getLogger(__name__)


_ENDPOINT_CORS_RE_SUFFIXES: tuple[str, ...] = (
    "/chat/completions",
    "/embeddings",
    "/rerank",
    "/images/generations",
    "/images/edits",
    "/models",
)


def _is_endpoint_invoke_cors_path(path: str) -> bool:
    if path.startswith("/v1/"):
        return path == "/v1/models" or path.startswith("/v1/images/")
    if not path.startswith("/api/v1/endpoints/"):
        return False
    return any(path.endswith(suffix) for suffix in _ENDPOINT_CORS_RE_SUFFIXES)


class _EndpointCorsMiddleware:
    """Bearer-only route-scoped CORS strictly for OpenAI/Cohere endpoint invoke & /models routes.

    Never sets Access-Control-Allow-Credentials, strips Cookie headers on cross-origin requests,
    and requires Authorization: Bearer for cross-origin invocations so session-cookie / CSRF
    boundaries remain strictly isolated.
    """

    def __init__(
        self,
        app: Any,
        *,
        allowed_origins: str = "",
        trust_proxy_headers: bool = False,
        trusted_proxy_cidrs: str = "",
    ) -> None:
        import ipaddress

        self.app = app
        self._allowed: set[str] = {
            o.strip().rstrip("/") for o in allowed_origins.split(",") if o.strip()
        }
        self._trust_proxy_headers = bool(trust_proxy_headers)
        nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
        for item in trusted_proxy_cidrs.split(","):
            raw = item.strip()
            if not raw:
                continue
            try:
                nets.append(ipaddress.ip_network(raw, strict=False))
            except ValueError:
                continue
        self._trusted_proxy_nets = nets

    def _peer_is_trusted_proxy(self, scope: dict[str, Any]) -> bool:
        if not self._trust_proxy_headers or not self._trusted_proxy_nets:
            return False
        import ipaddress

        client = scope.get("client")
        peer_raw = str(client[0]) if client and client[0] else ""
        if peer_raw == "testclient":
            peer_raw = "127.0.0.1"
        try:
            addr = ipaddress.ip_address(peer_raw)
        except ValueError:
            return False
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        return any(addr in net for net in self._trusted_proxy_nets)

    def _resolve_origin(self, request_origin: str | None) -> str | None:
        if not request_origin:
            return None
        if not self._allowed:
            return "*"
        cleaned = request_origin.strip().rstrip("/")
        return cleaned if cleaned in self._allowed else None

    def _is_same_origin(
        self,
        scope: dict[str, Any],
        request_origin: str,
        host_header: str,
        *,
        xf_proto: str = "",
        xf_host: str = "",
    ) -> bool:
        from urllib.parse import urlsplit

        parsed = urlsplit(request_origin.strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        o_scheme = parsed.scheme.lower()
        o_host = parsed.hostname.lower()
        o_port = parsed.port or (443 if o_scheme == "https" else 80)

        req_scheme = str(scope.get("scheme") or "http").lower()
        eff_host = host_header.strip()
        if self._peer_is_trusted_proxy(scope):
            first_proto = xf_proto.split(",", 1)[0].strip().lower()
            if first_proto in ("http", "https"):
                req_scheme = first_proto
            first_host = xf_host.split(",", 1)[0].strip()
            if first_host:
                eff_host = first_host
        if not eff_host:
            return False
        h_parsed = urlsplit(f"{req_scheme}://{eff_host}")
        if not h_parsed.hostname:
            return False
        h_host = h_parsed.hostname.lower()
        h_port = h_parsed.port or (443 if req_scheme == "https" else 80)
        return o_scheme == req_scheme and o_host == h_host and o_port == h_port

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path") or "")
        if not _is_endpoint_invoke_cors_path(path):
            await self.app(scope, receive, send)
            return

        req_origin: str | None = None
        req_host = ""
        xf_proto = ""
        xf_host = ""
        auth_header = ""
        raw_headers = list(scope.get("headers") or [])
        for hk, hv in raw_headers:
            kl = hk.lower()
            if kl == b"origin":
                req_origin = hv.decode("latin-1", errors="ignore")
            elif kl == b"host":
                req_host = hv.decode("latin-1", errors="ignore")
            elif kl == b"x-forwarded-proto":
                xf_proto = hv.decode("latin-1", errors="ignore")
            elif kl == b"x-forwarded-host":
                xf_host = hv.decode("latin-1", errors="ignore")
            elif kl == b"authorization":
                auth_header = hv.decode("latin-1", errors="ignore").strip()
        allow_origin = self._resolve_origin(req_origin)

        if str(scope.get("method") or "").upper() == "OPTIONS":
            hdrs: list[tuple[bytes, bytes]] = [
                (b"access-control-allow-methods", b"GET, POST, OPTIONS"),
                (
                    b"access-control-allow-headers",
                    b"Authorization, Content-Type, X-Requested-With",
                ),
                (b"access-control-max-age", b"600"),
            ]
            if allow_origin is not None:
                hdrs.append((b"access-control-allow-origin", allow_origin.encode("latin-1")))
                if allow_origin != "*":
                    hdrs.append((b"vary", b"Origin"))
            await send({"type": "http.response.start", "status": 204, "headers": hdrs})
            await send({"type": "http.response.body", "body": b""})
            return

        if req_origin is None:
            await self.app(scope, receive, send)
            return

        # Same-origin browser requests keep normal session-cookie + CSRF handling untouched.
        if (req_host or xf_host) and self._is_same_origin(
            scope, req_origin, req_host, xf_proto=xf_proto, xf_host=xf_host
        ):
            await self.app(scope, receive, send)
            return

        # Cross-origin requests MUST authenticate strictly via Bearer token (never session cookie).
        has_bearer = auth_header.lower().startswith("bearer ") and len(auth_header[7:].strip()) > 0
        if not has_bearer:
            body = (
                b'{"error_code":"BEARER_REQUIRED_FOR_CORS",'
                b'"message":"Cross-origin endpoint requests require '
                b'Authorization: Bearer authentication"}'
            )
            err_hdrs: list[tuple[bytes, bytes]] = [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ]
            if allow_origin is not None:
                err_hdrs.append((b"access-control-allow-origin", allow_origin.encode("latin-1")))
                if allow_origin != "*":
                    err_hdrs.append((b"vary", b"Origin"))
            await send({"type": "http.response.start", "status": 401, "headers": err_hdrs})
            await send({"type": "http.response.body", "body": body})
            return

        # Strip Cookie so mixed-credential cross-origin requests can never fall back to cookie
        sanitized_headers = [(hk, hv) for hk, hv in raw_headers if hk.lower() != b"cookie"]
        sanitized_scope = {**scope, "headers": sanitized_headers}

        if allow_origin is None:
            await self.app(sanitized_scope, receive, send)
            return

        async def _send_with_cors(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers") or [])
                headers.append((b"access-control-allow-origin", allow_origin.encode("latin-1")))
                if allow_origin != "*":
                    headers.append((b"vary", b"Origin"))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(sanitized_scope, receive, _send_with_cors)


def create_app(
    settings: Settings | None = None,
    *,
    provider: ComputeProvider | None = None,
    providers: ProviderRegistry | None = None,
    start_scheduler: bool = True,
) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncGenerator[None]:
        lock = SingleInstanceLock(cfg.lock_file_path)
        lock.acquire()

        if cfg.host not in {"127.0.0.1", "::1", "localhost"} and not cfg.trust_proxy_headers:
            logger.warning(
                "GPU.Boats bound to non-loopback host '%s' with "
                "GPU_BOATS_TRUST_PROXY_HEADERS=false; behind a reverse proxy all clients "
                "share one rate-limit IP bucket unless GPU_BOATS_TRUST_PROXY_HEADERS=true "
                "and GPU_BOATS_TRUSTED_PROXY_CIDRS are configured.",
                cfg.host,
            )

        storage = Storage(cfg.db_path)
        services: ControlPlaneServices | None = None
        scheduler: Scheduler | None = None
        endpoints: EndpointManager | None = None
        webhooks: WebhookDispatcher | None = None
        telegram: TelegramNotifier | None = None
        scheduler_started = False
        try:
            vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)
            vault.cleanup_stale_run_dirs()

            await storage.open()
            installation_id = await storage.get_or_create_installation_id()

            if cfg.bootstrap_api_key:
                key_hash = AuthCrypto.hash_api_key(cfg.bootstrap_api_key)
                # Check all keys including revoked so a revoked bootstrap key is never resurrected
                existing = await storage.find_any_api_key_by_hash(key_hash)
                if existing is None:
                    await storage.create_api_key(
                        name="bootstrap-admin",
                        key_prefix=cfg.bootstrap_api_key[:11],
                        key_hash=key_hash,
                        scopes=["admin"],
                    )

            def _register_builtin_cloud_providers(reg: ProviderRegistry) -> None:
                is_mock_mode = cfg.provider_mode == "mock"

                def _maybe_isolate(prov_obj: ComputeProvider) -> ComputeProvider:
                    return MockIsolatedProvider(prov_obj) if is_mock_mode else prov_obj

                if not reg.has("ssh"):
                    reg.register("ssh", _maybe_isolate(SSHProvider(vault, cfg.log_dir)))
                if not reg.has("runpod"):
                    reg.register("runpod", _maybe_isolate(RunPodProvider(vault, cfg.log_dir)))
                if not reg.has("autodl"):
                    reg.register(
                        "autodl",
                        _maybe_isolate(
                            AutoDLProvider(vault, cfg.log_dir, installation_id=installation_id)
                        ),
                    )
                if not reg.has("compshare"):
                    reg.register(
                        "compshare",
                        _maybe_isolate(
                            CompShareProvider(
                                vault,
                                cfg.log_dir,
                                compshare_bin=cfg.compshare_bin,
                                installation_id=installation_id,
                            )
                        ),
                    )
                if not reg.has("kaggle"):
                    kaggle_prov = KaggleProvider(
                        vault,
                        cfg.log_dir,
                        cfg.staging_dir,
                        kaggle_bin=cfg.kaggle_bin,
                        installation_id=installation_id,
                    )
                    kaggle_prov.cleanup_stale_staging_dirs()
                    reg.register("kaggle", _maybe_isolate(kaggle_prov))
                if not reg.has("modal"):
                    reg.register(
                        "modal",
                        _maybe_isolate(
                            ModalProvider(
                                vault,
                                cfg.log_dir,
                                modal_python_bin=cfg.modal_python_bin,
                                installation_id=installation_id,
                            )
                        ),
                    )

            registry: ProviderRegistry
            if providers is not None:
                registry = providers
            elif provider is not None:
                registry = ProviderRegistry()
                registry.register(provider.capabilities().name, provider)
                if cfg.provider_mode == "mock" and not registry.has("colab"):
                    registry.register("colab", provider)
                _register_builtin_cloud_providers(registry)
            else:
                registry = ProviderRegistry()
                if cfg.provider_mode == "mock":
                    mock_prov = MockProvider(cfg.log_dir)
                    registry.register("mock", mock_prov)
                    registry.register("colab", mock_prov)
                else:

                    async def _colab_assign_gate(
                        account_id: str,
                        accelerator: str,
                        endpoint_id: str | None,
                        cancel_event: asyncio.Event | None,
                    ) -> None:
                        rl_status, c1h, c24h, next_avail_ms = (
                            await storage.atomic_try_record_assign_attempt(
                                account_id,
                                endpoint_id=endpoint_id,
                                accelerator=accelerator,
                                limit_1h=cfg.colab_assign_limit_1h,
                                limit_24h=cfg.colab_assign_limit_24h,
                                min_spacing_seconds=cfg.colab_assign_min_spacing_seconds,
                            )
                        )
                        if rl_status == "min_spacing" and next_avail_ms is not None:
                            wait_s = max(0.0, (next_avail_ms - now_ms()) / 1000.0)
                            if wait_s > 0:
                                if cancel_event is not None:
                                    try:
                                        await asyncio.wait_for(
                                            cancel_event.wait(), timeout=wait_s
                                        )
                                        raise PreCreateValidationError(
                                            "Cancelled while waiting for Colab assign spacing"
                                        )
                                    except TimeoutError:
                                        pass
                                else:
                                    await asyncio.sleep(wait_s)
                            if cancel_event is not None and cancel_event.is_set():
                                raise PreCreateValidationError(
                                    "Cancelled while waiting for Colab assign spacing"
                                )
                            rl_status, c1h, c24h, next_avail_ms = (
                                await storage.atomic_try_record_assign_attempt(
                                    account_id,
                                    endpoint_id=endpoint_id,
                                    accelerator=accelerator,
                                    limit_1h=cfg.colab_assign_limit_1h,
                                    limit_24h=cfg.colab_assign_limit_24h,
                                    min_spacing_seconds=cfg.colab_assign_min_spacing_seconds,
                                )
                            )
                        if rl_status != "allowed":
                            retry_s = (
                                max(1, math.ceil((next_avail_ms - now_ms()) / 1000.0))
                                if next_avail_ms is not None
                                else 60
                            )
                            next_iso = (
                                datetime.fromtimestamp(next_avail_ms / 1000.0, tz=UTC).strftime(
                                    "%H:%M:%S UTC"
                                )
                                if next_avail_ms is not None
                                else "soon"
                            )
                            raise ProviderRateLimitError(
                                f"Colab anti-abuse assign rate limit reached for account "
                                f"'{account_id}' ({c1h}/{cfg.colab_assign_limit_1h} in 1h, "
                                f"{c24h}/{cfg.colab_assign_limit_24h} in 24h; "
                                f"next available at {next_iso})",
                                account_id=account_id,
                                reason=rl_status,
                                count_1h=c1h,
                                limit_1h=cfg.colab_assign_limit_1h,
                                count_24h=c24h,
                                limit_24h=cfg.colab_assign_limit_24h,
                                next_available_at_ms=next_avail_ms,
                                retry_after_seconds=retry_s,
                            )

                    registry.register(
                        "colab",
                        ColabProvider(
                            vault,
                            cfg.log_dir,
                            colab_bin=cfg.colab_bin,
                            assign_gate=_colab_assign_gate,
                        ),
                    )
                _register_builtin_cloud_providers(registry)

            templates = TemplateRegistry(cfg.templates_dir)
            templates.reload()

            artifact_store = build_artifact_store(cfg)
            # Encrypt any legacy plaintext job env_vars from pre-P2-14 databases into Vault
            await storage.migrate_legacy_plaintext_job_envs(vault)
            webhooks = WebhookDispatcher(cfg, storage, vault)
            telegram = TelegramNotifier(cfg, storage, vault)

            def _on_ep_state_change(ep: Any) -> None:
                webhooks.dispatch_endpoint_event(ep, "endpoint.state_changed")
                telegram.handle_endpoint_state_change(ep)
                if services is not None:
                    services.schedule_studio_runtime_key_sync(ep)

            endpoints = EndpointManager(
                cfg,
                storage,
                registry,
                vault=vault,
                artifact_store=artifact_store,
                on_state_change=_on_ep_state_change,
                on_prewarm_ready=telegram.handle_prewarm_ready,
            )
            await endpoints.reconcile_startup_media_tasks()
            scheduler = Scheduler(
                cfg,
                storage,
                registry,
                artifact_store=artifact_store,
                webhooks=webhooks,
                endpoints=endpoints,
                vault=vault,
            )
            services = ControlPlaneServices(
                cfg,
                storage,
                registry,
                scheduler,
                templates,
                artifact_store=artifact_store,
                vault=vault,
                webhooks=webhooks,
                endpoints=endpoints,
                telegram=telegram,
            )
            scheduler.set_in_flight_vault_refs_provider(lambda: set(services._in_flight_vault_refs))
            await services.ensure_auth_bootstrap()
            await services.sync_studio_external_api_on_boot()

            fastapi_app.state.settings = cfg
            fastapi_app.state.storage = storage
            fastapi_app.state.scheduler = scheduler
            fastapi_app.state.services = services
            fastapi_app.state.vault = vault

            if start_scheduler:
                await scheduler.start()
                scheduler_started = True
            yield
        finally:
            if scheduler_started and scheduler is not None:
                await scheduler.stop()
            if endpoints is not None:
                await endpoints.shutdown()
            if webhooks is not None:
                await webhooks.shutdown()
            if telegram is not None:
                await telegram.shutdown()
            if services is not None:
                services.shutdown_auth_resources()
            await storage.close()
            lock.release()

    fastapi_app = FastAPI(
        title="GPU.Boats Control Plane", version=_app_version(), lifespan=lifespan
    )
    fastapi_app.add_middleware(
        _EndpointCorsMiddleware,
        allowed_origins=cfg.allowed_origins,
        trust_proxy_headers=cfg.trust_proxy_headers,
        trusted_proxy_cidrs=cfg.trusted_proxy_cidrs,
    )
    fastapi_app.add_middleware(
        _BodySizeLimitMiddleware,
        max_json_bytes=2_097_152,
        max_upload_bytes=cfg.max_artifact_bytes + 1_048_576,
    )
    fastapi_app.add_exception_handler(ServiceError, service_error_handler)
    fastapi_app.add_exception_handler(RequestValidationError, request_validation_error_handler)
    fastapi_app.include_router(router)

    web_dist = Path(__file__).resolve().parent.parent.parent / "web" / "dist"
    if not web_dist.is_dir():
        web_dist = Path(__file__).resolve().parent / "_bundled_web"
    if web_dist.is_dir():
        fastapi_app.mount("/", StaticFiles(directory=str(web_dist), html=True), name="web")
    return fastapi_app


app = create_app()

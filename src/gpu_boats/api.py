"""FastAPI v1 REST + SSE routes delegating strictly to ControlPlaneServices."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import ipaddress
import json
import math
import os
import tempfile
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote, urlsplit

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    Header,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import ValidationError
from sse_starlette.sse import EventSourceResponse

from gpu_boats.models import (
    MAX_SAFE_SEED,
    TERMINAL_JOB_STATUSES,
    AccountRecord,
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
    EndpointImageGenerationRequest,
    EndpointImageGenerationResponse,
    EndpointModelsResponse,
    EndpointPreflightRequest,
    EndpointPreflightResponse,
    EndpointRerankRequest,
    EndpointRerankResponse,
    EndpointRuntimeLogsResponse,
    ErrorResponse,
    EstimateFitRequest,
    EstimateFitResponse,
    ExternalImageLorasResponse,
    ExternalImageModelsResponse,
    ExternalImageStatusResponse,
    ExternalImageTaskResponse,
    ImageGenerationRecord,
    ImageGenMode,
    JobCancelResponse,
    JobRecord,
    MediaFamily,
    MediaGenerationTaskRecord,
    MediaLoraAttachment,
    MediaStudioRuntimeLogsResponse,
    MediaStudioRuntimeResponse,
    ModelEndpointRecord,
    ModelPresetInfo,
    RemoteSessionHardwareProbeResponse,
    RemoteSessionInfo,
    RunTemplateRequest,
    RuntimeRecord,
    StudioExternalApiResponse,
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
)
from gpu_boats.services import ControlPlaneServices, ServiceError

router = APIRouter()

SESSION_COOKIE_NAME = "gpu_boats_session"
SESSION_COOKIE_PATH = "/api"
_AUTH_MAX_BODY_BYTES = 8192
_WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

_IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
_IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


def get_services(request: Request) -> ControlPlaneServices:
    return request.app.state.services  # type: ignore[no-any-return]


def _normalize_ip(raw: str) -> _IPAddress | None:
    text = raw.strip()
    if not text:
        return None
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    try:
        addr = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def _parse_trusted_proxy_networks(cidrs: str) -> list[_IPNetwork]:
    nets: list[_IPNetwork] = []
    for part in cidrs.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            nets.append(ipaddress.ip_network(token, strict=False))
        except ValueError:
            continue
    return nets


def _ip_in_networks(addr: _IPAddress, networks: list[_IPNetwork]) -> bool:
    return any(addr in net for net in networks)


def _extract_host_parts(raw_host: str, *, default_port: int) -> tuple[str, int] | None:
    text = raw_host.strip()
    if not text or "/" in text or "@" in text or " " in text:
        return None
    parsed = urlsplit(f"http://{text}")
    if not parsed.hostname:
        return None
    try:
        port = parsed.port if parsed.port is not None else default_port
    except ValueError:
        return None
    return parsed.hostname.lower(), port


def _normalize_origin_header(raw: str, *, allow_path: bool = False) -> tuple[str, str, int] | None:
    text = raw.strip()
    if not text or text.lower() == "null":
        return None
    parsed = urlsplit(text)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return None
    if not parsed.hostname or parsed.username is not None or parsed.password is not None:
        return None
    if not allow_path and (parsed.path != "" or parsed.query != "" or parsed.fragment != ""):
        return None
    default_port = 443 if scheme == "https" else 80
    try:
        port = parsed.port if parsed.port is not None else default_port
    except ValueError:
        return None
    return scheme, parsed.hostname.lower(), port


def _extract_client_context(
    request: Request, services: ControlPlaneServices
) -> tuple[str, bool, bool, bool]:
    """Return (client_ip, is_https, is_loopback, peer_is_trusted_proxy)."""
    peer_raw = request.client.host if request.client and request.client.host else "127.0.0.1"
    if peer_raw == "testclient":
        peer_addr: _IPAddress | None = ipaddress.ip_address("127.0.0.1")
    else:
        peer_addr = _normalize_ip(peer_raw)

    trusted_nets = _parse_trusted_proxy_networks(services.settings.trusted_proxy_cidrs)
    peer_trusted = (
        services.settings.trust_proxy_headers
        and peer_addr is not None
        and _ip_in_networks(peer_addr, trusted_nets)
    )

    client_addr = peer_addr
    is_https = request.url.scheme.lower() == "https"

    if peer_trusted:
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            chain: list[_IPAddress] = []
            for item in xff.split(","):
                parsed = _normalize_ip(item)
                if parsed is not None:
                    chain.append(parsed)
            # Walk right-to-left stripping ONLY configured trusted proxies (P1-4)
            selected: _IPAddress | None = None
            for candidate in reversed(chain):
                if not _ip_in_networks(candidate, trusted_nets):
                    selected = candidate
                    break
            if selected is not None:
                client_addr = selected
        xf_proto = request.headers.get("x-forwarded-proto", "")
        if xf_proto:
            first_proto = xf_proto.split(",", 1)[0].strip().lower()
            if first_proto == "https":
                is_https = True
            elif first_proto == "http":
                is_https = False

    client_ip = str(client_addr) if client_addr is not None else peer_raw

    host_hdr = request.headers.get("host") or request.url.netloc or ""
    host_parts = _extract_host_parts(host_hdr, default_port=443 if is_https else 80)
    host_is_loopback = host_parts is not None and host_parts[0] in _LOOPBACK_HOSTS
    is_loopback = (
        peer_addr is not None
        and peer_addr.is_loopback
        and client_addr is not None
        and client_addr.is_loopback
        and host_is_loopback
    )
    return client_ip, is_https, is_loopback, peer_trusted


def _effective_allowed_origins(
    request: Request,
    services: ControlPlaneServices,
    *,
    is_https: bool,
    peer_trusted: bool,
) -> set[tuple[str, str, int]]:
    configured = services.settings.allowed_origins.strip()
    if configured:
        allowed: set[tuple[str, str, int]] = set()
        for raw in configured.split(","):
            norm = _normalize_origin_header(raw, allow_path=False)
            if norm is not None:
                allowed.add(norm)
        return allowed

    scheme = "https" if is_https else "http"
    default_port = 443 if is_https else 80
    raw_host = request.headers.get("host") or request.url.netloc or ""
    if peer_trusted:
        xf_host = request.headers.get("x-forwarded-host", "").split(",", 1)[0].strip()
        if xf_host:
            raw_host = xf_host
    parts = _extract_host_parts(raw_host, default_port=default_port)
    if parts is None:
        return set()
    return {(scheme, parts[0], parts[1])}


def _verify_origin_and_fetch_site(
    request: Request,
    services: ControlPlaneServices,
    *,
    is_https: bool,
    peer_trusted: bool,
) -> None:
    sec_fetch_site = request.headers.get("sec-fetch-site")
    if sec_fetch_site is not None and sec_fetch_site.strip().lower() not in {"same-origin", "none"}:
        raise ServiceError(
            "CSRF_FAILED",
            "Cross-site request blocked by Sec-Fetch-Site policy",
            status_code=403,
        )

    allowed = _effective_allowed_origins(
        request, services, is_https=is_https, peer_trusted=peer_trusted
    )
    origin_hdr = request.headers.get("origin")
    if origin_hdr is not None:
        norm = _normalize_origin_header(origin_hdr, allow_path=False)
        if norm is None or norm not in allowed:
            raise ServiceError(
                "CSRF_FAILED",
                "Origin header does not match allowed application origin",
                status_code=403,
            )
        return

    referer_hdr = request.headers.get("referer")
    if referer_hdr is not None:
        norm_ref = _normalize_origin_header(referer_hdr, allow_path=True)
        if norm_ref is None or norm_ref not in allowed:
            raise ServiceError(
                "CSRF_FAILED",
                "Referer header does not match allowed application origin",
                status_code=403,
            )


def _require_json_content_type(request: Request, *, allow_empty_body: bool = False) -> None:
    ct = request.headers.get("content-type")
    if ct is None:
        if allow_empty_body:
            content_len = request.headers.get("content-length", "0").strip()
            if content_len in {"", "0"}:
                return
        raise ServiceError(
            "UNSUPPORTED_MEDIA_TYPE",
            "Content-Type must be application/json",
            status_code=415,
        )
    media_type = ct.split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise ServiceError(
            "UNSUPPORTED_MEDIA_TYPE",
            "Content-Type must be application/json",
            status_code=415,
        )


async def _read_bounded_json_body(
    request: Request, max_bytes: int = _AUTH_MAX_BODY_BYTES
) -> Any:
    """Stream ASGI body chunks enforcing max_bytes before buffering (prevents chunked OOM)."""
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > max_bytes:
                raise ServiceError(
                    "PAYLOAD_TOO_LARGE",
                    f"Request body exceeds limit of {max_bytes} bytes",
                    status_code=413,
                )
        except ValueError as exc:
            raise ServiceError(
                "INVALID_REQUEST", "Invalid Content-Length header", status_code=400
            ) from exc

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise ServiceError(
                "PAYLOAD_TOO_LARGE",
                f"Request body exceeds limit of {max_bytes} bytes",
                status_code=413,
            )
        chunks.append(chunk)
    try:
        return json.loads(b"".join(chunks).decode("utf-8"))
    except Exception as exc:
        raise ServiceError(
            "INVALID_REQUEST", f"Malformed JSON payload: {exc}", status_code=422
        ) from exc


def _require_transport_security(
    services: ControlPlaneServices, *, is_https: bool, is_loopback: bool
) -> None:
    if is_https or is_loopback or services.settings.allow_insecure_http_auth:
        return
    raise ServiceError(
        "HTTPS_REQUIRED",
        "Password authentication over non-loopback plain HTTP is disabled. "
        "Access via HTTPS (Caddy TLS 1.3) or explicitly set "
        "GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH=true for private LAN testing.",
        status_code=400,
    )


def _cookie_secure_flag(
    services: ControlPlaneServices, *, is_https: bool, is_loopback: bool
) -> bool:
    mode = services.settings.cookie_secure
    if mode == "always":
        return True
    if mode == "never":
        return False
    if is_https:
        return True
    return not (is_loopback or services.settings.allow_insecure_http_auth)


def _set_session_cookie(
    response: Response,
    raw_token: str,
    *,
    secure: bool,
    max_age: int | None,
) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        path=SESSION_COOKIE_PATH,
        secure=secure,
        max_age=max_age,
    )


def _clear_session_cookie(response: Response, *, secure: bool) -> None:
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path=SESSION_COOKIE_PATH,
        httponly=True,
        samesite="lax",
        secure=secure,
    )


def require_scope(scope: str | None = None, *, allow_multipart: bool = False) -> Any:
    async def _dep(
        request: Request,
        services: Annotated[ControlPlaneServices, Depends(get_services)],
        authorization: Annotated[str | None, Header()] = None,
    ) -> AuthPrincipal:
        # Authoritative Authorization header precedence (P2-4): never fall back to session cookie
        if authorization is not None:
            if not authorization.lower().startswith("bearer "):
                raise ServiceError(
                    "UNAUTHORIZED",
                    "Unsupported Authorization scheme; expected Bearer API key",
                    status_code=401,
                )
            token = authorization[7:].strip()
            if not token:
                raise ServiceError("UNAUTHORIZED", "Missing Bearer API key", status_code=401)
            return await services.authenticate_api_key_principal(token, required_scope=scope)

        raw_cookie = request.cookies.get(SESSION_COOKIE_NAME)
        if not raw_cookie:
            raise ServiceError("UNAUTHORIZED", "Authentication required", status_code=401)

        principal = await services.authenticate_session(raw_cookie, required_scope=scope)

        if request.method.upper() in _WRITE_METHODS:
            csrf_hdr = request.headers.get("x-csrf-token")
            if (
                not csrf_hdr
                or not principal.csrf_token
                or not hmac.compare_digest(
                    csrf_hdr.encode("utf-8"), principal.csrf_token.encode("utf-8")
                )
            ):
                raise ServiceError(
                    "CSRF_FAILED", "Missing or invalid X-CSRF-Token header", status_code=403
                )
            _ip, is_https, _loopback, peer_trusted = _extract_client_context(request, services)
            _verify_origin_and_fetch_site(
                request, services, is_https=is_https, peer_trusted=peer_trusted
            )
            if not allow_multipart:
                _require_json_content_type(request, allow_empty_body=True)

        return principal

    return Depends(_dep)


def require_any_scope(*scopes: str, allow_multipart: bool = False) -> Any:
    """Require authentication with AT LEAST ONE of the given scopes."""

    async def _dep(
        request: Request,
        services: Annotated[ControlPlaneServices, Depends(get_services)],
        authorization: Annotated[str | None, Header()] = None,
    ) -> AuthPrincipal:
        if authorization is not None:
            if not authorization.lower().startswith("bearer "):
                raise ServiceError(
                    "UNAUTHORIZED",
                    "Unsupported Authorization scheme; expected Bearer API key",
                    status_code=401,
                )
            token = authorization[7:].strip()
            if not token:
                raise ServiceError("UNAUTHORIZED", "Missing Bearer API key", status_code=401)
            principal = await services.authenticate_api_key_principal(token, required_scope=None)
            if not any(principal.has_scope(s) for s in scopes):
                raise ServiceError(
                    "FORBIDDEN",
                    f"API key lacks required scope ({' or '.join(scopes)})",
                    status_code=403,
                )
            return principal

        raw_cookie = request.cookies.get(SESSION_COOKIE_NAME)
        if not raw_cookie:
            raise ServiceError("UNAUTHORIZED", "Authentication required", status_code=401)

        principal = await services.authenticate_session(raw_cookie, required_scope=None)
        if not any(principal.has_scope(s) for s in scopes):
            raise ServiceError(
                "FORBIDDEN",
                f"Account lacks required scope ({' or '.join(scopes)})",
                status_code=403,
            )

        if request.method.upper() in _WRITE_METHODS:
            csrf_hdr = request.headers.get("x-csrf-token")
            if (
                not csrf_hdr
                or not principal.csrf_token
                or not hmac.compare_digest(
                    csrf_hdr.encode("utf-8"), principal.csrf_token.encode("utf-8")
                )
            ):
                raise ServiceError(
                    "CSRF_FAILED", "Missing or invalid X-CSRF-Token header", status_code=403
                )
            _ip, is_https, _loopback, peer_trusted = _extract_client_context(request, services)
            _verify_origin_and_fetch_site(
                request, services, is_https=is_https, peer_trusted=peer_trusted
            )
            if not allow_multipart:
                _require_json_content_type(request, allow_empty_body=True)

        return principal

    return Depends(_dep)


def require_web_session(*, verify_csrf: bool = False) -> Any:
    async def _dep(
        request: Request,
        services: Annotated[ControlPlaneServices, Depends(get_services)],
        authorization: Annotated[str | None, Header()] = None,
    ) -> AuthPrincipal:
        if authorization is not None:
            raise ServiceError(
                "SESSION_REQUIRED",
                "This endpoint requires a web session cookie, not an Authorization header",
                status_code=401,
            )
        raw_cookie = request.cookies.get(SESSION_COOKIE_NAME)
        if not raw_cookie:
            raise ServiceError("UNAUTHORIZED", "Authentication required", status_code=401)
        principal = await services.authenticate_session(raw_cookie, required_scope=None)
        if verify_csrf:
            csrf_hdr = request.headers.get("x-csrf-token")
            if (
                not csrf_hdr
                or not principal.csrf_token
                or not hmac.compare_digest(
                    csrf_hdr.encode("utf-8"), principal.csrf_token.encode("utf-8")
                )
            ):
                raise ServiceError(
                    "CSRF_FAILED", "Missing or invalid X-CSRF-Token header", status_code=403
                )
            _ip, is_https, _loopback, peer_trusted = _extract_client_context(request, services)
            _verify_origin_and_fetch_site(
                request, services, is_https=is_https, peer_trusted=peer_trusted
            )
            _require_json_content_type(request, allow_empty_body=True)
        return principal

    return Depends(_dep)


def require_bearer_any_scope(*scopes: str) -> Any:
    """Require Bearer API key authentication (never session cookies) with at least one scope."""

    async def _dep(
        services: Annotated[ControlPlaneServices, Depends(get_services)],
        authorization: Annotated[str | None, Header()] = None,
    ) -> AuthPrincipal:
        if authorization is None or not authorization.lower().startswith("bearer "):
            raise ServiceError(
                "UNAUTHORIZED",
                "Bearer API key required in Authorization header",
                status_code=401,
            )
        token = authorization[7:].strip()
        if not token:
            raise ServiceError("UNAUTHORIZED", "Missing Bearer API key", status_code=401)
        return await services.authenticate_external_image_api_principal(
            token, required_scopes=scopes
        )

    return Depends(_dep)


def _resolve_request_public_origin(request: Request, services: ControlPlaneServices) -> str | None:
    """Resolve an authoritative scheme://host origin for external API URLs."""
    configured = (services.settings.public_origin or "").strip().rstrip("/")
    if configured:
        return configured
    _ip, is_https, _loopback, peer_trusted = _extract_client_context(request, services)
    scheme = "https" if is_https else "http"
    default_port = 443 if is_https else 80
    raw_host = ""
    if peer_trusted:
        xf_host = (request.headers.get("x-forwarded-host") or "").split(",", 1)[0].strip()
        if xf_host:
            raw_host = xf_host
    if not raw_host:
        raw_host = (request.headers.get("host") or "").strip()
    parts = _extract_host_parts(raw_host, default_port=default_port)
    if parts is None:
        return None
    host, port = parts
    host_fmt = f"[{host}]" if ":" in host else host
    if port == default_port:
        return f"{scheme}://{host_fmt}"
    return f"{scheme}://{host_fmt}:{port}"


def require_job_or_owner_action(
    *,
    api_key_scope: str,
    member_session_scope: str,
) -> Any:
    """Enforce strict scope for API keys while allowing owner-scoped member sessions."""

    async def _dep(
        request: Request,
        services: Annotated[ControlPlaneServices, Depends(get_services)],
        authorization: Annotated[str | None, Header()] = None,
    ) -> AuthPrincipal:
        if authorization is not None:
            if not authorization.lower().startswith("bearer "):
                raise ServiceError(
                    "UNAUTHORIZED",
                    "Unsupported Authorization scheme; expected Bearer API key",
                    status_code=401,
                )
            token = authorization[7:].strip()
            if not token:
                raise ServiceError("UNAUTHORIZED", "Missing Bearer API key", status_code=401)
            return await services.authenticate_api_key_principal(
                token, required_scope=api_key_scope
            )

        raw_cookie = request.cookies.get(SESSION_COOKIE_NAME)
        if not raw_cookie:
            raise ServiceError("UNAUTHORIZED", "Authentication required", status_code=401)

        principal = await services.authenticate_session(
            raw_cookie, required_scope=member_session_scope
        )

        if request.method.upper() in _WRITE_METHODS:
            csrf_hdr = request.headers.get("x-csrf-token")
            if (
                not csrf_hdr
                or not principal.csrf_token
                or not hmac.compare_digest(
                    csrf_hdr.encode("utf-8"), principal.csrf_token.encode("utf-8")
                )
            ):
                raise ServiceError(
                    "CSRF_FAILED", "Missing or invalid X-CSRF-Token header", status_code=403
                )
            _ip, is_https, _loopback, peer_trusted = _extract_client_context(request, services)
            _verify_origin_and_fetch_site(
                request, services, is_https=is_https, peer_trusted=peer_trusted
            )
            _require_json_content_type(request, allow_empty_body=True)

        return principal

    return Depends(_dep)


_DYNAMIC_MAP_FIELDS = frozenset({"params", "env_vars", "credentials", "headers"})


def _sanitize_error_loc(raw_loc: Any) -> list[str | int]:
    """Truncate dynamic dict keys under params/env_vars/credentials to prevent echo."""
    out: list[str | int] = []
    for item in raw_loc or ():
        s = str(item)
        out.append(item if isinstance(item, int) else s)
        if s in _DYNAMIC_MAP_FIELDS:
            break
    return out


def _format_safe_validation_error(exc: Exception) -> str:
    """Format validation errors with field names and types only (never echo input)."""
    if isinstance(exc, (ValidationError, RequestValidationError)):
        parts: list[str] = []
        for err in exc.errors():
            loc_items = [
                str(item)
                for item in _sanitize_error_loc(err.get("loc", ()))
                if str(item) != "body"
            ]
            field = ".".join(loc_items) or "payload"
            err_type = str(err.get("type", "invalid"))
            parts.append(f"{field} ({err_type})")
        if parts:
            return "Invalid request fields: " + ", ".join(parts[:8])
    return "Invalid request payload"


async def request_validation_error_handler(
    _request: Request, exc: Exception
) -> JSONResponse:
    """Return sanitized 422 JSON that never echoes sensitive input values (passwords/keys)."""
    assert isinstance(exc, RequestValidationError)
    safe_details = []
    has_lora_error = False
    for err in exc.errors():
        err_type = str(err.get("type", "invalid"))
        raw_loc = err.get("loc", ())
        if isinstance(raw_loc, (tuple, list)) and "loras" in raw_loc:
            has_lora_error = True
        loc = _sanitize_error_loc(raw_loc)
        # Never reflect custom validator messages verbatim in case a future validator interpolates
        # untrusted or secret input; expose only field location and error type (P2-05).
        safe_msg = (
            "Invalid field value"
            if err_type in ("value_error", "assertion_error")
            else str(err.get("msg", "Invalid value"))
        )
        safe_details.append({"loc": loc, "type": err_type, "msg": safe_msg})
    return JSONResponse(
        status_code=422,
        content={
            "error_code": "INVALID_LORA_CONFIG" if has_lora_error else "INVALID_REQUEST",
            "message": _format_safe_validation_error(exc),
            "retryable": False,
            "detail": safe_details,
        },
    )


async def service_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ServiceError)
    body = ErrorResponse(
        error_code=exc.error_code, message=exc.message, retryable=exc.retryable
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=body.model_dump(),
        headers=exc.headers or None,
    )


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


# --- Web Authentication, Self-Hosted ALTCHA & Team User Management ---


@router.get("/api/v1/auth/status", response_model=AuthStatusResponse)
async def auth_status(
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
) -> AuthStatusResponse:
    _ip, is_https, is_loopback, _trusted = _extract_client_context(request, services)
    return await services.auth_status(
        transport_secure=is_https or is_loopback,
        session_cookie=request.cookies.get(SESSION_COOKIE_NAME),
    )


@router.get("/api/v1/auth/challenge", response_model=AltchaChallengeResponse)
async def auth_challenge(
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    username: Annotated[str | None, Query(max_length=64)] = None,
) -> AltchaChallengeResponse:
    client_ip, _is_https, _is_loopback, _trusted = _extract_client_context(request, services)
    return await services.auth_challenge(client_ip=client_ip, username=username)


@router.post("/api/v1/auth/setup", response_model=AuthMeResponse, status_code=201)
async def auth_setup(
    request: Request,
    response: Response,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    authorization: Annotated[str | None, Header()] = None,
) -> AuthMeResponse:
    client_ip, is_https, is_loopback, peer_trusted = _extract_client_context(request, services)
    _require_transport_security(services, is_https=is_https, is_loopback=is_loopback)
    _require_json_content_type(request, allow_empty_body=False)
    _verify_origin_and_fetch_site(request, services, is_https=is_https, peer_trusted=peer_trusted)
    raw_json = await _read_bounded_json_body(request)

    try:
        req = AuthSetupRequest.model_validate(raw_json)
    except Exception as exc:
        raise ServiceError(
            "INVALID_REQUEST", _format_safe_validation_error(exc), status_code=422
        ) from exc

    bearer_token: str | None = None
    if authorization is not None:
        if not authorization.lower().startswith("bearer "):
            raise ServiceError("UNAUTHORIZED", "Invalid Authorization header", status_code=401)
        bearer_token = authorization[7:].strip()

    me, raw_token, max_age = await services.auth_setup(
        req,
        client_ip=client_ip,
        user_agent=request.headers.get("user-agent"),
        bearer_token=bearer_token,
    )
    _set_session_cookie(
        response,
        raw_token,
        secure=_cookie_secure_flag(services, is_https=is_https, is_loopback=is_loopback),
        max_age=max_age,
    )
    return me


@router.post("/api/v1/auth/login", response_model=AuthMeResponse)
async def auth_login(
    request: Request,
    response: Response,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
) -> AuthMeResponse:
    client_ip, is_https, is_loopback, peer_trusted = _extract_client_context(request, services)
    _require_transport_security(services, is_https=is_https, is_loopback=is_loopback)
    _require_json_content_type(request, allow_empty_body=False)
    _verify_origin_and_fetch_site(request, services, is_https=is_https, peer_trusted=peer_trusted)
    raw_json = await _read_bounded_json_body(request)

    try:
        req = AuthLoginRequest.model_validate(raw_json)
    except Exception as exc:
        raise ServiceError(
            "INVALID_REQUEST", _format_safe_validation_error(exc), status_code=422
        ) from exc

    me, raw_token, cookie_max_age = await services.auth_login(
        req,
        client_ip=client_ip,
        user_agent=request.headers.get("user-agent"),
    )
    _set_session_cookie(
        response,
        raw_token,
        secure=_cookie_secure_flag(services, is_https=is_https, is_loopback=is_loopback),
        max_age=cookie_max_age,
    )
    return me


@router.get("/api/v1/auth/me", response_model=AuthMeResponse)
async def auth_me(
    auth: Annotated[AuthPrincipal, require_web_session(verify_csrf=False)],
) -> AuthMeResponse:
    assert auth.user is not None and auth.csrf_token is not None
    return AuthMeResponse(user=auth.user, csrf_token=auth.csrf_token, scopes=auth.scopes)


@router.post("/api/v1/auth/logout")
async def auth_logout(
    request: Request,
    response: Response,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_web_session(verify_csrf=True)],
) -> dict[str, bool]:
    _ip, is_https, is_loopback, _trusted = _extract_client_context(request, services)
    await services.auth_logout(auth)
    _clear_session_cookie(
        response,
        secure=_cookie_secure_flag(services, is_https=is_https, is_loopback=is_loopback),
    )
    return {"ok": True}


@router.post("/api/v1/auth/logout-all")
async def auth_logout_all(
    request: Request,
    response: Response,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_web_session(verify_csrf=True)],
) -> dict[str, int]:
    _ip, is_https, is_loopback, _trusted = _extract_client_context(request, services)
    revoked = await services.auth_logout_all(auth)
    _clear_session_cookie(
        response,
        secure=_cookie_secure_flag(services, is_https=is_https, is_loopback=is_loopback),
    )
    return {"revoked_sessions": revoked}


@router.post("/api/v1/auth/change-password", response_model=AuthMeResponse)
async def auth_change_password(
    request: Request,
    response: Response,
    req: ChangePasswordRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_web_session(verify_csrf=True)],
) -> AuthMeResponse:
    client_ip, is_https, is_loopback, _trusted = _extract_client_context(request, services)
    _require_transport_security(services, is_https=is_https, is_loopback=is_loopback)
    me, raw_token, max_age = await services.auth_change_password(
        auth,
        req,
        client_ip=client_ip,
        user_agent=request.headers.get("user-agent"),
    )
    _set_session_cookie(
        response,
        raw_token,
        secure=_cookie_secure_flag(services, is_https=is_https, is_loopback=is_loopback),
        max_age=max_age,
    )
    return me


@router.get("/api/v1/users", response_model=list[UserRecord])
async def list_users(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("admin")],
) -> list[UserRecord]:
    return await services.list_users()


@router.post("/api/v1/users", response_model=UserRecord, status_code=201)
async def create_user(
    request: Request,
    req: CreateUserRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("admin")],
) -> UserRecord:
    _ip, is_https, is_loopback, _trusted = _extract_client_context(request, services)
    _require_transport_security(services, is_https=is_https, is_loopback=is_loopback)
    return await services.create_user(req)


@router.patch("/api/v1/users/{user_id}", response_model=UserRecord)
async def update_user(
    request: Request,
    user_id: str,
    req: UpdateUserRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("admin")],
) -> UserRecord:
    _ip, is_https, is_loopback, _trusted = _extract_client_context(request, services)
    _require_transport_security(services, is_https=is_https, is_loopback=is_loopback)
    return await services.update_user(user_id, req)


@router.post("/api/v1/users/{user_id}/reset-password", response_model=UserRecord)
async def admin_reset_user_password(
    request: Request,
    user_id: str,
    req: AdminResetPasswordRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("admin")],
) -> UserRecord:
    _ip, is_https, is_loopback, _trusted = _extract_client_context(request, services)
    _require_transport_security(services, is_https=is_https, is_loopback=is_loopback)
    return await services.admin_reset_user_password(user_id, req)


@router.get("/api/v1/providers")
async def list_providers(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> list[dict[str, Any]]:
    return [
        {
            "name": cap.name,
            "supports_usage_query": cap.supports_usage_query,
            "supports_session_list": cap.supports_session_list,
            "supports_named_sessions": cap.supports_named_sessions,
            "supports_gpu_selection": cap.supports_gpu_selection,
            "supports_file_transfer": cap.supports_file_transfer,
            "supports_endpoints": cap.supports_endpoints,
            "supports_persistent_background_process": cap.supports_persistent_background_process,
            "billing_unit": cap.billing_unit,
            "execution_model": cap.execution_model,
            "accelerators": list(cap.accelerators),
        }
        for cap in services.list_providers()
    ]


@router.post("/api/v1/api-keys", response_model=CreateApiKeyResponse, status_code=201)
async def create_api_key(
    request: Request,
    req: CreateApiKeyRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("admin")],
) -> CreateApiKeyResponse:
    _ip, is_https, is_loopback, _trusted = _extract_client_context(request, services)
    _require_transport_security(services, is_https=is_https, is_loopback=is_loopback)
    return await services.create_api_key(req)


@router.get("/api/v1/api-keys", response_model=list[ApiKeyRecord])
async def list_api_keys(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("admin")],
) -> list[ApiKeyRecord]:
    return await services.list_api_keys()


@router.post("/api/v1/api-keys/{key_id}/revoke", response_model=ApiKeyRecord)
async def revoke_api_key(
    key_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("admin")],
) -> ApiKeyRecord:
    return await services.revoke_api_key(key_id)


@router.post("/api/v1/accounts", response_model=AccountRecord, status_code=201)
async def create_account(
    request: Request,
    req: CreateAccountRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("admin")],
) -> AccountRecord:
    if req.credentials:
        _ip, is_https, is_loopback, _trusted = _extract_client_context(request, services)
        _require_transport_security(services, is_https=is_https, is_loopback=is_loopback)
    return await services.create_account(req)


@router.get("/api/v1/accounts", response_model=list[AccountRecord])
async def list_accounts(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> list[AccountRecord]:
    return await services.list_accounts()


@router.post("/api/v1/accounts/{account_id}/usage/sync", response_model=UsageSnapshot)
async def sync_account_usage(
    account_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> UsageSnapshot:
    return await services.sync_account_usage(account_id)


@router.post("/api/v1/accounts/{account_id}/unfreeze", response_model=AccountRecord)
async def unfreeze_account(
    account_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("admin")],
) -> AccountRecord:
    return await services.unfreeze_account(account_id)


@router.patch("/api/v1/accounts/{account_id}/proxy", response_model=AccountRecord)
async def update_account_proxy(
    request: Request,
    account_id: str,
    req: UpdateAccountProxyRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("admin")],
) -> AccountRecord:
    if req.assign_proxy_url:
        _ip, is_https, is_loopback, _trusted = _extract_client_context(request, services)
        _require_transport_security(services, is_https=is_https, is_loopback=is_loopback)
    return await services.update_account_proxy(account_id, req)


@router.get(
    "/api/v1/accounts/{account_id}/remote-sessions",
    response_model=list[RemoteSessionInfo],
)
async def list_account_remote_sessions(
    account_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
    endpoint_id: Annotated[str | None, Query()] = None,
) -> list[RemoteSessionInfo]:
    return await services.list_account_remote_sessions(account_id, endpoint_id=endpoint_id)


@router.post(
    "/api/v1/accounts/{account_id}/remote-sessions/{remote_endpoint_id}/probe",
    response_model=RemoteSessionHardwareProbeResponse,
)
async def probe_account_remote_session_hardware(
    account_id: str,
    remote_endpoint_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
) -> RemoteSessionHardwareProbeResponse:
    return await services.probe_account_remote_session_hardware(account_id, remote_endpoint_id)


@router.get("/api/v1/templates", response_model=list[TemplateInfo])
async def list_templates(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> list[TemplateInfo]:
    return services.list_templates()


@router.get("/api/v1/estimator/presets", response_model=list[ModelPresetInfo])
async def list_estimator_presets(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> list[ModelPresetInfo]:
    return services.list_model_presets()


@router.post("/api/v1/estimator/check", response_model=EstimateFitResponse)
async def check_model_fit(
    req: EstimateFitRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> EstimateFitResponse:
    return await services.estimate_model_fit(req)


@router.get("/api/v1/templates/{name}", response_model=TemplateInfo)
async def get_template(
    name: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> TemplateInfo:
    return services.get_template(name)


@router.post("/api/v1/templates/{name}/run", response_model=JobRecord, status_code=202)
async def run_template(
    name: str,
    req: RunTemplateRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("templates:run")],
) -> JobRecord:
    job, _created = await services.run_template(name, req, principal=auth)
    return job


@router.post("/api/v1/uploads", response_model=ArtifactRecord, status_code=201)
async def upload_staged_input(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("templates:run", allow_multipart=True)],
    file: Annotated[UploadFile, File(...)],
) -> ArtifactRecord:
    max_bytes = services.settings.max_artifact_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(65_536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ServiceError(
                "ARTIFACT_TOO_LARGE",
                f"Upload exceeds max size of {max_bytes} bytes",
                status_code=413,
            )
        chunks.append(chunk)
    return await services.upload_staged_input(
        file.filename or "input.bin", b"".join(chunks), principal=auth
    )


@router.post("/api/v1/jobs/{job_id}/artifacts", response_model=ArtifactRecord, status_code=201)
async def upload_job_artifact(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:write", allow_multipart=True)],
    file: Annotated[UploadFile, File(...)],
) -> ArtifactRecord:
    max_bytes = services.settings.max_artifact_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(65_536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ServiceError(
                "ARTIFACT_TOO_LARGE",
                f"Artifact exceeds max size of {max_bytes} bytes",
                status_code=413,
            )
        chunks.append(chunk)
    return await services.upload_job_artifact(
        job_id, file.filename or "upload.bin", b"".join(chunks), principal=auth
    )


@router.get("/api/v1/jobs/{job_id}/artifacts", response_model=list[ArtifactRecord])
async def list_job_artifacts(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> list[ArtifactRecord]:
    return await services.list_job_artifacts(job_id, principal=auth)


def _content_disposition_attachment(filename: str) -> str:
    clean = filename.replace('"', "").replace("\r", "").replace("\n", "") or "download.bin"
    ascii_fallback = clean.encode("ascii", "ignore").decode("ascii").strip() or "download.bin"
    encoded = quote(clean, safe="")
    return f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded}"


@router.post("/api/v1/jobs/{job_id}/checkpoints", response_model=CheckpointRecord, status_code=201)
async def upload_job_checkpoint(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:write", allow_multipart=True)],
    file: Annotated[UploadFile, File(...)],
    step: Annotated[int, Query(ge=0, le=9_223_372_036_854_775_807)] = 0,
) -> CheckpointRecord:
    max_bytes = services.settings.max_artifact_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(65_536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ServiceError(
                "ARTIFACT_TOO_LARGE",
                f"Checkpoint exceeds max size of {max_bytes} bytes",
                status_code=413,
            )
        chunks.append(chunk)
    return await services.upload_job_checkpoint(
        job_id, step, file.filename or "checkpoint.bin", b"".join(chunks), principal=auth
    )


@router.get("/api/v1/jobs/{job_id}/checkpoints", response_model=list[CheckpointRecord])
async def list_job_checkpoints(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> list[CheckpointRecord]:
    return await services.list_job_checkpoints(job_id, principal=auth)


@router.get("/api/v1/checkpoints/{checkpoint_id}/download")
async def download_checkpoint(
    checkpoint_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> Response:
    ckpt, data = await services.get_checkpoint_bytes(checkpoint_id, principal=auth)
    fname = str(ckpt.metadata.get("filename") or f"checkpoint_{ckpt.step}.bin")
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"Content-Disposition": _content_disposition_attachment(fname)},
    )


@router.get("/api/v1/artifacts/{artifact_id}/download")
async def download_artifact(
    artifact_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> Response:
    if services.settings.artifact_backend == "local":
        art, path = await services.get_artifact_file(artifact_id, principal=auth)
        return FileResponse(path=path, filename=art.filename, media_type="application/octet-stream")
    art, data = await services.get_artifact_bytes(artifact_id, principal=auth)
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"Content-Disposition": _content_disposition_attachment(art.filename)},
    )


@router.post("/api/v1/jobs", response_model=JobRecord, status_code=202)
async def submit_job(
    req: SubmitJobRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:write")],
) -> JobRecord:
    job, _created = await services.submit_job(req, principal=auth)
    return job


@router.get("/api/v1/jobs", response_model=list[JobRecord])
async def list_jobs(
    response: Response,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    status: Annotated[str | None, Query(max_length=64)] = None,
    account_id: Annotated[str | None, Query(max_length=128)] = None,
    template_name: Annotated[str | None, Query(max_length=128)] = None,
    q: Annotated[str | None, Query(max_length=200)] = None,
) -> list[JobRecord]:
    items, total = await services.list_jobs_page(
        limit=limit,
        offset=offset,
        status=status,
        account_id=account_id,
        template_name=template_name,
        q=q,
        principal=auth,
    )
    response.headers["X-Total-Count"] = str(total)
    response.headers["X-Page-Limit"] = str(limit)
    response.headers["X-Page-Offset"] = str(offset)
    return items


@router.get("/api/v1/jobs/{job_id}", response_model=JobRecord)
async def get_job(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> JobRecord:
    return await services.get_job(job_id, principal=auth)


@router.post(
    "/api/v1/jobs/{job_id}/cancel", response_model=JobRecord | JobCancelResponse
)
async def cancel_job(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[
        AuthPrincipal,
        require_job_or_owner_action(
            api_key_scope="jobs:write", member_session_scope="templates:run"
        ),
    ],
) -> JobRecord | JobCancelResponse:
    job = await services.cancel_job(job_id, principal=auth)
    if not auth.has_scope("jobs:read"):
        return JobCancelResponse(
            id=job.id,
            status=job.status,
            runtime_cleanup_state=job.runtime_cleanup_state,
        )
    return job


@router.post("/api/v1/jobs/{job_id}/confirm-mode", response_model=JobRecord)
async def confirm_legacy_job_mode(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("admin")],
    target_mode: Annotated[str, Query(pattern="^(live|mock)$")] = "live",
    note: Annotated[str, Query(max_length=300)] = "",
) -> JobRecord:
    return await services.confirm_legacy_job_mode(
        job_id, target_mode=target_mode, note=note, principal=auth
    )


@router.get("/api/v1/jobs/{job_id}/logs")
async def get_job_logs(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
    offset: Annotated[int, Query(ge=0, le=1_000_000_000_000)] = 0,
    limit_bytes: Annotated[int, Query(ge=1, le=262_144)] = 65_536,
) -> dict[str, Any]:
    await services.get_job(job_id, principal=auth)
    content, next_offset = services.read_job_logs(job_id, offset=offset, limit_bytes=limit_bytes)
    return {"job_id": job_id, "offset": offset, "next_offset": next_offset, "content": content}


@router.get("/api/v1/jobs/{job_id}/logs/stream")
async def stream_job_logs(
    job_id: str,
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> EventSourceResponse:
    await services.get_job(job_id, principal=auth)

    async def _event_gen() -> AsyncGenerator[dict[str, str]]:
        offset = 0
        current_auth = auth
        while not await request.is_disconnected():
            # Live session/user/key revocation check before EVERY bounded log chunk (P2-01)
            try:
                current_auth = await services.revalidate_auth_principal(
                    current_auth, required_scope="jobs:read"
                )
                job = await services.get_job(job_id, principal=current_auth)
            except ServiceError as exc:
                yield {"event": "revoked", "data": exc.error_code}
                break

            content, next_offset = services.read_job_logs(job_id, offset=offset)
            if content:
                offset = next_offset
                yield {"event": "log", "data": content}
                continue

            if job.status in TERMINAL_JOB_STATUSES:
                # Re-verify auth on each remaining tail chunk before emitting done
                revoked = False
                while not await request.is_disconnected():
                    try:
                        current_auth = await services.revalidate_auth_principal(
                            current_auth, required_scope="jobs:read"
                        )
                    except ServiceError as exc:
                        yield {"event": "revoked", "data": exc.error_code}
                        revoked = True
                        break
                    tail, tail_next = services.read_job_logs(job_id, offset=offset)
                    if not tail:
                        break
                    offset = tail_next
                    yield {"event": "log", "data": tail}
                if not revoked:
                    yield {"event": "done", "data": job.status.value}
                break
            await asyncio.sleep(0.25)

    return EventSourceResponse(_event_gen())


@router.get("/api/v1/runtimes", response_model=list[RuntimeRecord])
async def list_runtimes(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
    active_only: bool = False,
) -> list[RuntimeRecord]:
    return await services.list_runtimes(active_only=active_only, principal=auth)


@router.post("/api/v1/runtimes/{runtime_id}/stop", response_model=RuntimeRecord)
async def stop_runtime(
    runtime_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[
        AuthPrincipal,
        require_job_or_owner_action(
            api_key_scope="jobs:write", member_session_scope="templates:run"
        ),
    ],
) -> RuntimeRecord:
    return await services.stop_runtime(runtime_id, principal=auth)


@router.post("/api/v1/runtimes/{runtime_id}/acknowledge-stopped", response_model=RuntimeRecord)
async def acknowledge_unknown_runtime_stopped(
    runtime_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("admin")],
    note: Annotated[str, Query(min_length=4, max_length=300)] = "Verified absent in cloud console",
) -> RuntimeRecord:
    return await services.confirm_unknown_runtime_stopped(
        runtime_id, note=note, principal=auth
    )


# --- Webhooks ---


@router.get("/api/v1/webhooks", response_model=list[WebhookRecord])
async def list_webhooks(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("webhooks:manage")],
) -> list[WebhookRecord]:
    return await services.list_webhooks()


@router.post("/api/v1/webhooks", response_model=CreateWebhookResponse, status_code=201)
async def create_webhook(
    request: Request,
    req: CreateWebhookRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("webhooks:manage")],
) -> CreateWebhookResponse:
    _ip, is_https, is_loopback, _trusted = _extract_client_context(request, services)
    _require_transport_security(services, is_https=is_https, is_loopback=is_loopback)
    return await services.create_webhook(req)


@router.delete("/api/v1/webhooks/{webhook_id}", status_code=204)
async def delete_webhook(
    webhook_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("webhooks:manage")],
) -> None:
    await services.delete_webhook(webhook_id)


@router.post("/api/v1/webhooks/{webhook_id}/test", response_model=WebhookTestResponse)
async def test_webhook(
    webhook_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("webhooks:manage")],
) -> WebhookTestResponse:
    return await services.test_webhook(webhook_id)


@router.get(
    "/api/v1/webhooks/{webhook_id}/deliveries",
    response_model=list[WebhookDeliveryRecord],
)
async def list_webhook_deliveries(
    webhook_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("webhooks:manage")],
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> list[WebhookDeliveryRecord]:
    return await services.list_webhook_deliveries(webhook_id, limit=limit)


# --- On-Demand Scale-to-Zero Model Endpoints ---


@router.post("/api/v1/endpoints/preflight", response_model=EndpointPreflightResponse)
async def preflight_endpoint(
    req: EndpointPreflightRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_any_scope("endpoints:manage", "jobs:read")],
) -> EndpointPreflightResponse:
    return await services.preflight_endpoint(req)


@router.post("/api/v1/endpoints/plan-for-hardware", response_model=EndpointHardwarePlanResponse)
async def plan_endpoint_for_hardware(
    req: EndpointHardwarePlanRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_any_scope("endpoints:manage", "jobs:read")],
) -> EndpointHardwarePlanResponse:
    return await services.plan_endpoint_for_hardware(req)


@router.get("/api/v1/endpoints", response_model=list[ModelEndpointRecord])
async def list_endpoints(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> list[ModelEndpointRecord]:
    return await services.list_endpoints()


@router.get("/api/v1/endpoints/{endpoint_id}", response_model=ModelEndpointRecord)
async def get_endpoint(
    endpoint_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> ModelEndpointRecord:
    return await services.get_endpoint(endpoint_id)


@router.post("/api/v1/endpoints", response_model=ModelEndpointRecord, status_code=201)
async def create_endpoint(
    req: CreateEndpointRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
) -> ModelEndpointRecord:
    return await services.create_endpoint(req)


@router.patch("/api/v1/endpoints/{endpoint_id}", response_model=ModelEndpointRecord)
async def update_endpoint(
    endpoint_id: str,
    req: UpdateEndpointRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
) -> ModelEndpointRecord:
    return await services.update_endpoint(endpoint_id, req)


@router.delete("/api/v1/endpoints/{endpoint_id}", status_code=204)
async def delete_endpoint(
    endpoint_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
) -> None:
    await services.delete_endpoint(endpoint_id)


@router.post("/api/v1/endpoints/{endpoint_id}/wake", response_model=ModelEndpointRecord)
async def wake_endpoint(
    endpoint_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_any_scope("endpoints:invoke", "endpoints:manage")],
    wait: Annotated[bool, Query()] = True,
) -> ModelEndpointRecord:
    return await services.wake_endpoint(endpoint_id, wait=wait)


@router.get("/api/v1/endpoints/{endpoint_id}/logs", response_model=EndpointRuntimeLogsResponse)
async def get_endpoint_logs(
    endpoint_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
    tail: Annotated[int, Query(ge=10, le=300)] = 120,
    refresh_remote: Annotated[bool, Query()] = False,
) -> EndpointRuntimeLogsResponse:
    return await services.get_endpoint_runtime_logs(
        endpoint_id, tail=tail, refresh_remote=refresh_remote
    )


@router.post("/api/v1/endpoints/{endpoint_id}/adopt", response_model=ModelEndpointRecord)
async def adopt_endpoint(
    endpoint_id: str,
    req: AdoptEndpointRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
    wait: Annotated[bool, Query()] = False,
) -> ModelEndpointRecord:
    return await services.adopt_endpoint(endpoint_id, req, wait=wait)


@router.post("/api/v1/endpoints/{endpoint_id}/sleep", response_model=ModelEndpointRecord)
async def sleep_endpoint(
    endpoint_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
    detach_only: Annotated[bool, Query()] = False,
) -> ModelEndpointRecord:
    return await services.sleep_endpoint(endpoint_id, detach_only=detach_only)


@router.post(
    "/api/v1/endpoints/{endpoint_id}/acknowledge-stopped",
    response_model=ModelEndpointRecord,
)
async def acknowledge_endpoint_stopped(
    endpoint_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("admin")],
    note: Annotated[str, Query(min_length=4, max_length=300)] = "Verified absent in cloud console",
) -> ModelEndpointRecord:
    return await services.confirm_endpoint_stopped(endpoint_id, note=note, principal=auth)


@router.post(
    "/api/v1/endpoints/{endpoint_id}/audio/{model}",
    response_class=Response,
    responses={200: {"content": {"audio/wav": {}}}},
    openapi_extra={"requestBody": {"required": True, "content": {
        "audio/wav": {"schema": {"type": "string", "format": "binary"}}
    }}},
)
async def endpoint_audio(
    endpoint_id: str,
    model: Literal["stem-fission", "cleaninvert"],
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:invoke")],
) -> Response:
    """Stereo WAV to stereo IEEE FLOAT WAV. Model parameters are fixed."""
    if request.headers.get("content-type", "").split(";")[0].lower() != "audio/wav":
        raise ServiceError("INVALID_FORMAT", "Expected audio/wav", status_code=415)
    data = bytearray()
    async for part in request.stream():
        if len(data) + len(part) > 128 * 1024**2:
            raise ServiceError("TOO_LARGE", "Maximum WAV size is 128 MiB", status_code=413)
        data.extend(part)
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ServiceError("INVALID_AUDIO", "Expected RIFF WAV", status_code=422)
    wav, headers = await services.invoke_endpoint_audio(endpoint_id, model, bytes(data))
    return Response(wav, media_type="audio/wav", headers=headers)


@router.post(
    "/api/v1/endpoints/{endpoint_id}/embeddings",
    response_model=EndpointEmbeddingsResponse,
)
async def endpoint_embeddings(
    endpoint_id: str,
    req: EndpointEmbeddingsRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:invoke")],
) -> EndpointEmbeddingsResponse:
    return await services.invoke_endpoint_embeddings(endpoint_id, req)


@router.post(
    "/api/v1/endpoints/{endpoint_id}/rerank",
    response_model=EndpointRerankResponse,
)
async def endpoint_rerank(
    endpoint_id: str,
    req: EndpointRerankRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:invoke")],
) -> EndpointRerankResponse:
    return await services.invoke_endpoint_rerank(endpoint_id, req)


@router.get(
    "/api/v1/endpoints/{endpoint_id}/models",
    response_model=EndpointModelsResponse,
)
async def endpoint_models(
    endpoint_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:invoke")],
) -> EndpointModelsResponse:
    return await services.get_endpoint_models(endpoint_id)


@router.post(
    "/api/v1/endpoints/{endpoint_id}/chat/completions",
    response_model=EndpointChatResponse,
)
async def endpoint_chat_completions(
    endpoint_id: str,
    req: EndpointChatRequest,
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:invoke")],
) -> EndpointChatResponse | StreamingResponse:
    cancel_event = asyncio.Event()
    if not req.stream:
        async def _watch_disconnect() -> None:
            try:
                while not cancel_event.is_set():
                    msg = await request.receive()
                    if msg.get("type") == "http.disconnect":
                        cancel_event.set()
                        return
            except Exception:
                return

        watcher = asyncio.create_task(_watch_disconnect())
        try:
            return await services.invoke_endpoint_chat(
                endpoint_id, req, cancel_event=cancel_event
            )
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        finally:
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher

    stream_handle = await services.invoke_endpoint_chat_stream(
        endpoint_id, req, cancel_event=cancel_event
    )
    stream_done = False

    async def _release_stream() -> None:
        if not stream_done:
            cancel_event.set()
        with contextlib.suppress(Exception):
            await stream_handle.aclose()

    async def _sse_relay() -> AsyncGenerator[str]:
        nonlocal stream_done
        try:
            async for chunk in stream_handle:
                if chunk.strip() == "data: [DONE]":
                    stream_done = True
                yield chunk
        finally:
            await _release_stream()

    try:
        bg = BackgroundTasks()
        bg.add_task(_release_stream)
        return StreamingResponse(
            _sse_relay(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            background=bg,
        )
    except BaseException:
        await _release_stream()
        raise


# --- Image / Media Studio & OpenAI-Compatible Image Routes ---

_MAX_IMAGE_EDIT_UPLOAD_BYTES = 16 * 1024 * 1024
_MAX_IMAGE_EDIT_FILES = 4


async def _read_bounded_upload_file(up: Any) -> bytes:
    buf = bytearray()
    while True:
        chunk = await up.read(65536)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > _MAX_IMAGE_EDIT_UPLOAD_BYTES:
            raise ServiceError(
                "IMAGE_TOO_LARGE",
                f"Uploaded image exceeds maximum size ({_MAX_IMAGE_EDIT_UPLOAD_BYTES} bytes)",
                status_code=413,
            )
    return bytes(buf)


def _parse_loras_form_field(raw: str | None) -> list[MediaLoraAttachment]:
    if not raw or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ServiceError(
            "INVALID_LORA_CONFIG", f"Invalid loras JSON: {exc}", status_code=422
        ) from exc
    if not isinstance(parsed, list):
        raise ServiceError("INVALID_LORA_CONFIG", "loras must be a JSON list", status_code=422)
    if len(parsed) > 4:
        raise ServiceError(
            "INVALID_LORA_CONFIG", "At most 4 LoRAs are allowed per request", status_code=422
        )
    out: list[MediaLoraAttachment] = []
    for item in parsed:
        try:
            out.append(MediaLoraAttachment.model_validate(item))
        except ValidationError as exc:
            raise ServiceError("INVALID_LORA_CONFIG", str(exc), status_code=422) from exc
    return out


@router.get("/api/v1/image-presets")
async def list_image_presets_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
    accelerator: Annotated[str | None, Query()] = None,
) -> list[dict[str, Any]]:
    return await services.list_media_models(accelerator=accelerator)


@router.get("/api/v1/media-studio/models")
async def list_media_studio_models_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
    accelerator: Annotated[str | None, Query()] = None,
) -> list[dict[str, Any]]:
    return await services.list_media_models(accelerator=accelerator)


@router.post(
    "/api/v1/media-studio/models",
    response_model=CustomMediaModelRecord,
    status_code=201,
)
async def create_custom_media_model_route(
    req: CreateCustomMediaModelRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
) -> CustomMediaModelRecord:
    return await services.create_custom_media_model(req, principal=auth)


@router.delete("/api/v1/media-studio/models/{model_id}", status_code=204)
async def delete_custom_media_model_route(
    model_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
) -> None:
    await services.delete_custom_media_model(model_id)


@router.get("/api/v1/media-studio/loras", response_model=list[CustomMediaLoraRecord])
async def list_custom_media_loras_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
    family: Annotated[MediaFamily | None, Query()] = None,
) -> list[CustomMediaLoraRecord]:
    return await services.list_custom_media_loras(family=family)


@router.post(
    "/api/v1/media-studio/loras",
    response_model=CustomMediaLoraRecord,
    status_code=201,
)
async def create_custom_media_lora_route(
    req: CreateCustomMediaLoraRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
) -> CustomMediaLoraRecord:
    return await services.create_custom_media_lora(req, principal=auth)


_MAX_LORA_UPLOAD_BYTES = 600 * 1024 * 1024  # 600 MiB


@router.post(
    "/api/v1/media-studio/loras/upload",
    response_model=CustomMediaLoraRecord,
    status_code=201,
)
async def upload_custom_media_lora_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("endpoints:manage", allow_multipart=True)],
    id: Annotated[str, Form(min_length=2, max_length=64)],
    display_name: Annotated[str, Form(min_length=1, max_length=128)],
    family: Annotated[MediaFamily, Form()],
    file: Annotated[UploadFile, File()],
    default_strength: Annotated[float, Form()] = 0.8,
    compatibility_note: Annotated[str, Form(max_length=256)] = "",
) -> CustomMediaLoraRecord:
    raw_name = (file.filename or f"{id}.safetensors").strip()
    if not raw_name.lower().endswith(".safetensors"):
        raise ServiceError(
            "INVALID_LORA_FILE",
            "Uploaded LoRA file must have a .safetensors extension",
            status_code=422,
        )
    tmp_path: Path | None = None
    try:
        def _open_temp() -> Path:
            fd, name = tempfile.mkstemp(prefix="boats-lora-up-", suffix=".safetensors")
            os.chmod(name, 0o600)
            os.close(fd)
            return Path(name)

        tmp_path = await asyncio.to_thread(_open_temp)
        total_written = 0
        with tmp_path.open("wb") as out_fp:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > _MAX_LORA_UPLOAD_BYTES:
                    raise ServiceError(
                        "LORA_FILE_TOO_LARGE",
                        "Uploaded LoRA exceeds maximum size of 600 MiB",
                        status_code=413,
                    )
                await asyncio.to_thread(out_fp.write, chunk)
        return await services.upload_custom_media_lora(
            lora_id=id,
            display_name=display_name,
            family=family,
            original_filename=raw_name,
            temp_file_path=tmp_path,
            default_strength=default_strength,
            compatibility_note=compatibility_note,
            principal=auth,
        )
    finally:
        await file.close()
        if tmp_path is not None:
            await asyncio.to_thread(tmp_path.unlink, True)


@router.delete("/api/v1/media-studio/loras/{lora_id}", status_code=204)
async def delete_custom_media_lora_route(
    lora_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
) -> None:
    await services.delete_custom_media_lora(lora_id)


@router.get("/api/v1/media-studio/runtime", response_model=MediaStudioRuntimeResponse)
async def get_media_studio_runtime_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> MediaStudioRuntimeResponse:
    return await services.get_media_studio_runtime()


@router.get(
    "/api/v1/media-studio/runtime/logs", response_model=MediaStudioRuntimeLogsResponse
)
async def get_media_studio_runtime_logs_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
    tail: int = Query(default=120, ge=10, le=300),
    refresh_remote: bool = Query(default=False),
) -> MediaStudioRuntimeLogsResponse:
    return await services.get_media_studio_runtime_logs(
        tail=tail, refresh_remote=refresh_remote
    )


@router.get(
    "/api/v1/notifications/telegram", response_model=TelegramNotificationConfig
)
async def get_telegram_notification_config_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("webhooks:manage")],
) -> TelegramNotificationConfig:
    return await services.get_telegram_notification_config()


@router.put(
    "/api/v1/notifications/telegram", response_model=TelegramNotificationConfig
)
async def update_telegram_notification_config_route(
    req: UpdateTelegramNotificationRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("webhooks:manage")],
) -> TelegramNotificationConfig:
    return await services.update_telegram_notification_config(req)


@router.post(
    "/api/v1/notifications/telegram/test", response_model=TelegramTestResponse
)
async def test_telegram_notification_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("webhooks:manage")],
) -> TelegramTestResponse:
    return await services.test_telegram_notification()


@router.put("/api/v1/media-studio/runtime", response_model=MediaStudioRuntimeResponse)
async def upsert_media_studio_runtime_route(
    req: UpsertMediaStudioRuntimeRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
) -> MediaStudioRuntimeResponse:
    return await services.upsert_media_studio_runtime(req)


@router.post("/api/v1/media-studio/runtime/wake", response_model=MediaStudioRuntimeResponse)
async def wake_media_studio_runtime_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:invoke")],
) -> MediaStudioRuntimeResponse:
    return await services.wake_media_studio_runtime()


@router.post("/api/v1/media-studio/runtime/adopt", response_model=MediaStudioRuntimeResponse)
async def adopt_media_studio_runtime_route(
    req: AdoptEndpointRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
    wait: Annotated[bool, Query()] = False,
) -> MediaStudioRuntimeResponse:
    return await services.adopt_media_studio_runtime(req, wait=wait)


@router.post("/api/v1/media-studio/runtime/sleep", response_model=MediaStudioRuntimeResponse)
async def sleep_media_studio_runtime_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
    detach_only: Annotated[bool, Query()] = False,
) -> MediaStudioRuntimeResponse:
    return await services.sleep_media_studio_runtime(detach_only=detach_only)


@router.get("/api/v1/media-studio/external-api", response_model=StudioExternalApiResponse)
async def get_studio_external_api_route(
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
    reveal: Annotated[bool, Query()] = False,
) -> StudioExternalApiResponse:
    origin = _resolve_request_public_origin(request, services)
    return await services.get_studio_external_api_status(reveal=reveal, request_origin=origin)


@router.put("/api/v1/media-studio/external-api", response_model=StudioExternalApiResponse)
async def update_studio_external_api_route(
    req: UpdateStudioExternalApiRequest,
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
    reveal: Annotated[bool, Query()] = False,
) -> StudioExternalApiResponse:
    origin = _resolve_request_public_origin(request, services)
    return await services.update_studio_external_api_config(
        req, reveal=reveal, request_origin=origin
    )


@router.post("/api/v1/media-studio/external-api/rotate", response_model=StudioExternalApiResponse)
async def rotate_studio_external_api_key_route(
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_scope("endpoints:manage")],
) -> StudioExternalApiResponse:
    origin = _resolve_request_public_origin(request, services)
    return await services.rotate_studio_external_api_key(request_origin=origin)


async def _parse_media_task_request(
    request: Request,
) -> dict[str, Any]:
    ctype = (request.headers.get("content-type") or "").lower()
    if ctype.startswith("multipart/form-data"):
        form = await request.form()
        try:
            raw_prompt = str(form.get("prompt") or "")
            raw_mode = str(form.get("mode") or "").strip().lower()
            model = str(form.get("model") or "").strip() or None
            raw_neg = form.get("negative_prompt")
            negative_prompt = str(raw_neg) if raw_neg is not None else None
            try:
                n = int(str(form.get("n") or "1"))
                size = str(form.get("size") or "").strip() or None
                width = (
                    int(str(form.get("width"))) if form.get("width") not in (None, "") else None
                )
                height = (
                    int(str(form.get("height"))) if form.get("height") not in (None, "") else None
                )
                steps = (
                    int(str(form.get("steps"))) if form.get("steps") not in (None, "") else None
                )
                cfg = float(str(form.get("cfg"))) if form.get("cfg") not in (None, "") else None
                seed = int(str(form.get("seed"))) if form.get("seed") not in (None, "") else None
                denoise = float(str(form.get("denoise") or "0.65"))
            except ValueError as exc:
                raise ServiceError(
                    "INVALID_REQUEST", f"Invalid form field: {exc}", status_code=422
                ) from exc
            if not math.isfinite(denoise) or not (0.1 <= denoise <= 1.0):
                raise ServiceError(
                    "INVALID_REQUEST", "denoise must be between 0.1 and 1.0", status_code=422
                )
            if cfg is not None and not math.isfinite(cfg):
                raise ServiceError(
                    "INVALID_REQUEST", "cfg must be a finite number", status_code=422
                )
            loras = _parse_loras_form_field(
                str(form.get("loras")) if form.get("loras") is not None else None
            )
            raw_expand = str(form.get("expand_prompt") or "").strip().lower()
            expand_prompt = raw_expand in ("1", "true", "yes", "on")
            try:
                validated = EndpointImageGenerationRequest(
                    model=model,
                    prompt=raw_prompt,
                    negative_prompt=negative_prompt,
                    n=n,
                    size=size,
                    width=width,
                    height=height,
                    steps=steps,
                    cfg=cfg,
                    seed=seed,
                    loras=loras,
                    expand_prompt=expand_prompt,
                )
            except ValidationError as exc:
                raise ServiceError("INVALID_REQUEST", str(exc), status_code=422) from exc
            uploads: list[Any] = []
            for field_name in ("images", "image"):
                for entry in form.getlist(field_name):
                    if not isinstance(entry, str) and hasattr(entry, "read"):
                        uploads.append(entry)
            if len(uploads) > _MAX_IMAGE_EDIT_FILES:
                raise ServiceError(
                    "TOO_MANY_REFERENCE_IMAGES",
                    f"At most {_MAX_IMAGE_EDIT_FILES} reference images are allowed per request",
                    status_code=422,
                )
            ref_bytes_list = [await _read_bounded_upload_file(up) for up in uploads]
            if not raw_mode:
                mode: ImageGenMode = "img2img" if ref_bytes_list else "txt2img"
            elif raw_mode in ("txt2img", "img2img", "edit"):
                mode = raw_mode  # type: ignore[assignment]
            else:
                raise ServiceError(
                    "UNSUPPORTED_IMAGE_MODE", f"Unsupported mode '{raw_mode}'", status_code=422
                )
            if mode == "txt2img" and ref_bytes_list:
                raise ServiceError(
                    "INVALID_REQUEST",
                    "Reference images cannot be attached when mode is 'txt2img'",
                    status_code=422,
                )
        finally:
            await form.close()
        return {
            "mode": mode,
            "model": validated.model,
            "prompt": validated.prompt,
            "negative_prompt": validated.negative_prompt,
            "n": validated.n,
            "size": validated.size,
            "width": validated.width,
            "height": validated.height,
            "steps": validated.steps,
            "cfg": validated.cfg,
            "seed": validated.seed,
            "denoise": denoise,
            "loras": validated.loras,
            "expand_prompt": validated.expand_prompt,
            "reference_images": ref_bytes_list or None,
        }

    try:
        raw_body = await request.json()
        req = EndpointImageGenerationRequest.model_validate(raw_body)
    except ValidationError as exc:
        has_lora_err = any("loras" in err.get("loc", ()) for err in exc.errors())
        raise ServiceError(
            "INVALID_LORA_CONFIG" if has_lora_err else "INVALID_REQUEST",
            str(exc),
            status_code=422,
        ) from exc
    except Exception as exc:
        raise ServiceError("INVALID_REQUEST", f"Invalid JSON body: {exc}", status_code=400) from exc
    if req.cfg is not None and not math.isfinite(req.cfg):
        raise ServiceError("INVALID_REQUEST", "cfg must be a finite number", status_code=422)
    return {
        "mode": "txt2img",
        "model": req.model,
        "prompt": req.prompt,
        "negative_prompt": req.negative_prompt,
        "n": req.n,
        "size": req.size,
        "width": req.width,
        "height": req.height,
        "steps": req.steps,
        "cfg": req.cfg,
        "seed": req.seed,
        "denoise": 1.0,
        "loras": req.loras,
        "expand_prompt": req.expand_prompt,
        "reference_images": None,
    }


@router.post(
    "/api/v1/media-studio/tasks",
    response_model=MediaGenerationTaskRecord,
    status_code=202,
)
async def submit_media_studio_runtime_task_route(
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("endpoints:invoke", allow_multipart=True)],
) -> MediaGenerationTaskRecord:
    parsed = await _parse_media_task_request(request)
    return await services.submit_media_studio_runtime_task(**parsed, principal=auth)


@router.post(
    "/api/v1/endpoints/{endpoint_id}/studio/tasks",
    response_model=MediaGenerationTaskRecord,
    status_code=202,
)
async def submit_media_studio_task_route(
    endpoint_id: str,
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("endpoints:invoke", allow_multipart=True)],
) -> MediaGenerationTaskRecord:
    parsed = await _parse_media_task_request(request)
    return await services.submit_media_studio_task(endpoint_id, **parsed, principal=auth)


@router.get("/api/v1/media-studio/tasks", response_model=list[MediaGenerationTaskRecord])
async def list_media_studio_tasks_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
    endpoint_id: Annotated[str | None, Query()] = None,
    active_only: Annotated[bool, Query()] = False,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[MediaGenerationTaskRecord]:
    return await services.list_media_studio_tasks(
        endpoint_id=endpoint_id,
        active_only=active_only,
        limit=limit,
        offset=offset,
        principal=auth,
    )


@router.get("/api/v1/media-studio/tasks/{task_id}", response_model=MediaGenerationTaskRecord)
async def get_media_studio_task_route(
    task_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> MediaGenerationTaskRecord:
    return await services.get_media_studio_task(task_id, principal=auth)


@router.post(
    "/api/v1/media-studio/tasks/{task_id}/cancel",
    response_model=MediaGenerationTaskRecord,
)
async def cancel_media_studio_task_route(
    task_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("endpoints:invoke")],
) -> MediaGenerationTaskRecord:
    return await services.cancel_media_studio_task(task_id, principal=auth)


@router.post(
    "/api/v1/endpoints/{endpoint_id}/images/generations",
    response_model=EndpointImageGenerationResponse,
)
async def endpoint_image_generations(
    endpoint_id: str,
    req: EndpointImageGenerationRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("endpoints:invoke")],
) -> EndpointImageGenerationResponse:
    return await services.invoke_endpoint_image_generation(
        endpoint_id, req, principal=auth
    )


@router.post(
    "/api/v1/endpoints/{endpoint_id}/images/edits",
    response_model=EndpointImageGenerationResponse,
)
async def endpoint_image_edits(
    endpoint_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("endpoints:invoke", allow_multipart=True)],
    prompt: Annotated[str, Form(min_length=1, max_length=8192)],
    image: Annotated[list[UploadFile] | None, File()] = None,
    images: Annotated[list[UploadFile] | None, File()] = None,
    model: Annotated[str | None, Form(max_length=128)] = None,
    mode: Annotated[ImageGenMode, Form()] = "img2img",
    negative_prompt: Annotated[str | None, Form(max_length=4096)] = None,
    n: Annotated[int, Form(ge=1, le=4)] = 1,
    size: Annotated[str | None, Form(pattern=r"^[0-9]{3,4}x[0-9]{3,4}$")] = None,
    width: Annotated[int | None, Form(ge=256, le=4096)] = None,
    height: Annotated[int | None, Form(ge=256, le=4096)] = None,
    steps: Annotated[int | None, Form(ge=1, le=80)] = None,
    cfg: Annotated[float | None, Form(ge=0.0, le=20.0)] = None,
    seed: Annotated[int | None, Form(ge=0, le=MAX_SAFE_SEED)] = None,
    denoise: Annotated[float, Form(ge=0.1, le=1.0)] = 0.65,
    loras: Annotated[str | None, Form(max_length=4096)] = None,
    response_format: Annotated[Literal["url", "b64_json"], Form()] = "url",
    wait: Annotated[bool, Form()] = True,
) -> EndpointImageGenerationResponse:
    uploads: list[UploadFile] = []
    if images:
        uploads.extend(images)
    if image:
        uploads.extend(image)
    if not uploads:
        raise ServiceError(
            "INVALID_IMAGE_UPLOAD", "At least one image file is required", status_code=400
        )
    if len(uploads) > _MAX_IMAGE_EDIT_FILES:
        raise ServiceError(
            "TOO_MANY_REFERENCE_IMAGES",
            f"At most {_MAX_IMAGE_EDIT_FILES} reference images are allowed per request",
            status_code=422,
        )
    ref_list = [await _read_bounded_upload_file(up) for up in uploads]
    parsed_loras = _parse_loras_form_field(loras)
    if mode not in ("img2img", "edit"):
        raise ServiceError(
            "UNSUPPORTED_IMAGE_MODE",
            f"Edit endpoint requires mode 'img2img' or 'edit' (got '{mode}')",
            status_code=422,
        )
    return await services.invoke_endpoint_image_edit(
        endpoint_id,
        reference_images=ref_list,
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
        loras=parsed_loras,
        response_format=response_format,
        wait=wait,
        principal=auth,
    )


@router.get(
    "/api/v1/image-studio/generations",
    response_model=list[ImageGenerationRecord],
)
async def list_image_studio_generations_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
    endpoint_id: Annotated[str | None, Query()] = None,
    preset_id: Annotated[str | None, Query()] = None,
    mode: Annotated[ImageGenMode | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[ImageGenerationRecord]:
    return await services.list_image_studio_generations(
        endpoint_id=endpoint_id,
        preset_id=preset_id,
        mode=mode,
        limit=limit,
        offset=offset,
        principal=auth,
    )


@router.get("/api/v1/image-studio/generations/{generation_id}/images/{index}")
async def download_image_studio_asset_route(
    generation_id: str,
    index: int,
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    authorization: Annotated[str | None, Header()] = None,
    exp: Annotated[int | None, Query()] = None,
    sig: Annotated[str | None, Query()] = None,
) -> Response:
    if exp is not None or sig is not None:
        if exp is None or not sig:
            raise ServiceError("FORBIDDEN", "Incomplete signed image URL", status_code=403)
        raw = await services.get_image_studio_asset_bytes(
            generation_id, index, signed_exp=exp, signed_sig=sig
        )
        cache_headers = {
            "Cache-Control": "private, max-age=300",
            "Vary": "Authorization, Cookie",
            "X-Content-Type-Options": "nosniff",
        }
    else:
        principal: AuthPrincipal | None = None
        if authorization is not None:
            if not authorization.lower().startswith("bearer "):
                raise ServiceError(
                    "UNAUTHORIZED",
                    "Unsupported Authorization scheme; expected Bearer API key",
                    status_code=401,
                )
            token = authorization[7:].strip()
            if not token:
                raise ServiceError("UNAUTHORIZED", "Missing Bearer API key", status_code=401)
            principal = await services.authenticate_api_key_principal(
                token, required_scope="jobs:read"
            )
        else:
            raw_cookie = request.cookies.get(SESSION_COOKIE_NAME)
            if not raw_cookie:
                raise ServiceError("UNAUTHORIZED", "Authentication required", status_code=401)
            principal = await services.authenticate_session(raw_cookie, required_scope="jobs:read")
        raw = await services.get_image_studio_asset_bytes(
            generation_id, index, principal=principal
        )
        cache_headers = {
            "Cache-Control": "private, max-age=86400",
            "Vary": "Authorization, Cookie",
            "X-Content-Type-Options": "nosniff",
        }
    media_type = (
        "image/webp"
        if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
        else "image/png"
    )
    return Response(
        content=raw,
        media_type=media_type,
        headers=cache_headers,
    )


@router.delete("/api/v1/image-studio/generations/{generation_id}", status_code=204)
async def delete_image_studio_generation_route(
    generation_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_scope("jobs:read")],
) -> None:
    await services.delete_image_studio_generation(generation_id, principal=auth)


# --- External OpenAI-Compatible Media Studio API (/v1/*, Bearer API Key Only) ---


@router.get("/v1/models", response_model=ExternalImageModelsResponse)
async def external_v1_models_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_bearer_any_scope("endpoints:invoke", "jobs:read")],
) -> ExternalImageModelsResponse:
    return await services.list_external_image_models()


@router.get("/v1/images/status", response_model=ExternalImageStatusResponse)
async def external_v1_images_status_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_bearer_any_scope("endpoints:invoke", "jobs:read")],
) -> ExternalImageStatusResponse:
    return await services.get_external_image_status()


@router.get("/v1/images/loras", response_model=ExternalImageLorasResponse)
async def external_v1_images_loras_route(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[AuthPrincipal, require_bearer_any_scope("endpoints:invoke", "jobs:read")],
    family: Annotated[MediaFamily | None, Query()] = None,
) -> ExternalImageLorasResponse:
    return await services.list_external_image_loras(family=family)


@router.post("/v1/images/generations", response_model=EndpointImageGenerationResponse)
async def external_v1_images_generations_route(
    req: EndpointImageGenerationRequest,
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_bearer_any_scope("endpoints:invoke")],
) -> EndpointImageGenerationResponse:
    origin = _resolve_request_public_origin(request, services)
    return await services.invoke_external_image_generation(
        req, principal=auth, public_origin=origin
    )


@router.post("/v1/images/edits", response_model=EndpointImageGenerationResponse)
async def external_v1_images_edits_route(
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_bearer_any_scope("endpoints:invoke")],
    prompt: Annotated[str, Form(min_length=1, max_length=8192)],
    image: Annotated[list[UploadFile] | None, File()] = None,
    images: Annotated[list[UploadFile] | None, File()] = None,
    model: Annotated[str | None, Form(max_length=128)] = None,
    mode: Annotated[ImageGenMode | None, Form()] = None,
    negative_prompt: Annotated[str | None, Form(max_length=4096)] = None,
    n: Annotated[int, Form(ge=1, le=4)] = 1,
    size: Annotated[str | None, Form(pattern=r"^[0-9]{3,4}x[0-9]{3,4}$")] = None,
    width: Annotated[int | None, Form(ge=256, le=6272)] = None,
    height: Annotated[int | None, Form(ge=256, le=6272)] = None,
    steps: Annotated[int | None, Form(ge=1, le=80)] = None,
    cfg: Annotated[float | None, Form(ge=0.0, le=20.0)] = None,
    seed: Annotated[int | None, Form(ge=0, le=MAX_SAFE_SEED)] = None,
    denoise: Annotated[float, Form(ge=0.1, le=1.0)] = 0.65,
    loras: Annotated[str | None, Form(max_length=4096)] = None,
    expand_prompt: Annotated[bool, Form()] = False,
    response_format: Annotated[Literal["url", "b64_json"], Form()] = "url",
    wait: Annotated[bool, Form()] = True,
) -> EndpointImageGenerationResponse:
    uploads: list[UploadFile] = []
    if images:
        uploads.extend(images)
    if image:
        uploads.extend(image)
    if not uploads:
        raise ServiceError(
            "INVALID_IMAGE_UPLOAD", "At least one image file is required", status_code=400
        )
    if len(uploads) > _MAX_IMAGE_EDIT_FILES:
        raise ServiceError(
            "TOO_MANY_REFERENCE_IMAGES",
            f"At most {_MAX_IMAGE_EDIT_FILES} reference images are allowed per request",
            status_code=422,
        )
    ref_list = [await _read_bounded_upload_file(up) for up in uploads]
    parsed_loras = _parse_loras_form_field(loras)
    if mode is not None and mode not in ("img2img", "edit"):
        raise ServiceError(
            "UNSUPPORTED_IMAGE_MODE",
            f"Edit endpoint requires mode 'img2img' or 'edit' (got '{mode}')",
            status_code=422,
        )
    origin = _resolve_request_public_origin(request, services)
    return await services.invoke_external_image_edit(
        reference_images=ref_list,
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
        loras=parsed_loras,
        expand_prompt=expand_prompt,
        response_format=response_format,
        wait=wait,
        principal=auth,
        public_origin=origin,
    )


@router.post("/v1/images/tasks", response_model=MediaGenerationTaskRecord, status_code=202)
async def external_v1_submit_image_task_route(
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_bearer_any_scope("endpoints:invoke")],
) -> MediaGenerationTaskRecord:
    parsed = await _parse_media_task_request(request)
    return await services.submit_external_image_task(**parsed, principal=auth)


@router.get("/v1/images/tasks/{task_id}", response_model=ExternalImageTaskResponse)
async def external_v1_get_image_task_route(
    task_id: str,
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_bearer_any_scope("endpoints:invoke", "jobs:read")],
) -> ExternalImageTaskResponse:
    origin = _resolve_request_public_origin(request, services)
    return await services.get_external_image_task(task_id, principal=auth, public_origin=origin)


@router.post("/v1/images/tasks/{task_id}/cancel", response_model=MediaGenerationTaskRecord)
async def external_v1_cancel_image_task_route(
    task_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    auth: Annotated[AuthPrincipal, require_bearer_any_scope("endpoints:invoke")],
) -> MediaGenerationTaskRecord:
    return await services.cancel_external_image_task(task_id, principal=auth)


@router.get("/v1/images/assets/{generation_id}/{index}")
async def external_v1_download_image_asset_route(
    generation_id: str,
    index: int,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    authorization: Annotated[str | None, Header()] = None,
    exp: Annotated[int | None, Query()] = None,
    sig: Annotated[str | None, Query()] = None,
) -> Response:
    if exp is not None or sig is not None:
        if exp is None or not sig:
            raise ServiceError("FORBIDDEN", "Incomplete signed image URL", status_code=403)
        raw = await services.get_external_image_asset_bytes(
            generation_id, index, signed_exp=exp, signed_sig=sig
        )
        cache_headers = {
            "Cache-Control": "private, max-age=300",
            "Vary": "Authorization",
            "X-Content-Type-Options": "nosniff",
        }
    else:
        if authorization is None or not authorization.lower().startswith("bearer "):
            raise ServiceError(
                "UNAUTHORIZED",
                "Bearer API key or signed URL query required",
                status_code=401,
            )
        token = authorization[7:].strip()
        if not token:
            raise ServiceError("UNAUTHORIZED", "Missing Bearer API key", status_code=401)
        principal = await services.authenticate_external_image_api_principal(
            token, required_scopes=("endpoints:invoke", "jobs:read")
        )
        raw = await services.get_external_image_asset_bytes(
            generation_id, index, principal=principal
        )
        cache_headers = {
            "Cache-Control": "private, max-age=86400",
            "Vary": "Authorization",
            "X-Content-Type-Options": "nosniff",
        }
    media_type = (
        "image/webp"
        if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
        else "image/png"
    )
    return Response(content=raw, media_type=media_type, headers=cache_headers)

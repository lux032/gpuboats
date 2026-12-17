"""Webhook SSRF protection, HMAC-SHA256 signing, and async event delivery."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import importlib.metadata
import ipaddress
import json
import logging
import secrets
import socket
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from gpu_boats.config import Settings
from gpu_boats.models import (
    CreateWebhookResponse,
    JobRecord,
    ModelEndpointRecord,
    WebhookDeliveryRecord,
    WebhookRecord,
    WebhookTestResponse,
)
from gpu_boats.security import CredentialVault, LogSanitizer
from gpu_boats.storage import Storage, now_ms

WEBHOOK_VAULT_NAMESPACE = "webhook"
_LINK_LOCAL_V4 = ipaddress.ip_network("169.254.0.0/16")
_LINK_LOCAL_V6 = ipaddress.ip_network("fe80::/10")
_ALIBABA_METADATA_V4 = ipaddress.ip_network("100.100.100.200/32")
_AWS_IMDS_V6 = ipaddress.ip_network("fd00:ec2::254/128")
_CGNAT_V4 = ipaddress.ip_network("100.64.0.0/10")
_DNS_TIMEOUT_SECONDS = 5.0
_MAX_CONCURRENT_WEBHOOKS = 8
_MAX_WEBHOOK_QUEUE_SIZE = 256
_WEBHOOK_WORKER_COUNT = 4
# Dedicated small DNS executor so slow/blackhole webhook domains never starve default to_thread
_DNS_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gb-webhook-dns")
logger = logging.getLogger(__name__)


def _package_version() -> str:
    try:
        return importlib.metadata.version("gpu-boats")
    except importlib.metadata.PackageNotFoundError:
        return "0.2.1"


class WebhookValidationError(ValueError):
    """Raised when a webhook URL fails SSRF or syntax validation."""


def _check_ip_allowed(ip_str: str, *, allow_private: bool) -> None:
    try:
        ip: ipaddress.IPv4Address | ipaddress.IPv6Address = ipaddress.ip_address(ip_str)
    except ValueError as exc:
        raise WebhookValidationError(f"Invalid webhook target IP address: {ip_str!r}") from exc
    # Normalize IPv4-mapped IPv6 (e.g. ::ffff:169.254.169.254 / ::ffff:127.0.0.1)
    # before evaluating metadata/private rules so IPv6 wrapping can never bypass SSRF guards.
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    # Cloud metadata & link-local are ALWAYS blocked even when allow_private=True
    if isinstance(ip, ipaddress.IPv4Address) and (
        ip in _LINK_LOCAL_V4 or ip in _ALIBABA_METADATA_V4
    ):
        raise WebhookValidationError(
            "Link-local / cloud metadata IP addresses are permanently blocked"
        )
    if isinstance(ip, ipaddress.IPv6Address) and (ip in _LINK_LOCAL_V6 or ip in _AWS_IMDS_V6):
        raise WebhookValidationError(
            "IPv6 link-local / cloud metadata addresses are permanently blocked"
        )
    if ip.is_multicast or ip.is_unspecified:
        raise WebhookValidationError(f"Webhook target IP {ip} is not allowed")
    is_cgnat = isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_V4
    if not allow_private and (
        not ip.is_global
        or is_cgnat
        or ip.is_private
        or ip.is_loopback
        or ip.is_reserved
        or ip.is_link_local
    ):
        raise WebhookValidationError(
            f"Private/loopback webhook target ({ip}) blocked. "
            "Set GPU_BOATS_ALLOW_PRIVATE_WEBHOOKS=1 to explicitly allow local/LAN callbacks."
        )


def validate_webhook_url(url: str, *, allow_private: bool = False) -> tuple[str, list[str]]:
    """Validate webhook URL and return (normalized_url, resolved_ips)."""
    try:
        parsed = urlsplit(url.strip())
    except ValueError as exc:
        raise WebhookValidationError(f"Invalid webhook URL syntax: {exc}") from exc
    scheme = parsed.scheme.lower()
    if allow_private:
        if scheme not in {"http", "https"}:
            raise WebhookValidationError("Webhook URL scheme must be http or https")
    else:
        if scheme != "https":
            raise WebhookValidationError(
                "Webhook URL must use https:// "
                "(set GPU_BOATS_ALLOW_PRIVATE_WEBHOOKS=1 for local http)"
            )
    if parsed.username or parsed.password:
        raise WebhookValidationError("Webhook URL must not contain userinfo credentials")
    host = parsed.hostname
    if not host:
        raise WebhookValidationError("Webhook URL is missing a valid hostname")
    try:
        raw_port = parsed.port
    except ValueError as exc:
        raise WebhookValidationError("Webhook URL port out of range") from exc
    port = raw_port or (443 if scheme == "https" else 80)
    if not (1 <= port <= 65535):
        raise WebhookValidationError("Webhook URL port out of range")

    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise WebhookValidationError(f"Unable to resolve webhook host '{host}': {exc}") from exc

    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        ip_str = str(sockaddr[0])
        _check_ip_allowed(ip_str, allow_private=allow_private)
        if ip_str not in ips:
            ips.append(ip_str)
    if not ips:
        raise WebhookValidationError(f"No IP addresses resolved for webhook host '{host}'")

    return url.strip(), ips


async def validate_webhook_url_async(
    url: str, *, allow_private: bool = False
) -> tuple[str, list[str]]:
    """Non-blocking SSRF + bounded-timeout DNS validation on dedicated executor."""
    loop = asyncio.get_running_loop()
    try:
        return await asyncio.wait_for(
            loop.run_in_executor(
                _DNS_EXECUTOR,
                partial(validate_webhook_url, url, allow_private=allow_private),
            ),
            timeout=_DNS_TIMEOUT_SECONDS,
        )
    except TimeoutError as exc:
        raise WebhookValidationError("DNS resolution timed out for webhook host") from exc


def sign_webhook_payload(secret: str, timestamp: int, body: bytes) -> str:
    """Compute HMAC-SHA256 signature header value."""
    msg = f"{timestamp}.".encode() + body
    digest = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def build_job_event_payload(job: JobRecord, event_type: str) -> dict[str, Any]:
    """Strict whitelist payload for job lifecycle events (NEVER includes env_vars or scripts)."""
    return {
        "event_id": f"evt_{uuid.uuid4().hex[:16]}",
        "event_type": event_type,
        "timestamp": int(time.time()),
        "job": {
            "id": job.id,
            "account_id": job.account_id,
            "template_name": job.template_name,
            "status": job.status.value,
            "runtime_cleanup_state": job.runtime_cleanup_state.value,
            "accelerator": str(job.payload.get("accelerator", "CPU")),
            "estimated_cu": job.estimated_cu,
            "error_code": job.error_code,
            "created_at": job.created_at,
            "finished_at": job.finished_at,
        },
    }


def build_endpoint_event_payload(
    ep: ModelEndpointRecord, event_type: str = "endpoint.state_changed"
) -> dict[str, Any]:
    """Strict whitelist payload for model endpoint lifecycle events."""
    safe_error: str | None = None
    if ep.last_error:
        safe_error = LogSanitizer().sanitize_line(ep.last_error).strip()[:500] or None
    return {
        "event_id": f"evt_{uuid.uuid4().hex[:16]}",
        "event_type": event_type,
        "timestamp": int(time.time()),
        "endpoint": {
            "id": ep.id,
            "name": ep.name,
            "account_id": ep.account_id,
            "capability": ep.capability,
            "accelerator": ep.accelerator,
            "lifecycle_mode": ep.lifecycle_mode,
            "keep_warm_active": ep.keep_warm_active,
            "pause_reason": ep.pause_reason,
            "state": ep.state,
            "daily_estimated_cu": ep.daily_estimated_cu,
            "max_daily_cu": ep.max_daily_cu,
            "last_error": safe_error,
            "updated_at": ep.updated_at,
        },
    }


def _build_pinned_request_url(original_url: str, pinned_ip: str) -> tuple[str, str, str]:
    """Rewrite URL to connect directly to pinned_ip while preserving Host header & TLS SNI."""
    parsed = urlsplit(original_url)
    host = parsed.hostname or ""
    scheme = parsed.scheme.lower()
    default_port = 443 if scheme == "https" else 80
    port = parsed.port or default_port
    host_header = host if port == default_port else f"{host}:{port}"
    ip_host = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
    netloc = f"{ip_host}:{port}"
    pinned_url = urlunsplit((scheme, netloc, parsed.path or "/", parsed.query, ""))
    return pinned_url, host_header, host


class WebhookDispatcher:
    """Manages webhook secrets in CredentialVault and delivers signed events safely."""

    def __init__(self, settings: Settings, storage: Storage, vault: CredentialVault) -> None:
        self.settings = settings
        self.storage = storage
        self.vault = vault
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._delivery_sem = asyncio.Semaphore(_MAX_CONCURRENT_WEBHOOKS)
        self._event_queue: asyncio.Queue[tuple[str, dict[str, Any]]] | None = None
        self._workers: list[asyncio.Task[None]] = []
        self._dropped_events: int = 0
        self._closing: bool = False

    def _ensure_workers(self) -> asyncio.Queue[tuple[str, dict[str, Any]]]:
        if self._closing:
            raise RuntimeError("WebhookDispatcher is shutting down")
        if self._event_queue is None:
            self._event_queue = asyncio.Queue(maxsize=_MAX_WEBHOOK_QUEUE_SIZE)
        live_workers = [w for w in self._workers if not w.done()]
        self._workers = live_workers
        while len(self._workers) < _WEBHOOK_WORKER_COUNT:
            worker = asyncio.create_task(self._worker_loop(), name="gb-webhook-worker")
            self._workers.append(worker)
            self._bg_tasks.add(worker)
            worker.add_done_callback(self._on_bg_task_done)
        return self._event_queue

    async def _worker_loop(self) -> None:
        assert self._event_queue is not None
        while True:
            event_type, payload = await self._event_queue.get()
            try:
                await self._fanout(event_type, payload)
            finally:
                self._event_queue.task_done()

    async def shutdown(self, *, timeout_seconds: float = 3.0) -> None:
        """Stop accepting events, gracefully drain pending queue, then cancel workers."""
        self._closing = True
        q = self._event_queue
        try:
            if q is not None and self._workers:
                try:
                    await asyncio.wait_for(q.join(), timeout=max(0.1, timeout_seconds))
                except TimeoutError:
                    logger.warning(
                        "Webhook shutdown timed out draining %d pending event(s)", q.qsize()
                    )
        finally:
            workers = list(self._workers)
            for w in workers:
                if not w.done():
                    w.cancel()
            if workers:
                await asyncio.gather(*workers, return_exceptions=True)
            self._workers.clear()
            self._bg_tasks.clear()
            self._event_queue = None

    async def create_webhook(
        self, *, name: str, url: str, events: list[str]
    ) -> CreateWebhookResponse:
        normalized_url, _ips = await validate_webhook_url_async(
            url, allow_private=self.settings.allow_private_webhooks
        )
        webhook_id = f"wh_{uuid.uuid4().hex[:12]}"
        signing_secret = f"whsec_{secrets.token_urlsafe(24)}"
        self.vault.save_account_secret_json(
            webhook_id,
            WEBHOOK_VAULT_NAMESPACE,
            {"secret": signing_secret},
            overwrite=True,
        )
        try:
            record = await self.storage.create_webhook(
                webhook_id=webhook_id,
                name=name,
                url=normalized_url,
                events=events,
            )
        except Exception:
            self.vault.delete_account_secret_json(webhook_id, WEBHOOK_VAULT_NAMESPACE)
            raise
        return CreateWebhookResponse(webhook=record, signing_secret=signing_secret)

    async def delete_webhook(self, webhook_id: str) -> bool:
        deleted = await self.storage.delete_webhook(webhook_id)
        if deleted:
            self.vault.delete_account_secret_json(webhook_id, WEBHOOK_VAULT_NAMESPACE)
        return deleted

    async def list_webhooks(self) -> list[WebhookRecord]:
        return await self.storage.list_webhooks()

    async def list_deliveries(
        self, webhook_id: str, *, limit: int = 50
    ) -> list[WebhookDeliveryRecord]:
        return await self.storage.list_webhook_deliveries(webhook_id, limit=limit)

    def _load_secret(self, webhook_id: str) -> str:
        data = self.vault.load_account_secret_json(webhook_id, WEBHOOK_VAULT_NAMESPACE)
        return str(data.get("secret", ""))

    async def _deliver_once(
        self,
        webhook: WebhookRecord,
        event_type: str,
        payload: dict[str, Any],
        *,
        max_attempts: int = 3,
    ) -> tuple[bool, int | None, str | None, int]:
        body_str = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        body_bytes = body_str.encode("utf-8")
        try:
            secret = self._load_secret(webhook.id)
        except Exception:
            return False, None, "vault_secret_missing", 1

        last_status: int | None = None
        last_err_class: str | None = None

        for attempt in range(1, max_attempts + 1):
            retry_after_hint: float | None = None
            async with self._delivery_sem:
                try:
                    norm_url, ips = await validate_webhook_url_async(
                        webhook.url, allow_private=self.settings.allow_private_webhooks
                    )
                except WebhookValidationError:
                    last_err_class = "ssrf_blocked"
                    return False, None, last_err_class, attempt

                pinned_ip = ips[0]
                pinned_url, host_header, sni_host = _build_pinned_request_url(norm_url, pinned_ip)
                ts = int(time.time())
                sig = sign_webhook_payload(secret, ts, body_bytes)
                headers = {
                    "Content-Type": "application/json",
                    "User-Agent": f"GPU.Boats-Webhook/{_package_version()}",
                    "Host": host_header,
                    "X-GpuBoats-Event": event_type,
                    "X-GpuBoats-Timestamp": str(ts),
                    "X-GpuBoats-Signature": sig,
                }
                extensions = (
                    {"sni_hostname": sni_host} if norm_url.startswith("https://") else None
                )

                try:
                    async with (
                        httpx.AsyncClient(
                            follow_redirects=False,
                            timeout=self.settings.webhook_timeout_seconds,
                        ) as client,
                        client.stream(
                            "POST",
                            pinned_url,
                            content=body_bytes,
                            headers=headers,
                            extensions=extensions,
                        ) as resp,
                    ):
                        # Stream response headers only; never buffer unbounded response bodies
                        last_status = resp.status_code
                        if 200 <= resp.status_code < 300:
                            return True, resp.status_code, None, attempt
                        if 300 <= resp.status_code < 400:
                            last_err_class = "redirect_blocked"
                            return False, resp.status_code, last_err_class, attempt
                        last_err_class = f"http_{resp.status_code}"
                        if (
                            400 <= resp.status_code < 500
                            and resp.status_code not in (408, 425, 429)
                        ):
                            return False, resp.status_code, last_err_class, attempt
                        raw_ra = resp.headers.get("retry-after")
                        if raw_ra is not None:
                            try:
                                parsed_ra = float(raw_ra.strip())
                                if 0.0 < parsed_ra <= 30.0:
                                    retry_after_hint = parsed_ra
                            except ValueError:
                                retry_after_hint = None
                except httpx.TimeoutException:
                    last_err_class = "timeout"
                except httpx.HTTPError:
                    last_err_class = "network_error"

            if attempt < max_attempts:
                base_delay = (
                    retry_after_hint
                    if retry_after_hint is not None
                    else 0.5 * (2 ** (attempt - 1))
                )
                jitter = secrets.randbelow(200) / 1000.0
                await asyncio.sleep(min(30.0, base_delay + jitter))

        return False, last_status, last_err_class, max_attempts

    async def test_webhook(self, webhook_id: str) -> WebhookTestResponse:
        wh = await self.storage.get_webhook(webhook_id)
        if wh is None:
            raise LookupError(f"Webhook '{webhook_id}' not found")
        payload = {
            "event_id": f"evt_{uuid.uuid4().hex[:16]}",
            "event_type": "webhook.test",
            "timestamp": int(time.time()),
            "message": "GPU.Boats webhook connectivity test",
        }
        ok, http_status, err_class, attempts = await self._deliver_once(
            wh, "webhook.test", payload, max_attempts=1
        )
        await self.storage.record_webhook_delivery(
            webhook_id=wh.id,
            event_type="webhook.test",
            payload_json=json.dumps(payload, ensure_ascii=False),
            status="delivered" if ok else "failed",
            attempts=attempts,
            http_status=http_status,
            error_message=err_class,
            delivered_at=now_ms() if ok else None,
        )
        return WebhookTestResponse(
            status="delivered" if ok else "failed",
            http_status=http_status,
            error_class=err_class,
        )

    def _on_bg_task_done(self, task: asyncio.Task[None]) -> None:
        self._bg_tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.warning("Webhook background fanout failed: %s", exc)

    def _enqueue_event(self, event_type: str, payload: dict[str, Any]) -> None:
        """Enqueue event onto bounded backlog queue; drop explicitly when saturated/closing."""
        if self._closing:
            self._dropped_events += 1
            return
        try:
            q = self._ensure_workers()
            q.put_nowait((event_type, payload))
        except asyncio.QueueFull:
            self._dropped_events += 1
            logger.warning(
                "Webhook event queue saturated (%d); dropped %s (total dropped=%d)",
                _MAX_WEBHOOK_QUEUE_SIZE,
                event_type,
                self._dropped_events,
            )
        except RuntimeError:
            # No running event loop (e.g. synchronous unit test)
            logger.debug("Skipping async webhook enqueue without active event loop")

    def dispatch_job_event(self, job: JobRecord, event_type: str) -> None:
        """Schedule bounded non-blocking webhook fan-out for a terminal job event."""
        payload = build_job_event_payload(job, event_type)
        self._enqueue_event(event_type, payload)

    def dispatch_endpoint_event(
        self, ep: ModelEndpointRecord, event_type: str = "endpoint.state_changed"
    ) -> None:
        """Schedule bounded non-blocking webhook fan-out for an endpoint state change."""
        payload = build_endpoint_event_payload(ep, event_type)
        self._enqueue_event(event_type, payload)

    async def _deliver_and_record(
        self, wh: WebhookRecord, event_type: str, payload: dict[str, Any], payload_json: str
    ) -> None:
        try:
            ok, http_status, err_class, attempts = await self._deliver_once(
                wh, event_type, payload, max_attempts=3
            )
            await self.storage.record_webhook_delivery(
                webhook_id=wh.id,
                event_type=event_type,
                payload_json=payload_json,
                status="delivered" if ok else "failed",
                attempts=attempts,
                http_status=http_status,
                error_message=err_class,
                delivered_at=now_ms() if ok else None,
            )
        except Exception:
            logger.exception("Unexpected error recording webhook delivery for %s", wh.id)

    async def _fanout(self, event_type: str, payload: dict[str, Any]) -> None:
        try:
            webhooks = await self.storage.list_webhooks()
            payload_json = json.dumps(payload, ensure_ascii=False)
            targets = [wh for wh in webhooks if wh.enabled and event_type in wh.events]
            if targets:
                await asyncio.gather(
                    *(
                        self._deliver_and_record(wh, event_type, payload, payload_json)
                        for wh in targets
                    ),
                    return_exceptions=True,
                )
        except Exception:
            logger.exception("Webhook fanout failed for event %s", event_type)

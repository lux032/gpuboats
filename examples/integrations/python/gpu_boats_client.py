"""Zero-dependency-overhead Python client for GPU.Boats (Scale-to-Zero Endpoints + Batch Jobs).

Drop this single file into any Python project (requires only `httpx` or standard library).
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import io
import json
import math
import time
import warnings
from typing import Any
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request

_RETRYABLE_503_CODES = frozenset(
    {"ENDPOINT_WARMING", "ENDPOINT_DRAINING", "ENDPOINT_NOT_READY"}
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DEFAULT_MAX_RESPONSE_BYTES = 32 * 1024 * 1024  # 32 MiB hard response cap (Pi P2-12)


class _NoRedirectHandler(request.HTTPRedirectHandler):
    """Fail-closed redirect blocker preventing Authorization Bearer leakage across 3xx."""

    def redirect_request(
        self,
        req: request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> request.Request | None:
        raise urlerror.HTTPError(
            req.full_url,
            code,
            f"HTTP {code} redirect blocked to protect Authorization header",
            headers,
            fp,
        )


_NO_REDIRECT_OPENER = request.build_opener(_NoRedirectHandler)


def _enforce_no_redirect_opener(opener: Any) -> Any:
    """Strip any HTTPRedirectHandler from injected OpenerDirector and pin _NoRedirectHandler."""
    if isinstance(opener, request.OpenerDirector):
        safe_handlers = [
            h for h in opener.handlers if not isinstance(h, request.HTTPRedirectHandler)
        ]
        return request.build_opener(*safe_handlers, _NoRedirectHandler())
    return opener


def _extract_raw_socket(obj: Any) -> Any:
    """Walk HTTPResponse / HTTPError wrappers to locate the underlying socket (Pi P2-1)."""
    cur: Any = obj
    for _ in range(4):
        if cur is None:
            return None
        raw_sock = getattr(getattr(cur, "raw", None), "_sock", None)
        if raw_sock is not None and hasattr(raw_sock, "settimeout"):
            return raw_sock
        direct_sock = getattr(cur, "_sock", None)
        if direct_sock is not None and hasattr(direct_sock, "settimeout"):
            return direct_sock
        nxt = getattr(cur, "fp", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return None


class GpuBoatsClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: float = 180.0,
        max_retry_seconds: float = 180.0,
        max_response_bytes: int = _DEFAULT_MAX_RESPONSE_BYTES,
        opener: Any | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        parsed = urlparse.urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"base_url must use http:// or https:// (got {base_url!r})")
        host = (parsed.hostname or "").lower()
        if parsed.scheme == "http" and host not in _LOOPBACK_HOSTS:
            warnings.warn(
                f"GpuBoatsClient configured with plaintext http:// for non-loopback host "
                f"'{host}'; use https:// in production to protect Bearer API keys.",
                UserWarning,
                stacklevel=2,
            )
        self.api_key = api_key
        self.timeout = timeout
        self.max_retry_seconds = max(0.0, max_retry_seconds)
        self.max_response_bytes = max(1, int(max_response_bytes))
        self._opener = (
            _enforce_no_redirect_opener(opener) if opener is not None else _NO_REDIRECT_OPENER
        )

    def __enter__(self) -> GpuBoatsClient:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Placeholder close hook for context-manager symmetry."""
        return None

    def _open(self, req: request.Request, *, timeout: float) -> Any:
        """Always open requests via fail-closed non-redirecting opener (Pi P1-1)."""
        return self._opener.open(req, timeout=timeout)

    @staticmethod
    def _read_body_with_deadline(
        resp: Any,
        deadline: float | None,
        *,
        per_read_timeout: float = 180.0,
        max_response_bytes: int = _DEFAULT_MAX_RESPONSE_BYTES,
    ) -> bytes:
        """Read full response body enforcing monotonic wall-clock deadline and byte cap.

        Uses single-recv `read1()` whenever available and caps socket timeout to
        `min(per_read_timeout, remaining)` so a slow trickling or oversized server can NEVER
        bypass total deadline or exhaust client memory (P2-05, F-14, Pi P2-1/P2-12).
        """
        headers = getattr(resp, "headers", None)
        if headers is not None and hasattr(headers, "get"):
            raw_cl = headers.get("Content-Length")
            if raw_cl is not None:
                try:
                    if int(str(raw_cl).strip()) > max_response_bytes:
                        raise ValueError(
                            f"GPU.Boats response Content-Length exceeds max_response_bytes "
                            f"({max_response_bytes})"
                        )
                except ValueError as exc:
                    if "max_response_bytes" in str(exc):
                        raise
        chunks: list[bytes] = []
        total_bytes = 0
        raw_sock = _extract_raw_socket(resp)
        read1 = getattr(resp, "read1", None)
        while True:
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("GPU.Boats response read exceeded total deadline")
                if raw_sock is not None and hasattr(raw_sock, "settimeout"):
                    sock_closed = bool(getattr(raw_sock, "_closed", False))
                    if not sock_closed and hasattr(raw_sock, "fileno"):
                        try:
                            if raw_sock.fileno() < 0:
                                sock_closed = True
                        except OSError:
                            sock_closed = True
                    if not sock_closed:
                        with contextlib.suppress(OSError):
                            raw_sock.settimeout(min(per_read_timeout, rem))
            try:
                if callable(read1):
                    chunk = read1(65_536)
                else:
                    try:
                        chunk = resp.read(4096)
                    except TypeError:
                        chunk = resp.read()
                        if chunk:
                            total_bytes += len(chunk)
                            if total_bytes > max_response_bytes:
                                raise ValueError(
                                    f"GPU.Boats response exceeded max_response_bytes "
                                    f"({max_response_bytes})"
                                ) from None
                            chunks.append(chunk)
                        if deadline is not None and time.monotonic() > deadline:
                            raise TimeoutError(
                                "GPU.Boats response read exceeded total deadline"
                            ) from None
                        break
            except TimeoutError:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(
                        "GPU.Boats response read exceeded total deadline"
                    ) from None
                raise
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_response_bytes:
                raise ValueError(
                    f"GPU.Boats response exceeded max_response_bytes ({max_response_bytes})"
                )
            chunks.append(chunk)
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("GPU.Boats response read exceeded total deadline")
        return b"".join(chunks)

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        has_budget = self.max_retry_seconds > 0
        # Even with retries disabled (max_retry_seconds == 0), enforce a single-attempt
        # wall-clock deadline so slow-trickling responses cannot stall indefinitely (P2-D).
        deadline = time.monotonic() + (self.max_retry_seconds if has_budget else self.timeout)
        while True:
            remaining_before = deadline - time.monotonic()
            if remaining_before <= 0:
                raise TimeoutError("GPU.Boats endpoint retry deadline exceeded")
            req_timeout = min(self.timeout, remaining_before)
            req = request.Request(  # noqa: S310
                f"{self.base_url}{path}",
                data=body,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with self._open(req, timeout=req_timeout) as resp:
                    raw = self._read_body_with_deadline(
                        resp,
                        deadline,
                        per_read_timeout=self.timeout,
                        max_response_bytes=self.max_response_bytes,
                    )
                    return dict(json.loads(raw.decode("utf-8")))
            except urlerror.HTTPError as exc:
                if exc.code != 503:
                    raise
                err_code = ""
                raw_body = b""
                try:
                    raw_body = (
                        self._read_body_with_deadline(
                            exc,
                            deadline,
                            per_read_timeout=self.timeout,
                            max_response_bytes=self.max_response_bytes,
                        )
                        if exc.fp is not None
                        else b""
                    )
                    parsed_err = json.loads(raw_body.decode("utf-8", errors="replace"))
                    if isinstance(parsed_err, dict):
                        err_code = str(parsed_err.get("error_code") or "")
                except TimeoutError:
                    exc.close()
                    raise
                except Exception:
                    err_code = ""
                finally:
                    # Always close underlying HTTP socket immediately to prevent leaks (Pi P2-12)
                    with contextlib.suppress(Exception):
                        exc.close()

                replay_err = urlerror.HTTPError(
                    exc.url, exc.code, exc.msg, exc.hdrs, io.BytesIO(raw_body)
                )

                if err_code not in _RETRYABLE_503_CODES:
                    raise replay_err from exc
                if not has_budget:
                    raise replay_err from exc
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise replay_err from exc
                raw_retry = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    wait_s = float(raw_retry) if raw_retry is not None else 5.0
                    if not math.isfinite(wait_s) or wait_s < 0:
                        wait_s = 5.0
                except ValueError:
                    wait_s = 5.0
                sleep_s = min(max(1.0, wait_s), remaining)
                if sleep_s <= 0:
                    raise replay_err from exc
                time.sleep(sleep_s)
                if time.monotonic() >= deadline:
                    raise replay_err from exc

    def embeddings(
        self,
        endpoint_id: str,
        texts: list[str],
        *,
        normalize: bool = True,
        wait: bool = True,
    ) -> list[list[float]]:
        """Invoke an OpenAI-compatible Scale-to-Zero embedding endpoint."""
        ep = urlparse.quote(endpoint_id, safe="")
        res = self._post_json(
            f"/api/v1/endpoints/{ep}/embeddings",
            {"input": texts, "normalize": normalize, "wait": wait},
        )
        return [item["embedding"] for item in res["data"]]

    def rerank(
        self,
        endpoint_id: str,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
        return_documents: bool = False,
        wait: bool = True,
    ) -> list[dict[str, Any]]:
        """Invoke a Cohere/Jina-compatible Scale-to-Zero rerank endpoint."""
        ep = urlparse.quote(endpoint_id, safe="")
        res = self._post_json(
            f"/api/v1/endpoints/{ep}/rerank",
            {
                "query": query,
                "documents": documents,
                "top_n": top_n,
                "return_documents": return_documents,
                "wait": wait,
            },
        )
        return list(res["results"])

    def chat(
        self,
        endpoint_id: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.7,
        wait: bool = True,
    ) -> str:
        """Invoke an OpenAI-compatible Scale-to-Zero LLM chat endpoint (e.g. Qwen 27B/35B)."""
        ep = urlparse.quote(endpoint_id, safe="")
        res = self._post_json(
            f"/api/v1/endpoints/{ep}/chat/completions",
            {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "wait": wait,
            },
        )
        return str(res["choices"][0]["message"]["content"])

    @staticmethod
    def verify_webhook_signature(
        secret: str,
        timestamp_header: str | None,
        signature_header: str | None,
        raw_body: bytes,
    ) -> bool:
        """Verify X-GpuBoats-Signature (HMAC-SHA256) with 5-minute replay window."""
        if not isinstance(timestamp_header, str) or not isinstance(signature_header, str):
            return False
        sig = signature_header.strip()
        if not sig.startswith("sha256="):
            return False
        try:
            ts = int(timestamp_header.strip())
        except (TypeError, ValueError):
            return False
        if abs(time.time() - ts) > 300:
            return False
        expected = "sha256=" + hmac.new(
            secret.encode("utf-8"),
            f"{ts}.".encode() + raw_body,
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(expected.encode("utf-8"), sig.encode("utf-8"))

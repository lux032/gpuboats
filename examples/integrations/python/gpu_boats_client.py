"""Zero-dependency-overhead Python client for GPU.Boats (Scale-to-Zero Endpoints + Batch Jobs).

Drop this single file into any Python project (requires only `httpx` or standard library).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Any
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request


class GpuBoatsClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: float = 180.0,
        max_retry_seconds: float = 180.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        parsed = urlparse.urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"base_url must use http:// or https:// (got {base_url!r})")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retry_seconds = max(0.0, max_retry_seconds)

    def __enter__(self) -> GpuBoatsClient:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Placeholder close hook for context-manager symmetry."""
        return None

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        deadline = time.monotonic() + self.max_retry_seconds
        while True:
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
                with request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                    return dict(json.loads(resp.read().decode("utf-8")))
            except urlerror.HTTPError as exc:
                if exc.code != 503 or time.monotonic() >= deadline:
                    raise
                raw_retry = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    wait_s = float(raw_retry) if raw_retry is not None else 5.0
                except ValueError:
                    wait_s = 5.0
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(max(1.0, wait_s), remaining))

    def embeddings(
        self,
        endpoint_id: str,
        texts: list[str],
        *,
        normalize: bool = True,
        wait: bool = True,
    ) -> list[list[float]]:
        """Invoke an OpenAI-compatible Scale-to-Zero embedding endpoint."""
        res = self._post_json(
            f"/api/v1/endpoints/{endpoint_id}/embeddings",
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
        res = self._post_json(
            f"/api/v1/endpoints/{endpoint_id}/rerank",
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
        res = self._post_json(
            f"/api/v1/endpoints/{endpoint_id}/chat/completions",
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
        secret: str, timestamp_header: str, signature_header: str, raw_body: bytes
    ) -> bool:
        """Verify X-GpuBoats-Signature (HMAC-SHA256) with 5-minute replay window."""
        try:
            ts = int(timestamp_header)
        except ValueError:
            return False
        if abs(time.time() - ts) > 300:
            return False
        expected = "sha256=" + hmac.new(
            secret.encode("utf-8"),
            f"{ts}.".encode() + raw_body,
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(expected, signature_header)

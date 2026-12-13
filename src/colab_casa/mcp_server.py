"""FastMCP 4 stateless forwarding server for Colab.casa Control Plane.

Runs as an independent process (stdio or Streamable HTTP) that forwards all calls
to the Control Plane REST API — never starts a duplicate scheduler or opens SQLite.
"""

from __future__ import annotations

import os
import re
import uuid
from typing import Any

import httpx
from fastmcp import FastMCP

MAX_MCP_LOG_BYTES = 16_384
_SAFE_SEGMENT_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")


def _safe_segment(value: str, field_name: str) -> str:
    """Validate a single URL path segment to prevent path/query traversal."""
    if not _SAFE_SEGMENT_RE.match(value) or ".." in value:
        raise ValueError(f"Invalid {field_name}: must be a single safe path segment")
    return value


def _base_url() -> str:
    return os.environ.get("COLAB_CASA_URL", "http://127.0.0.1:8000").rstrip("/")


def _api_key() -> str:
    return os.environ.get("COLAB_CASA_API_KEY", "").strip()


async def _api_call(
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> Any:
    url = (base_url or _base_url()).rstrip("/")
    key = api_key if api_key is not None else _api_key()
    headers: dict[str, str] = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=30.0) as client:
        resp = await client.request(method, path, json=json_body, params=params)
        try:
            data = resp.json()
        except ValueError:
            data = {"status_code": resp.status_code, "text": resp.text[:500]}
        if resp.is_error:
            return {"ok": False, "status_code": resp.status_code, "error": data}
        return {"ok": True, "data": data}


def build_mcp_server(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
) -> FastMCP:
    """Create a FastMCP 4 server bound to the Control Plane REST API."""
    mcp = FastMCP("colab-casa")

    @mcp.tool()
    async def list_providers() -> Any:
        """List all registered compute providers (Colab, SSH, RunPod) and capabilities."""
        return await _api_call("GET", "/api/v1/providers", base_url=base_url, api_key=api_key)

    @mcp.tool()
    async def estimate_model_fit(
        model_id: str | None = None,
        params_b: float | None = None,
        quantization: str = "awq-4bit",
        task_type: str = "llm",
        context_length: int = 4096,
        estimated_minutes: int = 30,
        fetch_hf: bool = True,
    ) -> Any:
        """Estimate GPU VRAM, compatible Colab accelerators (T4/L4/A100/G4/H100), and CU cost."""
        body: dict[str, Any] = {
            "quantization": quantization,
            "task_type": task_type,
            "context_length": context_length,
            "estimated_minutes": estimated_minutes,
            "fetch_hf": fetch_hf,
        }
        if model_id is not None:
            body["model_id"] = model_id
        if params_b is not None:
            body["params_b"] = params_b
        return await _api_call(
            "POST",
            "/api/v1/estimator/check",
            json_body=body,
            base_url=base_url,
            api_key=api_key,
        )

    @mcp.tool()
    async def list_job_checkpoints(job_id: str) -> Any:
        """List persisted checkpoints (step, sha256, metadata) for a compute job."""
        jid = _safe_segment(job_id, "job_id")
        return await _api_call(
            "GET",
            f"/api/v1/jobs/{jid}/checkpoints",
            base_url=base_url,
            api_key=api_key,
        )

    @mcp.tool()
    async def list_accounts() -> Any:
        """List registered compute accounts, balances, and freeze status."""
        return await _api_call("GET", "/api/v1/accounts", base_url=base_url, api_key=api_key)

    @mcp.tool()
    async def sync_account_usage(account_id: str) -> Any:
        """Query live Colab Compute Units (CU) balance and usage rate for an account."""
        aid = _safe_segment(account_id, "account_id")
        return await _api_call(
            "POST",
            f"/api/v1/accounts/{aid}/usage/sync",
            base_url=base_url,
            api_key=api_key,
        )

    @mcp.tool()
    async def list_templates() -> Any:
        """List available declarative compute templates (e.g. embedding-batch, rerank-batch)."""
        return await _api_call("GET", "/api/v1/templates", base_url=base_url, api_key=api_key)

    @mcp.tool()
    async def run_template(
        template_name: str,
        account_id: str,
        accelerator: str = "T4",
        params: dict[str, Any] | None = None,
        timeout_seconds: int = 300,
        max_cu_budget: float = 2.0,
        idempotency_key: str | None = None,
    ) -> Any:
        """Submit a non-blocking template job under an explicit CU budget cap."""
        tpl = _safe_segment(template_name, "template_name")
        idem = idempotency_key or f"mcp-{uuid.uuid4().hex[:16]}"
        return await _api_call(
            "POST",
            f"/api/v1/templates/{tpl}/run",
            json_body={
                "account_id": account_id,
                "idempotency_key": idem,
                "accelerator": accelerator.upper(),
                "params": params or {},
                "timeout_seconds": timeout_seconds,
                "max_cu_budget": max_cu_budget,
            },
            base_url=base_url,
            api_key=api_key,
        )

    @mcp.tool()
    async def submit_job(
        account_id: str,
        script_content: str,
        accelerator: str = "CPU",
        timeout_seconds: int = 300,
        max_cu_budget: float = 2.0,
        idempotency_key: str | None = None,
    ) -> Any:
        """Submit a non-blocking custom Python script job to the Control Plane."""
        idem = idempotency_key or f"mcp-{uuid.uuid4().hex[:16]}"
        return await _api_call(
            "POST",
            "/api/v1/jobs",
            json_body={
                "account_id": account_id,
                "idempotency_key": idem,
                "accelerator": accelerator.upper(),
                "script_content": script_content,
                "timeout_seconds": timeout_seconds,
                "max_cu_budget": max_cu_budget,
            },
            base_url=base_url,
            api_key=api_key,
        )

    @mcp.tool()
    async def get_job_status(job_id: str) -> Any:
        """Inspect a job's current lifecycle status, cleanup state, and error metadata."""
        jid = _safe_segment(job_id, "job_id")
        return await _api_call(
            "GET", f"/api/v1/jobs/{jid}", base_url=base_url, api_key=api_key
        )

    @mcp.tool()
    async def list_jobs(limit: int = 20) -> Any:
        """List recent compute jobs (capped at 100)."""
        capped = min(max(limit, 1), 100)
        return await _api_call(
            "GET", "/api/v1/jobs", params={"limit": capped}, base_url=base_url, api_key=api_key
        )

    @mcp.tool()
    async def get_job_logs(job_id: str, offset: int = 0, limit_bytes: int = 8192) -> Any:
        """Read paginated, sanitized execution logs for a job (capped at 16 KiB per call)."""
        jid = _safe_segment(job_id, "job_id")
        capped = min(max(limit_bytes, 256), MAX_MCP_LOG_BYTES)
        return await _api_call(
            "GET",
            f"/api/v1/jobs/{jid}/logs",
            params={"offset": max(offset, 0), "limit_bytes": capped},
            base_url=base_url,
            api_key=api_key,
        )

    @mcp.tool()
    async def cancel_job(job_id: str) -> Any:
        """Request bounded cancellation and remote GPU release for a running/queued job."""
        jid = _safe_segment(job_id, "job_id")
        return await _api_call(
            "POST", f"/api/v1/jobs/{jid}/cancel", base_url=base_url, api_key=api_key
        )

    @mcp.tool()
    async def list_job_artifacts(job_id: str) -> Any:
        """List SHA-256 verified input/output artifacts recorded for a job."""
        jid = _safe_segment(job_id, "job_id")
        return await _api_call(
            "GET", f"/api/v1/jobs/{jid}/artifacts", base_url=base_url, api_key=api_key
        )

    @mcp.tool()
    async def list_runtimes(active_only: bool = False) -> Any:
        """List registered remote Colab runtimes and their cleanup states."""
        return await _api_call(
            "GET",
            "/api/v1/runtimes",
            params={"active_only": active_only},
            base_url=base_url,
            api_key=api_key,
        )

    @mcp.tool()
    async def stop_runtime(runtime_id: str) -> Any:
        """Explicitly stop a registered remote runtime."""
        rid = _safe_segment(runtime_id, "runtime_id")
        return await _api_call(
            "POST",
            f"/api/v1/runtimes/{rid}/stop",
            base_url=base_url,
            api_key=api_key,
        )

    return mcp

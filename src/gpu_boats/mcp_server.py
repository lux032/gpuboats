"""FastMCP 4 stateless forwarding server for GPU.Boats Control Plane.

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
    return os.environ.get("GPU_BOATS_URL", "http://127.0.0.1:8000").rstrip("/")


def _api_key() -> str:
    return os.environ.get("GPU_BOATS_API_KEY", "").strip()


async def _api_call(
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_seconds: float = 30.0,
) -> Any:
    url = (base_url or _base_url()).rstrip("/")
    key = api_key if api_key is not None else _api_key()
    headers: dict[str, str] = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=timeout_seconds) as client:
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
    mcp = FastMCP("gpu-boats")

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

    @mcp.tool()
    async def list_remote_sessions(
        account_id: str,
        endpoint_id: str | None = None,
    ) -> Any:
        """List active remote Colab sessions on an account with GPU/VRAM & adoption info."""
        aid = _safe_segment(account_id, "account_id")
        params: dict[str, Any] | None = None
        if endpoint_id:
            params = {"endpoint_id": _safe_segment(endpoint_id, "endpoint_id")}
        return await _api_call(
            "GET",
            f"/api/v1/accounts/{aid}/remote-sessions",
            params=params,
            base_url=base_url,
            api_key=api_key,
        )

    @mcp.tool()
    async def probe_remote_session_hardware(
        account_id: str,
        remote_endpoint_id: str,
    ) -> Any:
        """Probe exact live GPU name, VRAM MiB, host RAM, and free disk on a remote session."""
        aid = _safe_segment(account_id, "account_id")
        rid = _safe_segment(remote_endpoint_id, "remote_endpoint_id")
        return await _api_call(
            "POST",
            f"/api/v1/accounts/{aid}/remote-sessions/{rid}/probe",
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=60.0,
        )

    @mcp.tool()
    async def preflight_endpoint(
        model_name: str,
        accelerator: str = "A100",
        capability: str = "llm",
        engine: str = "auto",
        model_file: str | None = None,
        max_model_len: int | None = None,
        usable_vram_gb: float | None = None,
        host_ram_gb: float | None = None,
        high_mem: bool = False,
        engine_config: dict[str, Any] | None = None,
        fetch_hf: bool = True,
    ) -> Any:
        """Run exact Hugging Face & VRAM preflight for a model endpoint on target GPU specs."""
        body: dict[str, Any] = {
            "model_name": model_name,
            "accelerator": accelerator.upper(),
            "capability": capability,
            "engine": engine,
            "high_mem": high_mem,
            "fetch_hf": fetch_hf,
        }
        if model_file is not None:
            body["model_file"] = model_file
        if max_model_len is not None:
            body["max_model_len"] = max_model_len
        if usable_vram_gb is not None:
            body["usable_vram_gb"] = usable_vram_gb
        if host_ram_gb is not None:
            body["host_ram_gb"] = host_ram_gb
        if engine_config is not None:
            body["engine_config"] = engine_config
        return await _api_call(
            "POST",
            "/api/v1/endpoints/preflight",
            json_body=body,
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=45.0,
        )

    @mcp.tool()
    async def plan_endpoint_for_hardware(
        candidate_models: list[str] | None = None,
        account_id: str | None = None,
        remote_endpoint_id: str | None = None,
        probe_if_needed: bool = False,
        accelerator: str | None = None,
        high_mem: bool = False,
        usable_vram_gb: float | None = None,
        host_ram_gb: float | None = None,
        free_disk_gb: float | None = None,
        capability: str = "llm",
        target_context_length: int = 131_072,
        parallel_slots: int = 1,
        kv_cache_type: str = "q8_0",
        idle_ttl_seconds: int = 7200,
        max_daily_cu: float = 120.0,
        fetch_hf: bool = True,
    ) -> Any:
        """Rank candidate HF models for a live GPU/VRAM and generate ready create payloads."""
        body: dict[str, Any] = {
            "probe_if_needed": probe_if_needed,
            "high_mem": high_mem,
            "capability": capability,
            "candidate_models": candidate_models or [],
            "target_context_length": target_context_length,
            "parallel_slots": parallel_slots,
            "kv_cache_type": kv_cache_type,
            "idle_ttl_seconds": idle_ttl_seconds,
            "max_daily_cu": max_daily_cu,
            "fetch_hf": fetch_hf,
        }
        if account_id is not None:
            body["account_id"] = account_id
        if remote_endpoint_id is not None:
            body["remote_endpoint_id"] = remote_endpoint_id
        if accelerator is not None:
            body["accelerator"] = accelerator.upper()
        if usable_vram_gb is not None:
            body["usable_vram_gb"] = usable_vram_gb
        if host_ram_gb is not None:
            body["host_ram_gb"] = host_ram_gb
        if free_disk_gb is not None:
            body["free_disk_gb"] = free_disk_gb
        return await _api_call(
            "POST",
            "/api/v1/endpoints/plan-for-hardware",
            json_body=body,
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=60.0,
        )

    @mcp.tool()
    async def list_endpoints() -> Any:
        """List all configured model endpoints with live state, active GPU, and context."""
        return await _api_call(
            "GET", "/api/v1/endpoints", base_url=base_url, api_key=api_key
        )

    @mcp.tool()
    async def get_endpoint(endpoint_id: str) -> Any:
        """Get full configuration and live runtime state for one model endpoint."""
        eid = _safe_segment(endpoint_id, "endpoint_id")
        return await _api_call(
            "GET", f"/api/v1/endpoints/{eid}", base_url=base_url, api_key=api_key
        )

    @mcp.tool()
    async def create_endpoint(
        endpoint_id: str,
        name: str,
        account_id: str,
        model_name: str,
        capability: str = "llm",
        engine: str = "auto",
        accelerator: str = "A100",
        high_mem: bool = False,
        model_file: str | None = None,
        quantization: str = "auto",
        max_model_len: int | None = None,
        engine_config: dict[str, Any] | None = None,
        idle_ttl_seconds: int = 7200,
        max_session_seconds: int = 43_200,
        max_daily_cu: float = 120.0,
        allow_risky_deploy: bool = False,
        accelerator_fallback: list[dict[str, Any]] | None = None,
    ) -> Any:
        """Create a sleeping model endpoint (0 CU) ready for adoption or asynchronous wake."""
        acc_up = accelerator.upper()
        fallback = (
            accelerator_fallback
            if accelerator_fallback is not None
            else [{"accelerator": acc_up, "high_mem": high_mem}]
        )
        body: dict[str, Any] = {
            "id": _safe_segment(endpoint_id, "endpoint_id"),
            "name": name,
            "account_id": account_id,
            "model_name": model_name,
            "capability": capability,
            "engine": engine,
            "accelerator": acc_up,
            "accelerator_fallback": fallback,
            "quantization": quantization,
            "idle_ttl_seconds": idle_ttl_seconds,
            "max_session_seconds": max_session_seconds,
            "max_daily_cu": max_daily_cu,
            "allow_risky_deploy": allow_risky_deploy,
        }
        if model_file is not None:
            body["model_file"] = model_file
        if max_model_len is not None:
            body["max_model_len"] = max_model_len
        if engine_config is not None:
            body["engine_config"] = engine_config
        return await _api_call(
            "POST",
            "/api/v1/endpoints",
            json_body=body,
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=45.0,
        )

    @mcp.tool()
    async def update_endpoint(
        endpoint_id: str,
        model_name: str | None = None,
        model_file: str | None = None,
        engine: str | None = None,
        accelerator: str | None = None,
        accelerator_fallback: list[dict[str, Any]] | None = None,
        max_model_len: int | None = None,
        engine_config: dict[str, Any] | None = None,
        idle_ttl_seconds: int | None = None,
        max_session_seconds: int | None = None,
        max_daily_cu: float | None = None,
        allow_risky_deploy: bool | None = None,
    ) -> Any:
        """Update configuration of a model endpoint (use while sleeping to change model/quant)."""
        eid = _safe_segment(endpoint_id, "endpoint_id")
        body: dict[str, Any] = {}
        if model_name is not None:
            body["model_name"] = model_name
        if model_file is not None:
            body["model_file"] = model_file
        if engine is not None:
            body["engine"] = engine
        if accelerator is not None:
            body["accelerator"] = accelerator.upper()
        if accelerator_fallback is not None:
            body["accelerator_fallback"] = accelerator_fallback
        if max_model_len is not None:
            body["max_model_len"] = max_model_len
        if engine_config is not None:
            body["engine_config"] = engine_config
        if idle_ttl_seconds is not None:
            body["idle_ttl_seconds"] = idle_ttl_seconds
        if max_session_seconds is not None:
            body["max_session_seconds"] = max_session_seconds
        if max_daily_cu is not None:
            body["max_daily_cu"] = max_daily_cu
        if allow_risky_deploy is not None:
            body["allow_risky_deploy"] = allow_risky_deploy
        return await _api_call(
            "PATCH",
            f"/api/v1/endpoints/{eid}",
            json_body=body,
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=45.0,
        )

    @mcp.tool()
    async def adopt_endpoint(endpoint_id: str, remote_endpoint_id: str) -> Any:
        """Non-blockingly adopt a live browser GPU session into an endpoint (zero assign)."""
        eid = _safe_segment(endpoint_id, "endpoint_id")
        rid = _safe_segment(remote_endpoint_id, "remote_endpoint_id")
        return await _api_call(
            "POST",
            f"/api/v1/endpoints/{eid}/adopt",
            params={"wait": "false"},
            json_body={"remote_endpoint_id": rid},
            base_url=base_url,
            api_key=api_key,
        )

    @mcp.tool()
    async def wake_endpoint(endpoint_id: str) -> Any:
        """Non-blockingly wake a sleeping model endpoint (poll get_endpoint & logs)."""
        eid = _safe_segment(endpoint_id, "endpoint_id")
        return await _api_call(
            "POST",
            f"/api/v1/endpoints/{eid}/wake",
            params={"wait": "false"},
            base_url=base_url,
            api_key=api_key,
        )

    @mcp.tool()
    async def sleep_endpoint(endpoint_id: str, detach_only: bool = False) -> Any:
        """Sleep an endpoint (detach_only=True stops only the worker and preserves browser GPU)."""
        eid = _safe_segment(endpoint_id, "endpoint_id")
        return await _api_call(
            "POST",
            f"/api/v1/endpoints/{eid}/sleep",
            params={"detach_only": str(detach_only).lower()},
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=90.0,
        )

    @mcp.tool()
    async def get_endpoint_logs(
        endpoint_id: str,
        tail: int = 120,
        refresh_remote: bool = False,
    ) -> Any:
        """Read sanitized deployment/runtime logs and live VRAM telemetry for an endpoint."""
        eid = _safe_segment(endpoint_id, "endpoint_id")
        capped_tail = min(max(tail, 10), 300)
        return await _api_call(
            "GET",
            f"/api/v1/endpoints/{eid}/logs",
            params={
                "tail": capped_tail,
                "refresh_remote": str(refresh_remote).lower(),
            },
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=45.0,
        )

    return mcp

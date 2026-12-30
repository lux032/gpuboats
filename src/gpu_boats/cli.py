"""gpu-boats CLI client (communicates strictly via Control Plane REST API)."""

from __future__ import annotations

import asyncio
import getpass
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote, urlparse

import httpx
import typer

from gpu_boats.config import Settings
from gpu_boats.mcp_server import build_mcp_server
from gpu_boats.recovery import offline_create_admin, offline_reset_password
from gpu_boats.security import CredentialVault, SingleInstanceError

app = typer.Typer(name="gpu-boats", help="GPU.Boats AI Native GPU Compute CLI")
_DEFAULT_DATA_DIR = Path.home() / ".local" / "share" / "gpu-boats"
auth_app = typer.Typer(help="Offline single-writer emergency authentication recovery")
users_app = typer.Typer(help="Online team user management via admin API")
accounts_app = typer.Typer(help="Manage compute accounts")
templates_app = typer.Typer(help="List and run declarative compute templates")
jobs_app = typer.Typer(help="Submit and inspect compute jobs")
runtimes_app = typer.Typer(help="Inspect and stop runtimes")
endpoints_app = typer.Typer(help="Inspect and control Scale-to-Zero model endpoints")
mcp_app = typer.Typer(help="Run FastMCP 4 forwarding server for AI Harnesses")
app.add_typer(auth_app, name="auth")
app.add_typer(users_app, name="users")
app.add_typer(accounts_app, name="accounts")
app.add_typer(templates_app, name="templates")
app.add_typer(jobs_app, name="jobs")
app.add_typer(runtimes_app, name="runtimes")
app.add_typer(endpoints_app, name="endpoints")
app.add_typer(mcp_app, name="mcp")


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _safe_path_seg(value: str, field: str) -> str:
    cleaned = value.strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or any(ch in cleaned for ch in ("/", "\\", "?", "#", "\x00"))
        or any(ch.isspace() for ch in cleaned)
    ):
        typer.echo(f"Invalid {field}: {value!r}", err=True)
        raise typer.Exit(code=2)
    return quote(cleaned, safe="")


def _client(base_url: str, api_key: str, *, timeout: float = 30.0) -> httpx.Client:
    cleaned = base_url.rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        typer.echo(f"Invalid --base-url: {base_url!r} (expected http:// or https://)", err=True)
        raise typer.Exit(code=2)
    host = (parsed.hostname or "").lower()
    if api_key and parsed.scheme == "http" and host not in _LOOPBACK_HOSTS:
        typer.echo(
            f"Warning: sending API key over plaintext http:// to non-loopback host '{host}'. "
            "Use https:// for remote Control Plane servers.",
            err=True,
        )
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return httpx.Client(base_url=cleaned, headers=headers, timeout=timeout)


def _default_url() -> str:
    return os.environ.get("GPU_BOATS_URL", "http://127.0.0.1:8000")


def _default_key() -> str:
    return os.environ.get("GPU_BOATS_API_KEY", "")


def _emit(data: Any, as_json: bool) -> None:
    if as_json:
        typer.echo(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        typer.echo(json.dumps(data, ensure_ascii=False))


def _handle_response(resp: httpx.Response, as_json: bool) -> None:
    try:
        payload = resp.json()
    except ValueError:
        payload = {"status_code": resp.status_code, "text": resp.text}
    if resp.is_error:
        _emit(payload, as_json)
        raise typer.Exit(code=1)
    _emit(payload, as_json)


@app.command("providers")
def list_providers(
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        _handle_response(c.get("/api/v1/providers"), as_json)


@accounts_app.command("create")
def create_account(
    account_id: str,
    label: str,
    provider: str = "colab",
    credentials_file: Annotated[Path | None, typer.Option("--credentials-file")] = None,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    payload: dict[str, Any] = {"id": account_id, "provider": provider, "label": label}
    if credentials_file is not None:
        try:
            payload["credentials"] = json.loads(credentials_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _emit({"error": f"Failed to read credentials file: {exc}"}, as_json)
            raise typer.Exit(code=2) from exc
    with _client(base_url, api_key) as c:
        resp = c.post("/api/v1/accounts", json=payload)
        _handle_response(resp, as_json)


@accounts_app.command("list")
def list_accounts(
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        _handle_response(c.get("/api/v1/accounts"), as_json)


@accounts_app.command("unfreeze")
def unfreeze_account(
    account_id: str,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Unfreeze a frozen account after confirming no orphan remote GPU remains."""
    with _client(base_url, api_key) as c:
        seg = _safe_path_seg(account_id, "account_id")
        _handle_response(c.post(f"/api/v1/accounts/{seg}/unfreeze"), as_json)


@accounts_app.command("remote-sessions")
def list_account_remote_sessions(
    account_id: str,
    endpoint_id: Annotated[str | None, typer.Option("--endpoint")] = None,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """List live remote Colab sessions on an account (read-only, zero assign)."""
    with _client(base_url, api_key) as c:
        seg = _safe_path_seg(account_id, "account_id")
        params = {"endpoint_id": endpoint_id} if endpoint_id else None
        _handle_response(c.get(f"/api/v1/accounts/{seg}/remote-sessions", params=params), as_json)


@accounts_app.command("probe-session")
def probe_account_remote_session(
    account_id: str,
    remote_endpoint_id: str,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Probe exact live GPU model, VRAM, RAM, and disk on a remote Colab session."""
    with _client(base_url, api_key, timeout=60.0) as c:
        acc_seg = _safe_path_seg(account_id, "account_id")
        rt_seg = _safe_path_seg(remote_endpoint_id, "remote_endpoint_id")
        _handle_response(
            c.post(f"/api/v1/accounts/{acc_seg}/remote-sessions/{rt_seg}/probe"), as_json
        )


@accounts_app.command("proxy")
def set_account_proxy(
    account_id: str,
    proxy_url: Annotated[
        str | None,
        typer.Option(
            "--url",
            envvar="GPU_BOATS_PROXY_URL",
            help=(
                "Outbound proxy URL (http/https/socks5/socks5h). Prefer interactive hidden "
                "prompt, --stdin, or GPU_BOATS_PROXY_URL over passing credentials in argv."
            ),
        ),
    ] = None,
    from_stdin: Annotated[
        bool,
        typer.Option("--stdin", help="Read outbound proxy URL from stdin (avoids shell history)"),
    ] = False,
    clear: Annotated[bool, typer.Option("--clear", help="Clear existing egress proxy")] = False,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Configure or clear the Vault-encrypted Colab egress proxy for an account."""
    if clear and (proxy_url is not None or from_stdin):
        typer.echo("Error: --clear cannot be combined with --url or --stdin.", err=True)
        raise typer.Exit(code=2)
    resolved_url: str | None
    if clear:
        resolved_url = None
    elif from_stdin:
        raw = sys.stdin.read()
        if raw.endswith("\r\n"):
            raw = raw[:-2]
        elif raw.endswith("\n"):
            raw = raw[:-1]
        if not raw:
            typer.echo(
                "Error: --stdin received empty input; use --clear to remove proxy.", err=True
            )
            raise typer.Exit(code=2)
        resolved_url = raw
    elif proxy_url is not None:
        if "@" in proxy_url and not os.environ.get("GPU_BOATS_PROXY_URL"):
            typer.echo(
                "Warning: passing proxy credentials via --url exposes them in shell history / ps; "
                "prefer interactive prompt, --stdin, or GPU_BOATS_PROXY_URL.",
                err=True,
            )
        resolved_url = proxy_url
    else:
        if not sys.stdin.isatty():
            typer.echo(
                "Error: provide --stdin, GPU_BOATS_PROXY_URL, or --clear in non-interactive mode.",
                err=True,
            )
            raise typer.Exit(code=2)
        entered = getpass.getpass("Colab egress proxy URL (input hidden): ")
        if not entered:
            typer.echo("Error: empty proxy URL; use --clear to remove an existing proxy.", err=True)
            raise typer.Exit(code=2)
        resolved_url = entered
    payload = {"assign_proxy_url": resolved_url}
    with _client(base_url, api_key) as c:
        seg = _safe_path_seg(account_id, "account_id")
        _handle_response(c.patch(f"/api/v1/accounts/{seg}/proxy", json=payload), as_json)


@accounts_app.command("auth")
def auth_colab_account(
    account_id: str,
    data_dir: Annotated[
        Path, typer.Option("--data-dir", envvar="GPU_BOATS_DATA_DIR")
    ] = _DEFAULT_DATA_DIR,
    colab_bin: Annotated[str, typer.Option("--colab-bin")] = "colab",
) -> None:
    """Run interactive Colab OAuth2 login inside the account's isolated AES-256-GCM vault."""
    cfg = Settings(data_dir=data_dir, colab_bin=colab_bin)
    vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)

    async def _run_auth() -> int:
        async with vault.isolated_env(account_id) as (_run_dir, env):
            proc = await asyncio.create_subprocess_exec(
                colab_bin, "--auth", "oauth2", "whoami", env=env
            )
            return await proc.wait()

    rc = asyncio.run(_run_auth())
    if rc != 0:
        typer.echo(f"Colab OAuth2 auth failed (exit={rc})", err=True)
        raise typer.Exit(code=rc)
    typer.echo(f"Encrypted OAuth2 credentials saved to vault for account '{account_id}'.")


@templates_app.command("list")
def list_templates(
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        _handle_response(c.get("/api/v1/templates"), as_json)


@templates_app.command("run")
def run_template(
    name: str,
    account_id: Annotated[str, typer.Option("--account")] = "acc-primary",
    gpu: Annotated[str, typer.Option("--gpu")] = "T4",
    params_json: Annotated[str, typer.Option("--params")] = "{}",
    max_cu: Annotated[float, typer.Option("--max-cu")] = 2.0,
    idempotency_key: Annotated[str | None, typer.Option("--idempotency-key")] = None,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    try:
        params = json.loads(params_json)
    except json.JSONDecodeError as exc:
        typer.echo(f"Invalid --params JSON: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    idem = idempotency_key or str(uuid.uuid4())
    with _client(base_url, api_key) as c:
        seg = _safe_path_seg(name, "template name")
        resp = c.post(
            f"/api/v1/templates/{seg}/run",
            json={
                "account_id": account_id,
                "idempotency_key": idem,
                "accelerator": gpu.upper(),
                "params": params,
                "max_cu_budget": max_cu,
            },
        )
        _handle_response(resp, as_json)


@jobs_app.command("submit")
def submit_job(
    script: Path,
    account_id: Annotated[str, typer.Option("--account")] = "acc-primary",
    gpu: Annotated[str, typer.Option("--gpu")] = "CPU",
    timeout: Annotated[int, typer.Option("--timeout")] = 300,
    max_cu: Annotated[float, typer.Option("--max-cu")] = 2.0,
    idempotency_key: Annotated[str | None, typer.Option("--idempotency-key")] = None,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    if not script.exists():
        typer.echo(f"Script not found: {script}", err=True)
        raise typer.Exit(code=2)
    idem = idempotency_key or str(uuid.uuid4())
    with _client(base_url, api_key) as c:
        resp = c.post(
            "/api/v1/jobs",
            json={
                "account_id": account_id,
                "idempotency_key": idem,
                "accelerator": gpu.upper(),
                "script_content": script.read_text(encoding="utf-8"),
                "timeout_seconds": timeout,
                "max_cu_budget": max_cu,
            },
        )
        _handle_response(resp, as_json)


@jobs_app.command("list")
def list_jobs(
    limit: int = 50,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        _handle_response(c.get("/api/v1/jobs", params={"limit": limit}), as_json)


@jobs_app.command("status")
def job_status(
    job_id: str,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        seg = _safe_path_seg(job_id, "job_id")
        _handle_response(c.get(f"/api/v1/jobs/{seg}"), as_json)


@jobs_app.command("cancel")
def cancel_job(
    job_id: str,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        seg = _safe_path_seg(job_id, "job_id")
        _handle_response(c.post(f"/api/v1/jobs/{seg}/cancel"), as_json)


@jobs_app.command("logs")
def job_logs(
    job_id: str,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        seg = _safe_path_seg(job_id, "job_id")
        resp = c.get(f"/api/v1/jobs/{seg}/logs")
        if as_json or resp.is_error:
            _handle_response(resp, as_json)
            return
        sys.stdout.write(str(resp.json().get("content", "")))


@runtimes_app.command("list")
def list_runtimes(
    active_only: bool = False,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        _handle_response(
            c.get("/api/v1/runtimes", params={"active_only": active_only}), as_json
        )


@endpoints_app.command("list")
def list_endpoints(
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """List Scale-to-Zero model endpoints."""
    with _client(base_url, api_key) as c:
        _handle_response(c.get("/api/v1/endpoints"), as_json)


def _parse_fallback_cli(raw: str) -> list[dict[str, Any]]:
    tiers: list[dict[str, Any]] = []
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if ":" in item:
            acc, flag = item.split(":", 1)
            high_mem = flag.strip().lower() in ("hm", "high-mem", "high_mem", "true", "1")
        else:
            acc, high_mem = item, False
        tiers.append({"accelerator": acc.strip().upper(), "high_mem": high_mem})
    return tiers


@endpoints_app.command("create")
def create_endpoint(
    endpoint_id: str = typer.Option(..., "--id", help="Endpoint URL slug"),
    name: str | None = typer.Option(
        None, "--name", help="Display name (defaults to model name + accelerator)"
    ),
    account: str = typer.Option(..., "--account", help="Compute account ID"),
    model_name: str = typer.Option(
        ..., "--model", help="Hugging Face repo ID (org/model) or curated image preset"
    ),
    model_file: str | None = typer.Option(
        None, "--model-file", help="Optional GGUF filename/path in repository"
    ),
    model_revision: str | None = typer.Option(
        None, "--revision", help="Optional pinned HF branch/tag/commit SHA"
    ),
    capability: str = typer.Option("llm", "--capability", help="embedding | rerank | llm | image"),
    engine: str = typer.Option(
        "auto", "--engine", help="auto | vllm | llamacpp | strata | magnitude | comfyui"
    ),
    accelerator: str = typer.Option("T4", "--accelerator", help="Primary accelerator (e.g. L4)"),
    fallback: str | None = typer.Option(
        None,
        "--fallback",
        help="Ordered GPU fallback tiers, e.g. 'L4,A100:high-mem,T4'",
    ),
    hunt: bool = typer.Option(
        False, "--hunt/--no-hunt", help="Enable bounded background GPU hunting on capacity miss"
    ),
    hunt_max_seconds: int = typer.Option(
        1800, "--hunt-max-seconds", help="Max hunting duration in seconds (60..14400)"
    ),
    quantization: str = typer.Option("auto", "--quantization", help="auto|fp16|bf16|awq|gptq|fp8"),
    lifecycle_mode: str = typer.Option(
        "scale_to_zero", "--mode", "--lifecycle-mode", help="scale_to_zero | always_on"
    ),
    idle_ttl_seconds: int = typer.Option(300, "--idle-ttl", help="Idle sleep TTL in seconds"),
    max_daily_cu: float = typer.Option(5.0, "--max-daily-cu", help="Daily CU hard cap"),
    max_model_len: int | None = typer.Option(
        None, "--max-model-len", help="Optional context length per slot"
    ),
    n_gpu_layers: int | None = typer.Option(
        None, "--n-gpu-layers", help="llama.cpp GPU offload layers (-1 = all)"
    ),
    parallel_slots: int | None = typer.Option(
        None, "--parallel-slots", help="llama.cpp concurrent slots"
    ),
    kv_cache_type: str | None = typer.Option(
        None, "--kv-cache-type", help="llama.cpp KV cache precision: f16 | q8_0 | q4_0"
    ),
    allow_risky_deploy: bool = typer.Option(
        False, "--allow-risky-deploy", help="Opt into trial deployment for non-deterministic risks"
    ),
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Create a Scale-to-Zero or Always-On model endpoint."""
    resolved_name = (name or "").strip() or f"{model_name.split('/')[-1]} ({accelerator})"
    payload: dict[str, Any] = {
        "id": endpoint_id,
        "name": resolved_name[:80],
        "capability": capability,
        "engine": engine,
        "account_id": account,
        "model_name": model_name,
        "accelerator": accelerator,
        "quantization": quantization,
        "lifecycle_mode": lifecycle_mode,
        "idle_ttl_seconds": idle_ttl_seconds,
        "max_daily_cu": max_daily_cu,
        "allow_risky_deploy": allow_risky_deploy,
    }
    if model_file is not None:
        payload["model_file"] = model_file
    if model_revision is not None:
        payload["model_revision"] = model_revision
    if max_model_len is not None:
        payload["max_model_len"] = max_model_len
    if fallback is not None:
        payload["accelerator_fallback"] = _parse_fallback_cli(fallback)
    if hunt:
        payload["hunting_config"] = {
            "enabled": True,
            "max_duration_seconds": hunt_max_seconds,
        }
    engine_cfg: dict[str, Any] = {}
    if n_gpu_layers is not None:
        engine_cfg["n_gpu_layers"] = n_gpu_layers
    if parallel_slots is not None:
        engine_cfg["parallel_slots"] = parallel_slots
    if kv_cache_type is not None:
        engine_cfg["kv_cache_type"] = kv_cache_type
    if engine_cfg:
        payload["engine_config"] = engine_cfg
    with _client(base_url, api_key, timeout=60.0) as c:
        _handle_response(c.post("/api/v1/endpoints", json=payload), as_json)


@endpoints_app.command("update")
def update_endpoint(
    endpoint_id: str,
    lifecycle_mode: str | None = typer.Option(
        None, "--mode", "--lifecycle-mode", help="scale_to_zero | always_on"
    ),
    idle_ttl_seconds: int | None = typer.Option(None, "--idle-ttl"),
    max_daily_cu: float | None = typer.Option(None, "--max-daily-cu"),
    max_model_len: int | None = typer.Option(None, "--max-model-len"),
    model_name: str | None = typer.Option(None, "--model"),
    model_file: str | None = typer.Option(None, "--model-file"),
    model_revision: str | None = typer.Option(None, "--revision"),
    engine: str | None = typer.Option(None, "--engine"),
    quantization: str | None = typer.Option(None, "--quantization"),
    accelerator: str | None = typer.Option(None, "--accelerator"),
    fallback: str | None = typer.Option(None, "--fallback"),
    hunt: bool | None = typer.Option(None, "--hunt/--no-hunt"),
    hunt_max_seconds: int | None = typer.Option(None, "--hunt-max-seconds"),
    allow_risky_deploy: bool = typer.Option(False, "--allow-risky-deploy"),
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Update an existing model endpoint (PATCH)."""
    payload: dict[str, Any] = {}
    if lifecycle_mode is not None:
        payload["lifecycle_mode"] = lifecycle_mode
    if idle_ttl_seconds is not None:
        payload["idle_ttl_seconds"] = idle_ttl_seconds
    if max_daily_cu is not None:
        payload["max_daily_cu"] = max_daily_cu
    if max_model_len is not None:
        payload["max_model_len"] = max_model_len
    if model_name is not None:
        payload["model_name"] = model_name
    if model_file is not None:
        payload["model_file"] = model_file
    if model_revision is not None:
        payload["model_revision"] = model_revision
    if engine is not None:
        payload["engine"] = engine
    if quantization is not None:
        payload["quantization"] = quantization
    if accelerator is not None:
        payload["accelerator"] = accelerator
    if fallback is not None:
        payload["accelerator_fallback"] = _parse_fallback_cli(fallback)
    if hunt is not None or hunt_max_seconds is not None:
        h_patch: dict[str, Any] = {}
        if hunt is not None:
            h_patch["enabled"] = hunt
        if hunt_max_seconds is not None:
            h_patch["max_duration_seconds"] = hunt_max_seconds
        payload["hunting_config"] = h_patch
    if allow_risky_deploy:
        payload["allow_risky_deploy"] = True
    with _client(base_url, api_key, timeout=60.0) as c:
        seg = _safe_path_seg(endpoint_id, "endpoint_id")
        _handle_response(c.patch(f"/api/v1/endpoints/{seg}", json=payload), as_json)


@endpoints_app.command("delete")
def delete_endpoint(
    endpoint_id: str,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Delete a model endpoint (stops active runtime first)."""
    with _client(base_url, api_key, timeout=180.0) as c:
        seg = _safe_path_seg(endpoint_id, "endpoint_id")
        resp = c.delete(f"/api/v1/endpoints/{seg}")
        if resp.status_code == 204:
            _emit({"deleted": endpoint_id}, as_json)
            return
        _handle_response(resp, as_json)


@endpoints_app.command("wake")
def wake_endpoint(
    endpoint_id: str,
    timeout: float = typer.Option(
        900.0, "--timeout", help="HTTP wait timeout in seconds (covers full Colab cold start)"
    ),
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Wake a sleeping model endpoint (default 900s timeout covers full Colab cold start)."""
    with _client(base_url, api_key, timeout=timeout) as c:
        seg = _safe_path_seg(endpoint_id, "endpoint_id")
        _handle_response(c.post(f"/api/v1/endpoints/{seg}/wake"), as_json)


@endpoints_app.command("adopt")
def adopt_endpoint(
    endpoint_id: str,
    remote_endpoint_id: str,
    wait: Annotated[bool, typer.Option("--wait/--no-wait")] = False,
    timeout: float = typer.Option(
        900.0, "--timeout", help="HTTP wait timeout in seconds when --wait is enabled"
    ),
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Adopt an active browser-allocated Colab runtime into an endpoint (zero assign)."""
    with _client(base_url, api_key, timeout=timeout) as c:
        seg = _safe_path_seg(endpoint_id, "endpoint_id")
        _handle_response(
            c.post(
                f"/api/v1/endpoints/{seg}/adopt",
                params={"wait": str(wait).lower()},
                json={"remote_endpoint_id": remote_endpoint_id},
            ),
            as_json,
        )


@endpoints_app.command("sleep")
def sleep_endpoint(
    endpoint_id: str,
    detach_only: Annotated[
        bool,
        typer.Option(
            "--detach-only",
            help="Stop remote worker and unbind locally without terminating the Colab VM",
        ),
    ] = False,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Put a warm model endpoint to sleep (releases GPU by default, or --detach-only)."""
    with _client(base_url, api_key, timeout=180.0) as c:
        seg = _safe_path_seg(endpoint_id, "endpoint_id")
        _handle_response(
            c.post(
                f"/api/v1/endpoints/{seg}/sleep",
                params={"detach_only": str(detach_only).lower()},
            ),
            as_json,
        )


@endpoints_app.command("show")
def show_endpoint(
    endpoint_id: str,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show full configuration and live runtime state for one model endpoint."""
    with _client(base_url, api_key) as c:
        seg = _safe_path_seg(endpoint_id, "endpoint_id")
        _handle_response(c.get(f"/api/v1/endpoints/{seg}"), as_json)


@endpoints_app.command("logs")
def endpoint_logs(
    endpoint_id: str,
    tail: Annotated[int, typer.Option("--tail")] = 120,
    refresh_remote: Annotated[bool, typer.Option("--refresh-remote")] = False,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Fetch sanitized deployment and remote engine logs for a model endpoint."""
    with _client(base_url, api_key, timeout=45.0) as c:
        seg = _safe_path_seg(endpoint_id, "endpoint_id")
        _handle_response(
            c.get(
                f"/api/v1/endpoints/{seg}/logs",
                params={
                    "tail": tail,
                    "refresh_remote": str(refresh_remote).lower(),
                },
            ),
            as_json,
        )


@endpoints_app.command("preflight")
def preflight_endpoint_cli(
    model_name: str,
    accelerator: Annotated[str, typer.Option("--accelerator")] = "A100",
    capability: Annotated[str, typer.Option("--capability")] = "llm",
    engine: Annotated[str, typer.Option("--engine")] = "auto",
    model_file: Annotated[str | None, typer.Option("--model-file")] = None,
    max_model_len: Annotated[int | None, typer.Option("--max-model-len")] = None,
    usable_vram_gb: Annotated[float | None, typer.Option("--usable-vram-gb")] = None,
    host_ram_gb: Annotated[float | None, typer.Option("--host-ram-gb")] = None,
    high_mem: Annotated[bool, typer.Option("--high-mem")] = False,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run Hugging Face & measured-VRAM preflight for a candidate model."""
    body: dict[str, Any] = {
        "model_name": model_name,
        "accelerator": accelerator.upper(),
        "capability": capability,
        "engine": engine,
        "high_mem": high_mem,
    }
    if model_file is not None:
        body["model_file"] = model_file
    if max_model_len is not None:
        body["max_model_len"] = max_model_len
    if usable_vram_gb is not None:
        body["usable_vram_gb"] = usable_vram_gb
    if host_ram_gb is not None:
        body["host_ram_gb"] = host_ram_gb
    with _client(base_url, api_key, timeout=45.0) as c:
        _handle_response(c.post("/api/v1/endpoints/preflight", json=body), as_json)


@endpoints_app.command("plan")
def plan_endpoint_cli(
    account_id: Annotated[str | None, typer.Option("--account")] = None,
    remote_session: Annotated[str | None, typer.Option("--remote-session")] = None,
    probe: Annotated[bool, typer.Option("--probe/--no-probe")] = False,
    accelerator: Annotated[str | None, typer.Option("--accelerator")] = None,
    high_mem: Annotated[bool, typer.Option("--high-mem")] = False,
    usable_vram_gb: Annotated[float | None, typer.Option("--usable-vram-gb")] = None,
    host_ram_gb: Annotated[float | None, typer.Option("--host-ram-gb")] = None,
    free_disk_gb: Annotated[float | None, typer.Option("--free-disk-gb")] = None,
    models: Annotated[
        str | None,
        typer.Option("--models", help="Comma-separated Hugging Face model IDs to rank"),
    ] = None,
    capability: Annotated[str, typer.Option("--capability")] = "llm",
    target_ctx: Annotated[int, typer.Option("--target-ctx")] = 131_072,
    slots: Annotated[int, typer.Option("--slots")] = 1,
    kv_cache: Annotated[str, typer.Option("--kv-cache")] = "q8_0",
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Rank candidate models for a live GPU card/VRAM and emit ready create payloads."""
    cand_list = [m.strip() for m in (models or "").split(",") if m.strip()]
    body: dict[str, Any] = {
        "probe_if_needed": probe,
        "high_mem": high_mem,
        "capability": capability,
        "candidate_models": cand_list,
        "target_context_length": target_ctx,
        "parallel_slots": slots,
        "kv_cache_type": kv_cache,
    }
    if account_id is not None:
        body["account_id"] = account_id
    if remote_session is not None:
        body["remote_endpoint_id"] = remote_session
    if accelerator is not None:
        body["accelerator"] = accelerator.upper()
    if usable_vram_gb is not None:
        body["usable_vram_gb"] = usable_vram_gb
    if host_ram_gb is not None:
        body["host_ram_gb"] = host_ram_gb
    if free_disk_gb is not None:
        body["free_disk_gb"] = free_disk_gb
    with _client(base_url, api_key, timeout=60.0) as c:
        _handle_response(c.post("/api/v1/endpoints/plan-for-hardware", json=body), as_json)


@mcp_app.command("serve")
def serve_mcp(
    transport: Annotated[str, typer.Option("--transport")] = "stdio",
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
) -> None:
    """Start the stateless FastMCP 4 forwarding server (stdio transport only)."""
    if transport != "stdio":
        typer.echo(
            f"Transport '{transport}' is disabled without dedicated inbound MCP auth; "
            "use --transport stdio.",
            err=True,
        )
        raise typer.Exit(code=2)
    server = build_mcp_server(base_url=base_url, api_key=api_key)
    server.run(transport="stdio")


@app.command("estimate")
def estimate_fit(
    model_id: Annotated[str | None, typer.Option("--model")] = None,
    params_b: Annotated[float | None, typer.Option("--params-b")] = None,
    quantization: Annotated[str, typer.Option("--quant")] = "awq-4bit",
    task_type: Annotated[str, typer.Option("--task")] = "llm",
    context_length: Annotated[int, typer.Option("--context")] = 4096,
    minutes: Annotated[int, typer.Option("--minutes")] = 30,
    fetch_hf: Annotated[bool, typer.Option("--fetch-hf/--offline")] = True,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Estimate model VRAM requirements, compatible GPUs, and Colab CU cost."""
    body: dict[str, Any] = {
        "quantization": quantization,
        "task_type": task_type,
        "context_length": context_length,
        "estimated_minutes": minutes,
        "fetch_hf": fetch_hf,
    }
    if model_id is not None:
        body["model_id"] = model_id
    if params_b is not None:
        body["params_b"] = params_b
    with _client(base_url, api_key) as c:
        _handle_response(c.post("/api/v1/estimator/check", json=body), as_json)


def _find_web_dist_dir() -> Path | None:
    repo_dist = Path(__file__).resolve().parent.parent.parent / "web" / "dist"
    if repo_dist.is_dir():
        return repo_dist
    bundled = Path(__file__).resolve().parent / "_bundled_web"
    if bundled.is_dir():
        return bundled
    return None


def _check_modal_sdk(modal_python: str) -> bool:
    exe = shutil.which(modal_python) or modal_python
    try:
        proc = subprocess.run(  # noqa: S603
            [exe, "-c", "import modal"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except OSError:
        return False


def _collect_doctor_report(data_dir: Path) -> dict[str, Any]:
    colab_path = shutil.which("colab")
    colab_ver: str | None = None
    if colab_path:
        try:
            proc = subprocess.run(  # noqa: S603
                [colab_path, "version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            colab_ver = (proc.stdout or proc.stderr).strip()[:120] or None
        except OSError:
            colab_ver = None
    ssh_path = shutil.which("ssh")
    scp_path = shutil.which("scp")
    compshare_bin = os.environ.get("GPU_BOATS_COMPSHARE_BIN", "compshare")
    compshare_path = shutil.which(compshare_bin)
    kaggle_bin = os.environ.get("GPU_BOATS_KAGGLE_BIN", "kaggle")
    kaggle_path = shutil.which(kaggle_bin)
    modal_python = os.environ.get("GPU_BOATS_MODAL_PYTHON_BIN", sys.executable)
    modal_ok = _check_modal_sdk(modal_python)
    web_dist = _find_web_dist_dir()
    granian_path = shutil.which("granian")
    shm_ok = Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK)  # noqa: S108
    recommendations: list[str] = []
    if not colab_path:
        recommendations.append(
            "Install official Colab CLI: "
            "uv tool install --python 3.15.3 --with keyrings.alt==5.0.2 google-colab-cli==0.8.1"
        )
    if not ssh_path or not scp_path:
        recommendations.append("Install openssh-client to enable SSH & RunPod Pod SSH execution.")
    if not compshare_path:
        recommendations.append(
            "Optional (CompShare/优云智算): install compshare CLI or use the official Docker image."
        )
    if not kaggle_path:
        recommendations.append(
            "Optional (Kaggle Kernels): install kaggle CLI (uv tool install kaggle)."
        )
    if not modal_ok:
        recommendations.append(
            "Optional (Modal): install Modal SDK (pip/uv install modal) and set "
            "GPU_BOATS_MODAL_PYTHON_BIN if installed in a separate venv."
        )
    if web_dist is None:
        recommendations.append(
            "Web UI bundle missing: run 'cd web && npm ci && npm run build' before "
            "starting gpu-boats up from a source checkout."
        )
    return {
        "python_version": sys.version.split()[0],
        "data_dir": str(data_dir),
        "shm_writable": shm_ok,
        "colab_cli": {"installed": bool(colab_path), "path": colab_path, "version": colab_ver},
        "openssh": {"ssh": bool(ssh_path), "scp": bool(scp_path)},
        "providers_runtime": {
            "compshare_cli": {"installed": bool(compshare_path), "path": compshare_path},
            "kaggle_cli": {"installed": bool(kaggle_path), "path": kaggle_path},
            "modal_sdk": {"installed": modal_ok, "python": modal_python},
        },
        "web_ui": {"ready": web_dist is not None, "path": str(web_dist) if web_dist else None},
        "granian_installed": bool(granian_path),
        "recommendations": recommendations,
    }


@app.command("doctor")
def doctor(
    data_dir: Annotated[
        Path, typer.Option("--data-dir", envvar="GPU_BOATS_DATA_DIR")
    ] = _DEFAULT_DATA_DIR,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Check local runtime prerequisites (Python, provider CLIs, OpenSSH, Web UI, /dev/shm)."""
    report = _collect_doctor_report(data_dir)
    _emit(report, as_json)


def _ensure_local_bootstrap_key(data_dir: Path) -> tuple[str, bool]:
    data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(data_dir, 0o700)
    key_file = data_dir / ".bootstrap_api_key"
    if key_file.is_symlink():
        raise RuntimeError(f"Refusing symlink for bootstrap key file: {key_file}")

    new_key = f"gb_local000_{secrets.token_urlsafe(32)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(key_file, flags, 0o600)
    except FileExistsError:
        read_flags = os.O_RDONLY | (os.O_NOFOLLOW if hasattr(os, "O_NOFOLLOW") else 0)
        rfd = os.open(key_file, read_flags)
        try:
            st = os.fstat(rfd)
            if (st.st_mode & 0o170000) != 0o100000:
                msg = f"Bootstrap key path is not a regular file: {key_file}"
                raise RuntimeError(msg) from None
            with os.fdopen(rfd, "r", encoding="utf-8") as fp:
                existing = fp.read().strip()
        except Exception:
            raise
        if not existing:
            raise RuntimeError(f"Bootstrap key file is empty: {key_file}") from None
        return existing, False
    try:
        os.write(fd, (new_key + "\n").encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return new_key, True


@app.command("up")
def launch_local(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=1024, max=65535)] = 8000,
    provider_mode: Annotated[str, typer.Option("--provider-mode")] = "colab",
    data_dir: Annotated[
        Path, typer.Option("--data-dir", envvar="GPU_BOATS_DATA_DIR")
    ] = _DEFAULT_DATA_DIR,
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
) -> None:
    """Zero-Docker single-command launcher for local GPU.Boats Control Plane + Web UI."""
    if provider_mode not in {"colab", "mock"}:
        typer.echo("Invalid --provider-mode; expected 'colab' or 'mock'.", err=True)
        raise typer.Exit(code=2)

    key, created = _ensure_local_bootstrap_key(data_dir)
    report = _collect_doctor_report(data_dir)
    url = f"http://{host}:{port}"

    typer.echo(f"GPU.Boats Control Plane starting at {url} (provider_mode={provider_mode})")
    key_path = data_dir / ".bootstrap_api_key"
    if created:
        typer.echo(
            f"Generated local Admin API Key for CLI/MCP (saved mode 0600 at {key_path}). "
            "Read this file directly when configuring local CLI/MCP clients."
        )
    else:
        typer.echo(f"Using saved Admin API Key for CLI/MCP from {key_path}")
    typer.echo(
        f"Web UI login uses username + password. On first run, read the one-time Setup Token "
        f"from {data_dir / '.setup_token'} (mode 0600)."
    )

    if provider_mode == "colab" and not report["colab_cli"]["installed"]:
        typer.echo(
            "Note: google-colab-cli is not detected on PATH. To run real Colab GPUs:\n"
            "  1) uv tool install --python 3.15.3 --with keyrings.alt==5.0.2 "
            "google-colab-cli==0.8.1\n"
            "  2) Run isolated vault login: gpu-boats accounts auth <account_id> "
            "or use --provider-mode mock to try UI."
        )

    if not report["shm_writable"]:
        typer.echo(
            "Warning: /dev/shm is not writable on this host (e.g. macOS or restricted container). "
            "CredentialVault will use the platform temp run_root fallback; set GPU_BOATS_RUN_ROOT "
            "to a RAM-backed tmpfs directory if available.",
            err=True,
        )

    if not report["web_ui"]["ready"]:
        typer.echo(
            "Warning: Web UI static bundle not found (web/dist missing). "
            "Build it first with 'cd web && npm ci && npm run build' to access the console.",
            err=True,
        )

    env = dict(os.environ)
    env["GPU_BOATS_DATA_DIR"] = str(data_dir)
    env["GPU_BOATS_HOST"] = host
    env["GPU_BOATS_PORT"] = str(port)
    env["GPU_BOATS_PROVIDER_MODE"] = provider_mode
    env["GPU_BOATS_BOOTSTRAP_API_KEY"] = key

    proc = subprocess.Popen(  # noqa: S603
        [
            sys.executable,
            "-m",
            "granian",
            "--interface",
            "asgi",
            "--workers",
            "1",
            "--host",
            host,
            "--port",
            str(port),
            "gpu_boats.app:app",
        ],
        env=env,
        start_new_session=True,
    )

    if open_browser:
        def _open_when_ready() -> None:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    return
                try:
                    resp = httpx.get(f"{url}/healthz", timeout=1.0)
                    if resp.status_code == 200:
                        webbrowser.open(url)
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(0.3)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    rc = _wait_child_with_signal_escalation(proc, kill_timeout_seconds=10.0)
    raise typer.Exit(code=rc)


class _SigtermInterrupt(BaseException):
    """Internal signal exception unifying SIGTERM and KeyboardInterrupt handling (N-11)."""


def _wait_child_with_signal_escalation(
    proc: subprocess.Popen[Any], *, kill_timeout_seconds: float = 10.0
) -> int:
    """Wait on a start_new_session child; forward SIGINT/SIGTERM and escalate to SIGKILL (N-11)."""

    def _signal_group(sig: signal.Signals) -> None:
        try:
            os.killpg(proc.pid, sig)
        except OSError:
            if sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.terminate()

    is_main = threading.current_thread() is threading.main_thread()
    prev_sigterm = signal.getsignal(signal.SIGTERM) if is_main else None

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        raise _SigtermInterrupt

    if is_main:
        signal.signal(signal.SIGTERM, _on_sigterm)

    try:
        return proc.wait()
    except (KeyboardInterrupt, _SigtermInterrupt):
        _signal_group(signal.SIGTERM)
        try:
            return proc.wait(timeout=kill_timeout_seconds)
        except (subprocess.TimeoutExpired, KeyboardInterrupt, _SigtermInterrupt):
            _signal_group(signal.SIGKILL)
            return proc.wait()
    finally:
        if is_main and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


def _read_password_input(*, password_stdin: bool, prompt: str, confirm: bool) -> str:
    if password_stdin:
        raw = sys.stdin.readline().rstrip("\r\n")
        if not raw:
            typer.echo("Password read from stdin was empty.", err=True)
            raise typer.Exit(code=2)
        return raw
    pw = getpass.getpass(prompt)
    if confirm:
        pw2 = getpass.getpass("Confirm password: ")
        if pw != pw2:
            typer.echo("Passwords do not match.", err=True)
            raise typer.Exit(code=2)
    return pw


@auth_app.command("create-admin")
def auth_create_admin(
    username: Annotated[str, typer.Option("--username")],
    display_name: Annotated[str | None, typer.Option("--display-name")] = None,
    data_dir: Annotated[
        Path, typer.Option("--data-dir", envvar="GPU_BOATS_DATA_DIR")
    ] = _DEFAULT_DATA_DIR,
    offline: Annotated[bool, typer.Option("--offline")] = False,
    password_stdin: Annotated[bool, typer.Option("--password-stdin")] = False,
) -> None:
    """Create an admin account offline under Control Plane's SingleInstanceLock."""
    if not offline:
        typer.echo(
            "Refusing direct SQLite write without --offline. Stop the Control Plane and pass "
            "--offline, or use 'gpu-boats users create' against the running admin API.",
            err=True,
        )
        raise typer.Exit(code=2)
    password = _read_password_input(
        password_stdin=password_stdin, prompt="New admin password: ", confirm=True
    )
    try:
        user = asyncio.run(
            offline_create_admin(
                data_dir=data_dir,
                username=username,
                display_name=display_name or username,
                password=password,
            )
        )
    except SingleInstanceError as exc:
        typer.echo(
            f"Control Plane is currently running ({exc}). Stop the service before running "
            "offline recovery, or use 'gpu-boats users create' online.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        typer.echo(f"Failed to create admin user: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Created admin user '{user.username}' (id={user.id}).")


@auth_app.command("reset-password")
def auth_reset_password(
    username: Annotated[str, typer.Option("--username")],
    data_dir: Annotated[
        Path, typer.Option("--data-dir", envvar="GPU_BOATS_DATA_DIR")
    ] = _DEFAULT_DATA_DIR,
    offline: Annotated[bool, typer.Option("--offline")] = False,
    enable_user: Annotated[bool, typer.Option("--enable")] = False,
    password_stdin: Annotated[bool, typer.Option("--password-stdin")] = False,
) -> None:
    """Reset a user password offline (revokes all sessions) under SingleInstanceLock."""
    if not offline:
        typer.echo(
            "Refusing direct SQLite write without --offline. Stop the Control Plane and pass "
            "--offline, or use 'gpu-boats users reset-password' against the running admin API.",
            err=True,
        )
        raise typer.Exit(code=2)
    new_password = _read_password_input(
        password_stdin=password_stdin, prompt="New password: ", confirm=True
    )
    try:
        user = asyncio.run(
            offline_reset_password(
                data_dir=data_dir,
                username=username,
                new_password=new_password,
                enable_user=enable_user,
            )
        )
    except SingleInstanceError as exc:
        typer.echo(
            f"Control Plane is currently running ({exc}). Stop the service before running "
            "offline recovery, or use 'gpu-boats users reset-password' online.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        typer.echo(f"Failed to reset password: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"Password reset for '{user.username}' (id={user.id}); all active sessions revoked."
    )


@users_app.command("list")
def users_list(
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        _handle_response(c.get("/api/v1/users"), as_json)


@users_app.command("create")
def users_create(
    username: Annotated[str, typer.Option("--username")],
    display_name: Annotated[str | None, typer.Option("--display-name")] = None,
    role: Annotated[str, typer.Option("--role")] = "member",
    password_stdin: Annotated[bool, typer.Option("--password-stdin")] = False,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    password = _read_password_input(
        password_stdin=password_stdin, prompt="User password: ", confirm=True
    )
    with _client(base_url, api_key) as c:
        resp = c.post(
            "/api/v1/users",
            json={
                "username": username,
                "display_name": display_name or username,
                "password": password,
                "role": role,
            },
        )
        _handle_response(resp, as_json)


@users_app.command("reset-password")
def users_reset_password(
    user_id: str,
    password_stdin: Annotated[bool, typer.Option("--password-stdin")] = False,
    base_url: Annotated[str, typer.Option(envvar="GPU_BOATS_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="GPU_BOATS_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    new_password = _read_password_input(
        password_stdin=password_stdin, prompt="New password: ", confirm=True
    )
    with _client(base_url, api_key) as c:
        seg = _safe_path_seg(user_id, "user_id")
        resp = c.post(
            f"/api/v1/users/{seg}/reset-password",
            json={"new_password": new_password},
        )
        _handle_response(resp, as_json)

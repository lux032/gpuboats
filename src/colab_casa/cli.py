"""colab-casa CLI client (communicates strictly via Control Plane REST API)."""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer

from colab_casa.mcp_server import build_mcp_server

app = typer.Typer(name="colab-casa", help="Colab.casa AI Native GPU Compute CLI")
accounts_app = typer.Typer(help="Manage compute accounts")
templates_app = typer.Typer(help="List and run declarative compute templates")
jobs_app = typer.Typer(help="Submit and inspect compute jobs")
runtimes_app = typer.Typer(help="Inspect and stop runtimes")
mcp_app = typer.Typer(help="Run FastMCP 4 forwarding server for AI Harnesses")
app.add_typer(accounts_app, name="accounts")
app.add_typer(templates_app, name="templates")
app.add_typer(jobs_app, name="jobs")
app.add_typer(runtimes_app, name="runtimes")
app.add_typer(mcp_app, name="mcp")


def _client(base_url: str, api_key: str) -> httpx.Client:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=30.0)


def _default_url() -> str:
    return os.environ.get("COLAB_CASA_URL", "http://127.0.0.1:8000")


def _default_key() -> str:
    return os.environ.get("COLAB_CASA_API_KEY", "")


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
    base_url: Annotated[str, typer.Option(envvar="COLAB_CASA_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="COLAB_CASA_API_KEY")] = "",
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
    base_url: Annotated[str, typer.Option(envvar="COLAB_CASA_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="COLAB_CASA_API_KEY")] = "",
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
    base_url: Annotated[str, typer.Option(envvar="COLAB_CASA_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="COLAB_CASA_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        _handle_response(c.get("/api/v1/accounts"), as_json)


@templates_app.command("list")
def list_templates(
    base_url: Annotated[str, typer.Option(envvar="COLAB_CASA_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="COLAB_CASA_API_KEY")] = "",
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
    base_url: Annotated[str, typer.Option(envvar="COLAB_CASA_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="COLAB_CASA_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    try:
        params = json.loads(params_json)
    except json.JSONDecodeError as exc:
        typer.echo(f"Invalid --params JSON: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    idem = idempotency_key or str(uuid.uuid4())
    with _client(base_url, api_key) as c:
        resp = c.post(
            f"/api/v1/templates/{name}/run",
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
    base_url: Annotated[str, typer.Option(envvar="COLAB_CASA_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="COLAB_CASA_API_KEY")] = "",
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
    base_url: Annotated[str, typer.Option(envvar="COLAB_CASA_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="COLAB_CASA_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        _handle_response(c.get("/api/v1/jobs", params={"limit": limit}), as_json)


@jobs_app.command("status")
def job_status(
    job_id: str,
    base_url: Annotated[str, typer.Option(envvar="COLAB_CASA_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="COLAB_CASA_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        _handle_response(c.get(f"/api/v1/jobs/{job_id}"), as_json)


@jobs_app.command("cancel")
def cancel_job(
    job_id: str,
    base_url: Annotated[str, typer.Option(envvar="COLAB_CASA_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="COLAB_CASA_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        _handle_response(c.post(f"/api/v1/jobs/{job_id}/cancel"), as_json)


@jobs_app.command("logs")
def job_logs(
    job_id: str,
    base_url: Annotated[str, typer.Option(envvar="COLAB_CASA_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="COLAB_CASA_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        resp = c.get(f"/api/v1/jobs/{job_id}/logs")
        if as_json or resp.is_error:
            _handle_response(resp, as_json)
            return
        sys.stdout.write(str(resp.json().get("content", "")))


@runtimes_app.command("list")
def list_runtimes(
    active_only: bool = False,
    base_url: Annotated[str, typer.Option(envvar="COLAB_CASA_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="COLAB_CASA_API_KEY")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    with _client(base_url, api_key) as c:
        _handle_response(
            c.get("/api/v1/runtimes", params={"active_only": active_only}), as_json
        )


@mcp_app.command("serve")
def serve_mcp(
    transport: Annotated[str, typer.Option("--transport")] = "stdio",
    base_url: Annotated[str, typer.Option(envvar="COLAB_CASA_URL")] = "http://127.0.0.1:8000",
    api_key: Annotated[str, typer.Option(envvar="COLAB_CASA_API_KEY")] = "",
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

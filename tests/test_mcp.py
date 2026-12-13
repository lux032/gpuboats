"""Phase 4 tests: FastMCP 4 stateless forwarding server against live Control Plane."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import uvicorn
from fastmcp import Client

from colab_casa.app import create_app
from colab_casa.config import Settings
from colab_casa.mcp_server import build_mcp_server
from colab_casa.providers.mock import MockProvider

REPO_TEMPLATES = Path(__file__).resolve().parent.parent / "templates"


async def test_fastmcp_tools_end_to_end(tmp_path: Path) -> None:
    admin_key = "cc_mcp00000_testbootstrapkey1234567890"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "shm",
        provider_mode="mock",
        templates_dir=REPO_TEMPLATES,
        bootstrap_api_key=admin_key,
        poll_interval_seconds=0.05,
    )
    provider = MockProvider(cfg.log_dir, create_delay=0.01, exec_delay=0.02)
    fastapi_app = create_app(cfg, provider=provider, start_scheduler=True)

    # Start a lightweight local ASGI server on an ephemeral test port for REST forwarding
    port = 18123
    config = uvicorn.Config(fastapi_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(50):
            if server.started:
                break
            await asyncio.sleep(0.05)

        mcp = build_mcp_server(base_url=f"http://127.0.0.1:{port}", api_key=admin_key)
        async with Client(mcp) as mcp_client:
            tools = await mcp_client.list_tools()
            tool_names = {t.name for t in tools}
            assert {
                "list_providers",
                "list_accounts",
                "list_templates",
                "run_template",
                "get_job_status",
                "get_job_logs",
                "cancel_job",
                "list_job_artifacts",
            }.issubset(tool_names)

            # Malicious path traversal segment must be rejected before hitting REST API
            import pytest

            with pytest.raises(Exception, match="Invalid job_id"):
                await mcp_client.call_tool("get_job_status", {"job_id": "../accounts"})

            tpl_res = await mcp_client.call_tool("list_templates", {})
            assert "embedding-batch" in str(tpl_res)

            # Register account via REST, then dispatch template via MCP
            import httpx

            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}",
                headers={"Authorization": f"Bearer {admin_key}"},
            ) as hc:
                r_acc = await hc.post(
                    "/api/v1/accounts",
                    json={"id": "acc-mcp", "label": "MCP Account"},
                )
                assert r_acc.status_code == 201

            run_res = await mcp_client.call_tool(
                "run_template",
                {
                    "template_name": "gpu-smoke-test",
                    "account_id": "acc-mcp",
                    "accelerator": "CPU",
                    "max_cu_budget": 1.0,
                    "idempotency_key": "mcp-e2e-1",
                },
            )
            assert "ok" in str(run_res)

            # Poll jobs via MCP until succeeded
            for _ in range(40):
                jobs_res = await mcp_client.call_tool("list_jobs", {"limit": 5})
                if "succeeded" in str(jobs_res):
                    break
                await asyncio.sleep(0.05)
            assert "succeeded" in str(jobs_res)
    finally:
        server.should_exit = True
        thread.join(timeout=5)

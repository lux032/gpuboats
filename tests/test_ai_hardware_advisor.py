"""Tests for external AI hardware probing, measured-VRAM planning, MCP tools, CLI, and Skills."""

from __future__ import annotations

import dataclasses
import struct
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from gpu_boats.app import create_app
from gpu_boats.cli import app as cli_app
from gpu_boats.config import Settings
from gpu_boats.endpoints import EndpointManager
from gpu_boats.mcp_server import build_mcp_server
from gpu_boats.models import (
    CreateApiKeyRequest,
    EndpointHardwarePlanRequest,
    EndpointPreflightRequest,
)
from gpu_boats.providers.base import ExecResult
from gpu_boats.providers.mock import MockProvider
from gpu_boats.providers.registry import ProviderRegistry
from gpu_boats.storage import Storage


def _build_minimal_gguf_header(kv_pairs: list[tuple[str, int, bytes]]) -> bytes:
    """Construct a valid GGUF v3 binary header for offline Range-probe tests."""
    out = bytearray(b"GGUF")
    out.extend(struct.pack("<IQQ", 3, 0, len(kv_pairs)))
    for key, vtype, raw_val in kv_pairs:
        kb = key.encode("utf-8")
        out.extend(struct.pack("<Q", len(kb)))
        out.extend(kb)
        out.extend(struct.pack("<I", vtype))
        out.extend(raw_val)
    return bytes(out)


def _gguf_str(val: str) -> tuple[int, bytes]:
    b = val.encode("utf-8")
    return 8, struct.pack("<Q", len(b)) + b


def _gguf_u32(val: int) -> tuple[int, bytes]:
    return 4, struct.pack("<I", val)


def _make_mock_hf_transport() -> httpx.MockTransport:
    """Offline HF Hub transport serving realistic 27B hybrid & 122B MoE GGUF repos."""
    qwen27_hdr = _build_minimal_gguf_header(
        [
            ("general.architecture", *_gguf_str("qwen35")),
            ("general.type", *_gguf_str("model")),
            ("qwen35.block_count", *_gguf_u32(64)),
            ("qwen35.context_length", *_gguf_u32(262_144)),
            ("qwen35.embedding_length", *_gguf_u32(5120)),
            ("qwen35.attention.head_count", *_gguf_u32(24)),
            ("qwen35.attention.head_count_kv", *_gguf_u32(4)),
            ("qwen35.attention.key_length", *_gguf_u32(256)),
            ("qwen35.attention.value_length", *_gguf_u32(256)),
            ("qwen35.full_attention_interval", *_gguf_u32(4)),
        ]
    )
    qwen122_hdr = _build_minimal_gguf_header(
        [
            ("general.architecture", *_gguf_str("qwen35moe")),
            ("general.type", *_gguf_str("model")),
            ("qwen35moe.block_count", *_gguf_u32(48)),
            ("qwen35moe.context_length", *_gguf_u32(262_144)),
            ("qwen35moe.embedding_length", *_gguf_u32(3072)),
            ("qwen35moe.attention.head_count", *_gguf_u32(32)),
            ("qwen35moe.attention.head_count_kv", *_gguf_u32(2)),
            ("qwen35moe.attention.key_length", *_gguf_u32(256)),
            ("qwen35moe.attention.value_length", *_gguf_u32(256)),
            ("qwen35moe.full_attention_interval", *_gguf_u32(4)),
        ]
    )

    gib = 1024**3
    repos: dict[str, dict[str, Any]] = {
        "org/Qwen3.8-27B-Abliterated-GGUF": {
            "meta": {
                "id": "org/Qwen3.8-27B-Abliterated-GGUF",
                "sha": "rev27b",
                "pipeline_tag": "text-generation",
                "siblings": [
                    {"rfilename": "Qwen3.8-27B-Q4_K_M.gguf", "size": int(15.4 * gib)},
                    {"rfilename": "Qwen3.8-27B-Q6_K.gguf", "size": int(20.9 * gib)},
                    {"rfilename": "Qwen3.8-27B-Q8_0.gguf", "size": int(27.05 * gib)},
                    {"rfilename": "Qwen3.8-27B-BF16.gguf", "size": int(50.9 * gib)},
                    {
                        "rfilename": "patch-unsloth/patch-all-5.gguf",
                        "size": int(0.59 * gib),
                    },
                ],
            },
            "hdr": qwen27_hdr,
        },
        "org/Qwen3.5-122B-A10B-Uncensored-GGUF": {
            "meta": {
                "id": "org/Qwen3.5-122B-A10B-Uncensored-GGUF",
                "sha": "rev122b",
                "pipeline_tag": "text-generation",
                "siblings": [
                    {"rfilename": "Qwen3.5-122B-IQ4_XS.gguf", "size": int(60.76 * gib)},
                    {"rfilename": "Qwen3.5-122B-Q4_K_M.gguf", "size": int(69.11 * gib)},
                ],
            },
            "hdr": qwen122_hdr,
        },
    }

    def _handler(req: httpx.Request) -> httpx.Response:
        url_str = str(req.url)
        for repo_id, entry in repos.items():
            if f"/api/models/{repo_id}/tree/" in url_str:
                tree = [
                    {"type": "file", "path": s["rfilename"], "size": s["size"]}
                    for s in entry["meta"]["siblings"]
                ]
                return httpx.Response(200, json=tree)
            if f"/api/models/{repo_id}" in url_str:
                return httpx.Response(200, json=entry["meta"])
            if f"/{repo_id}/resolve/" in url_str and url_str.endswith(".gguf"):
                return httpx.Response(206, content=entry["hdr"])
        return httpx.Response(404, json={"error": "Not found"})

    return httpx.MockTransport(_handler)


@pytest.mark.asyncio
async def test_live_hardware_probe_ephemeral_detach_and_measured_vram_planning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify live hardware probing (both mock & colab ephemeral-alias path) and VRAM planning."""
    cfg = Settings(data_dir=tmp_path / "adv_data", provider_mode="mock")
    store = Storage(tmp_path / "adv.db")
    await store.open()
    mock = MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
    hf_transport = _make_mock_hf_transport()

    # Inject TWO A100 sessions with DIFFERENT real VRAM: 80GB vs 40GB!
    mock.inject_external_session(
        "acc-ai",
        "gpu-a100-hm-80g-001",
        local_name=None,
        hardware="A100",
        shape="High-RAM",
        hardware_probe={
            "gpu_name": "NVIDIA A100-SXM4-80GB",
            "gpu_count": 1,
            "vram_total_mb": 81_920,
            "vram_used_mb": 0,
            "vram_free_mb": 81_920,
            "system_ram_total_mb": 171_100,
            "system_ram_available_mb": 165_000,
            "free_disk_gb": 235.0,
            "compute_capability": "8.0",
        },
    )
    mock.inject_external_session(
        "acc-ai",
        "gpu-a100-std-40g-002",
        local_name=None,
        hardware="A100",
        shape="Standard",
        hardware_probe={
            "gpu_name": "NVIDIA A100-PCIE-40GB",
            "gpu_count": 1,
            "vram_total_mb": 40_960,
            "vram_used_mb": 0,
            "vram_free_mb": 40_960,
            "system_ram_total_mb": 85_000,
            "system_ram_available_mb": 80_000,
            "free_disk_gb": 200.0,
            "compute_capability": "8.0",
        },
    )
    mgr = EndpointManager(cfg, store, ProviderRegistry({"colab": mock, "mock": mock}))
    try:
        await store.create_account(account_id="acc-ai", provider="colab", label="AI Ultra")

        # 1. Probe 80GB A100 -> exact measured VRAM 79.0 GiB & enriched remote-sessions listing
        p80 = await mgr.probe_remote_session_hardware("acc-ai", "gpu-a100-hm-80g-001")
        assert p80.probed_live is True
        assert p80.gpu_name == "NVIDIA A100-SXM4-80GB"
        assert p80.vram_total_mb == 81_920
        assert p80.usable_vram_gb == 79.0
        assert p80.supports_bf16 is True
        assert p80.supports_fp8 is False
        assert p80.free_disk_gb == 235.0

        listed = await mgr.list_remote_sessions("acc-ai")
        s80 = next(s for s in listed if s.endpoint_id == "gpu-a100-hm-80g-001")
        assert s80.live_gpu_name == "NVIDIA A100-SXM4-80GB"
        assert s80.live_vram_total_mb == 81_920
        assert s80.usable_vram_gb == 79.0
        assert s80.estimated_cu_per_hour is not None

        # 2. Plan both 27B & 122B models for the 80GB A100 at 128K context
        plan80 = await mgr.plan_endpoint_for_hardware(
            EndpointHardwarePlanRequest(
                account_id="acc-ai",
                remote_endpoint_id="gpu-a100-hm-80g-001",
                candidate_models=[
                    "org/Qwen3.8-27B-Abliterated-GGUF",
                    "org/Qwen3.5-122B-A10B-Uncensored-GGUF",
                ],
                target_context_length=131_072,
                parallel_slots=1,
                kv_cache_type="q8_0",
            ),
            transport=hf_transport,
        )
        assert plan80.hardware_summary["usable_vram_gb"] == 79.0
        assert plan80.hardware_summary["probed_live"] is True
        by_model_80 = {c.model_name: c for c in plan80.candidates}
        c27_80 = by_model_80["org/Qwen3.8-27B-Abliterated-GGUF"]
        assert c27_80.fit_status in ("compatible", "warning")
        assert c27_80.recommended_quant == "Q8_0"  # prefers practical Q8_0 over BF16
        assert c27_80.meets_target_context is True
        assert c27_80.recommended_max_model_len == 131_072
        assert c27_80.ready_create_payload is not None
        assert c27_80.ready_create_payload["model_file"] == "Qwen3.8-27B-Q8_0.gguf"

        c122_80 = by_model_80["org/Qwen3.5-122B-A10B-Uncensored-GGUF"]
        assert c122_80.fit_status in ("compatible", "warning")
        assert c122_80.recommended_quant == "Q4_K_M"
        assert c122_80.meets_target_context is True
        assert c122_80.disk_fit is True

        # 3. Probe 40GB A100 -> measured usable_vram_gb=39.0 overrides nominal 79.0 GiB!
        plan40 = await mgr.plan_endpoint_for_hardware(
            EndpointHardwarePlanRequest(
                account_id="acc-ai",
                remote_endpoint_id="gpu-a100-std-40g-002",
                probe_if_needed=True,
                candidate_models=[
                    "org/Qwen3.8-27B-Abliterated-GGUF",
                    "org/Qwen3.5-122B-A10B-Uncensored-GGUF",
                ],
                target_context_length=131_072,
                parallel_slots=1,
                kv_cache_type="q8_0",
            ),
            transport=hf_transport,
        )
        assert plan40.hardware_summary["usable_vram_gb"] == 39.0
        by_model_40 = {c.model_name: c for c in plan40.candidates}
        # 27B Q8_0 (27.05 + 4.0 KV + ~1.5 overhead = 32.55 < 39.0) STILL fits 128K!
        assert by_model_40["org/Qwen3.8-27B-Abliterated-GGUF"].fit_status in (
            "compatible",
            "warning",
        )
        assert by_model_40["org/Qwen3.8-27B-Abliterated-GGUF"].meets_target_context is True
        # 122B-A10B (60.76 GiB min) is cleanly rejected on measured 39.0 GiB A100!
        assert by_model_40["org/Qwen3.5-122B-A10B-Uncensored-GGUF"].fit_status == "incompatible"
        assert by_model_40["org/Qwen3.5-122B-A10B-Uncensored-GGUF"].ready_create_payload is None

        # 4. Low free_disk_gb (25 GiB) auto-selects Q4_K_M (15.4 GiB) instead of Q8_0 (27.05 GiB)
        plan_low_disk = await mgr.plan_endpoint_for_hardware(
            EndpointHardwarePlanRequest(
                accelerator="A100",
                usable_vram_gb=79.0,
                free_disk_gb=25.0,
                candidate_models=["org/Qwen3.8-27B-Abliterated-GGUF"],
                target_context_length=131_072,
                parallel_slots=1,
                kv_cache_type="q8_0",
            ),
            transport=hf_transport,
        )
        assert plan_low_disk.candidates[0].recommended_quant == "Q4_K_M"
        assert plan_low_disk.candidates[0].disk_fit is True

        # 5. Non-mock (Colab) ephemeral probe path adopts temp alias & ALWAYS detaches in finally
        orig_caps = mock.capabilities
        exec_calls: list[str] = []

        async def _fake_colab_exec(
            account_id: str,
            session_name: str,
            local_script: Path,
            *,
            job_id: str,
            timeout_seconds: int = 300,
            **_: Any,
        ) -> ExecResult:
            exec_calls.append(session_name)
            return ExecResult(
                returncode=0,
                stdout=(
                    'HW_PROBE_JSON:{"gpu_name":"NVIDIA L4","gpu_count":1,'
                    '"vram_total_mb":23034,"vram_used_mb":0,"vram_free_mb":23034,'
                    '"system_ram_total_mb":54272,"system_ram_available_mb":51000,'
                    '"free_disk_gb":198.5,"compute_capability":"8.9"}\n'
                ),
                stderr="",
            )

        mock.inject_external_session(
            "acc-ai", "gpu-l4-s-ephemeral-003", local_name=None, hardware="L4", shape="Standard"
        )
        monkeypatch.setattr(
            mock, "capabilities", lambda: dataclasses.replace(orig_caps(), name="colab")
        )
        monkeypatch.setattr(mock, "execute_script", _fake_colab_exec)
        before_adopt = len(mock.adopt_calls)
        before_detach = len(mock.detach_calls)
        before_stop = len(mock.stop_calls)

        p_l4 = await mgr.probe_remote_session_hardware("acc-ai", "gpu-l4-s-ephemeral-003")
        assert p_l4.probed_live is True
        assert p_l4.gpu_name == "NVIDIA L4"
        assert p_l4.usable_vram_gb == 21.5
        assert p_l4.supports_fp8 is True
        assert len(exec_calls) == 1 and exec_calls[0].startswith("probe-")
        assert len(mock.adopt_calls) == before_adopt + 1
        assert len(mock.detach_calls) == before_detach + 1
        assert len(mock.stop_calls) == before_stop  # NEVER calls stop_runtime!
    finally:
        await mgr.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_api_hardware_probe_plan_create_get_adopt_and_rbac(
    tmp_path: Path,
) -> None:
    """End-to-end REST API test for AI hardware advisor flow + RBAC enforcement."""
    cfg = Settings(
        data_dir=tmp_path / "api_adv_data",
        provider_mode="mock",
        bootstrap_api_key="adm-adv-key",
    )
    app = create_app(cfg, start_scheduler=False)
    async with app.router.lifespan_context(app):
        services = app.state.services
        services._hf_transport = _make_mock_hf_transport()
        mock = services.providers.get("mock")
        mock.inject_external_session(
            "acc-api",
            "gpu-a100-hm-api-001",
            local_name=None,
            hardware="A100",
            shape="High-RAM",
            hardware_probe={
                "gpu_name": "NVIDIA A100-SXM4-80GB",
                "gpu_count": 1,
                "vram_total_mb": 81_920,
                "vram_used_mb": 0,
                "vram_free_mb": 81_920,
                "system_ram_total_mb": 171_100,
                "system_ram_available_mb": 166_000,
                "free_disk_gb": 220.0,
                "compute_capability": "8.0",
            },
        )
        await services.storage.create_account(account_id="acc-api", provider="colab", label="API")

        # Create a read-only key to verify RBAC on probe endpoint
        ro_resp = await services.create_api_key(
            CreateApiKeyRequest(name="ro-agent", scopes=["jobs:read"])
        )
        ro_headers = {"Authorization": f"Bearer {ro_resp.plaintext_key}"}
        adm_headers = {"Authorization": "Bearer adm-adv-key"}

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Read-only key cannot run active hardware probe (requires endpoints:manage)
            r_deny = await client.post(
                "/api/v1/accounts/acc-api/remote-sessions/gpu-a100-hm-api-001/probe",
                headers=ro_headers,
            )
            assert r_deny.status_code == 403

            # Admin / endpoints:manage probes live GPU
            r_probe = await client.post(
                "/api/v1/accounts/acc-api/remote-sessions/gpu-a100-hm-api-001/probe",
                headers=adm_headers,
            )
            assert r_probe.status_code == 200
            probe_data = r_probe.json()
            assert probe_data["gpu_name"] == "NVIDIA A100-SXM4-80GB"
            assert probe_data["usable_vram_gb"] == 79.0

            # Plan candidate models against probed session
            r_plan = await client.post(
                "/api/v1/endpoints/plan-for-hardware",
                headers=adm_headers,
                json={
                    "account_id": "acc-api",
                    "remote_endpoint_id": "gpu-a100-hm-api-001",
                    "candidate_models": ["org/Qwen3.8-27B-Abliterated-GGUF"],
                    "target_context_length": 131_072,
                    "parallel_slots": 1,
                    "kv_cache_type": "q8_0",
                },
            )
            assert r_plan.status_code == 200
            plan = r_plan.json()
            assert len(plan["candidates"]) == 1
            payload = plan["candidates"][0]["ready_create_payload"]
            assert payload is not None

            # Directly submit ready_create_payload to POST /api/v1/endpoints!
            r_create = await client.post(
                "/api/v1/endpoints", headers=adm_headers, json=payload
            )
            assert r_create.status_code == 201, r_create.text
            created = r_create.json()
            ep_id = created["id"]
            assert created["state"] == "sleeping"

            # Verify new GET /api/v1/endpoints/{endpoint_id} works (and 404s on missing)
            r_get = await client.get(f"/api/v1/endpoints/{ep_id}", headers=ro_headers)
            assert r_get.status_code == 200
            assert r_get.json()["id"] == ep_id
            r_missing = await client.get("/api/v1/endpoints/ep-does-not-exist", headers=ro_headers)
            assert r_missing.status_code == 404

            # Adopt browser VM, then detach_only preserves browser GPU
            r_adopt = await client.post(
                f"/api/v1/endpoints/{ep_id}/adopt",
                params={"wait": "true"},
                headers=adm_headers,
                json={"remote_endpoint_id": "gpu-a100-hm-api-001"},
            )
            assert r_adopt.status_code == 200
            assert r_adopt.json()["state"] == "warm"

            r_detach = await client.post(
                f"/api/v1/endpoints/{ep_id}/sleep",
                params={"detach_only": "true"},
                headers=adm_headers,
            )
            assert r_detach.status_code == 200
            assert r_detach.json()["state"] == "sleeping"
            assert len(mock.stop_calls) == 0


@pytest.mark.asyncio
async def test_mcp_endpoint_advisor_tools_cli_commands_and_skills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify new FastMCP 4 tools, non-blocking adopt/wake, CLI commands, and Skill files."""
    mcp = build_mcp_server(base_url="http://127.0.0.1:8000", api_key="test-key")
    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    expected_new = {
        "list_remote_sessions",
        "probe_remote_session_hardware",
        "preflight_endpoint",
        "plan_endpoint_for_hardware",
        "list_endpoints",
        "get_endpoint",
        "create_endpoint",
        "update_endpoint",
        "adopt_endpoint",
        "wake_endpoint",
        "sleep_endpoint",
        "get_endpoint_logs",
    }
    assert expected_new.issubset(tool_names)

    # Verify adopt_endpoint & wake_endpoint strictly forward wait=false and reject traversal
    captured: list[tuple[str, str, dict[str, Any] | None, dict[str, Any] | None]] = []

    async def _fake_api_call(
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        **_: Any,
    ) -> Any:
        captured.append((method, path, params, json_body))
        return {"ok": True, "data": {}}

    monkeypatch.setattr("gpu_boats.mcp_server._api_call", _fake_api_call)
    adopt_tool = await mcp.get_tool("adopt_endpoint")
    assert adopt_tool is not None
    await adopt_tool.run({"endpoint_id": "ep-test", "remote_endpoint_id": "gpu-a100-hm-001"})
    wake_tool = await mcp.get_tool("wake_endpoint")
    assert wake_tool is not None
    await wake_tool.run({"endpoint_id": "ep-test"})
    assert captured[0] == (
        "POST",
        "/api/v1/endpoints/ep-test/adopt",
        {"wait": "false"},
        {"remote_endpoint_id": "gpu-a100-hm-001"},
    )
    assert captured[1] == ("POST", "/api/v1/endpoints/ep-test/wake", {"wait": "false"}, None)

    probe_tool = await mcp.get_tool("probe_remote_session_hardware")
    assert probe_tool is not None
    with pytest.raises(ValueError, match="Invalid remote_endpoint_id"):
        await probe_tool.run({"account_id": "acc-1", "remote_endpoint_id": "../evil"})

    # Verify EndpointPreflightRequest honors usable_vram_gb & host_ram_gb validation
    pf_req = EndpointPreflightRequest(
        model_name="org/model",
        accelerator="A100",
        usable_vram_gb=39.0,
        host_ram_gb=80.0,
    )
    assert pf_req.usable_vram_gb == 39.0
    assert pf_req.host_ram_gb == 80.0

    # Verify CLI subcommands are wired up cleanly
    runner = CliRunner()
    assert "probe-session" in runner.invoke(cli_app, ["accounts", "--help"]).output
    ep_help = runner.invoke(cli_app, ["endpoints", "--help"]).output
    for cmd in ("show", "logs", "preflight", "plan"):
        assert cmd in ep_help


def test_ai_skills_frontmatter_and_core_workflows() -> None:
    """Verify both AI skills exist and document live hardware probe + planner + detach."""
    repo_root = Path(__file__).resolve().parent.parent
    advisor_skill = (repo_root / "skills" / "gpu-boats-deploy-advisor" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    operator_skill = (repo_root / "skills" / "gpu-boats-operator" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert "name: gpu-boats-deploy-advisor" in advisor_skill
    assert "probe_remote_session_hardware" in advisor_skill
    assert "plan_endpoint_for_hardware" in advisor_skill
    assert "detach_only=true" in advisor_skill
    assert "name: gpu-boats-operator" in operator_skill
    assert "probe_remote_session_hardware" in operator_skill

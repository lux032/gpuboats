"""API and CLI contract tests for single-account GPU fallback and hunting."""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from gpu_boats.app import create_app
from gpu_boats.cli import _parse_fallback_cli
from gpu_boats.config import Settings
from gpu_boats.providers.mock import MockProvider


def test_cli_parse_fallback_tiers() -> None:
    parsed = _parse_fallback_cli("L4, A100:high-mem, t4:hm, T4")
    assert parsed == [
        {"accelerator": "L4", "high_mem": False},
        {"accelerator": "A100", "high_mem": True},
        {"accelerator": "T4", "high_mem": True},
        {"accelerator": "T4", "high_mem": False},
    ]


@pytest.mark.asyncio
async def test_api_gpu_hunting_create_wake_patch_and_cancel(tmp_path: Path) -> None:
    admin_key = "gb_admin_hunting_test_0001"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    mock_prov = MockProvider(cfg.log_dir, unavailable_accelerators={"L4", "A100"})
    app = create_app(cfg, provider=mock_prov, start_scheduler=False)
    async with app.router.lifespan_context(app):
        app.state.services.endpoints._hunting_sleep_scale = 0.05

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="https://test",
            headers={"Authorization": f"Bearer {admin_key}"},
        ) as client:
            acc_res = await client.post(
                "/api/v1/accounts",
                json={"id": "acc-c1", "provider": "colab", "label": "Colab 1"},
            )
            assert acc_res.status_code == 201

            # Create image endpoint with fallback + hunting
            ep_res = await client.post(
                "/api/v1/endpoints",
                json={
                    "id": "studio-1",
                    "name": "Anime Studio",
                    "capability": "image",
                    "engine": "auto",
                    "account_id": "acc-c1",
                    "model_name": "wai-anima",
                    "accelerator": "L4",
                    "accelerator_fallback": [
                        {"accelerator": "L4", "high_mem": False},
                        {"accelerator": "A100", "high_mem": True},
                        {"accelerator": "T4", "high_mem": False},
                    ],
                    "hunting_config": {"enabled": True, "inter_tier_cooldown_seconds": 15},
                },
            )
            assert ep_res.status_code == 201, ep_res.text
            body = ep_res.json()
            assert body["engine"] == "comfyui"
            assert len(body["accelerator_fallback"]) == 3
            assert body["hunting_config"]["enabled"] is True

            # Wake falls back L4 -> A100 -> T4
            wake_res = await client.post("/api/v1/endpoints/studio-1/wake")
            assert wake_res.status_code == 200, wake_res.text
            woken = wake_res.json()
            assert woken["state"] == "warm"
            assert woken["active_accelerator"] == "T4"

            # Sleep and make T4 unavailable too to enter hunting state
            sleep_res = await client.post("/api/v1/endpoints/studio-1/sleep")
            assert sleep_res.status_code == 200
            mock_prov.unavailable_accelerators.add("T4")

            hunt_res = await client.post("/api/v1/endpoints/studio-1/wake")
            assert hunt_res.status_code == 200, hunt_res.text
            hunted = hunt_res.json()
            assert hunted["state"] == "hunting"
            assert hunted["hunting_attempts"] == 1

            # Runtime-bound PATCH rejected while hunting
            patch_res = await client.patch(
                "/api/v1/endpoints/studio-1",
                json={"hunting_config": {"enabled": False}},
            )
            assert patch_res.status_code == 409

            # Cancel hunting via sleep at 0 extra CU
            cancel_res = await client.post("/api/v1/endpoints/studio-1/sleep")
            assert cancel_res.status_code == 200
            assert cancel_res.json()["state"] == "sleeping"
            assert cancel_res.json()["pause_reason"] == "manual"
        await app.state.services.endpoints.wait_hunting_tasks()

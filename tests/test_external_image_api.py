"""Tests for External OpenAI-compatible Image API (/v1/*) and per-deploy random API key rotation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from urllib.parse import urlparse

import pytest
from httpx import ASGITransport, AsyncClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.image_presets import synthesize_deterministic_png
from gpu_boats.providers.mock import MockProvider


@pytest.mark.asyncio
async def test_external_image_api_random_key_on_deploy_and_e2e_flow(tmp_path: Path) -> None:
    admin_key = "gb_admin_ext_api_0001"
    data_dir = tmp_path / "data"
    run_root = tmp_path / "run"

    cfg = Settings(
        data_dir=data_dir,
        run_root=run_root,
        provider_mode="mock",
        bootstrap_api_key=admin_key,
        public_origin="https://gpubot.032.im",
    )
    mock_prov = MockProvider(cfg.log_dir)
    app = create_app(cfg, provider=mock_prov, start_scheduler=False)

    async with app.router.lifespan_context(app), AsyncClient(
        transport=ASGITransport(app=app),
        base_url="https://gpubot.032.im",
    ) as client:
        admin_hdr = {"Authorization": f"Bearer {admin_key}"}

        # 1. Boot automatically minted a random ephemeral key (masked unless reveal=true)
        masked = await client.get("/api/v1/media-studio/external-api", headers=admin_hdr)
        assert masked.status_code == 200, masked.text
        masked_body = masked.json()
        assert masked_body["enabled"] is True
        assert masked_body["rotate_on_deploy"] is True
        assert masked_body["key_active"] is True
        assert masked_body["plaintext_key"] is None
        assert masked_body["base_url"] == "https://gpubot.032.im/v1"
        assert masked_body["rotation_reason"] == "service_boot"

        revealed = await client.get(
            "/api/v1/media-studio/external-api?reveal=true", headers=admin_hdr
        )
        assert revealed.status_code == 200
        boot_key = revealed.json()["plaintext_key"]
        assert isinstance(boot_key, str) and boot_key.startswith("gb_")

        # 2. Unauthenticated / cookie-less request to /v1/models fails with 401
        no_auth = await client.get("/v1/models")
        assert no_auth.status_code == 401

        # 3. Least-privilege check: ephemeral key can read /v1/models & /v1/images/status
        #    but CANNOT manage external API or accounts
        ext_hdr = {"Authorization": f"Bearer {boot_key}"}
        models_resp = await client.get("/v1/models", headers=ext_hdr)
        assert models_resp.status_code == 200, models_resp.text
        assert models_resp.json()["object"] == "list"
        assert any(m["id"] == "minimax-h3-image" for m in models_resp.json()["data"])

        status_resp = await client.get("/v1/images/status", headers=ext_hdr)
        assert status_resp.status_code == 200
        assert status_resp.json()["configured"] is False
        assert status_resp.json()["ready"] is False

        # Ephemeral studio key is strictly isolated to /v1/* and rejected on /api/v1/*
        forbidden_mgmt = await client.get("/api/v1/media-studio/external-api", headers=ext_hdr)
        assert forbidden_mgmt.status_code == 401
        forbidden_jobs = await client.get("/api/v1/jobs", headers=ext_hdr)
        assert forbidden_jobs.status_code == 401

        # 4. Provision Studio account & runtime, then wake -> fresh random key minted on GPU deploy
        acc = await client.post(
            "/api/v1/accounts",
            headers=admin_hdr,
            json={"id": "acc-ext", "provider": "mock", "label": "Mock GPU"},
        )
        assert acc.status_code == 201, acc.text

        rt_cfg = await client.put(
            "/api/v1/media-studio/runtime",
            headers=admin_hdr,
            json={
                "account_id": "acc-ext",
                "accelerator_fallback": [{"accelerator": "L4", "high_mem": True}],
                "prewarm_model_id": "minimax-h3-image",
            },
        )
        assert rt_cfg.status_code == 200, rt_cfg.text

        wake = await client.post("/api/v1/media-studio/runtime/wake", headers=admin_hdr)
        assert wake.status_code == 200, wake.text
        assert wake.json()["state"] == "warm"

        # Wait briefly for async on_state_change rotation task to finish
        warm_key: str | None = None
        for _ in range(30):
            st = await client.get(
                "/api/v1/media-studio/external-api?reveal=true", headers=admin_hdr
            )
            body = st.json()
            if body["rotation_reason"] == "runtime_warm" and body["plaintext_key"] != boot_key:
                warm_key = body["plaintext_key"]
                break
            await asyncio.sleep(0.05)
        assert warm_key is not None and warm_key != boot_key

        # Prior boot key is immediately revoked
        old_key_resp = await client.get("/v1/models", headers=ext_hdr)
        assert old_key_resp.status_code == 401

        warm_hdr = {"Authorization": f"Bearer {warm_key}"}
        warm_status = await client.get("/v1/images/status", headers=warm_hdr)
        assert warm_status.status_code == 200
        assert warm_status.json()["ready"] is True
        assert warm_status.json()["active_accelerator"] == "L4"

        # 5. Synchronous /v1/images/generations (omitting model uses studio default)
        gen = await client.post(
            "/v1/images/generations",
            headers=warm_hdr,
            json={
                "prompt": "Alpenglow mountain peaks mirrored in a calm alpine lake",
                "width": 512,
                "height": 512,
                "steps": 4,
                "response_format": "url",
            },
        )
        assert gen.status_code == 200, gen.text
        gen_body = gen.json()
        assert gen_body["preset_id"] == "minimax-h3-image"
        assert len(gen_body["data"]) == 1
        signed_url = gen_body["data"][0]["url"]
        assert signed_url.startswith("https://gpubot.032.im/v1/images/assets/")
        parsed = urlparse(signed_url)

        # Download via signed URL without Authorization header
        dl_signed = await client.get(f"{parsed.path}?{parsed.query}")
        assert dl_signed.status_code == 200
        assert dl_signed.headers["content-type"] in ("image/png", "image/webp")
        assert len(dl_signed.content) > 64

        # Download via Bearer key without query signature
        dl_bearer = await client.get(parsed.path, headers=warm_hdr)
        assert dl_bearer.status_code == 200
        assert dl_bearer.content == dl_signed.content

        # Generated image is visible to admin in Web Studio Gallery
        gallery = await client.get("/api/v1/image-studio/generations", headers=admin_hdr)
        assert gallery.status_code == 200
        assert any(g["id"] == gen_body["generation_id"] for g in gallery.json())

        # 6. Synchronous /v1/images/edits with multipart reference image
        ref_png = synthesize_deterministic_png(256, 256, prompt="ref-subject", seed=7)
        edit_resp = await client.post(
            "/v1/images/edits",
            headers=warm_hdr,
            data={"prompt": "Place <Picture 1> in neon Tokyo rain", "steps": "4"},
            files=[("images", ("ref.png", ref_png, "image/png"))],
        )
        assert edit_resp.status_code == 200, edit_resp.text
        assert edit_resp.json()["mode"] == "edit"
        assert edit_resp.json()["data"][0]["url"].startswith(
            "https://gpubot.032.im/v1/images/assets/"
        )

        # 7. Async /v1/images/tasks submit + poll
        task_sub = await client.post(
            "/v1/images/tasks",
            headers=warm_hdr,
            json={"prompt": "Async snow village under aurora", "width": 512, "height": 512},
        )
        assert task_sub.status_code == 202, task_sub.text
        task_id = task_sub.json()["id"]
        final_task = None
        for _ in range(60):
            poll = await client.get(f"/v1/images/tasks/{task_id}", headers=warm_hdr)
            assert poll.status_code == 200
            final_task = poll.json()
            if final_task["status"] in ("succeeded", "failed", "cancelled"):
                break
            await asyncio.sleep(0.05)
        assert final_task is not None and final_task["status"] == "succeeded"
        assert final_task["images"][0]["url"].startswith(
            "https://gpubot.032.im/v1/images/assets/"
        )

        # 8. Manual rotate revokes warm_key immediately
        rot = await client.post("/api/v1/media-studio/external-api/rotate", headers=admin_hdr)
        assert rot.status_code == 200
        manual_key = rot.json()["plaintext_key"]
        assert manual_key and manual_key != warm_key
        assert (await client.get("/v1/models", headers=warm_hdr)).status_code == 401
        assert (
            await client.get("/v1/models", headers={"Authorization": f"Bearer {manual_key}"})
        ).status_code == 200

        # 9. Enable revoke_on_sleep and sleep runtime -> key automatically revoked
        upd = await client.put(
            "/api/v1/media-studio/external-api",
            headers=admin_hdr,
            json={"revoke_on_sleep": True},
        )
        assert upd.status_code == 200
        slept = await client.post("/api/v1/media-studio/runtime/sleep", headers=admin_hdr)
        assert slept.status_code == 200
        for _ in range(30):
            st = await client.get("/api/v1/media-studio/external-api", headers=admin_hdr)
            if not st.json()["key_active"]:
                break
            await asyncio.sleep(0.05)
        assert (
            await client.get("/v1/models", headers={"Authorization": f"Bearer {manual_key}"})
        ).status_code == 401

        # 10. Disabling external API fails closed with 403 even for admin key on /v1/*
        dis = await client.put(
            "/api/v1/media-studio/external-api",
            headers=admin_hdr,
            json={"enabled": False, "revoke_on_sleep": False},
        )
        assert dis.status_code == 200
        assert dis.json()["enabled"] is False
        assert (await client.get("/v1/models", headers=admin_hdr)).status_code == 403

        # Re-enable so boot-rotation test below verifies container redeploy rotation
        reen = await client.put(
            "/api/v1/media-studio/external-api?reveal=true",
            headers=admin_hdr,
            json={"enabled": True, "rotate_on_deploy": True},
        )
        assert reen.status_code == 200
        pre_redeploy_key = reen.json()["plaintext_key"]
        assert pre_redeploy_key

    # 11. Simulated container redeploy against the same data_dir -> rotates to a fresh random key
    app2 = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app2.router.lifespan_context(app2), AsyncClient(
        transport=ASGITransport(app=app2),
        base_url="https://gpubot.032.im",
    ) as client2:
        admin_hdr = {"Authorization": f"Bearer {admin_key}"}
        after = await client2.get(
            "/api/v1/media-studio/external-api?reveal=true", headers=admin_hdr
        )
        assert after.status_code == 200
        post_redeploy_key = after.json()["plaintext_key"]
        assert post_redeploy_key and post_redeploy_key != pre_redeploy_key
        assert after.json()["rotation_reason"] == "service_boot"
        assert (
            await client2.get(
                "/v1/models", headers={"Authorization": f"Bearer {pre_redeploy_key}"}
            )
        ).status_code == 401
        assert (
            await client2.get(
                "/v1/models", headers={"Authorization": f"Bearer {post_redeploy_key}"}
            )
        ).status_code == 200

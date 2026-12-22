"""End-to-end API tests for Image Studio, OpenAI image routes, and persistent gallery."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.image_presets import synthesize_deterministic_png
from gpu_boats.providers.mock import MockProvider


@pytest.mark.asyncio
async def test_image_studio_full_lifecycle_and_persistent_gallery(tmp_path: Path) -> None:
    admin_key = "gb_admin_img_studio_0001"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    mock_prov = MockProvider(cfg.log_dir)
    app = create_app(cfg, provider=mock_prov, start_scheduler=False)

    async with app.router.lifespan_context(app):
        app.state.services.endpoints._hunting_sleep_scale = 0.05
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="https://test",
            headers={"Authorization": f"Bearer {admin_key}"},
        ) as client:
            # 1. List curated presets (including MiniMax H3-Image and MOSS-Image SFT)
            presets_res = await client.get("/api/v1/image-presets")
            assert presets_res.status_code == 200
            preset_ids = [p["id"] for p in presets_res.json()]
            assert preset_ids == [
                "wai-anima",
                "anima-turbo",
                "wai-illustrious",
                "qwen-image-2.1",
                "minimax-h3-image",
                "moss-image-sft",
            ]

            # 2. Register account and create image endpoint
            assert (
                await client.post(
                    "/api/v1/accounts",
                    json={"id": "acc-img", "provider": "colab", "label": "Colab Img"},
                )
            ).status_code == 201
            ep_res = await client.post(
                "/api/v1/endpoints",
                json={
                    "id": "my-studio",
                    "name": "My Anime Studio",
                    "capability": "image",
                    "engine": "auto",
                    "account_id": "acc-img",
                    "model_name": "wai-anima",
                    "accelerator": "L4",
                    "accelerator_fallback": [
                        {"accelerator": "L4", "high_mem": False},
                        {"accelerator": "T4", "high_mem": False},
                    ],
                    "hunting_config": {"enabled": True},
                },
            )
            assert ep_res.status_code == 201

            # 3. OpenAI-compatible txt2img (auto-wakes, batch=2, b64_json)
            gen_res = await client.post(
                "/api/v1/endpoints/my-studio/images/generations",
                json={
                    "model": "wai-anima",
                    "prompt": "1girl, kita ikuyo, sunset street",
                    "n": 2,
                    "size": "896x1152",
                    "seed": 100,
                    "response_format": "b64_json",
                },
            )
            assert gen_res.status_code == 200, gen_res.text
            gen_body = gen_res.json()
            assert gen_body["preset_id"] == "wai-anima"
            assert gen_body["seeds"] == [100, 101]
            assert len(gen_body["data"]) == 2
            decoded_png = base64.b64decode(gen_body["data"][0]["b64_json"])
            assert decoded_png[:8] == b"\x89PNG\r\n\x1a\n"
            gen_id = gen_body["generation_id"]

            # 4. Hot-swap to qwen-image-2.1 instruction edit on the SAME warm runtime
            ref_png = synthesize_deterministic_png(128, 128, prompt="ref", seed=7)
            edit_res = await client.post(
                "/api/v1/endpoints/my-studio/images/edits",
                files={"image": ("ref.png", ref_png, "image/png")},
                data={
                    "model": "qwen-image-2.1",
                    "mode": "edit",
                    "prompt": "change school uniform to black leather jacket",
                    "n": "1",
                    "size": "1024x1024",
                },
            )
            assert edit_res.status_code == 200, edit_res.text
            edit_body = edit_res.json()
            assert edit_body["mode"] == "edit"
            assert edit_body["preset_id"] == "qwen-image-2.1"
            signed_url = edit_body["data"][0]["url"]
            assert "/api/v1/image-studio/generations/" in signed_url
            assert "exp=" in signed_url and "sig=" in signed_url
            # Verify signed URL works without Authorization header (OpenAI SDK friendly)
            rel_signed = signed_url.split("/api/v1/", 1)[1]
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="https://test"
            ) as anon:
                signed_dl = await anon.get(f"/api/v1/{rel_signed}")
                assert signed_dl.status_code == 200
                assert signed_dl.content[:8] == b"\x89PNG\r\n\x1a\n"
                assert "Authorization" in signed_dl.headers.get("vary", "")
                assert "Cookie" in signed_dl.headers.get("vary", "")

            # 5. Reject edit mode on wai-anima (422) and invalid non-image payload (400)
            bad_mode = await client.post(
                "/api/v1/endpoints/my-studio/images/edits",
                files={"image": ("ref.png", ref_png, "image/png")},
                data={"model": "wai-anima", "mode": "edit", "prompt": "edit"},
            )
            assert bad_mode.status_code == 422

            bad_file = await client.post(
                "/api/v1/endpoints/my-studio/images/edits",
                files={"image": ("evil.txt", b"not-a-png", "text/plain")},
                data={"model": "wai-anima", "mode": "img2img", "prompt": "redraw"},
            )
            assert bad_file.status_code == 400

            # 6. Sleep GPU to 0 CU -> verify gallery & PNG downloads STILL work!
            assert (await client.post("/api/v1/endpoints/my-studio/sleep")).status_code == 200

            gal_res = await client.get("/api/v1/image-studio/generations?endpoint_id=my-studio")
            assert gal_res.status_code == 200
            gal = gal_res.json()
            assert len(gal) == 2

            img_res = await client.get(f"/api/v1/image-studio/generations/{gen_id}/images/0")
            assert img_res.status_code == 200
            assert img_res.headers["content-type"] == "image/png"
            assert img_res.headers["x-content-type-options"] == "nosniff"
            assert img_res.content[:8] == b"\x89PNG\r\n\x1a\n"

            # 7. Delete gallery record removes both DB row and stored PNG object
            del_res = await client.delete(f"/api/v1/image-studio/generations/{gen_id}")
            assert del_res.status_code == 204
            assert (
                await client.get(f"/api/v1/image-studio/generations/{gen_id}/images/0")
            ).status_code == 404

            # 8. While hunting, image generation returns 503 ENDPOINT_HUNTING + Retry-After
            mock_prov.unavailable_accelerators.update({"L4", "T4"})
            hunt_res = await client.post("/api/v1/endpoints/my-studio/wake")
            assert hunt_res.status_code == 200
            assert hunt_res.json()["state"] == "hunting"

            during_hunt = await client.post(
                "/api/v1/endpoints/my-studio/images/generations",
                json={"model": "wai-anima", "prompt": "blocked while hunting"},
            )
            assert during_hunt.status_code == 503
            assert during_hunt.headers.get("retry-after") == "30"
            assert during_hunt.json()["error_code"] == "ENDPOINT_HUNTING"

            await client.post("/api/v1/endpoints/my-studio/sleep")
        await app.state.services.endpoints.wait_hunting_tasks()

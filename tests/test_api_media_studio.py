"""End-to-end API tests for Media Studio models/LoRAs CRUD, multi-ref edits, and async tasks."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.image_presets import synthesize_deterministic_png
from gpu_boats.providers.mock import MockProvider


@pytest.mark.asyncio
async def test_media_studio_models_loras_and_async_tasks_e2e(tmp_path: Path) -> None:
    admin_key = "gb_admin_media_studio_0001"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    mock_prov = MockProvider(cfg.log_dir)
    app = create_app(cfg, provider=mock_prov, start_scheduler=False)

    async with app.router.lifespan_context(app), AsyncClient(
        transport=ASGITransport(app=app),
        base_url="https://test",
        headers={"Authorization": f"Bearer {admin_key}"},
    ) as client:
        # 1. Query merged catalog with accelerator hint (G4 Blackwell NVFP4)
        cat_g4 = await client.get("/api/v1/media-studio/models?accelerator=G4")
        assert cat_g4.status_code == 200
        h3_g4 = next(m for m in cat_g4.json() if m["id"] == "minimax-h3-image")
        assert h3_g4["accelerator_fit"] == "recommended"
        assert h3_g4["weights_gib"] < 30.0
        assert h3_g4["max_reference_images"] == 4

        cat_t4 = await client.get("/api/v1/media-studio/models?accelerator=T4")
        assert cat_t4.status_code == 200
        h3_t4 = next(m for m in cat_t4.json() if m["id"] == "minimax-h3-image")
        assert h3_t4["accelerator_fit"] == "incompatible"

        # 2. Register custom model + reject duplicate/builtin conflict + reject deleting builtin
        create_m = await client.post(
            "/api/v1/media-studio/models",
            json={
                "id": "custom-h3-art",
                "display_name": "Custom H3 Art",
                "family": "minimax_h3_image",
                "primary_repo_id": "artist/h3-art",
                "primary_repo_file": "h3_art_v1.safetensors",
                "size_gib": 19.5,
            },
        )
        assert create_m.status_code == 201, create_m.text
        assert create_m.json()["primary_subdir"] == "diffusion_models"

        dup_m = await client.post(
            "/api/v1/media-studio/models",
            json={
                "id": "wai-anima",
                "display_name": "Conflict",
                "family": "anima",
                "primary_repo_id": "a/b",
                "primary_repo_file": "x.safetensors",
            },
        )
        assert dup_m.status_code == 409

        del_builtin = await client.delete("/api/v1/media-studio/models/wai-anima")
        assert del_builtin.status_code == 400

        # Legacy /api/v1/image-presets also exposes newly registered custom model
        legacy = await client.get("/api/v1/image-presets")
        assert any(m["id"] == "custom-h3-art" for m in legacy.json())

        # 3. Register custom LoRAs (matching & mismatched families)
        lora_ok = await client.post(
            "/api/v1/media-studio/loras",
            json={
                "id": "h3-cinema",
                "display_name": "H3 Cinema",
                "family": "minimax_h3_image",
                "repo_id": "artist/h3-loras",
                "repo_file": "cinema.safetensors",
                "default_strength": 0.75,
            },
        )
        assert lora_ok.status_code == 201

        lora_sdxl = await client.post(
            "/api/v1/media-studio/loras",
            json={
                "id": "sdxl-comic",
                "display_name": "SDXL Comic",
                "family": "sdxl",
                "repo_id": "artist/sdxl-loras",
                "repo_file": "comic.safetensors",
            },
        )
        assert lora_sdxl.status_code == 201

        loras_h3 = await client.get("/api/v1/media-studio/loras?family=minimax_h3_image")
        assert [lr["id"] for lr in loras_h3.json()] == ["h3-cinema"]

        # 4. Create account + G4 media studio endpoint with custom hunting ladder
        assert (
            await client.post(
                "/api/v1/accounts",
                json={"id": "acc-g4", "provider": "colab", "label": "Colab G4"},
            )
        ).status_code == 201
        ep_res = await client.post(
            "/api/v1/endpoints",
            json={
                "id": "studio-g4",
                "name": "H3 Studio",
                "capability": "image",
                "engine": "comfyui",
                "account_id": "acc-g4",
                "model_name": "minimax-h3-image",
                "accelerator": "G4",
                "accelerator_fallback": [
                    {"accelerator": "G4", "high_mem": True},
                    {"accelerator": "H100", "high_mem": True},
                    {"accelerator": "A100", "high_mem": True},
                    {"accelerator": "L4", "high_mem": True},
                ],
                "hunting_config": {"enabled": True},
            },
        )
        assert ep_res.status_code == 201, ep_res.text

        # 5. Submit async multi-ref edit task (2 refs + matching LoRA) -> 202 -> poll succeeded
        ref1 = synthesize_deterministic_png(128, 128, prompt="r1", seed=1)
        ref2 = synthesize_deterministic_png(128, 128, prompt="r2", seed=2)
        task_res = await client.post(
            "/api/v1/endpoints/studio-g4/studio/tasks",
            files=[
                ("images", ("ref1.png", ref1, "image/png")),
                ("images", ("ref2.png", ref2, "image/png")),
            ],
            data={
                "model": "custom-h3-art",
                "mode": "edit",
                "prompt": "Blend <Picture 1> and <Picture 2>",
                "n": "1",
                "size": "1536x1536",
                "loras": json.dumps([{"lora_id": "h3-cinema", "strength": 0.75}]),
            },
        )
        assert task_res.status_code == 202, task_res.text
        task_id = task_res.json()["id"]

        final_task = task_res.json()
        for _ in range(50):
            poll = await client.get(f"/api/v1/media-studio/tasks/{task_id}")
            assert poll.status_code == 200
            final_task = poll.json()
            if final_task["status"] in ("succeeded", "failed", "cancelled"):
                break
            await asyncio.sleep(0.05)

        assert final_task["status"] == "succeeded"
        assert final_task["generation_id"] is not None

        # 6. Cross-family LoRA rejected with 422 INVALID_LORA_CONFIG
        bad_lora = await client.post(
            "/api/v1/endpoints/studio-g4/studio/tasks",
            json={
                "model": "minimax-h3-image",
                "prompt": "test",
                "loras": [{"lora_id": "sdxl-comic", "strength": 0.8}],
            },
        )
        assert bad_lora.status_code == 422
        assert bad_lora.json()["error_code"] == "INVALID_LORA_CONFIG"

        # 7. >4 reference images rejected with 422 TOO_MANY_REFERENCE_IMAGES
        too_many = await client.post(
            "/api/v1/endpoints/studio-g4/images/edits",
            files=[("images", (f"r{i}.png", ref1, "image/png")) for i in range(5)],
            data={"model": "minimax-h3-image", "mode": "edit", "prompt": "too many"},
        )
        assert too_many.status_code == 422
        assert too_many.json()["error_code"] == "TOO_MANY_REFERENCE_IMAGES"

        # 8. OpenAI-compatible multi-ref /images/edits with LoRA works directly
        sync_edit = await client.post(
            "/api/v1/endpoints/studio-g4/images/edits",
            files=[
                ("images", ("ref1.png", ref1, "image/png")),
                ("images", ("ref2.png", ref2, "image/png")),
            ],
            data={
                "model": "minimax-h3-image",
                "mode": "edit",
                "prompt": "Edit <Picture 1> with style of <Picture 2>",
                "loras": json.dumps([{"lora_id": "h3-cinema", "strength": 0.6}]),
            },
        )
        assert sync_edit.status_code == 200, sync_edit.text
        assert sync_edit.json()["preset_id"] == "minimax-h3-image"

        # 9. Non-privileged API key cannot create/delete custom models (403)
        key_res = await client.post(
            "/api/v1/api-keys",
            json={"name": "invoker-only", "scopes": ["jobs:read", "endpoints:invoke"]},
        )
        assert key_res.status_code == 201
        member_key = key_res.json()["plaintext_key"]
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="https://test",
            headers={"Authorization": f"Bearer {member_key}"},
        ) as member_client:
            forbid = await member_client.post(
                "/api/v1/media-studio/models",
                json={
                    "id": "unauth-model",
                    "display_name": "No",
                    "family": "sdxl",
                    "primary_repo_id": "a/b",
                    "primary_repo_file": "x.safetensors",
                },
            )
            assert forbid.status_code == 403

        # 10. Verify multipart strict bounds, txt2img+files rejection, active_only query,
        # JSON LoRA error code mapping, and JSON 2 MiB body cap on /studio/tasks
        bad_n = await client.post(
            "/api/v1/endpoints/studio-g4/studio/tasks",
            files=[("images", ("ref1.png", ref1, "image/png"))],
            data={"model": "minimax-h3-image", "mode": "edit", "prompt": "hi", "n": "100"},
        )
        assert bad_n.status_code == 422

        bad_denoise = await client.post(
            "/api/v1/endpoints/studio-g4/studio/tasks",
            files=[("images", ("ref1.png", ref1, "image/png"))],
            data={
                "model": "minimax-h3-image",
                "mode": "edit",
                "prompt": "hi",
                "denoise": "nan",
            },
        )
        assert bad_denoise.status_code == 422

        bad_txt2img_ref = await client.post(
            "/api/v1/endpoints/studio-g4/studio/tasks",
            files=[("images", ("ref1.png", ref1, "image/png"))],
            data={"model": "minimax-h3-image", "mode": "txt2img", "prompt": "hi"},
        )
        assert bad_txt2img_ref.status_code == 422

        bad_json_lora_count = await client.post(
            "/api/v1/endpoints/studio-g4/studio/tasks",
            json={
                "model": "minimax-h3-image",
                "prompt": "hi",
                "loras": [{"lora_id": f"l{i}", "strength": 0.5} for i in range(5)],
            },
        )
        assert bad_json_lora_count.status_code == 422
        assert bad_json_lora_count.json()["error_code"] == "INVALID_LORA_CONFIG"

        bad_sync_lora = await client.post(
            "/api/v1/endpoints/studio-g4/images/generations",
            json={
                "model": "minimax-h3-image",
                "prompt": "hi",
                "loras": [{"lora_id": "h3-cinema", "strength": 9.9}],
            },
        )
        assert bad_sync_lora.status_code == 422
        assert bad_sync_lora.json()["error_code"] == "INVALID_LORA_CONFIG"

        # Non-multipart JSON /studio/tasks must enforce standard 2 MiB JSON cap (413)
        oversized_json = json.dumps({"prompt": "x" * (2 * 1024 * 1024 + 4096)})
        big_json = await client.post(
            "/api/v1/endpoints/studio-g4/studio/tasks",
            content=oversized_json,
            headers={"Content-Type": "application/json"},
        )
        assert big_json.status_code == 413

        active_tasks_resp = await client.get(
            "/api/v1/media-studio/tasks?endpoint_id=studio-g4&active_only=true"
        )
        assert active_tasks_resp.status_code == 200
        assert active_tasks_resp.json() == []

        # 11. Clean up custom model and LoRA
        assert (await client.delete("/api/v1/media-studio/models/custom-h3-art")).status_code == 204
        assert (await client.delete("/api/v1/media-studio/loras/h3-cinema")).status_code == 204


@pytest.mark.asyncio
async def test_decoupled_studio_runtime_h3_a100_l4_preflight_and_schedule_api(
    tmp_path: Path,
) -> None:
    from gpu_boats.estimator import preflight_endpoint_model
    from gpu_boats.models import EndpointPreflightRequest

    # 1. Verify exact user screenshot bug is fixed: H3-Image on G4/H100/A100/L4 has 0 blockers
    for acc in ("G4", "H100", "A100", "L4"):
        pf = await preflight_endpoint_model(
            EndpointPreflightRequest(
                model_name="minimax-h3-image",
                capability="image",
                accelerator=acc,
                high_mem=True,
                engine="comfyui",
            )
        )
        assert pf.blockers == [], f"Unexpected blocker on {acc}: {pf.blockers}"
        assert pf.risks == [], f"Unexpected risk on {acc}: {pf.risks}"

    pf_t4 = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="minimax-h3-image",
            capability="image",
            accelerator="T4",
            engine="comfyui",
        )
    )
    assert pf_t4.status == "incompatible"
    assert any(b.code == "OOM" for b in pf_t4.blockers)

    # 2. End-to-end decoupled /api/v1/media-studio/runtime + extended idle TTL + SGT/JST schedule
    admin_key = "gb_admin_decoupled_studio_01"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)

    async with app.router.lifespan_context(app), AsyncClient(
        transport=ASGITransport(app=app),
        base_url="https://test",
        headers={"Authorization": f"Bearer {admin_key}"},
    ) as client:
        assert (
            await client.post(
                "/api/v1/accounts",
                json={"id": "acc-5x", "provider": "colab", "label": "Colab 5x"},
            )
        ).status_code == 201

        rt0 = await client.get("/api/v1/media-studio/runtime")
        assert rt0.status_code == 200
        assert rt0.json()["configured"] is False

        # Save decoupled studio runtime with 12h idle TTL + Tokyo JST schedule
        rt_put = await client.put(
            "/api/v1/media-studio/runtime",
            json={
                "account_id": "acc-5x",
                "accelerator_fallback": [
                    {"accelerator": "G4", "high_mem": True},
                    {"accelerator": "H100", "high_mem": True},
                    {"accelerator": "A100", "high_mem": True},
                    {"accelerator": "L4", "high_mem": True},
                ],
                "hunting_config": {"enabled": True, "max_duration_seconds": 3600},
                "max_daily_cu": 100.0,
                "idle_ttl_seconds": 43200,
                "schedule_config": {
                    "enabled": True,
                    "timezone": "Asia/Tokyo",
                    "repeat": "daily",
                    "time_hhmm": "07:30",
                    "behavior": "hunt",
                },
                "prewarm_model_id": "minimax-h3-image",
                "prewarm_load_vram": True,
            },
        )
        assert rt_put.status_code == 200, rt_put.text
        rt_body = rt_put.json()
        assert rt_body["configured"] is True
        assert rt_body["idle_ttl_seconds"] == 43200
        assert rt_body["schedule_config"]["timezone"] == "Asia/Tokyo"
        assert "JST" in (rt_body["next_schedule_label"] or "")
        assert rt_body["prewarm_model_id"] == "minimax-h3-image"
        assert rt_body["prewarm_load_vram"] is True

        # Reject unknown prewarm model id cleanly with 422
        bad_pw = await client.put(
            "/api/v1/media-studio/runtime",
            json={
                "account_id": "acc-5x",
                "accelerator_fallback": [{"accelerator": "G4", "high_mem": True}],
                "hunting_config": {"enabled": True, "max_duration_seconds": 3600},
                "max_daily_cu": 100.0,
                "idle_ttl_seconds": 7200,
                "prewarm_model_id": "nonexistent-model-xyz",
                "prewarm_load_vram": False,
            },
        )
        assert bad_pw.status_code == 422
        assert bad_pw.json()["error_code"] == "INVALID_PREWARM_MODEL"

        # Also accept idle_ttl_seconds=0 (manual / CU guardrail only) + Singapore SGT schedule
        rt_put2 = await client.put(
            "/api/v1/media-studio/runtime",
            json={
                "account_id": "acc-5x",
                "accelerator_fallback": [
                    {"accelerator": "G4", "high_mem": True},
                    {"accelerator": "A100", "high_mem": True},
                ],
                "hunting_config": {"enabled": True, "max_duration_seconds": 3600},
                "max_daily_cu": 100.0,
                "idle_ttl_seconds": 0,
                "schedule_config": {
                    "enabled": True,
                    "timezone": "Asia/Singapore",
                    "repeat": "weekdays",
                    "time_hhmm": "08:00",
                    "behavior": "hunt",
                },
            },
        )
        assert rt_put2.status_code == 200, rt_put2.text
        assert rt_put2.json()["idle_ttl_seconds"] == 0
        assert "SGT" in (rt_put2.json()["next_schedule_label"] or "")

        # Wake, submit decoupled task via /api/v1/media-studio/tasks, and sleep
        woke = await client.post("/api/v1/media-studio/runtime/wake")
        assert woke.status_code == 200, woke.text
        assert woke.json()["state"] == "warm"

        # /endpoints/{id}/models on ComfyUI runtime returns curated catalog
        rt_id = woke.json()["runtime_id"]
        models_resp = await client.get(f"/api/v1/endpoints/{rt_id}/models")
        assert models_resp.status_code == 200
        model_ids = [m["id"] for m in models_resp.json()["data"]]
        assert "minimax-h3-image" in model_ids

        sub = await client.post(
            "/api/v1/media-studio/tasks",
            json={"model": "minimax-h3-image", "prompt": "Darkroom neon lotus"},
        )
        assert sub.status_code == 202, sub.text
        tid = sub.json()["id"]
        for _ in range(50):
            poll = await client.get(f"/api/v1/media-studio/tasks/{tid}")
            if poll.json()["status"] in ("succeeded", "failed", "cancelled"):
                break
            await asyncio.sleep(0.05)
        assert poll.json()["status"] == "succeeded"

        slept = await client.post("/api/v1/media-studio/runtime/sleep")
        assert slept.status_code == 200
        assert slept.json()["state"] == "sleeping"


def _make_valid_safetensors_bytes() -> bytes:
    import json
    import struct

    header = json.dumps(
        {
            "__metadata__": {"format": "pt"},
            "lora_unet.weight": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]},
        }
    ).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00"


@pytest.mark.asyncio
async def test_multi_source_loras_upload_url_ssrf_and_remote_cache_parity(
    tmp_path: Path,
) -> None:
    from gpu_boats.endpoints import EndpointManager

    admin_key = "gb_admin_lora_multisource_01"
    settings = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
        altcha_enabled=False,
    )
    app = create_app(settings, provider=MockProvider(settings.log_dir), start_scheduler=False)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app),
            base_url="https://test",
            headers={"Authorization": f"Bearer {admin_key}"},
        ) as client,
    ):
        # 1) Reject HTML model detail page URL, credential-bearing URLs, bad ports, and SSRF URLs
        for bad_url in (
            "https://civarchive.com/models/3054468?modelVersionId=3516461",
            "http://example.com/lora.safetensors",
            "https://127.0.0.1/lora.safetensors",
            "https://169.254.169.254/latest/meta-data",
            "https://localhost/lora.safetensors",
            "https://civitai.com/api/download/models/3516461?token=secret123",
            "https://cdn.example.com/lora.safetensors?X-Amz-Signature=deadbeef",
            "https://example.com:99999/lora.safetensors",
            "https://example.com:notaport/lora.safetensors",
        ):
            r_bad = await client.post(
                "/api/v1/media-studio/loras",
                json={
                    "id": "bad-url-lora",
                    "display_name": "Bad URL",
                    "family": "sdxl",
                    "source_type": "url",
                    "source_url": bad_url,
                },
            )
            assert r_bad.status_code == 422, f"Expected 422 for {bad_url}, got {r_bad.status_code}"

        # 2) Register valid direct HTTPS URL LoRA
        r_url = await client.post(
            "/api/v1/media-studio/loras",
            json={
                "id": "civit-direct-lora",
                "display_name": "Civit Direct LoRA",
                "family": "sdxl",
                "source_type": "url",
                "source_url": "https://civitai.com/api/download/models/3516461",
                "filename": "cool_style.safetensors",
                "default_strength": 0.75,
            },
        )
        assert r_url.status_code == 201, r_url.text
        url_rec = r_url.json()
        assert url_rec["source_type"] == "url"
        assert url_rec["repo_id"] == "url/direct"
        assert url_rec["filename"] == "cool_style.safetensors"
        assert url_rec["source_url"] == "https://civitai.com/api/download/models/3516461"

        # 3) Reject fake/HTML, metadata-only, and truncated files disguised as .safetensors
        import json as _json
        import struct as _struct

        valid_st = _make_valid_safetensors_bytes()
        meta_only_hdr = _json.dumps({"__metadata__": {"format": "pt"}}).encode("utf-8")
        meta_only_st = _struct.pack("<Q", len(meta_only_hdr)) + meta_only_hdr
        truncated_st = valid_st[:-2]  # missing last 2 tensor payload bytes
        for bad_name, bad_payload in (
            ("fake.safetensors", b"<!DOCTYPE html><html><body>Cloudflare</body></html>"),
            ("meta_only.safetensors", meta_only_st),
            ("trunc.safetensors", truncated_st),
        ):
            r_bad_f = await client.post(
                "/api/v1/media-studio/loras/upload",
                data={
                    "id": "fake-html-lora",
                    "display_name": "Fake LoRA",
                    "family": "minimax_h3_image",
                },
                files={"file": (bad_name, bad_payload, "application/octet-stream")},
            )
            assert r_bad_f.status_code == 422, f"Expected 422 for {bad_name}: {r_bad_f.text}"

        # 4) Upload valid .safetensors LoRA
        r_up = await client.post(
            "/api/v1/media-studio/loras/upload",
            data={
                "id": "local-h3-lora",
                "display_name": "Local H3 LoRA",
                "family": "minimax_h3_image",
                "default_strength": "0.9",
            },
            files={"file": ("my_style.safetensors", valid_st, "application/octet-stream")},
        )
        assert r_up.status_code == 201, r_up.text
        up_rec = r_up.json()
        assert up_rec["source_type"] == "upload"
        assert up_rec["repo_id"] == "local/uploads"
        assert up_rec["filename"] == "my_style.safetensors"
        assert up_rec["object_key"] is not None
        stored_file = settings.data_dir / "media_loras" / up_rec["object_key"]
        assert stored_file.exists()

        # Duplicate upload with same ID returns 409 and MUST NOT unlink the winning file
        r_dup = await client.post(
            "/api/v1/media-studio/loras/upload",
            data={
                "id": "local-h3-lora",
                "display_name": "Duplicate LoRA",
                "family": "minimax_h3_image",
            },
            files={"file": ("my_style.safetensors", valid_st, "application/octet-stream")},
        )
        assert r_dup.status_code == 409
        assert stored_file.exists()

        # Verify remote cache filename helper matches worker formula
        cache_name = EndpointManager._remote_lora_cache_filename(
            up_rec["repo_id"], up_rec["repo_file"], up_rec["filename"]
        )
        assert cache_name.endswith("_my_style.safetensors")

        # 5) Delete uploaded LoRA atomically cleans up stored file on disk
        r_del = await client.delete("/api/v1/media-studio/loras/local-h3-lora")
        assert r_del.status_code == 204
        assert not stored_file.exists()

    # 6) Verify browser cookie-session + X-CSRF-Token multipart upload (allow_multipart=True)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app),
            base_url="https://test",
            headers={"Origin": "https://test", "Sec-Fetch-Site": "same-origin"},
        ) as cookie_client,
    ):
        setup_tok = (settings.data_dir / ".setup_token").read_text(encoding="utf-8").strip()
        r_setup = await cookie_client.post(
            "/api/v1/auth/setup",
            json={
                "setup_token": setup_tok,
                "username": "lora_admin",
                "display_name": "LoRA Admin",
                "password": "LoraAdminPass#2026!",
            },
        )
        assert r_setup.status_code == 201, r_setup.text
        csrf_tok = str(r_setup.json()["csrf_token"])
        r_cookie_up = await cookie_client.post(
            "/api/v1/media-studio/loras/upload",
            headers={"X-CSRF-Token": csrf_tok},
            data={
                "id": "cookie-h3-lora",
                "display_name": "Cookie H3 LoRA",
                "family": "minimax_h3_image",
            },
            files={"file": ("cookie_style.safetensors", valid_st, "application/octet-stream")},
        )
        assert r_cookie_up.status_code == 201, r_cookie_up.text
        assert r_cookie_up.json()["source_type"] == "upload"


@pytest.mark.asyncio
async def test_moss_image_sft_catalog_custom_assets_and_generation_api(tmp_path: Path) -> None:
    admin_key = "gb_admin_moss_studio_0001"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    mock_prov = MockProvider(cfg.log_dir)
    app = create_app(cfg, provider=mock_prov, start_scheduler=False)

    async with app.router.lifespan_context(app), AsyncClient(
        transport=ASGITransport(app=app),
        base_url="https://test",
        headers={"Authorization": f"Bearer {admin_key}"},
    ) as client:
        # 1. Both /media-studio/models and legacy /image-presets expose moss-image-sft
        cat_l4 = await client.get("/api/v1/media-studio/models?accelerator=L4")
        assert cat_l4.status_code == 200
        moss_l4 = next(m for m in cat_l4.json() if m["id"] == "moss-image-sft")
        assert moss_l4["family"] == "moss_image"
        assert moss_l4["source"] == "builtin"
        assert moss_l4["supported_modes"] == ["txt2img", "img2img"]
        assert moss_l4["default_width"] == 1024
        assert moss_l4["default_height"] == 1536
        assert moss_l4["min_gpu_tier"] == "L4"
        assert moss_l4["accelerator_fit"] == "recommended"
        assert moss_l4["weights_gib"] == pytest.approx(12.11, abs=0.02)
        assert "nsfw" not in moss_l4["default_negative_prompt"].lower()

        legacy = await client.get("/api/v1/image-presets?accelerator=T4")
        assert legacy.status_code == 200
        moss_t4 = next(m for m in legacy.json() if m["id"] == "moss-image-sft")
        assert moss_t4["accelerator_fit"] == "risky"

        # 2. Register custom moss_image model + LoRA
        cm = await client.post(
            "/api/v1/media-studio/models",
            json={
                "id": "moss-base-custom",
                "display_name": "MOSS Base Custom",
                "family": "moss_image",
                "primary_repo_id": "Comfy-Org/MOSS-Image",
                "primary_repo_file": "diffusion_models/moss_image_base_int8_convrot.safetensors",
                "size_gib": 5.04,
            },
        )
        assert cm.status_code == 201, cm.text
        assert cm.json()["min_gpu_tier"] == "L4"
        assert cm.json()["supported_modes"] == ["txt2img", "img2img"]

        cl = await client.post(
            "/api/v1/media-studio/loras",
            json={
                "id": "moss-asian-style",
                "display_name": "MOSS Asian Style",
                "family": "moss_image",
                "repo_id": "artist/moss-loras",
                "repo_file": "asian_style.safetensors",
                "default_strength": 0.75,
            },
        )
        assert cl.status_code == 201, cl.text

        # 3. Create L4 endpoint, run txt2img with LoRA, and verify unsupported edit rejected (422)
        assert (
            await client.post(
                "/api/v1/accounts",
                json={"id": "acc-l4", "provider": "colab", "label": "Colab L4"},
            )
        ).status_code == 201
        ep_res = await client.post(
            "/api/v1/endpoints",
            json={
                "id": "studio-moss",
                "name": "MOSS Studio",
                "capability": "image",
                "engine": "comfyui",
                "account_id": "acc-l4",
                "model_name": "moss-image-sft",
                "accelerator": "L4",
            },
        )
        assert ep_res.status_code == 201, ep_res.text

        gen = await client.post(
            "/api/v1/endpoints/studio-moss/images/generations",
            json={
                "model": "moss-image-sft",
                "prompt": "candid portrait of a Japanese woman, window light",
                "size": "1344x1792",
                "loras": [{"lora_id": "moss-asian-style", "strength": 0.75}],
            },
        )
        assert gen.status_code == 200, gen.text
        assert gen.json()["preset_id"] == "moss-image-sft"

        ref = synthesize_deterministic_png(128, 128, prompt="ref", seed=7)
        bad_edit = await client.post(
            "/api/v1/endpoints/studio-moss/images/edits",
            files=[("image", ("ref.png", ref, "image/png"))],
            data={"model": "moss-image-sft", "mode": "edit", "prompt": "edit outfit"},
        )
        assert bad_edit.status_code == 422
        assert bad_edit.json()["error_code"] == "UNSUPPORTED_IMAGE_MODE"



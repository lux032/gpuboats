"""Regression tests for Codex review remediation on Image Studio & GPU hunting."""

from __future__ import annotations

import asyncio
import struct
import zlib
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.endpoints import (
    _COMFYUI_PINNED_REF,
    EndpointError,
    EndpointManager,
    _build_comfyui_worker_script,
)
from gpu_boats.image_presets import (
    build_comfyui_api_workflow,
    synthesize_deterministic_png,
    validate_and_inspect_image_bytes,
)
from gpu_boats.models import (
    MAX_SAFE_SEED,
    AcceleratorTierSpec,
    AccountStatus,
    HuntingConfig,
    ImageGenerationAssetRecord,
    ImageGenerationRecord,
    ModelEndpointRecord,
    UpdateEndpointRequest,
    UpdateHuntingConfigRequest,
)
from gpu_boats.object_store import LocalArtifactStore
from gpu_boats.providers.base import ProviderCapacityError
from gpu_boats.providers.mock import MockProvider
from gpu_boats.providers.registry import ProviderRegistry
from gpu_boats.storage import Storage, now_ms


def _png_chunk(ctype: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)


def test_image_validation_rejects_forged_headers_and_animated_frames() -> None:
    # Exact dimensions preserved in mock PNG synthesis
    raw = synthesize_deterministic_png(896, 1152, prompt="exact-size", seed=123)
    fmt, w, h = validate_and_inspect_image_bytes(raw)
    assert (fmt, w, h) == ("png", 896, 1152)

    # 24-byte forged PNG header only (missing CRC/IDAT/IEND)
    forged_png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 64, 64)
    with pytest.raises(ValueError):
        validate_and_inspect_image_bytes(forged_png)

    # Animated PNG (acTL chunk) rejected
    ihdr = struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00" * (4 * (1 + 4 * 3)))
    apng = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"acTL", struct.pack(">II", 2, 0))
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    with pytest.raises(ValueError, match="Animated PNG"):
        validate_and_inspect_image_bytes(apng)

    # Animated WebP (VP8X animation flag 0x02) rejected
    vp8x_payload = bytes([0x02, 0, 0, 0]) + (63).to_bytes(3, "little") + (63).to_bytes(3, "little")
    riff_body = b"WEBP" + b"VP8X" + struct.pack("<I", len(vp8x_payload)) + vp8x_payload
    anim_webp = b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body
    with pytest.raises(ValueError, match="Animated WebP"):
        validate_and_inspect_image_bytes(anim_webp)


def test_comfyui_worker_and_workflows_v049_hardening() -> None:
    assert _COMFYUI_PINNED_REF == "v0.49.0"

    # Anima uses cosmos CLIPLoader type + EmptySD3LatentImage + ImageScale for img2img
    anima_t2i = build_comfyui_api_workflow("wai-anima", mode="txt2img", prompt="1girl")
    assert anima_t2i["2"]["inputs"]["type"] == "cosmos"
    assert anima_t2i["6"]["class_type"] == "EmptySD3LatentImage"

    anima_i2i = build_comfyui_api_workflow(
        "wai-anima",
        mode="img2img",
        prompt="1girl",
        width=896,
        height=1152,
        input_image_name="ref.png",
    )
    assert anima_i2i["12"]["class_type"] == "ImageScale"
    assert anima_i2i["12"]["inputs"]["width"] == 896
    assert anima_i2i["12"]["inputs"]["height"] == 1152
    assert anima_i2i["11"]["inputs"]["pixels"] == ["12", 0]

    sdxl_i2i = build_comfyui_api_workflow(
        "wai-illustrious",
        mode="img2img",
        prompt="1girl",
        width=832,
        height=1216,
        input_image_name="ref.png",
    )
    assert sdxl_i2i["12"]["class_type"] == "ImageScale"
    assert sdxl_i2i["11"]["inputs"]["pixels"] == ["12", 0]

    ep = ModelEndpointRecord(
        id="img-hardened",
        name="Hardened Studio",
        capability="image",
        engine="comfyui",
        account_id="acc-1",
        model_name="wai-anima",
        accelerator="T4",
        created_at=1,
        updated_at=1,
    )
    script = _build_comfyui_worker_script(ep)
    assert "v0.49.0" in script
    assert "--disable-all-custom-nodes" in script
    assert ".gpuboats_comfyui" in script
    assert ".gpuboats_hf_cache" in script
    assert "signal.SIGTERM" in script
    assert "_validate_comfyui_nodes" in script
    assert "/v1/image/cleanup" in script
    assert "ImageScale" in script
    assert "clip_type = 'minimax'" in script
    assert "clip_type = 'qwen_image'" in script
    assert "clip_type = 'cosmos'" in script


@pytest.mark.asyncio
async def test_scoped_api_key_gallery_ownership_and_tombstone_deletion(tmp_path: Path) -> None:
    admin_key = "gb_admin_scope_test_0001"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)

    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="https://test",
            headers={"Authorization": f"Bearer {admin_key}"},
        ) as admin:
            assert (
                await admin.post(
                    "/api/v1/accounts",
                    json={"id": "acc-s", "provider": "colab", "label": "Colab"},
                )
            ).status_code == 201
            assert (
                await admin.post(
                    "/api/v1/endpoints",
                    json={
                        "id": "ep-s",
                        "name": "Studio",
                        "capability": "image",
                        "engine": "comfyui",
                        "account_id": "acc-s",
                        "model_name": "wai-anima",
                        "accelerator": "L4",
                    },
                )
            ).status_code == 201

            # Create two distinct non-admin scoped API keys
            k1_res = await admin.post(
                "/api/v1/api-keys",
                json={"name": "key-a", "scopes": ["jobs:read", "endpoints:invoke"]},
            )
            k2_res = await admin.post(
                "/api/v1/api-keys",
                json={"name": "key-b", "scopes": ["jobs:read", "endpoints:invoke"]},
            )
            key_a = k1_res.json()["plaintext_key"]
            key_b = k2_res.json()["plaintext_key"]

            # Also insert an ownerless generation directly to verify deny-by-default for non-admins
            ownerless_png = synthesize_deterministic_png(256, 256, prompt="ownerless", seed=1)
            await app.state.services.artifact_store.put_bytes(
                "image-studio/ep-s/gen-ownerless/0.png", ownerless_png
            )
            await app.state.services.storage.create_image_generation(
                ImageGenerationRecord(
                    id="gen-ownerless",
                    endpoint_id="ep-s",
                    owner_id=None,
                    preset_id="wai-anima",
                    mode="txt2img",
                    prompt="ownerless secret",
                    width=256,
                    height=256,
                    steps=10,
                    cfg=4.5,
                    images=[
                        ImageGenerationAssetRecord(
                            index=0,
                            object_key="image-studio/ep-s/gen-ownerless/0.png",
                            sha256="0" * 64,
                            size_bytes=len(ownerless_png),
                            width=256,
                            height=256,
                            seed=1,
                            url="/api/v1/image-studio/generations/gen-ownerless/images/0",
                        )
                    ],
                    created_at=now_ms(),
                )
            )

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="https://test",
            headers={"Authorization": f"Bearer {key_a}"},
        ) as client_a, AsyncClient(
            transport=ASGITransport(app=app),
            base_url="https://test",
            headers={"Authorization": f"Bearer {key_b}"},
        ) as client_b:
            gen_a = await client_a.post(
                "/api/v1/endpoints/ep-s/images/generations",
                json={"model": "wai-anima", "prompt": "key A private art"},
            )
            assert gen_a.status_code == 200
            gen_a_id = gen_a.json()["generation_id"]

            # Key B cannot list, download, or delete Key A's generation or ownerless generation
            list_b = await client_b.get("/api/v1/image-studio/generations")
            assert list_b.status_code == 200
            assert list_b.json() == []

            assert (
                await client_b.get(f"/api/v1/image-studio/generations/{gen_a_id}/images/0")
            ).status_code == 403
            assert (
                await client_b.get("/api/v1/image-studio/generations/gen-ownerless/images/0")
            ).status_code == 403
            assert (
                await client_b.delete(f"/api/v1/image-studio/generations/{gen_a_id}")
            ).status_code == 403

            # Key A CAN list and read its own generation
            list_a = await client_a.get("/api/v1/image-studio/generations")
            assert [g["id"] for g in list_a.json()] == [gen_a_id]
            assert (
                await client_a.get(f"/api/v1/image-studio/generations/{gen_a_id}/images/0")
            ).status_code == 200

            # Simulate transient artifact_store delete failure -> 502 + tombstone retained
            orig_delete = app.state.services.artifact_store.delete

            async def _failing_delete(_key: str) -> None:
                raise RuntimeError("S3 unavailable")

            app.state.services.artifact_store.delete = _failing_delete  # type: ignore[method-assign]
            del_fail = await client_a.delete(f"/api/v1/image-studio/generations/{gen_a_id}")
            assert del_fail.status_code == 502
            assert del_fail.json()["error_code"] == "ARTIFACT_DELETE_FAILED"

            # Hidden immediately from gallery, tombstone preserved for retry
            assert (await client_a.get("/api/v1/image-studio/generations")).json() == []
            tombs = await app.state.services.storage.list_tombstoned_image_generations()
            assert [t.id for t in tombs] == [gen_a_id]

            # Restore delete & run reconcile -> object deleted and tombstone hard-removed
            app.state.services.artifact_store.delete = orig_delete  # type: ignore[method-assign]
            await app.state.services.endpoints.reap_stale_endpoints()
            assert await app.state.services.storage.list_tombstoned_image_generations() == []


@pytest.mark.asyncio
async def test_mock_image_lifecycle_is_strictly_zero_cu(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", run_root=tmp_path / "run", provider_mode="mock")
    store = Storage(tmp_path / "zero.db")
    await store.open()
    await store.create_account(account_id="acc-z", provider="colab", label="Zero")
    mock = MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
    reg = ProviderRegistry()
    reg.register("colab", mock)
    reg.register("mock", mock)
    art_store = LocalArtifactStore(tmp_path / "artifacts")
    mgr = EndpointManager(cfg, store, reg, artifact_store=art_store)
    try:
        ep = await store.create_endpoint(
            endpoint_id="img-zero",
            name="Zero Mock Image",
            capability="image",
            engine="comfyui",
            account_id="acc-z",
            model_name="wai-anima",
            model_revision=None,
            quantization="auto",
            accelerator="A100",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=0.05,  # Even tiny cap succeeds because mock image is 0 CU
        )
        woken = await mgr.wake(ep.id)
        assert woken.state == "warm"
        assert woken.daily_estimated_cu == 0.0

        from gpu_boats.models import EndpointImageGenerationRequest

        res = await mgr.invoke_image_generation(
            ep.id, EndpointImageGenerationRequest(model="wai-anima", prompt="sunset", n=2)
        )
        assert len(res.data) == 2

        # Simulate +1h idle accrual -> still 0.0 CU
        await mgr.reap_stale_endpoints(now=now_ms() + 3_600_000)
        slept = await mgr.sleep(ep.id)
        assert slept.state == "sleeping"
        assert slept.daily_estimated_cu == 0.0
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_ambiguous_create_failure_does_not_advance_to_next_tier(tmp_path: Path) -> None:
    class _AmbiguousTierProvider(MockProvider):
        async def create_runtime(
            self,
            account_id: str,
            session_name: str,
            accelerator: str,
            *,
            job_id: str,
            cancel_event: asyncio.Event | None = None,
            high_mem: bool = False,
            fast_fail: bool = False,
        ) -> str:
            self.create_calls.append(
                {"accelerator": accelerator.upper(), "session_name": session_name}
            )
            if accelerator.upper() == "L4":
                raise RuntimeError("colab new timed out waiting for assignment")
            return await super().create_runtime(
                account_id,
                session_name,
                accelerator,
                job_id=job_id,
                cancel_event=cancel_event,
                high_mem=high_mem,
                fast_fail=fast_fail,
            )

    cfg = Settings(data_dir=tmp_path / "data", run_root=tmp_path / "run", provider_mode="mock")
    store = Storage(tmp_path / "ambig.db")
    await store.open()
    await store.create_account(account_id="acc-a", provider="colab", label="Ambig")
    prov = _AmbiguousTierProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
    reg = ProviderRegistry()
    reg.register("colab", prov)
    mgr = EndpointManager(
        cfg,
        store,
        reg,
        absence_verify_attempts=1,
        absence_verify_delay=0.0,
    )
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-ambig",
            name="Ambiguous",
            capability="llm",
            engine="vllm",
            account_id="acc-a",
            model_name="Qwen/Qwen2.5-3B-Instruct",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            accelerator_fallback=[
                AcceleratorTierSpec(accelerator="L4"),
                AcceleratorTierSpec(accelerator="T4"),
            ],
            hunting_config=HuntingConfig(enabled=True),
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=10.0,
        )
        with pytest.raises(EndpointError):
            await mgr.wake(ep.id)
        # MUST NOT probe T4 after ambiguous L4 timeout, and MUST freeze account fail-closed
        assert [c["accelerator"] for c in prov.create_calls] == ["L4"]
        acc = await store.get_account("acc-a")
        assert acc is not None and acc.status == AccountStatus.FROZEN
        saved = await store.get_endpoint("ep-ambig")
        assert saved is not None and saved.session_name == prov.create_calls[0]["session_name"]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_monthly_budget_skips_expensive_tier_and_persists_session_name(
    tmp_path: Path,
) -> None:
    observed_db_sessions: list[tuple[str, str | None]] = []

    class _InspectingProvider(MockProvider):
        def __init__(self, log_dir: Path, storage: Storage) -> None:
            super().__init__(log_dir, create_delay=0.0, exec_delay=0.0)
            self._storage = storage

        async def create_runtime(
            self,
            account_id: str,
            session_name: str,
            accelerator: str,
            *,
            job_id: str,
            cancel_event: asyncio.Event | None = None,
            high_mem: bool = False,
            fast_fail: bool = False,
        ) -> str:
            ep_row = await self._storage.get_endpoint("ep-m")
            observed_db_sessions.append(
                (accelerator.upper(), ep_row.session_name if ep_row else None)
            )
            return await super().create_runtime(
                account_id,
                session_name,
                accelerator,
                job_id=job_id,
                cancel_event=cancel_event,
                high_mem=high_mem,
                fast_fail=fast_fail,
            )

    cfg = Settings(data_dir=tmp_path / "data", run_root=tmp_path / "run", provider_mode="mock")
    store = Storage(tmp_path / "monthly.db")
    await store.open()
    # Monthly cap 0.12 CU: A100 startup (~0.3923) exceeds monthly cap, T4 (~0.0653) fits!
    await store.create_account(
        account_id="acc-m", provider="colab", label="Monthly", max_monthly_cu=0.12
    )
    prov = _InspectingProvider(tmp_path / "logs", store)
    reg = ProviderRegistry()
    reg.register("colab", prov)
    mgr = EndpointManager(cfg, store, reg)
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-m",
            name="Monthly Skip",
            capability="llm",
            engine="vllm",
            account_id="acc-m",
            model_name="Qwen/Qwen2.5-3B-Instruct",
            model_revision=None,
            quantization="auto",
            accelerator="A100",
            accelerator_fallback=[
                AcceleratorTierSpec(accelerator="A100"),
                AcceleratorTierSpec(accelerator="T4"),
            ],
            hunting_config=HuntingConfig(enabled=False),
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=10.0,
        )
        woken = await mgr.wake(ep.id)
        assert woken.state == "warm"
        assert woken.active_accelerator == "T4"
        assert len(observed_db_sessions) == 1
        assert observed_db_sessions[0][0] == "T4"
        assert observed_db_sessions[0][1] == woken.session_name
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_hunting_deadline_bounds_long_backoff_and_partial_patch_preserves_policy(
    tmp_path: Path,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", run_root=tmp_path / "run", provider_mode="mock")
    store = Storage(tmp_path / "deadline.db")
    await store.open()
    await store.create_account(account_id="acc-d", provider="colab", label="Deadline")
    mock = MockProvider(
        tmp_path / "logs",
        create_delay=0.0,
        exec_delay=0.0,
        unavailable_accelerators={"L4"},
    )
    reg = ProviderRegistry()
    reg.register("colab", mock)
    mgr = EndpointManager(cfg, store, reg, hunting_sleep_scale=0.001)
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-dl",
            name="Deadline Bound",
            capability="llm",
            engine="vllm",
            account_id="acc-d",
            model_name="Qwen/Qwen2.5-3B-Instruct",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            hunting_config=HuntingConfig(
                enabled=True,
                inter_tier_cooldown_seconds=10,
                round_backoff_seconds=[3600],  # Much longer than max_duration_seconds=60!
                max_duration_seconds=60,
            ),
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=10.0,
        )
        # Round 1 misses -> enters hunting; with sleep_scale=0.001, 60s deadline is 0.06s
        # (NOT 3.6s for 3600s backoff!) and MUST NOT make a 2nd probe after deadline.
        hunted = await mgr.wake(ep.id)
        assert hunted.state == "hunting"
        await mgr.wait_hunting_tasks(timeout_seconds=1.5)
        final = await store.get_endpoint(ep.id)
        assert final is not None
        assert final.state == "sleeping"
        assert final.pause_reason == "hunt_timeout"
        assert len(mock.create_calls) == 1

        # Partial hunting_config PATCH preserves custom cooldown, backoff & max_duration
        patched = await mgr.update_endpoint(
            ep.id,
            UpdateEndpointRequest(hunting_config=UpdateHuntingConfigRequest(enabled=False)),
        )
        assert patched.hunting_config.enabled is False
        assert patched.hunting_config.inter_tier_cooldown_seconds == 10
        assert patched.hunting_config.round_backoff_seconds == [3600]
        assert patched.hunting_config.max_duration_seconds == 60
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_api_edit_validation_and_tier_compatibility_rejection(tmp_path: Path) -> None:
    admin_key = "gb_admin_val_0001"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app),
            base_url="https://test",
            headers={"Authorization": f"Bearer {admin_key}"},
        ) as client,
    ):
        assert (
            await client.post(
                "/api/v1/accounts",
                json={"id": "acc-v", "provider": "colab", "label": "Colab"},
            )
        ).status_code == 201

        # Reject CPU in image endpoint fallback ladder
        bad_cpu = await client.post(
            "/api/v1/endpoints",
            json={
                "id": "ep-bad-cpu",
                "name": "Bad CPU Img",
                "capability": "image",
                "engine": "comfyui",
                "account_id": "acc-v",
                "model_name": "wai-anima",
                "accelerator": "L4",
                "accelerator_fallback": [
                    {"accelerator": "L4"},
                    {"accelerator": "CPU"},
                ],
            },
        )
        assert bad_cpu.status_code == 422

        # Reject fp8 quantization on T4 fallback tier for LLM
        bad_quant = await client.post(
            "/api/v1/endpoints",
            json={
                "id": "ep-bad-q",
                "name": "Bad FP8 Fallback",
                "capability": "llm",
                "engine": "vllm",
                "account_id": "acc-v",
                "model_name": "Qwen/Qwen2.5-7B-Instruct",
                "quantization": "fp8",
                "accelerator": "L4",
                "accelerator_fallback": [
                    {"accelerator": "L4"},
                    {"accelerator": "T4"},
                ],
            },
        )
        assert bad_quant.status_code == 422

        # Create valid image endpoint to test multipart validation
        assert (
            await client.post(
                "/api/v1/endpoints",
                json={
                    "id": "ep-ok-img",
                    "name": "Valid Studio",
                    "capability": "image",
                    "engine": "comfyui",
                    "account_id": "acc-v",
                    "model_name": "wai-anima",
                    "accelerator": "L4",
                },
            )
        ).status_code == 201

        valid_png = synthesize_deterministic_png(128, 128, prompt="ok", seed=1)
        # Reject denoise < 0.1
        bad_denoise = await client.post(
            "/api/v1/endpoints/ep-ok-img/images/edits",
            files={"image": ("ok.png", valid_png, "image/png")},
            data={"prompt": "test", "denoise": "0.05"},
        )
        assert bad_denoise.status_code == 422

        # Reject invalid response_format
        bad_fmt = await client.post(
            "/api/v1/endpoints/ep-ok-img/images/edits",
            files={"image": ("ok.png", valid_png, "image/png")},
            data={"prompt": "test", "response_format": "png_raw"},
        )
        assert bad_fmt.status_code == 422

        # Reject seed > MAX_SAFE_SEED
        bad_seed = await client.post(
            "/api/v1/endpoints/ep-ok-img/images/generations",
            json={"model": "wai-anima", "prompt": "test", "seed": MAX_SAFE_SEED + 1},
        )
        assert bad_seed.status_code == 422


@pytest.mark.asyncio
async def test_provider_capacity_error_classification() -> None:
    from gpu_boats.endpoints import _is_transient_capacity_miss

    assert _is_transient_capacity_miss(ProviderCapacityError("busy", confirmed_no_runtime=True))
    assert not _is_transient_capacity_miss(
        ProviderCapacityError("busy", confirmed_no_runtime=False)
    )
    assert not _is_transient_capacity_miss(RuntimeError("colab new failed (1): unknown flag"))
    assert not _is_transient_capacity_miss(RuntimeError("no such file or directory"))

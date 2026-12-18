"""Tests for async Media Studio tasks, custom models/LoRAs, multi-ref edit, and T4 guard."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from gpu_boats.config import Settings
from gpu_boats.endpoints import (
    MAX_PENDING_MEDIA_TASKS_PER_ENDPOINT,
    EndpointError,
    EndpointManager,
)
from gpu_boats.image_presets import (
    build_custom_model_preset,
    evaluate_preset_accelerator_fit,
    synthesize_deterministic_png,
)
from gpu_boats.models import (
    CustomMediaLoraRecord,
    CustomMediaModelRecord,
    MediaLoraAttachment,
)
from gpu_boats.object_store import LocalArtifactStore
from gpu_boats.providers.mock import MockProvider
from gpu_boats.providers.registry import ProviderRegistry
from gpu_boats.storage import Storage, now_ms


async def _setup_manager(
    tmp_path: Path, *, accelerator: str = "G4"
) -> tuple[Storage, EndpointManager, str]:
    settings = Settings(data_dir=tmp_path / "data", provider_mode="mock")
    store = Storage(tmp_path / "db.sqlite")
    await store.open()
    await store.create_account(account_id="acc-mock", provider="mock", label="Mock")
    reg = ProviderRegistry()
    reg.register("mock", MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0))
    art_store = LocalArtifactStore(tmp_path / "artifacts")
    mgr = EndpointManager(settings, store, reg, artifact_store=art_store)
    ep = await store.create_endpoint(
        endpoint_id="ep-studio",
        name="Media Studio",
        capability="image",
        engine="comfyui",
        account_id="acc-mock",
        model_name="wai-anima",
        model_revision=None,
        quantization="auto",
        accelerator=accelerator,
        idle_ttl_seconds=300,
        max_session_seconds=3600,
        max_daily_cu=25.0,
    )
    return store, mgr, ep.id


@pytest.mark.asyncio
async def test_async_media_task_mock_multiref_h3_and_lora_lifecycle(tmp_path: Path) -> None:
    store, mgr, ep_id = await _setup_manager(tmp_path, accelerator="G4")
    try:
        ts = now_ms()
        await store.create_custom_media_model(
            CustomMediaModelRecord(
                id="my-h3-custom",
                display_name="My H3 Custom",
                family="minimax_h3_image",
                primary_repo_id="community/my-h3",
                primary_repo_file="my_h3.safetensors",
                primary_subdir="diffusion_models",
                primary_filename="my_h3.safetensors",
                size_gib=19.5,
                supported_modes=["txt2img", "edit"],
                defaults={"steps": 6, "cfg": 1.0},
                min_gpu_tier="L4",
                created_at=ts,
                updated_at=ts,
            )
        )
        await store.create_custom_media_lora(
            CustomMediaLoraRecord(
                id="h3-style",
                display_name="H3 Style",
                family="minimax_h3_image",
                repo_id="community/h3-loras",
                repo_file="h3_style.safetensors",
                filename="h3_style.safetensors",
                default_strength=0.7,
                created_at=ts,
                updated_at=ts,
            )
        )
        await store.create_custom_media_lora(
            CustomMediaLoraRecord(
                id="sdxl-only-lora",
                display_name="SDXL Only",
                family="sdxl",
                repo_id="community/sdxl-loras",
                repo_file="sdxl.safetensors",
                filename="sdxl.safetensors",
                created_at=ts,
                updated_at=ts,
            )
        )

        # Cross-family LoRA must be rejected with 422 INVALID_LORA_CONFIG
        with pytest.raises(EndpointError) as bad_lora:
            await mgr.submit_media_task(
                ep_id,
                mode="txt2img",
                model_or_preset="my-h3-custom",
                prompt="test",
                loras=[MediaLoraAttachment(lora_id="sdxl-only-lora", strength=0.8)],
            )
        assert bad_lora.value.status_code == 422
        assert bad_lora.value.error_code == "INVALID_LORA_CONFIG"

        # Valid multi-ref (2 images) edit with custom H3 model + matching LoRA
        ref1 = synthesize_deterministic_png(256, 256, prompt="ref1", seed=1)
        ref2 = synthesize_deterministic_png(256, 256, prompt="ref2", seed=2)
        task = await mgr.submit_media_task(
            ep_id,
            mode="edit",
            model_or_preset="my-h3-custom",
            prompt="Put <Picture 1> into <Picture 2>",
            n=2,
            loras=[MediaLoraAttachment(lora_id="h3-style", strength=0.7)],
            reference_images=[ref1, ref2],
            owner_id="usr_1",
        )
        assert task.status == "queued"

        # Wait for async consumer to complete
        final = task
        for _ in range(50):
            got = await mgr.get_media_task(task.id)
            assert got is not None
            final = got
            if final.status in ("succeeded", "failed", "cancelled"):
                break
            await asyncio.sleep(0.05)

        assert final.status == "succeeded"
        assert final.generation_id is not None
        assert final.active_accelerator == "G4"

        gen = await store.get_image_generation(final.generation_id)
        assert gen is not None
        assert gen.preset_id == "my-h3-custom"
        assert gen.mode == "edit"
        assert len(gen.images) == 2
        assert len(gen.reference_sha256s) == 2
        assert gen.loras == [{"lora_id": "h3-style", "display_name": "H3 Style", "strength": 0.7}]
    finally:
        await mgr.shutdown_media_consumers()
        await store.close()


@pytest.mark.asyncio
async def test_t4_blocks_minimax_h3_and_hunting_rejects_503(tmp_path: Path) -> None:
    store, mgr, ep_id = await _setup_manager(tmp_path, accelerator="T4")
    try:
        # Wake endpoint on T4 first
        await mgr.wake(ep_id)
        with pytest.raises(EndpointError) as exc:
            await mgr.submit_media_task(
                ep_id,
                mode="txt2img",
                model_or_preset="minimax-h3-image",
                prompt="fox",
            )
        assert exc.value.status_code == 422
        assert exc.value.error_code == "ACCELERATOR_INCOMPATIBLE_WITH_MODEL"

        # Put endpoint into hunting state -> submit_media_task must reject with 503
        await store.update_endpoint_state(ep_id, state="hunting")
        await store.update_endpoint_hunting_state(
            ep_id,
            hunting_started_at=now_ms(),
            hunting_attempts=1,
            next_hunt_at=now_ms() + 30_000,
            hunting_status_detail="Waiting for G4",
        )
        with pytest.raises(EndpointError) as hunt_exc:
            await mgr.submit_media_task(
                ep_id,
                mode="txt2img",
                model_or_preset="wai-anima",
                prompt="girl",
            )
        assert hunt_exc.value.status_code == 503
        assert hunt_exc.value.error_code == "ENDPOINT_HUNTING"
        assert hunt_exc.value.retry_after is not None
    finally:
        await mgr.shutdown_media_consumers()
        await store.close()


@pytest.mark.asyncio
async def test_cancel_queued_task_and_reconcile_startup(tmp_path: Path) -> None:
    store, mgr, ep_id = await _setup_manager(tmp_path, accelerator="G4")
    try:
        # Directly create a queued task in DB without consumer running and cancel it
        ts = now_ms()
        from gpu_boats.models import MediaGenerationTaskRecord

        queued = MediaGenerationTaskRecord(
            id="mtask-q1",
            endpoint_id=ep_id,
            preset_id="wai-anima",
            mode="txt2img",
            status="queued",
            prompt="waiting",
            created_at=ts,
            updated_at=ts,
        )
        await store.create_media_generation_task(queued)
        cancelled = await mgr.cancel_media_task("mtask-q1")
        assert cancelled.status == "cancelled"
        assert cancelled.finished_at is not None

        # Simulate orphaned running task before restart
        orphan = MediaGenerationTaskRecord(
            id="mtask-orphan",
            endpoint_id=ep_id,
            preset_id="minimax-h3-image",
            mode="txt2img",
            status="downloading",
            progress_stage="downloading",
            prompt="orphaned",
            created_at=ts,
            updated_at=ts,
        )
        await store.create_media_generation_task(orphan)
        count = await mgr.reconcile_startup_media_tasks()
        assert count == 1
        reconciled = await mgr.get_media_task("mtask-orphan")
        assert reconciled is not None
        assert reconciled.status == "failed"
        assert reconciled.error_code == "CONTROL_PLANE_RESTARTED"
    finally:
        await mgr.shutdown_media_consumers()
        await store.close()


@pytest.mark.asyncio
async def test_queue_cap_staged_refs_cleanup_and_active_only_query(tmp_path: Path) -> None:
    store, mgr, ep_id = await _setup_manager(tmp_path, accelerator="G4")
    try:
        from gpu_boats.models import MediaGenerationTaskRecord

        ts = now_ms()
        # Seed MAX_PENDING_MEDIA_TASKS_PER_ENDPOINT active rows directly -> next submit is 429
        for i in range(MAX_PENDING_MEDIA_TASKS_PER_ENDPOINT):
            await store.create_media_generation_task(
                MediaGenerationTaskRecord(
                    id=f"mtask-cap-{i}",
                    endpoint_id=ep_id,
                    preset_id="wai-anima",
                    mode="txt2img",
                    status="queued",
                    prompt=f"job {i}",
                    created_at=ts + i,
                    updated_at=ts + i,
                )
            )
        with pytest.raises(EndpointError) as cap_exc:
            await mgr.submit_media_task(
                ep_id,
                mode="txt2img",
                model_or_preset="wai-anima",
                prompt="overflow",
            )
        assert cap_exc.value.status_code == 429
        assert cap_exc.value.error_code == "QUEUE_FULL"

        # Add 15 newer terminal tasks and confirm active_only=True still returns all active ones
        for i in range(15):
            await store.create_media_generation_task(
                MediaGenerationTaskRecord(
                    id=f"mtask-done-{i}",
                    endpoint_id=ep_id,
                    preset_id="wai-anima",
                    mode="txt2img",
                    status="succeeded",
                    prompt=f"done {i}",
                    created_at=ts + 100 + i,
                    updated_at=ts + 100 + i,
                    finished_at=ts + 100 + i,
                )
            )
        active = await mgr.list_media_tasks(endpoint_id=ep_id, active_only=True, limit=50)
        assert len(active) == MAX_PENDING_MEDIA_TASKS_PER_ENDPOINT
        assert all(t.status == "queued" for t in active)

        # Cancel all seeded queued tasks, then verify staged reference files are cleaned up
        for i in range(MAX_PENDING_MEDIA_TASKS_PER_ENDPOINT):
            await mgr.cancel_media_task(f"mtask-cap-{i}")

        ref1 = synthesize_deterministic_png(128, 128, prompt="stage", seed=9)
        task = await mgr.submit_media_task(
            ep_id,
            mode="edit",
            model_or_preset="minimax-h3-image",
            prompt="Edit <Picture 1>",
            reference_images=[ref1],
        )
        # Wait for completion and verify staged ref folder is cleaned up
        for _ in range(50):
            got = await mgr.get_media_task(task.id)
            assert got is not None
            if got.status in ("succeeded", "failed", "cancelled"):
                break
            await asyncio.sleep(0.05)
        staged_dir = mgr.settings.data_dir / "staged_media_refs" / task.id
        assert not staged_dir.exists()

        # Reconcile also purges any orphaned staged_media_refs directories
        orphan_dir = mgr.settings.data_dir / "staged_media_refs" / "mtask-stale"
        orphan_dir.mkdir(parents=True, exist_ok=True)
        (orphan_dir / "ref_0.png").write_bytes(b"stale")
        await mgr.reconcile_startup_media_tasks()
        assert not orphan_dir.exists()
    finally:
        await mgr.shutdown_media_consumers()
        await store.close()


def test_custom_h3_accelerator_fit_does_not_claim_builtin_nvfp4() -> None:
    custom_h3 = build_custom_model_preset(
        model_id="my-h3",
        display_name="My H3",
        family="minimax_h3_image",
        repo_id="artist/my-h3",
        repo_file="my_h3.safetensors",
        filename="my_h3.safetensors",
        subdir="diffusion_models",
        size_gib=19.5,
    )
    fit, note = evaluate_preset_accelerator_fit(custom_h3, "G4")
    assert fit == "recommended"
    assert "Custom H3 weights" in note
    assert "35.2 GiB" in note
    fit_t4, _ = evaluate_preset_accelerator_fit(custom_h3, "T4")
    assert fit_t4 == "incompatible"


@pytest.mark.asyncio
async def test_idle_ttl_zero_skips_reap_and_scheduled_wake_sgt_jst(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from gpu_boats.models import StudioScheduleConfig

    store, mgr, ep_id = await _setup_manager(tmp_path, accelerator="G4")
    try:
        # 1. idle_ttl_seconds=0 must NOT be reaped due to idle timeout
        await store.update_endpoint_config(
            ep_id,
            idle_ttl_seconds=0,
            max_session_seconds=43200,
        )
        await mgr.wake(ep_id)
        two_hours_later = now_ms() + 7200 * 1000
        stale = await store.find_stale_endpoints(now=two_hours_later)
        assert all(s.id != ep_id for s in stale)
        await mgr.sleep(ep_id)

        # 2. Scheduled wake in Asia/Singapore (UTC+8): 2026-12-18 07:30 SGT = 2026-12-17 23:30 UTC
        sgt_sched = StudioScheduleConfig(
            enabled=True,
            timezone="Asia/Singapore",
            repeat="daily",
            time_hhmm="07:30",
            behavior="hunt",
        )
        await store.update_endpoint_config(
            ep_id,
            schedule_config=sgt_sched,
            set_schedule_config=True,
        )
        # Before window (07:25 SGT = 23:25 UTC) -> does not fire
        before_dt = datetime(2026, 12, 17, 23, 25, tzinfo=UTC)
        assert await mgr.tick_scheduled_wakes(now_utc=before_dt) == 0
        # Inside window (07:31 SGT = 23:31 UTC) -> fires once
        hit_dt = datetime(2026, 12, 17, 23, 31, tzinfo=UTC)
        assert await mgr.tick_scheduled_wakes(now_utc=hit_dt) == 1
        # Same window again -> idempotent, does NOT double-fire
        dup_dt = datetime(2026, 12, 17, 23, 31, 30, tzinfo=UTC)
        assert await mgr.tick_scheduled_wakes(now_utc=dup_dt) == 0
        # Wait briefly for background wake task to finish and verify endpoint is warm
        await asyncio.sleep(0.1)
        ep_after = await store.get_endpoint(ep_id)
        assert ep_after is not None and ep_after.state == "warm"

        # 3. One-time schedule in Asia/Tokyo (UTC+9) disables itself after firing
        await mgr.sleep(ep_id)
        jst_once = StudioScheduleConfig(
            enabled=True,
            timezone="Asia/Tokyo",
            repeat="once",
            once_date="2026-12-19",
            time_hhmm="09:00",
            behavior="once",
        )
        await store.update_endpoint_config(
            ep_id,
            schedule_config=jst_once,
            set_schedule_config=True,
        )
        # 2026-12-19 09:00 JST = 2026-12-19 00:00 UTC
        assert await mgr.tick_scheduled_wakes(now_utc=datetime(2026, 12, 19, 0, 1, tzinfo=UTC)) == 1
        ep_jst = await store.get_endpoint(ep_id)
        assert ep_jst is not None
        assert ep_jst.schedule_config is not None
        assert ep_jst.schedule_config.enabled is False
        await asyncio.sleep(0.1)
    finally:
        await mgr.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_transient_poll_errors_retry_and_do_not_trip_circuit_breaker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, mgr, ep_id = await _setup_manager(tmp_path, accelerator="L4")
    try:
        # Force non-mock provider path by wrapping MockProvider with capabilities(name="colab")
        orig_prov = mgr.providers.get("mock")
        orig_caps = orig_prov.capabilities()

        class _ColabLikeCaps:
            def __getattr__(self, name: str) -> object:
                if name == "name":
                    return "colab"
                return getattr(orig_caps, name)

        monkeypatch.setattr(orig_prov, "capabilities", lambda: _ColabLikeCaps())
        # Wake via normal mock-bypassed bootstrap stub
        async def _noop_bootstrap(*args: object, **kwargs: object) -> None:
            del args, kwargs

        monkeypatch.setattr(mgr, "_bootstrap_remote_worker", _noop_bootstrap)
        woken = await mgr.wake(ep_id)
        assert woken.state == "warm"

        # Simulate 3 transient poll failures during download before succeeding
        poll_calls = 0

        async def _fake_invoke_remote_json(
            ep: object,
            path: str,
            payload: dict[str, object],
            *,
            cancel_event: object = None,
            request_timeout_seconds: int = 120,
            record_health: bool = True,
        ) -> dict[str, object]:
            nonlocal poll_calls
            del ep, payload, cancel_event, request_timeout_seconds, record_health
            if path == "/v1/image/jobs":
                return {"worker_job_id": "wj-test", "status": "queued"}
            if path == "/v1/image/jobs/status":
                poll_calls += 1
                if poll_calls in (1, 2, 4):
                    raise EndpointError(
                        "ENDPOINT_INVOKE_FAILED",
                        "Remote worker call failed (rc=-15)",
                        status_code=502,
                    )
                if poll_calls == 3:
                    return {
                        "status": "downloading",
                        "phase": "downloading",
                        "progress_step": 0,
                        "progress_total": 6,
                        "progress_detail": "Downloading 1/3",
                    }
                return {
                    "status": "succeeded",
                    "phase": "ready",
                    "progress_step": 6,
                    "progress_total": 6,
                    "progress_detail": "Done",
                    "output_paths": ["/content/gpuboats_out/out_0.png"],
                    "resolved_seeds": [42],
                    "timings_ms": {"download_ms": 100, "sample_ms": 200, "total_ms": 300},
                }
            return {"cleaned": True}

        png_bytes = synthesize_deterministic_png(256, 256, prompt="resilient", seed=42)

        async def _fake_dl(*args: object, **kwargs: object) -> list[tuple[int, bytes, int, int]]:
            del args, kwargs
            return [(42, png_bytes, 256, 256)]

        # Speed up asyncio.sleep inside this test only for poll backoffs
        real_sleep = asyncio.sleep

        async def _fast_sleep(delay: float) -> None:
            await real_sleep(min(delay, 0.01))

        monkeypatch.setattr(mgr, "_invoke_remote_json", _fake_invoke_remote_json)
        monkeypatch.setattr(mgr, "_download_remote_image_outputs", _fake_dl)
        monkeypatch.setattr(asyncio, "sleep", _fast_sleep)

        task = await mgr.submit_media_task(
            ep_id,
            mode="txt2img",
            model_or_preset="minimax-h3-image",
            prompt="Resilient download test",
        )
        final = None
        for _ in range(100):
            final = await mgr.get_media_task(task.id)
            if final is not None and final.status in ("succeeded", "failed", "cancelled"):
                break
            await real_sleep(0.02)
        assert final is not None
        assert final.status == "succeeded", f"Unexpected task state: {final}"
        assert poll_calls >= 5
        ep_after = await store.get_endpoint(ep_id)
        assert ep_after is not None
        assert ep_after.state == "warm"
        assert ep_after.health_failures == 0
    finally:
        await mgr.shutdown()
        await store.close()

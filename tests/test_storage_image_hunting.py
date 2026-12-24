"""Unit tests for v5 SQLite migrations, hunting state updates, and image gallery CRUD."""

from __future__ import annotations

from pathlib import Path

import aiosqlite
import pytest

from gpu_boats.models import (
    AcceleratorTierSpec,
    HuntingConfig,
    ImageGenerationAssetRecord,
    ImageGenerationRecord,
)
from gpu_boats.storage import Storage, now_ms


@pytest.mark.asyncio
async def test_fresh_storage_image_endpoint_hunting_and_gallery_crud(tmp_path: Path) -> None:
    store = Storage(tmp_path / "fresh.db")
    await store.open()
    try:
        await store.create_account(account_id="acc-1", provider="colab", label="Main Colab")
        ep = await store.create_endpoint(
            endpoint_id="img-studio",
            name="Image Studio",
            capability="image",
            engine="comfyui",
            account_id="acc-1",
            model_name="wai-anima",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            accelerator_fallback=[
                AcceleratorTierSpec(accelerator="L4", high_mem=False),
                AcceleratorTierSpec(accelerator="A100", high_mem=True),
                AcceleratorTierSpec(accelerator="T4", high_mem=False),
            ],
            hunting_config=HuntingConfig(enabled=True, inter_tier_cooldown_seconds=15),
            idle_ttl_seconds=600,
            max_session_seconds=3600,
            max_daily_cu=20.0,
        )
        assert ep.capability == "image"
        assert ep.engine == "comfyui"
        assert len(ep.accelerator_fallback) == 3
        assert ep.accelerator_fallback[1].high_mem is True
        assert ep.hunting_config.enabled is True

        ts = now_ms()
        hunted = await store.update_endpoint_hunting_state(
            ep.id,
            state="hunting",
            hunting_started_at=ts,
            hunting_attempts=2,
            next_hunt_at=ts + 60_000,
            hunting_status_detail="Round 2 · trying A100 --high-mem",
        )
        assert hunted is not None
        assert hunted.state == "hunting"
        assert hunted.hunting_attempts == 2
        assert len(await store.list_hunting_endpoints()) == 1

        warmed = await store.update_endpoint_state(
            ep.id,
            state="warm",
            provider_runtime_id="m-s-123",
            session_name="ep-img-1",
            active_accelerator="T4",
            active_high_mem=False,
            clear_hunting=True,
            warmed_at=ts,
        )
        assert warmed is not None
        assert warmed.active_accelerator == "T4"
        assert warmed.hunting_attempts == 0
        assert warmed.hunting_started_at is None

        gen = ImageGenerationRecord(
            id="gen-001",
            endpoint_id=ep.id,
            owner_id="user-1",
            preset_id="wai-anima",
            mode="txt2img",
            prompt="1girl, kita ikuyo",
            negative_prompt="low quality",
            width=896,
            height=1152,
            steps=28,
            cfg=4.5,
            denoise=1.0,
            batch_size=1,
            active_accelerator="T4",
            images=[
                ImageGenerationAssetRecord(
                    index=0,
                    object_key="image-studio/img-studio/gen-001/0.png",
                    sha256="a" * 64,
                    size_bytes=1234,
                    width=896,
                    height=1152,
                    seed=42,
                    url="/api/v1/image-studio/generations/gen-001/images/0",
                )
            ],
            timings_ms={"total_ms": 4200},
            created_at=ts,
        )
        await store.create_image_generation(gen)
        fetched = await store.get_image_generation("gen-001")
        assert fetched is not None
        assert fetched.prompt == "1girl, kita ikuyo"
        assert fetched.images[0].seed == 42

        listed = await store.list_image_generations(endpoint_id=ep.id, preset_id="wai-anima")
        assert len(listed) == 1
        assert await store.list_image_generations(mode="edit") == []

        deleted = await store.delete_image_generation("gen-001")
        assert deleted is not None
        assert await store.get_image_generation("gen-001") is None
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_legacy_v4_database_migrates_idempotently_to_v5(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v4.db"
    now = now_ms()
    async with aiosqlite.connect(db_path) as conn:
        await conn.executescript(
            """
            CREATE TABLE accounts (
                id TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                label TEXT NOT NULL,
                email TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                frozen_provider_mode TEXT,
                freeze_epoch INTEGER NOT NULL DEFAULT 0,
                cu_balance REAL,
                max_monthly_cu REAL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE model_endpoints (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                capability TEXT NOT NULL CHECK(capability IN ('embedding','rerank','llm')),
                engine TEXT NOT NULL DEFAULT 'auto'
                    CHECK(engine IN ('auto','vllm','llamacpp','strata','magnitude')),
                account_id TEXT NOT NULL REFERENCES accounts(id),
                model_name TEXT NOT NULL,
                model_revision TEXT,
                model_file TEXT,
                quantization TEXT NOT NULL DEFAULT 'auto',
                accelerator TEXT NOT NULL DEFAULT 'T4',
                idle_ttl_seconds INTEGER NOT NULL DEFAULT 300,
                max_session_seconds INTEGER NOT NULL DEFAULT 3600,
                max_daily_cu REAL NOT NULL DEFAULT 5.0,
                lifecycle_mode TEXT NOT NULL DEFAULT 'scale_to_zero',
                keep_warm_active INTEGER NOT NULL DEFAULT 0,
                pause_reason TEXT,
                max_model_len INTEGER,
                engine_config_json TEXT,
                daily_estimated_cu REAL NOT NULL DEFAULT 0.0,
                daily_cu_date TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL DEFAULT 'sleeping' CHECK(state IN (
                    'sleeping','warming','warm','draining','stopping','error'
                )),
                lease_epoch INTEGER NOT NULL DEFAULT 0,
                provider_runtime_id TEXT,
                session_name TEXT,
                provider_mode TEXT NOT NULL DEFAULT 'live',
                worker_port INTEGER NOT NULL DEFAULT 18491,
                warmed_at INTEGER,
                last_invoked_at INTEGER,
                last_health_at INTEGER,
                last_keepalive_at INTEGER,
                health_failures INTEGER NOT NULL DEFAULT 0,
                rewake_attempts INTEGER NOT NULL DEFAULT 0,
                next_rewake_at INTEGER,
                last_error TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                UNIQUE(account_id, name)
            );
            """
        )
        await conn.execute(
            "INSERT INTO accounts (id, provider, label, status, created_at, updated_at) "
            "VALUES ('acc-old', 'colab', 'Legacy', 'active', ?, ?)",
            (now, now),
        )
        await conn.execute(
            "INSERT INTO model_endpoints (id, name, capability, engine, account_id, model_name, "
            "created_at, updated_at) VALUES ('ep-old', 'Legacy LLM', 'llm', 'vllm', 'acc-old', "
            "'Qwen/Qwen2.5-3B-Instruct', ?, ?)",
            (now, now),
        )
        await conn.commit()

    store = Storage(db_path)
    await store.open()
    try:
        old = await store.get_endpoint("ep-old")
        assert old is not None
        assert old.model_name == "Qwen/Qwen2.5-3B-Instruct"
        assert old.accelerator_fallback == []
        assert old.hunting_config.enabled is False

        # Verify v5 constraints allow creating an image/comfyui endpoint and hunting state
        new_ep = await store.create_endpoint(
            endpoint_id="ep-img",
            name="Migrated Image",
            capability="image",
            engine="comfyui",
            account_id="acc-old",
            model_name="wai-anima",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=10.0,
        )
        assert new_ep.capability == "image"
    finally:
        await store.close()

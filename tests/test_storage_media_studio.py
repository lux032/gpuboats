"""Storage tests for custom media models, LoRAs, async tasks, and v6 idempotent migrations."""

from __future__ import annotations

from pathlib import Path

import aiosqlite
import pytest

from gpu_boats.models import (
    CustomMediaLoraRecord,
    CustomMediaModelRecord,
    ImageGenerationAssetRecord,
    ImageGenerationRecord,
    MediaGenerationTaskRecord,
)
from gpu_boats.storage import Storage, now_ms


@pytest.mark.asyncio
async def test_custom_media_models_and_loras_crud(tmp_path: Path) -> None:
    st = Storage(tmp_path / "db.sqlite")
    await st.open()
    try:
        ts = now_ms()
        model = CustomMediaModelRecord(
            id="my-sdxl-mix",
            display_name="My SDXL Mix",
            family="sdxl",
            primary_repo_id="artist/sdxl-mix",
            primary_repo_file="sdxl_mix_v1.safetensors",
            primary_subdir="checkpoints",
            primary_filename="sdxl_mix_v1.safetensors",
            size_gib=6.6,
            supported_modes=["txt2img", "img2img"],
            defaults={"steps": 24, "cfg": 5.5},
            min_gpu_tier="T4",
            description="Custom anime SDXL",
            owner_id="usr_1",
            created_at=ts,
            updated_at=ts,
        )
        await st.create_custom_media_model(model)
        fetched = await st.get_custom_media_model("my-sdxl-mix")
        assert fetched is not None
        assert fetched.display_name == "My SDXL Mix"
        assert fetched.defaults == {"steps": 24, "cfg": 5.5}
        assert len(await st.list_custom_media_models()) == 1

        lora = CustomMediaLoraRecord(
            id="ink-style",
            display_name="Ink Style",
            family="sdxl",
            repo_id="artist/loras",
            repo_file="ink_style.safetensors",
            filename="ink_style.safetensors",
            size_gib=0.22,
            default_strength=0.75,
            compatibility_note="SDXL only",
            owner_id="usr_1",
            created_at=ts,
            updated_at=ts,
        )
        await st.create_custom_media_lora(lora)
        assert (await st.get_custom_media_lora("ink-style")) is not None
        assert len(await st.list_custom_media_loras(family="sdxl")) == 1
        assert len(await st.list_custom_media_loras(family="anima")) == 0

        assert await st.delete_custom_media_lora("ink-style") == (True, None)
        assert await st.delete_custom_media_lora("ink-style") == (False, None)
        assert await st.delete_custom_media_model("my-sdxl-mix") is True
        assert await st.get_custom_media_model("my-sdxl-mix") is None
    finally:
        await st.close()


@pytest.mark.asyncio
async def test_media_generation_tasks_lifecycle_and_restart_reconcile(tmp_path: Path) -> None:
    st = Storage(tmp_path / "db.sqlite")
    await st.open()
    try:
        ts = now_ms()
        t1 = MediaGenerationTaskRecord(
            id="mtask_1",
            endpoint_id="ep-img",
            owner_id="usr_1",
            preset_id="minimax-h3-image",
            mode="edit",
            status="queued",
            progress_stage="queued",
            prompt="edit <Picture 1>",
            loras=[{"lora_id": "ink-style", "strength": 0.7}],
            created_at=ts,
            updated_at=ts,
        )
        t2 = MediaGenerationTaskRecord(
            id="mtask_2",
            endpoint_id="ep-img",
            owner_id="usr_1",
            preset_id="wai-anima",
            mode="txt2img",
            status="succeeded",
            progress_stage="succeeded",
            progress_step=28,
            progress_total=28,
            generation_id="igen_done",
            created_at=ts + 1,
            started_at=ts + 1,
            updated_at=ts + 2,
            finished_at=ts + 2,
        )
        await st.create_media_generation_task(t1)
        await st.create_media_generation_task(t2)

        updated = await st.update_media_generation_task(
            "mtask_1",
            status="running",
            progress_stage="sampling",
            progress_step=3,
            progress_total=6,
            progress_detail="Step 3/6",
            active_accelerator="G4",
            started_at=ts + 10,
        )
        assert updated is not None
        assert updated.status == "running"
        assert updated.progress_step == 3
        assert updated.progress_total == 6
        assert updated.active_accelerator == "G4"

        listed = await st.list_media_generation_tasks(endpoint_id="ep-img")
        assert [t.id for t in listed] == ["mtask_2", "mtask_1"]

        reconciled = await st.reconcile_orphaned_media_tasks(now_ts=ts + 100)
        assert reconciled == 1
        after_t1 = await st.get_media_generation_task("mtask_1")
        after_t2 = await st.get_media_generation_task("mtask_2")
        assert after_t1 is not None and after_t1.status == "failed"
        assert after_t1.error_code == "CONTROL_PLANE_RESTARTED"
        assert after_t2 is not None and after_t2.status == "succeeded"
    finally:
        await st.close()


@pytest.mark.asyncio
async def test_image_generations_v6_idempotent_migration_and_multiref_loras(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy.sqlite"
    # Simulate a pre-v6 database with image_generations lacking loras_json / reference_sha256s_json
    async with aiosqlite.connect(db_path) as conn:
        await conn.execute(
            """
            CREATE TABLE image_generations (
                id TEXT PRIMARY KEY,
                endpoint_id TEXT NOT NULL,
                owner_id TEXT,
                preset_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                prompt TEXT NOT NULL,
                negative_prompt TEXT NOT NULL DEFAULT '',
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                steps INTEGER NOT NULL,
                cfg REAL NOT NULL,
                denoise REAL NOT NULL DEFAULT 1.0,
                batch_size INTEGER NOT NULL DEFAULT 1,
                active_accelerator TEXT,
                reference_sha256 TEXT,
                images_json TEXT NOT NULL,
                timings_json TEXT NOT NULL DEFAULT '{}',
                created_at INTEGER NOT NULL
            )
            """
        )
        await conn.commit()

    st = Storage(db_path)
    await st.open()
    try:
        rec = ImageGenerationRecord(
            id="igen_h3",
            endpoint_id="ep-1",
            owner_id="usr_1",
            preset_id="minimax-h3-image",
            mode="edit",
            prompt="combine <Picture 1> and <Picture 2>",
            width=1536,
            height=1536,
            steps=6,
            cfg=1.0,
            active_accelerator="G4",
            reference_sha256="aaa111",
            reference_sha256s=["aaa111", "bbb222"],
            loras=[{"lora_id": "style-1", "strength": 0.6}],
            images=[
                ImageGenerationAssetRecord(
                    index=0,
                    object_key="studio/igen_h3/0.png",
                    sha256="ccc333",
                    size_bytes=1234,
                    width=1536,
                    height=1536,
                    seed=42,
                    url="/api/v1/image-studio/generations/igen_h3/images/0",
                )
            ],
            created_at=now_ms(),
        )
        await st.create_image_generation(rec)
        got = await st.get_image_generation("igen_h3")
        assert got is not None
        assert got.reference_sha256s == ["aaa111", "bbb222"]
        assert got.loras == [{"lora_id": "style-1", "strength": 0.6}]
    finally:
        await st.close()


@pytest.mark.asyncio
async def test_media_custom_tables_moss_image_check_migration_preserves_rows(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_media_custom.sqlite"
    ts = now_ms()
    async with aiosqlite.connect(db_path) as conn:
        await conn.executescript(
            """
            CREATE TABLE media_custom_models (
                id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                media_kind TEXT NOT NULL DEFAULT 'image' CHECK(media_kind IN ('image','video')),
                family TEXT NOT NULL CHECK(
                    family IN ('anima','sdxl','qwen_image','minimax_h3_image')
                ),
                primary_repo_id TEXT NOT NULL,
                primary_repo_file TEXT NOT NULL,
                primary_subdir TEXT NOT NULL,
                primary_filename TEXT NOT NULL,
                size_gib REAL NOT NULL DEFAULT 6.5,
                supported_modes_json TEXT NOT NULL DEFAULT '["txt2img","img2img"]',
                defaults_json TEXT NOT NULL DEFAULT '{}',
                min_gpu_tier TEXT NOT NULL DEFAULT 'T4',
                description TEXT NOT NULL DEFAULT '',
                owner_id TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE media_custom_loras (
                id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                family TEXT NOT NULL CHECK(
                    family IN ('anima','sdxl','qwen_image','minimax_h3_image')
                ),
                repo_id TEXT NOT NULL,
                repo_file TEXT NOT NULL,
                filename TEXT NOT NULL,
                size_gib REAL NOT NULL DEFAULT 0.25,
                default_strength REAL NOT NULL DEFAULT 0.8,
                compatibility_note TEXT NOT NULL DEFAULT '',
                owner_id TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            """
        )
        await conn.execute(
            """
            INSERT INTO media_custom_models (
                id, display_name, media_kind, family, primary_repo_id, primary_repo_file,
                primary_subdir, primary_filename, size_gib, supported_modes_json,
                defaults_json, min_gpu_tier, description, owner_id, created_at, updated_at
            ) VALUES (?, ?, 'image', 'sdxl', 'a/b', 'old.safetensors',
                      'checkpoints', 'old.safetensors', 6.5, '["txt2img","img2img"]',
                      '{}', 'T4', 'legacy', 'usr_1', ?, ?)
            """,
            ("legacy-sdxl", "Legacy SDXL", ts, ts),
        )
        await conn.execute(
            """
            INSERT INTO media_custom_loras (
                id, display_name, family, repo_id, repo_file, filename,
                size_gib, default_strength, compatibility_note, owner_id, created_at, updated_at
            ) VALUES (?, ?, 'anima', 'a/l', 'old_l.safetensors', 'old_l.safetensors',
                      0.2, 0.8, 'legacy', 'usr_1', ?, ?)
            """,
            ("legacy-lora", "Legacy LoRA", ts, ts),
        )
        await conn.commit()

    st = Storage(db_path)
    await st.open()
    try:
        # Existing rows preserved across table rebuild
        old_m = await st.get_custom_media_model("legacy-sdxl")
        old_l = await st.get_custom_media_lora("legacy-lora")
        assert old_m is not None and old_m.display_name == "Legacy SDXL"
        assert old_l is not None and old_l.source_type == "huggingface"

        # New moss_image custom model and LoRA insert cleanly
        moss_m = CustomMediaModelRecord(
            id="moss-base",
            display_name="MOSS-Image Base",
            family="moss_image",
            primary_repo_id="Comfy-Org/MOSS-Image",
            primary_repo_file="diffusion_models/moss_image_base_int8_convrot.safetensors",
            primary_subdir="diffusion_models",
            primary_filename="moss_image_base_int8_convrot.safetensors",
            size_gib=5.04,
            supported_modes=["txt2img", "img2img"],
            min_gpu_tier="L4",
            owner_id="usr_1",
            created_at=ts + 1,
            updated_at=ts + 1,
        )
        await st.create_custom_media_model(moss_m)
        fetched_m = await st.get_custom_media_model("moss-base")
        assert fetched_m is not None and fetched_m.family == "moss_image"

        moss_l = CustomMediaLoraRecord(
            id="moss-portrait-lora",
            display_name="MOSS Portrait LoRA",
            family="moss_image",
            source_type="upload",
            repo_id="upload/moss",
            repo_file="moss_portrait.safetensors",
            filename="moss_portrait.safetensors",
            object_key="loras/moss-portrait-lora.safetensors",
            sha256="a" * 64,
            size_gib=0.28,
            default_strength=0.7,
            owner_id="usr_1",
            created_at=ts + 1,
            updated_at=ts + 1,
        )
        await st.create_custom_media_lora(moss_l)
        fetched_l = await st.get_custom_media_lora("moss-portrait-lora")
        assert fetched_l is not None
        assert fetched_l.family == "moss_image"
        assert fetched_l.source_type == "upload"
        assert fetched_l.sha256 == "a" * 64
    finally:
        await st.close()


@pytest.mark.asyncio
async def test_media_custom_tables_moss_migration_rolls_back_atomically_on_second_table_failure(
    tmp_path: Path,
) -> None:
    import sqlite3

    db_path = tmp_path / "atomic_rollback.sqlite"
    ts = now_ms()
    async with aiosqlite.connect(db_path) as conn:
        await conn.executescript(
            """
            CREATE TABLE media_custom_models (
                id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                media_kind TEXT NOT NULL DEFAULT 'image' CHECK(media_kind IN ('image','video')),
                family TEXT NOT NULL CHECK(
                    family IN ('anima','sdxl','qwen_image','minimax_h3_image')
                ),
                primary_repo_id TEXT NOT NULL,
                primary_repo_file TEXT NOT NULL,
                primary_subdir TEXT NOT NULL,
                primary_filename TEXT NOT NULL,
                size_gib REAL NOT NULL DEFAULT 6.5,
                supported_modes_json TEXT NOT NULL DEFAULT '["txt2img","img2img"]',
                defaults_json TEXT NOT NULL DEFAULT '{}',
                min_gpu_tier TEXT NOT NULL DEFAULT 'T4',
                description TEXT NOT NULL DEFAULT '',
                owner_id TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE media_custom_loras (
                id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                family TEXT NOT NULL CHECK(
                    family IN ('anima','sdxl','qwen_image','minimax_h3_image')
                ),
                source_type TEXT NOT NULL DEFAULT 'huggingface',
                repo_id TEXT NOT NULL,
                repo_file TEXT NOT NULL,
                filename TEXT NOT NULL,
                source_url TEXT,
                object_key TEXT,
                sha256 TEXT,
                size_gib REAL NOT NULL DEFAULT 0.25,
                default_strength REAL NOT NULL DEFAULT 0.8,
                compatibility_note TEXT NOT NULL DEFAULT '',
                owner_id TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            """
        )
        await conn.execute(
            """
            INSERT INTO media_custom_models (
                id, display_name, media_kind, family, primary_repo_id, primary_repo_file,
                primary_subdir, primary_filename, size_gib, supported_modes_json,
                defaults_json, min_gpu_tier, description, owner_id, created_at, updated_at
            ) VALUES (?, ?, 'image', 'sdxl', 'a/b', 'old.safetensors',
                      'checkpoints', 'old.safetensors', 6.5, '["txt2img","img2img"]',
                      '{}', 'T4', 'legacy', 'usr_1', ?, ?)
            """,
            ("legacy-sdxl", "Legacy SDXL", ts, ts),
        )
        # Deliberately inject an invalid source_type so the second table copy fails CHECK
        await conn.execute(
            """
            INSERT INTO media_custom_loras (
                id, display_name, family, source_type, repo_id, repo_file, filename,
                size_gib, default_strength, compatibility_note, owner_id, created_at, updated_at
            ) VALUES (?, ?, 'anima', 'corrupt_source', 'a/l', 'old_l.safetensors',
                      'old_l.safetensors', 0.2, 0.8, 'legacy', 'usr_1', ?, ?)
            """,
            ("corrupt-lora", "Corrupt LoRA", ts, ts),
        )
        await conn.commit()

    st = Storage(db_path)
    with pytest.raises(sqlite3.IntegrityError):
        await st.open()
    await st.close()

    # Neither table should have been upgraded: media_custom_models rolled back atomically
    async with aiosqlite.connect(db_path) as check_conn:
        cur_m = await check_conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='media_custom_models'"
        )
        m_row = await cur_m.fetchone()
        await cur_m.close()
        assert m_row is not None and "'moss_image'" not in str(m_row[0])

        cur_l = await check_conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='media_custom_loras'"
        )
        l_row = await cur_l.fetchone()
        await cur_l.close()
        assert l_row is not None and "'moss_image'" not in str(l_row[0])

        cur_cnt = await check_conn.execute("SELECT COUNT(*) FROM media_custom_models")
        cnt_row = await cur_cnt.fetchone()
        await cur_cnt.close()
        assert cnt_row is not None and int(cnt_row[0]) == 1



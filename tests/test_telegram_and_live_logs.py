"""Unit & API tests for global Telegram alerts, live deploy logs, and prewarm progress."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.endpoints import EndpointManager, _build_comfyui_worker_script
from gpu_boats.image_presets import get_image_preset, serialize_image_preset
from gpu_boats.models import (
    PrewarmProgressSnapshot,
    UpdateTelegramNotificationRequest,
)
from gpu_boats.notifications import TELEGRAM_META_KEY, TelegramNotifier
from gpu_boats.providers import MockProvider, ProviderRegistry
from gpu_boats.security import CredentialVault
from gpu_boats.storage import Storage


def _test_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path,
        provider_mode="mock",
        bootstrap_api_key="gb_live_test_telegram_admin_key_1234567890",
    )


@pytest.mark.asyncio
async def test_telegram_token_vault_encryption_and_notifications(tmp_path: Path) -> None:
    cfg = _test_settings(tmp_path)
    storage = Storage(cfg.db_path)
    await storage.open()
    vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)

    sent_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(
            {
                "url": str(request.url),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 42}})

    notifier = TelegramNotifier(
        cfg, storage, vault, transport=httpx.MockTransport(_handler)
    )

    secret_token = "123456789:AAH_super_secret_telegram_bot_token_9876"
    saved = await notifier.update_config(
        UpdateTelegramNotificationRequest(
            enabled=True,
            chat_id="-1001234567890",
            bot_token=secret_token,
            notify_on_warm=True,
            notify_on_prewarm_ready=True,
            notify_on_error=True,
            notify_on_sleep=True,
        )
    )
    assert saved.enabled is True
    assert saved.chat_id == "-1001234567890"
    assert saved.bot_token_configured is True
    assert saved.bot_token_hint == "****9876"

    # Bot token must NEVER appear in SQLite control_plane_meta
    raw_meta = await storage.get_meta(TELEGRAM_META_KEY)
    assert raw_meta is not None
    assert secret_token not in raw_meta
    assert "bot_token" not in raw_meta

    # Updating other fields with bot_token=None preserves existing encrypted token
    saved2 = await notifier.update_config(
        UpdateTelegramNotificationRequest(
            enabled=True,
            chat_id="-1001234567890",
            bot_token=None,
            notify_on_warm=True,
            notify_on_prewarm_ready=True,
            notify_on_error=True,
            notify_on_sleep=False,
        )
    )
    assert saved2.bot_token_configured is True
    assert saved2.notify_on_sleep is False

    # Test send works
    test_res = await notifier.send_test()
    assert test_res.ok is True
    assert len(sent_payloads) == 1
    assert sent_payloads[0]["body"]["chat_id"] == "-1001234567890"

    # Clearing token removes secret from vault
    cleared = await notifier.update_config(
        UpdateTelegramNotificationRequest(
            enabled=False,
            chat_id="-1001234567890",
            bot_token="",
        )
    )
    assert cleared.bot_token_configured is False
    assert cleared.bot_token_hint is None
    fail_res = await notifier.send_test()
    assert fail_res.ok is False

    await notifier.shutdown()
    await storage.close()


@pytest.mark.asyncio
async def test_telegram_error_redacts_bot_token(tmp_path: Path) -> None:
    cfg = _test_settings(tmp_path)
    storage = Storage(cfg.db_path)
    await storage.open()
    vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)

    secret_token = "999888777:AAH_very_sensitive_token_xyz123"

    def _fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"ok": False, "description": f"Unauthorized for {secret_token}"},
        )

    notifier = TelegramNotifier(
        cfg, storage, vault, transport=httpx.MockTransport(_fail_handler)
    )
    await notifier.update_config(
        UpdateTelegramNotificationRequest(
            enabled=True, chat_id="12345", bot_token=secret_token
        )
    )
    res = await notifier.send_test()
    assert res.ok is False
    assert secret_token not in res.detail

    await notifier.shutdown()
    await storage.close()


@pytest.mark.asyncio
async def test_prewarm_healthz_telemetry_and_callback(tmp_path: Path) -> None:
    cfg = _test_settings(tmp_path)
    storage = Storage(cfg.db_path)
    await storage.open()
    await storage.create_account(account_id="acc-tg", provider="colab", label="Colab TG")
    ep = await storage.create_endpoint(
        endpoint_id="ep-studio-logs",
        name="Studio Test",
        capability="image",
        engine="comfyui",
        account_id="acc-tg",
        model_name="studio/comfyui",
        model_revision=None,
        quantization="auto",
        accelerator="L4",
        idle_ttl_seconds=3600,
        max_session_seconds=43200,
        max_daily_cu=35.0,
        engine_config={"prewarm_model_id": "minimax-h3-image", "prewarm_load_vram": True},
        studio_managed=True,
    )
    # Mark warm at epoch 1
    await storage.update_endpoint_state(
        ep.id, state="warm", provider_runtime_id="rt-1", session_name="sess-1"
    )
    warm_ep = await storage.get_endpoint(ep.id)
    assert warm_ep is not None

    ready_events: list[tuple[str, str | None]] = []
    reg = ProviderRegistry({"colab": MockProvider(cfg.log_dir), "mock": MockProvider(cfg.log_dir)})
    mgr = EndpointManager(
        cfg,
        storage,
        reg,
        on_prewarm_ready=lambda e, pw: ready_events.append((e.id, pw.model_id)),
    )

    # Simulate downloading telemetry from remote /healthz
    mgr._ingest_worker_healthz(
        warm_ep,
        {
            "status": "ok",
            "free_disk_gb": 92.4,
            "downloaded_assets": ["vae/minimax_h3_image_vae.safetensors"],
            "prewarm": {
                "status": "downloading",
                "model_id": "minimax-h3-image",
                "detail": "Downloading minimax_h3_image_pruned_int8_convrot.safetensors (1/4)",
                "current_file": "minimax_h3_image_pruned_int8_convrot.safetensors",
                "file_index": 1,
                "file_total": 4,
                "downloaded_bytes": 10 * 1024**3,
                "total_bytes": 20 * 1024**3,
                "percent": 50,
                "speed_mb_s": 210.5,
                "eta_seconds": 48,
            },
            "recent_logs": [
                "[06:55:01] ComfyUI ready on L4 (free disk: 92.4 GiB)",
                "[06:55:03] Downloading (1/4) minimax_h3_image_pruned_int8_convrot.safetensors",
            ],
        },
    )

    stage, detail, pw = mgr.get_endpoint_live_status(warm_ep)
    assert stage == "prewarming_download"
    assert "minimax_h3_image" in detail
    assert isinstance(pw, PrewarmProgressSnapshot)
    assert pw.percent == 50
    assert pw.speed_mb_s == 210.5
    assert ready_events == []

    # Write a boot log file and verify runtime logs merge control-plane + remote logs
    ep_hash = hashlib.sha256(warm_ep.id.encode("utf-8")).hexdigest()[:12]
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    (cfg.log_dir / f"ep-{ep_hash}-boot-abcd1234.log").write_text(
        "[colab] Creating session...\n[stderr] HTTP 503 while allocating G4\n",
        encoding="utf-8",
    )
    mgr._record_deploy_event(warm_ep.id, "Round 1 · Probing L4...")

    logs = await mgr.get_endpoint_runtime_logs(warm_ep, tail=50)
    assert logs.configured is True
    assert logs.free_disk_gb == 92.4
    assert any("HTTP 503" in line for line in logs.control_plane_logs)
    assert any("Probing L4" in line for line in logs.control_plane_logs)
    assert any("ComfyUI ready on L4" in line for line in logs.remote_worker_logs)

    # Transition prewarm to ready -> callback fires exactly once
    mgr._ingest_worker_healthz(
        warm_ep,
        {
            "status": "ok",
            "prewarm": {
                "status": "ready",
                "model_id": "minimax-h3-image",
                "detail": "minimax-h3-image ready",
                "percent": 100,
            },
        },
    )
    mgr._ingest_worker_healthz(
        warm_ep,
        {
            "status": "ok",
            "prewarm": {
                "status": "ready",
                "model_id": "minimax-h3-image",
                "detail": "minimax-h3-image ready",
                "percent": 100,
            },
        },
    )
    assert ready_events == [(warm_ep.id, "minimax-h3-image")]

    # Verify generated ComfyUI worker script compiles cleanly with byte monitor + recent_logs
    preset = get_image_preset("minimax-h3-image")
    assert preset is not None
    script = _build_comfyui_worker_script(
        warm_ep,
        prewarm_preset=serialize_image_preset(preset, accelerator="L4"),
        prewarm_load_vram=True,
    )
    compile(script, "<comfyui_worker>", "exec")
    assert "_dir_total_bytes" in script
    assert "'recent_logs': log_tail" in script

    await mgr.shutdown()
    await storage.close()


def test_api_telegram_logs_and_hunting_intervals(tmp_path: Path) -> None:
    cfg = _test_settings(tmp_path)
    app = create_app(cfg, start_scheduler=False)
    headers = {"Authorization": f"Bearer {cfg.bootstrap_api_key}"}

    with TestClient(app) as client:
        # Create mock GPU account and configure Media Studio runtime with custom intervals
        r_acc = client.post(
            "/api/v1/accounts",
            headers=headers,
            json={"id": "colab-test", "provider": "colab", "label": "Colab Test"},
        )
        assert r_acc.status_code == 201

        r_up = client.put(
            "/api/v1/media-studio/runtime",
            headers=headers,
            json={
                "account_id": "colab-test",
                "accelerator_fallback": [
                    {"accelerator": "G4", "high_mem": True},
                    {"accelerator": "L4", "high_mem": True},
                ],
                "hunting_config": {
                    "enabled": True,
                    "inter_tier_cooldown_seconds": 15,
                    "round_backoff_seconds": [60, 60, 90],
                    "max_duration_seconds": 3600,
                },
                "prewarm_model_id": "minimax-h3-image",
                "prewarm_load_vram": True,
            },
        )
        assert r_up.status_code == 200
        rt_data = r_up.json()
        assert rt_data["hunting_config"]["inter_tier_cooldown_seconds"] == 15
        assert rt_data["hunting_config"]["round_backoff_seconds"] == [60, 60, 90]
        assert rt_data["deploy_stage"] == "sleeping"

        # Runtime logs route returns structured payload
        r_logs = client.get("/api/v1/media-studio/runtime/logs", headers=headers)
        assert r_logs.status_code == 200
        logs_data = r_logs.json()
        assert logs_data["configured"] is True
        assert logs_data["deploy_stage"] == "sleeping"

        # Telegram settings GET/PUT roundtrip
        r_tg0 = client.get("/api/v1/notifications/telegram", headers=headers)
        assert r_tg0.status_code == 200
        assert r_tg0.json()["bot_token_configured"] is False

        r_tg1 = client.put(
            "/api/v1/notifications/telegram",
            headers=headers,
            json={
                "enabled": True,
                "chat_id": "987654321",
                "bot_token": "111222333:AAH_example_token_5566",
                "notify_on_warm": True,
                "notify_on_prewarm_ready": True,
                "notify_on_error": True,
                "notify_on_sleep": False,
            },
        )
        assert r_tg1.status_code == 200
        tg_body = r_tg1.json()
        assert tg_body["enabled"] is True
        assert tg_body["bot_token_configured"] is True
        assert tg_body["bot_token_hint"] == "****5566"
        assert "AAH_example_token" not in json.dumps(tg_body)


@pytest.mark.asyncio
async def test_telegram_state_change_dedup(tmp_path: Path) -> None:
    cfg = _test_settings(tmp_path)
    storage = Storage(cfg.db_path)
    await storage.open()
    vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)
    await storage.create_account(account_id="acc-d", provider="colab", label="Colab D")
    ep = await storage.create_endpoint(
        endpoint_id="ep-dedup",
        name="Studio Dedup",
        capability="image",
        engine="comfyui",
        account_id="acc-d",
        model_name="studio/comfyui",
        model_revision=None,
        quantization="auto",
        accelerator="L4",
        idle_ttl_seconds=3600,
        max_session_seconds=43200,
        max_daily_cu=35.0,
        studio_managed=True,
    )

    sent: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content.decode("utf-8"))["text"])
        return httpx.Response(200, json={"ok": True})

    notifier = TelegramNotifier(
        cfg, storage, vault, transport=httpx.MockTransport(_handler)
    )
    await notifier.update_config(
        UpdateTelegramNotificationRequest(
            enabled=True,
            chat_id="12345",
            bot_token="12345:AAH_dedup_token_abcd",
            notify_on_warm=True,
            notify_on_prewarm_ready=True,
            notify_on_error=True,
            notify_on_sleep=True,
        )
    )

    warm_ep = ep.model_copy(update={"state": "warm", "active_accelerator": "L4", "lease_epoch": 2})
    notifier.handle_endpoint_state_change(warm_ep)
    notifier.handle_endpoint_state_change(warm_ep)  # duplicate same epoch/state
    await asyncio.sleep(0.05)
    assert len(sent) == 1
    assert "算力已就绪" in sent[0]

    # Prewarm ready fires once per epoch
    pw = PrewarmProgressSnapshot(status="ready", model_id="minimax-h3-image")
    notifier.handle_prewarm_ready(warm_ep, pw)
    notifier.handle_prewarm_ready(warm_ep, pw)
    await asyncio.sleep(0.05)
    assert len(sent) == 2
    assert "模型预热完成" in sent[1]

    await notifier.shutdown()
    await storage.close()


def test_api_generic_endpoint_logs_and_async_wake(tmp_path: Path) -> None:
    """Task 2.4 + 2.3 API: GET /api/v1/endpoints/{id}/logs and POST /wake?wait=false."""
    cfg = _test_settings(tmp_path)
    app = create_app(cfg, start_scheduler=False)
    headers = {"Authorization": f"Bearer {cfg.bootstrap_api_key}"}
    with TestClient(app) as client:

        r_acc = client.post(
            "/api/v1/accounts",
            headers=headers,
            json={"id": "colab-ep", "provider": "colab", "label": "Colab Ep"},
        )
        assert r_acc.status_code == 201

        r_ep = client.post(
            "/api/v1/endpoints",
            headers=headers,
            json={
                "id": "ep-llm-logs",
                "name": "LLM Logs",
                "capability": "llm",
                "engine": "vllm",
                "account_id": "colab-ep",
                "model_name": "Qwen/Qwen2.5-3B-Instruct",
                "quantization": "fp16",
                "accelerator": "L4",
                "max_model_len": 8192,
                "max_daily_cu": 120.0,
            },
        )
        assert r_ep.status_code == 201, r_ep.text

        # B-P2-4: While sleeping (no active GPU), active_max_model_len must be None
        r_sleep_logs = client.get("/api/v1/endpoints/ep-llm-logs/logs?tail=80", headers=headers)
        assert r_sleep_logs.status_code == 200
        assert r_sleep_logs.json()["active_max_model_len"] is None

        # Non-blocking wake via ?wait=false
        r_wake = client.post("/api/v1/endpoints/ep-llm-logs/wake?wait=false", headers=headers)
        assert r_wake.status_code == 200, r_wake.text
        assert r_wake.json()["state"] in ("warming", "warm")

        # Wait briefly for async mock wake to acquire GPU & transition to warm
        import time

        body: dict[str, object] = {}
        for _ in range(40):
            r_logs = client.get("/api/v1/endpoints/ep-llm-logs/logs?tail=80", headers=headers)
            assert r_logs.status_code == 200, r_logs.text
            body = r_logs.json()
            if body.get("state") == "warm":
                break
            time.sleep(0.05)

        # Generic endpoint logs route returns engine-aware vLLM logs (never ComfyUI)
        assert body["configured"] is True
        assert body["runtime_id"] == "ep-llm-logs"
        assert body["state"] == "warm"
        assert body["engine"] == "vllm"
        assert body["active_max_model_len"] == 8192
        assert "ComfyUI" not in str(body["deploy_stage_detail"])
        assert all("ComfyUI" not in str(ln) for ln in body["control_plane_logs"])  # type: ignore[union-attr]

        # Non-LLM embedding endpoint never reports active_max_model_len even when warm
        r_emb = client.post(
            "/api/v1/endpoints",
            headers=headers,
            json={
                "id": "ep-emb-logs",
                "name": "Emb Logs",
                "capability": "embedding",
                "engine": "auto",
                "account_id": "colab-ep",
                "model_name": "BAAI/bge-m3",
                "quantization": "fp16",
                "accelerator": "T4",
                "max_daily_cu": 50.0,
            },
        )
        assert r_emb.status_code == 201, r_emb.text
        r_emb_wake = client.post("/api/v1/endpoints/ep-emb-logs/wake", headers=headers)
        assert r_emb_wake.status_code == 200
        r_emb_logs = client.get("/api/v1/endpoints/ep-emb-logs/logs", headers=headers)
        assert r_emb_logs.status_code == 200
        assert r_emb_logs.json()["active_max_model_len"] is None

        # Missing endpoint -> 404
        r_missing = client.get("/api/v1/endpoints/does-not-exist/logs", headers=headers)
        assert r_missing.status_code == 404


"""Unit tests for headless ComfyUI worker generation, PNG synthesis, and cleanup."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from gpu_boats.config import Settings
from gpu_boats.endpoints import EndpointError, EndpointManager, _build_remote_worker_script
from gpu_boats.image_presets import (
    synthesize_deterministic_png,
    validate_and_inspect_image_bytes,
)
from gpu_boats.models import ModelEndpointRecord
from gpu_boats.providers.mock import MockProvider
from gpu_boats.providers.registry import ProviderRegistry
from gpu_boats.storage import Storage, now_ms


def _make_image_ep(active_acc: str) -> ModelEndpointRecord:
    now = now_ms()
    return ModelEndpointRecord(
        id="img-1",
        name="Studio",
        capability="image",
        engine="comfyui",
        account_id="acc-1",
        model_name="wai-anima",
        accelerator="L4",
        active_accelerator=active_acc,
        created_at=now,
        updated_at=now,
    )


def test_comfyui_worker_script_compiles_is_loopback_only_and_sets_vram_flags() -> None:
    for acc, expected_flag in (
        ("T4", "--lowvram"),
        ("L4", None),
        ("A100", "--highvram"),
    ):
        script = _build_remote_worker_script(_make_image_ep(acc))
        compile(script, f"comfy_worker_{acc}.py", "exec")
        assert "127.0.0.1" in script
        assert "0.0." + "0.0" not in script
        assert "cloudflared" not in script
        assert "X-Worker-Token" in script
        assert "INSUFFICIENT_REMOTE_DISK" in script
        assert "comfy_env['PYTHONPATH'] = str(COMFY_DIR)" in script
        assert "--normalvram" not in script
        if expected_flag is not None:
            assert expected_flag in script


def test_synthesize_and_validate_image_bytes() -> None:
    png_a = synthesize_deterministic_png(896, 1152, prompt="kita ikuyo", seed=42)
    png_b = synthesize_deterministic_png(896, 1152, prompt="kita ikuyo", seed=42)
    png_c = synthesize_deterministic_png(896, 1152, prompt="kita ikuyo", seed=43)
    assert png_a == png_b
    assert png_a != png_c

    fmt, w, h = validate_and_inspect_image_bytes(png_a)
    assert fmt == "png"
    assert w > 0 and h > 0

    with pytest.raises(ValueError, match="Unsupported image format"):
        validate_and_inspect_image_bytes(b"not an image at all")

    with pytest.raises(ValueError, match="exceeds maximum size"):
        validate_and_inspect_image_bytes(png_a, max_bytes=16)


@pytest.mark.asyncio
async def test_comfyui_bootstrap_failure_rolls_back_remote_runtime_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(data_dir=tmp_path / "data", provider_mode="live")
    store = Storage(tmp_path / "db.sqlite")
    await store.open()
    try:
        await store.create_account(account_id="acc-1", provider="colab", label="Colab")
        mock = MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0, fail_exec=True)

        # Simulate non-mock provider name so _bootstrap_remote_worker executes and fails
        orig_caps = mock.capabilities()
        monkeypatch.setattr(mock, "capabilities", lambda: replace(orig_caps, name="colab"))
        reg = ProviderRegistry()
        reg.register("colab", mock)
        mgr = EndpointManager(settings, store, reg)
        ep = await store.create_endpoint(
            endpoint_id="ep-comfy-fail",
            name="Comfy Fail",
            capability="image",
            engine="comfyui",
            account_id="acc-1",
            model_name="wai-anima",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=10.0,
        )
        with pytest.raises(EndpointError) as exc_info:
            await mgr.wake(ep.id)
        assert exc_info.value.error_code == "ENDPOINT_WAKE_FAILED"
        # Confirm remote session was stopped and cleaned up (zero leaked GPU)
        assert await mock.list_sessions("acc-1") == []
        refreshed = await store.get_endpoint(ep.id)
        assert refreshed is not None
        assert refreshed.state == "error"
        assert refreshed.provider_runtime_id is None
    finally:
        await store.close()

"""Unit tests for headless ComfyUI worker generation, PNG synthesis, and cleanup."""

from __future__ import annotations

import ast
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
    for acc, expected_flag, forbidden_flag in (
        ("T4", "--lowvram", "--highvram"),
        ("L4", None, "--highvram"),
        ("A100", None, "--highvram"),
        ("G4", "--highvram", "--lowvram"),
        ("H100", "--highvram", "--lowvram"),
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
        assert "MiniMaxH3ImageConditioning" in script
        assert "ConditioningZeroOut" in script
        assert "/v1/image/jobs" in script
        assert "/v1/image/jobs/cancel" in script
        assert "/interrupt" in script
        if expected_flag is not None:
            assert expected_flag in script
        if forbidden_flag is not None:
            assert forbidden_flag not in script


def test_comfyui_worker_asset_validation_and_lru_protects_shared_encoders() -> None:
    script = _build_remote_worker_script(_make_image_ep("G4"))
    assert "_ALLOWED_SUBDIRS" in script
    assert "_validate_asset" in script
    assert "_local_asset_filename" in script
    assert "_resolve_remote_size_gib" in script
    assert "get_paths_info" in script
    assert "errno.ENOSPC" in script
    assert "_lru_primary" in script
    assert "_lru_shared" in script
    assert "real_gib + 2.0" in script
    assert "_cancel_comfy_prompt" in script
    assert "_comfy_queue_state" in script
    assert "re.IGNORECASE" in script
    assert "LoraLoaderModelOnly" in script
    assert "LoraLoader" in script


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


def test_comfyui_worker_script_includes_optional_prewarm_and_hf_xet() -> None:
    from gpu_boats.image_presets import get_image_preset, serialize_image_preset

    ep = _make_image_ep("G4")
    h3 = get_image_preset("minimax-h3-image")
    assert h3 is not None
    pw_payload = serialize_image_preset(h3, accelerator="G4")
    src = _build_remote_worker_script(
        ep,
        prewarm_preset=pw_payload,
        prewarm_load_vram=True,
    )
    ast.parse(src)
    assert "'hf-xet'" in src
    assert "PREWARM_PRESET" in src
    assert "PREWARM_LOAD_VRAM" in src
    assert "def _run_prewarm():" in src
    assert "_prewarm_cancel.set()" in src
    assert "minimax_h3_image_pruned_nvfp4.safetensors" in src
    assert "threading.Thread(target=_run_prewarm, daemon=True).start()" in src
    assert "VAEDecodeTiled" in src
    assert "TextGenerateV2" in src
    assert "PreviewAny" in src
    assert "def _expand_prompt_with_comfy(" in src
    assert "def _clean_expanded_prompt(" in src
    assert "JsonExtractString" not in src
    assert "qwen3.5_9b_w4a8_gptq.safetensors" in src

    # Extract and unit-test _clean_expanded_prompt directly from the generated worker script
    tree = ast.parse(src)
    clean_fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_clean_expanded_prompt"
    )
    from collections.abc import Callable
    from typing import cast

    ns: dict[str, object] = {"re": __import__("re"), "json": __import__("json")}
    code = compile(ast.Module(body=[clean_fn_node], type_ignores=[]), "<pe>", "exec")
    exec(code, ns)  # noqa: S102
    clean_fn = cast(Callable[[str, str], tuple[str, bool]], ns["_clean_expanded_prompt"])

    # 1. Empty / unusable output MUST fall back to original raw prompt (never "")
    out_empty, fb_empty = clean_fn("", "来一张秋叶原的街景图片")
    assert fb_empty is True
    assert out_empty == "来一张秋叶原的街景图片"

    # 2. Broken JSON with unescaped inner double quotes (exact Akihabara bug) is recovered
    broken_json = (
        '{"expanded_caption": "A candid 35mm photograph of Akihabara street with glowing '
        'neon signs reading "SEGA" and "AKIHABARA" reflected on wet asphalt."}'
    )
    out_broken, fb_broken = clean_fn(broken_json, "raw")
    assert fb_broken is False
    assert "Akihabara" in out_broken and '"SEGA"' in out_broken

    # 3. <think> block + markdown fence stripped cleanly
    fenced = "<think>planning...</think>\n```text\nA sunlit Tokyo street at dusk with taxis.\n```"
    out_fenced, fb_fenced = clean_fn(fenced, "raw")
    assert fb_fenced is False
    assert out_fenced == "A sunlit Tokyo street at dusk with taxis."

    # 4. Instruction edit mode MUST force denoise=1.0 on empty-latent models (MiniMax H3 / Qwen)
    assert "denoise = 1.0 if mode in ('txt2img', 'edit')" in src


def test_h3_16mp_dimension_bounds_and_expand_prompt_flag() -> None:
    from pydantic import ValidationError

    from gpu_boats.models import EndpointImageGenerationRequest

    req16 = EndpointImageGenerationRequest(
        model="minimax-h3-image",
        prompt="Akihabara street",
        size="5472x3072",
        expand_prompt=True,
    )
    assert req16.resolved_dimensions(3104, 3104) == (5472, 3072)
    assert req16.expand_prompt is True

    with pytest.raises(ValueError, match="20 megapixels"):
        EndpointImageGenerationRequest(
            model="minimax-h3-image",
            prompt="Too big",
            width=5000,
            height=5000,
        ).resolved_dimensions(3104, 3104)

    with pytest.raises(ValidationError):
        EndpointImageGenerationRequest(
            model="minimax-h3-image",
            prompt="Too wide",
            width=7000,
            height=2000,
        )


@pytest.mark.asyncio
async def test_bootstrap_retries_on_transient_colab_ws_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from gpu_boats.providers.base import ExecResult

    settings = Settings(data_dir=tmp_path / "data", provider_mode="mock")
    store = Storage(tmp_path / "test.db")
    await store.open()
    await store.create_account(account_id="acc-1", provider="colab", label="Colab")
    mock = MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
    reg = ProviderRegistry()
    reg.register("colab", mock)
    mgr = EndpointManager(settings, store, reg)

    exec_attempts = 0

    async def flaky_exec(*args: object, **kwargs: object) -> ExecResult:
        nonlocal exec_attempts
        del args, kwargs
        exec_attempts += 1
        if exec_attempts == 1:
            return ExecResult(
                returncode=-15,
                stdout="",
                stderr="RuntimeError: Connection was lost.\n",
            )
        return ExecResult(
            returncode=0,
            stdout='WORKER_READY:{"status": "ok"}\n',
            stderr="",
        )

    real_sleep = asyncio.sleep

    async def fast_sleep(_delay: float) -> None:
        await real_sleep(0.01)

    monkeypatch.setattr(mock, "execute_script", flaky_exec)
    monkeypatch.setattr(asyncio, "sleep", fast_sleep)
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-boot-retry",
            name="Boot Retry",
            capability="image",
            engine="comfyui",
            account_id="acc-1",
            model_name="studio/comfyui",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=10.0,
        )
        await mgr._bootstrap_remote_worker(mock, ep, "ep-sess-1", "tok-123", "job-boot-1")
        assert exec_attempts == 2
    finally:
        await store.close()

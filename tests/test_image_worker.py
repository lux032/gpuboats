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


def _exec_worker_helpers(tmp_path: Path) -> dict[str, object]:
    """Execute only the import/helper definitions of the generated ComfyUI worker script."""
    script = _build_remote_worker_script(_make_image_ep("L4"))
    tree = ast.parse(script)
    token_file = tmp_path / ".gpuboats_ep_token"
    token_file.write_text("test-worker-token", encoding="utf-8")

    # Stop right before the server startup (`_ensure_comfyui()` / `_srv = ...`)
    helper_nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_ensure_comfyui":
            helper_nodes.append(node)
            break
        helper_nodes.append(node)
    mod = ast.Module(body=helper_nodes, type_ignores=[])
    ns: dict[str, object] = {}
    import os

    prev_workdir = os.environ.get("GPUBOATS_WORKDIR")
    os.environ["GPUBOATS_WORKDIR"] = str(tmp_path)
    try:
        exec(compile(mod, "<comfyui_helpers>", "exec"), ns)  # noqa: S102
    finally:
        if prev_workdir is None:
            os.environ.pop("GPUBOATS_WORKDIR", None)
        else:
            os.environ["GPUBOATS_WORKDIR"] = prev_workdir
    return ns


def test_comfyui_filtered_requirements_skips_bloat_and_preinstalled_torch(tmp_path: Path) -> None:
    ns = _exec_worker_helpers(tmp_path)
    build_filtered = ns["_build_filtered_requirements"]
    assert callable(build_filtered)

    comfy_dir = tmp_path / ".gpuboats_comfyui"
    comfy_dir.mkdir(parents=True, exist_ok=True)
    req_file = comfy_dir / "requirements.txt"
    req_file.write_text(
        "\n".join(
            [
                "comfyui-frontend-package==1.61.21",
                "comfyui-workflow-templates==0.11.135",
                "comfyui-embedded-docs==0.5.20",
                "torch",
                "torchsde",
                "torchvision",
                "torchaudio",
                "transformers>=4.50.3",
                "comfy-aimdo==0.6.2",
                "comfy-kitchen==0.2.44",
                "#non essential dependencies:",
                "kornia>=0.7.1",
                "spandrel",
                "PyOpenGL>=3.1.8",
                "comfy-angle",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Case 1: torch & torchvision preinstalled (typical Colab runtime)
    ns["_is_pkg_installed"] = lambda name: name in {"torch", "torchvision"}
    filtered_path = build_filtered(req_file)
    lines = [
        ln.strip()
        for ln in Path(str(filtered_path)).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert "comfyui-frontend-package==1.61.21" in lines
    assert "torchsde" in lines
    assert "torchaudio" in lines  # not installed -> kept
    assert "transformers>=4.50.3" in lines
    assert "comfy-aimdo==0.6.2" in lines
    assert "comfy-kitchen==0.2.44" in lines
    assert "kornia>=0.7.1" in lines
    assert "spandrel" in lines
    assert "torch" not in lines
    assert "torchvision" not in lines
    assert not any("workflow-templates" in ln for ln in lines)
    assert not any("embedded-docs" in ln for ln in lines)
    assert not any("PyOpenGL" in ln for ln in lines)
    assert not any("comfy-angle" in ln for ln in lines)

    # Case 2: fresh env without torch -> keeps torch & torchvision
    ns["_is_pkg_installed"] = lambda _name: False
    filtered_path2 = build_filtered(req_file)
    lines2 = [
        ln.strip()
        for ln in Path(str(filtered_path2)).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert "torch" in lines2
    assert "torchvision" in lines2


def test_comfyui_deps_installer_prefers_uv_falls_back_to_pip_and_is_idempotent(
    tmp_path: Path,
) -> None:
    ns = _exec_worker_helpers(tmp_path)
    install_deps = ns["_install_comfyui_deps"]
    assert callable(install_deps)

    comfy_dir = tmp_path / ".gpuboats_comfyui"
    comfy_dir.mkdir(parents=True, exist_ok=True)
    req_file = comfy_dir / "requirements.txt"
    req_file.write_text("einops\ncomfy-kitchen==0.2.44\n", encoding="utf-8")

    # 1) Fast path: uv succeeds and writes marker
    calls: list[tuple[list[str], int, dict[str, str] | None]] = []

    def fake_run_ok(
        argv: list[str],
        cwd: str | None = None,
        timeout: int = 300,
        capture: bool = False,
        env: dict[str, str] | None = None,
    ) -> str:
        del cwd, capture
        calls.append((list(argv), timeout, env))
        return ""

    ns["_run_cmd"] = fake_run_ok
    ns["_resolve_uv_cmd"] = lambda: ["/usr/local/bin/uv"]
    ns["_is_pkg_installed"] = lambda name: name == "huggingface_hub"

    install_deps(req_file)
    assert len(calls) == 1
    argv, timeout, env = calls[0]
    assert argv[:4] == ["/usr/local/bin/uv", "pip", "install", "--system"]
    assert "--no-cache" in argv
    assert "huggingface_hub" in argv
    assert "hf-xet" in argv
    assert timeout == 300
    assert env is not None and env.get("UV_LINK_MODE") == "copy"

    # 2) Idempotent second call: marker exists -> skips install
    calls.clear()
    install_deps(req_file)
    assert calls == []

    # 3) Fallback path: remove marker and simulate uv failure -> falls back to pip (600s)
    (comfy_dir / ".gpuboats_deps_ref").unlink()

    def fake_run_uv_fails(
        argv: list[str],
        cwd: str | None = None,
        timeout: int = 300,
        capture: bool = False,
        env: dict[str, str] | None = None,
    ) -> str:
        del cwd, capture
        calls.append((list(argv), timeout, env))
        if argv[0] == "/usr/local/bin/uv":
            raise RuntimeError("uv resolver error")
        return ""

    ns["_run_cmd"] = fake_run_uv_fails
    install_deps(req_file)
    assert len(calls) == 2
    assert calls[0][0][0] == "/usr/local/bin/uv"
    pip_argv, pip_timeout, _ = calls[1]
    assert pip_argv[1:4] == ["-m", "pip", "install"]
    assert "--no-cache-dir" in pip_argv
    assert "--prefer-binary" in pip_argv
    assert "--upgrade-strategy" in pip_argv
    assert "--progress-bar" in pip_argv
    assert pip_timeout == 600
    assert (comfy_dir / ".gpuboats_deps_ref").exists()


def _make_minimal_valid_webp_bytes() -> bytes:
    """Build a valid 1x1 lossless WebP (VP8L) payload without requiring Pillow."""
    # VP8L 1x1 bitstream (valid RIFF/WEBP container recognized by _validate_webp_bytes)
    vp8l = b"\x2f\x00\x00\x00\x10\x07\x10\x11\x11\x88\x88\xfe\x07\x00"
    chunk = b"VP8L" + len(vp8l).to_bytes(4, "little") + vp8l
    if len(vp8l) & 1:
        chunk += b"\x00"
    riff_size = 4 + len(chunk)
    return b"RIFF" + riff_size.to_bytes(4, "little") + b"WEBP" + chunk


def test_comfyui_worker_script_exports_high_quality_webp_and_cleans_both_exts() -> None:
    script = _build_remote_worker_script(_make_image_ep("G4"))
    ast.parse(script)
    assert "_export_output_image" in script
    assert "format='WEBP', quality=95, method=4" in script
    assert "OUT_DIR.glob(f'{gid}_*.webp')" in script
    assert "OUT_DIR.glob(f'{gid}_*.png')" in script


@pytest.mark.asyncio
async def test_download_remote_image_outputs_accepts_webp_and_png_and_persists_ext(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from gpu_boats.providers.base import ExecResult

    settings = Settings(data_dir=tmp_path / "data", provider_mode="live")
    store = Storage(tmp_path / "db.sqlite")
    await store.open()
    try:
        await store.create_account(account_id="acc-1", provider="colab", label="Colab")
        mock = MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
        reg = ProviderRegistry()
        reg.register("colab", mock)
        mgr = EndpointManager(settings, store, reg)
        ep = _make_image_ep("G4")

        webp_bytes = _make_minimal_valid_webp_bytes()
        png_bytes = synthesize_deterministic_png(16, 16, prompt="test", seed=7)

        async def fake_download(
            _account_id: str,
            _session: str,
            remote_path: str,
            local_path: Path,
            **_kwargs: object,
        ) -> ExecResult:
            payload = webp_bytes if remote_path.endswith(".webp") else png_bytes
            await asyncio.to_thread(local_path.write_bytes, payload)
            return ExecResult(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(mock, "download", fake_download)

        # WebP output accepted and validated
        payloads = await mgr._download_remote_image_outputs(
            provider=mock,
            ep=ep,
            session="sess-1",
            gen_id="gen-webp-1",
            batch_size=1,
            base_seed=42,
            out_paths=["/content/gpuboats_out/gen-webp-1_0.webp"],
            resolved_seeds=[42],
        )
        assert len(payloads) == 1
        assert payloads[0][0] == 42
        assert payloads[0][1] == webp_bytes
        assert payloads[0][2] == 1 and payloads[0][3] == 1

        # Legacy PNG output still accepted
        png_payloads = await mgr._download_remote_image_outputs(
            provider=mock,
            ep=ep,
            session="sess-1",
            gen_id="gen-png-1",
            batch_size=1,
            base_seed=7,
            out_paths=["/content/gpuboats_out/gen-png-1_0.png"],
            resolved_seeds=[7],
        )
        assert len(png_payloads) == 1
        assert png_payloads[0][1] == png_bytes

        # Mismatched format (PNG bytes in .webp path) rejected
        async def fake_download_mismatch(
            _account_id: str,
            _session: str,
            _remote_path: str,
            local_path: Path,
            **_kwargs: object,
        ) -> ExecResult:
            await asyncio.to_thread(local_path.write_bytes, png_bytes)
            return ExecResult(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(mock, "download", fake_download_mismatch)
        with pytest.raises(EndpointError) as exc_info:
            await mgr._download_remote_image_outputs(
                provider=mock,
                ep=ep,
                session="sess-1",
                gen_id="gen-bad-1",
                batch_size=1,
                base_seed=1,
                out_paths=["/content/gpuboats_out/gen-bad-1_0.webp"],
                resolved_seeds=[1],
            )
        assert exc_info.value.error_code == "IMAGE_OUTPUT_INVALID"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_scale_to_zero_warm_endpoint_survives_control_plane_restart_via_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: scale_to_zero warm GPUs persist worker token in Vault and survive restarts."""
    from gpu_boats.security import CredentialVault

    settings = Settings(data_dir=tmp_path / "data", run_root=tmp_path / "run", provider_mode="live")
    vault = CredentialVault(settings.vault_dir, settings.master_key_path, settings.run_root)
    store = Storage(tmp_path / "db.sqlite")
    await store.open()
    try:
        await store.create_account(account_id="acc-1", provider="colab", label="Colab")
        mock = MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
        orig_caps = mock.capabilities()
        monkeypatch.setattr(mock, "capabilities", lambda: replace(orig_caps, name="colab"))
        reg = ProviderRegistry()
        reg.register("colab", mock)

        mgr1 = EndpointManager(settings, store, reg, vault=vault)

        async def fake_bootstrap(*_args: object, **_kwargs: object) -> None:
            return None

        monkeypatch.setattr(mgr1, "_bootstrap_remote_worker", fake_bootstrap)

        ep = await store.create_endpoint(
            endpoint_id="ep-studio-survive",
            name="Studio Survive",
            capability="image",
            engine="comfyui",
            account_id="acc-1",
            model_name="studio/comfyui",
            model_revision=None,
            quantization="auto",
            accelerator="A100",
            lifecycle_mode="scale_to_zero",
            idle_ttl_seconds=14400,
            max_session_seconds=43200,
            max_daily_cu=100.0,
        )
        warmed = await mgr1.wake(ep.id)
        assert warmed.state == "warm"
        assert warmed.provider_runtime_id is not None

        # Simulate Control Plane restart: brand-new EndpointManager with empty in-memory tokens
        mgr2 = EndpointManager(settings, store, reg, vault=vault)
        assert ep.id not in mgr2._worker_tokens

        async def fake_probe_ok(*_args: object, **_kwargs: object) -> str:
            return "ok"

        monkeypatch.setattr(mgr2, "_probe_remote_healthz", fake_probe_ok)
        reaped = await mgr2.reap_stale_endpoints(include_warming=True)
        assert reaped == 0

        after = await store.get_endpoint(ep.id)
        assert after is not None
        assert after.state == "warm"
        assert after.provider_runtime_id == warmed.provider_runtime_id
        assert ep.id in mgr2._worker_tokens
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_stage_remote_uploaded_lora_caches_per_runtime_and_retries_lchk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uploaded LoRAs cache in-memory per runtime_id and retry transient rc=-15 on lchk."""
    import asyncio
    import hashlib
    import json as _json

    from gpu_boats.providers.base import ExecResult

    settings = Settings(data_dir=tmp_path / "data", provider_mode="live")
    store = Storage(tmp_path / "db.sqlite")
    await store.open()
    try:
        lora_dir = settings.data_dir / "media_loras"
        lora_dir.mkdir(parents=True, exist_ok=True)
        payload = b"dummy-lora-bytes-for-cache-test"
        sha = hashlib.sha256(payload).hexdigest()
        obj_key = "test-lora_abc123_0001.safetensors"
        (lora_dir / obj_key).write_bytes(payload)

        mock = MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
        reg = ProviderRegistry()
        reg.register("colab", mock)
        mgr = EndpointManager(settings, store, reg)

        ep = _make_image_ep("L4").model_copy(
            update={"provider_runtime_id": "gpu-l4-rt-1", "session_name": "sess-l4-1"}
        )
        worker_loras = [
            {
                "id": "test-lora",
                "repo_id": "local/uploads",
                "repo_file": f"{sha[:12]}_style.safetensors",
                "filename": "style.safetensors",
                "size_gib": 0.25,
                "strength": 0.8,
                "source_type": "upload",
                "source_url": None,
                "object_key": obj_key,
                "sha256": sha,
            }
        ]
        cache_name = EndpointManager._remote_lora_cache_filename(
            "local/uploads", f"{sha[:12]}_style.safetensors", "style.safetensors"
        )
        remote_path = f"/content/.gpuboats_comfyui/models/loras/{cache_name}"

        exec_calls: list[str] = []
        upload_calls: list[str] = []
        lchk_calls = 0

        async def fake_exec(
            _acc: str, _sess: str, _script: Path, *, job_id: str | None = None, **_kw: object
        ) -> ExecResult:
            nonlocal lchk_calls
            jid = str(job_id or "")
            exec_calls.append(jid)
            if jid.endswith("-lchk"):
                lchk_calls += 1
                if lchk_calls == 1:
                    return ExecResult(
                        returncode=0,
                        stdout=f"LORA_SHA:{_json.dumps({remote_path: ''})}\n",
                        stderr="",
                    )
                if lchk_calls == 2:
                    # Simulate transient Colab WS disconnect on first attempt after restart
                    return ExecResult(returncode=-15, stdout="", stderr="Connection was lost.")
                return ExecResult(
                    returncode=0,
                    stdout=f"LORA_SHA:{_json.dumps({remote_path: sha})}\n",
                    stderr="",
                )
            return ExecResult(returncode=0, stdout="", stderr="")

        async def fake_upload(
            _acc: str, _sess: str, _local: Path, rpath: str, **_kw: object
        ) -> ExecResult:
            upload_calls.append(rpath)
            return ExecResult(returncode=0, stdout="", stderr="")

        async def fast_sleep(_delay: float) -> None:
            return None

        monkeypatch.setattr(mock, "execute_script", fake_exec)
        monkeypatch.setattr(mock, "upload", fake_upload)
        monkeypatch.setattr(asyncio, "sleep", fast_sleep)

        # 1) First generation: checks remote, uploads once, verifies once
        await mgr._stage_remote_non_hf_loras(
            provider=mock, ep=ep, session="sess-l4-1", gen_id="g1", worker_loras=worker_loras
        )
        assert len(upload_calls) == 1
        assert len(exec_calls) == 2  # lchk + lver

        # 2) Second generation on SAME runtime: 0 remote calls, 0 uploads!
        exec_calls.clear()
        upload_calls.clear()
        await mgr._stage_remote_non_hf_loras(
            provider=mock, ep=ep, session="sess-l4-1", gen_id="g2", worker_loras=worker_loras
        )
        assert exec_calls == []
        assert upload_calls == []

        # 3) Simulated restart: lchk hits rc=-15 then retries and hits cache -> 0 uploads!
        mgr._verified_remote_loras.clear()
        await mgr._stage_remote_non_hf_loras(
            provider=mock, ep=ep, session="sess-l4-1", gen_id="g3", worker_loras=worker_loras
        )
        assert len(exec_calls) == 2  # 1 failed rc=-15 + 1 succeeded retry
        assert upload_calls == []
    finally:
        await store.close()


def test_comfyui_worker_supports_moss_image_validation_and_graph_rendering() -> None:
    import hashlib
    import json
    import re
    from collections.abc import Callable
    from types import SimpleNamespace
    from typing import Any, cast

    from gpu_boats.image_presets import (
        MINIMAX_H3_PROMPT_EXPANDER_ASSET,
        get_image_preset,
        serialize_image_preset,
    )

    src = _build_remote_worker_script(_make_image_ep("L4"))
    compile(src, "comfy_worker_moss_l4.py", "exec")

    tree = ast.parse(src)
    wanted = {
        "_align_multiple",
        "_build_graph",
        "_validate_comfyui_nodes",
        "_local_asset_filename",
        "_validate_asset",
    }
    fn_nodes: list[ast.stmt] = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]

    # 1. Actually execute _validate_comfyui_nodes against mocked /object_info payloads
    mock_obj_info: dict[str, Any] = {}

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    fake_urllib = SimpleNamespace(
        request=SimpleNamespace(urlopen=lambda _url, timeout=15: _FakeResp(mock_obj_info))
    )
    ns: dict[str, Any] = {
        "ACCELERATOR": "L4",
        "COMFY_PORT": 8188,
        "urllib": fake_urllib,
        "json": json,
        "hashlib": hashlib,
        "re": re,
        "_ALLOWED_SUBDIRS": {"checkpoints", "diffusion_models", "text_encoders", "vae", "loras"},
        "_SAFE_FNAME_RE": re.compile(
            r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.safetensors$", re.IGNORECASE
        ),
        "_SAFE_REPO_RE": re.compile(
            r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
        ),
    }
    code = compile(ast.Module(body=fn_nodes, type_ignores=[]), "<moss_worker>", "exec")
    exec(code, ns)  # noqa: S102
    build_graph = cast(Callable[..., dict[str, Any]], ns["_build_graph"])
    validate_nodes = cast(Callable[[], None], ns["_validate_comfyui_nodes"])
    validate_asset = cast(Callable[[dict[str, Any]], dict[str, Any]], ns["_validate_asset"])

    all_nodes = {
        "CheckpointLoaderSimple",
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "LoraLoader",
        "LoraLoaderModelOnly",
        "CLIPTextEncode",
        "TextEncodeQwenImageEdit",
        "EmptyLatentImage",
        "EmptySD3LatentImage",
        "EmptyFlux2LatentImage",
        "LoadImage",
        "ImageScale",
        "VAEEncode",
        "RepeatLatentBatch",
        "KSampler",
        "VAEDecode",
        "VAEDecodeTiled",
        "SaveImage",
        "MiniMaxH3ImageConditioning",
        "ConditioningZeroOut",
        "TextGenerateV2",
        "PreviewAny",
        "PrimitiveStringMultiline",
    }
    base_obj_info: dict[str, Any] = {name: {} for name in all_nodes}
    base_obj_info["CLIPLoader"] = {
        "input": {"required": {"type": [["cosmos", "qwen_image", "minimax", "moss_image"]]}}
    }

    # Complete installation passes
    mock_obj_info.clear()
    mock_obj_info.update(base_obj_info)
    validate_nodes()

    # Missing EmptyFlux2LatentImage rejected
    mock_obj_info.clear()
    mock_obj_info.update({k: v for k, v in base_obj_info.items() if k != "EmptyFlux2LatentImage"})
    with pytest.raises(RuntimeError, match="EmptyFlux2LatentImage"):
        validate_nodes()

    # Missing moss_image CLIP type rejected
    mock_obj_info.clear()
    mock_obj_info.update(base_obj_info)
    mock_obj_info["CLIPLoader"] = {
        "input": {"required": {"type": [["cosmos", "qwen_image", "minimax"]]}}
    }
    with pytest.raises(RuntimeError, match="CLIPLoader missing type: moss_image"):
        validate_nodes()

    # 2. Content-SHA256 cache deduplication preserves repo provenance across Comfy-Org repos
    moss = get_image_preset("moss-image-sft")
    assert moss is not None
    preset_dict = serialize_image_preset(moss, accelerator="L4")
    moss_te_asset = next(
        a for a in preset_dict["assets"] if a["filename"] == "qwen3.5_9b_w4a8_gptq.safetensors"
    )
    h3_pe_asset = {
        "repo_id": MINIMAX_H3_PROMPT_EXPANDER_ASSET.repo_id,
        "repo_file": MINIMAX_H3_PROMPT_EXPANDER_ASSET.repo_file,
        "subdir": MINIMAX_H3_PROMPT_EXPANDER_ASSET.subdir,
        "filename": MINIMAX_H3_PROMPT_EXPANDER_ASSET.filename,
        "size_gib": MINIMAX_H3_PROMPT_EXPANDER_ASSET.size_gib,
        "shared": MINIMAX_H3_PROMPT_EXPANDER_ASSET.shared,
        "sha256": MINIMAX_H3_PROMPT_EXPANDER_ASSET.sha256,
    }
    val_moss_te = validate_asset(moss_te_asset)
    val_h3_pe = validate_asset(h3_pe_asset)
    assert val_moss_te["repo_id"] == "Comfy-Org/MOSS-Image"
    assert val_h3_pe["repo_id"] == "Comfy-Org/Qwen3.5"
    assert val_moss_te["local_filename"] == val_h3_pe["local_filename"]
    with pytest.raises(ValueError, match="INVALID_ASSET_SHA256"):
        validate_asset({**moss_te_asset, "sha256": "not-a-valid-sha"})

    # 3. txt2img with 16-px snap + LoRA
    g_t2i = build_graph(
        preset_dict,
        {
            "mode": "txt2img",
            "prompt": "candid portrait by window light",
            "width": 1030,
            "height": 1545,
        },
        [],
        "gb_moss",
        loras=[{"filename": "asian_style.safetensors", "strength": 0.75}],
        seed_override=123,
    )
    assert g_t2i["2"]["inputs"]["type"] == "moss_image"
    assert g_t2i["6"]["class_type"] == "EmptyFlux2LatentImage"
    assert g_t2i["6"]["inputs"]["width"] == 1024
    assert g_t2i["6"]["inputs"]["height"] == 1552
    assert g_t2i["L0"]["class_type"] == "LoraLoaderModelOnly"
    assert g_t2i["7"]["inputs"]["model"] == ["L0", 0]
    assert g_t2i["8"]["class_type"] == "VAEDecode"
    assert "nsfw" not in g_t2i["5"]["inputs"]["text"].lower()

    # 4. img2img with 16-px snap
    g_i2i = build_graph(
        preset_dict,
        {
            "mode": "img2img",
            "prompt": "soft daylight",
            "width": 1350,
            "height": 1799,
            "denoise": 0.65,
        },
        ["ref.png"],
        "gb_moss_i2i",
        loras=[],
        seed_override=456,
    )
    assert g_i2i["10"]["class_type"] == "LoadImage"
    assert g_i2i["12"]["inputs"]["width"] == 1344
    assert g_i2i["12"]["inputs"]["height"] == 1792
    assert g_i2i["11"]["class_type"] == "VAEEncode"
    assert g_i2i["7"]["inputs"]["denoise"] == pytest.approx(0.65)

    # 5. Aligned-area tiled VAE threshold parity (2048x2048 vs 2041x2057 -> 2048x2064)
    g_2k = build_graph(
        preset_dict,
        {"mode": "txt2img", "prompt": "2k", "width": 2048, "height": 2048},
        [],
        "gb_moss_2k",
        loras=[],
        seed_override=700,
    )
    assert g_2k["8"]["class_type"] == "VAEDecode"

    g_tiled = build_graph(
        preset_dict,
        {
            "mode": "txt2img",
            "prompt": "highres 2k portrait",
            "width": 2041,
            "height": 2057,
        },
        [],
        "gb_moss_tiled",
        loras=[],
        seed_override=789,
    )
    assert g_tiled["6"]["class_type"] == "EmptyFlux2LatentImage"
    assert g_tiled["6"]["inputs"]["width"] == 2048
    assert g_tiled["6"]["inputs"]["height"] == 2064
    assert g_tiled["8"]["class_type"] == "VAEDecodeTiled"






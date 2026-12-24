"""Unit tests for single-account GPU preemption fallback ladder and hunting loop."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from gpu_boats.config import Settings
from gpu_boats.endpoints import EndpointError, EndpointManager
from gpu_boats.models import (
    AcceleratorTierSpec,
    AccountStatus,
    EndpointChatRequest,
    HuntingConfig,
    UpdateEndpointRequest,
)
from gpu_boats.providers.base import ExecResult, ProviderCapacityError
from gpu_boats.providers.colab import ColabProvider
from gpu_boats.providers.mock import MockProvider
from gpu_boats.providers.registry import ProviderRegistry
from gpu_boats.security import CredentialVault
from gpu_boats.storage import Storage


async def _make_env(
    tmp_path: Path,
    *,
    unavailable: set[str] | None = None,
    fail_remaining: dict[str, int] | None = None,
    fail_error: str | None = None,
    hunting_sleep_scale: float = 0.0005,
    kill_switch: bool = False,
) -> tuple[Storage, MockProvider, EndpointManager, Settings]:
    settings = Settings(
        data_dir=tmp_path / "data",
        provider_mode="mock",
        gpu_kill_switch=kill_switch,
    )
    store = Storage(tmp_path / "test.db")
    await store.open()
    await store.create_account(account_id="acc-1", provider="colab", label="Main Colab")
    mock = MockProvider(
        tmp_path / "logs",
        create_delay=0.0,
        exec_delay=0.0,
        unavailable_accelerators=unavailable,
        fail_create_remaining=fail_remaining,
        fail_create_error=fail_error,
    )
    reg = ProviderRegistry()
    reg.register("colab", mock)
    reg.register("mock", mock)
    mgr = EndpointManager(
        settings,
        store,
        reg,
        hunting_sleep_scale=hunting_sleep_scale,
    )
    return store, mock, mgr, settings


@pytest.mark.asyncio
async def test_fallback_ladder_acquires_t4_and_meters_at_t4_rate(tmp_path: Path) -> None:
    store, mock, mgr, _ = await _make_env(tmp_path, unavailable={"L4", "A100"})
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-fb",
            name="Fallback LLM",
            capability="llm",
            engine="vllm",
            account_id="acc-1",
            model_name="Qwen/Qwen2.5-3B-Instruct",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            accelerator_fallback=[
                AcceleratorTierSpec(accelerator="L4", high_mem=False),
                AcceleratorTierSpec(accelerator="A100", high_mem=True),
                AcceleratorTierSpec(accelerator="T4", high_mem=False),
            ],
            hunting_config=HuntingConfig(enabled=False, inter_tier_cooldown_seconds=10),
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=10.0,
        )
        woken = await mgr.wake(ep.id)
        assert woken.state == "warm"
        assert woken.accelerator == "L4"
        assert woken.active_accelerator == "T4"
        assert woken.active_high_mem is False
        # T4 2-minute startup CU is ~0.0653 (much less than L4 ~0.1607)
        assert 0.0 < woken.daily_estimated_cu < 0.10
        assert [c["accelerator"] for c in mock.create_calls] == ["L4", "A100", "T4"]
        assert mock.create_calls[1]["high_mem"] is True
        assert all(c["fast_fail"] is True for c in mock.create_calls)
    finally:
        await mgr.wait_hunting_tasks()
        await store.close()


@pytest.mark.asyncio
async def test_fallback_skips_unaffordable_tier_before_probing(tmp_path: Path) -> None:
    store, mock, mgr, _ = await _make_env(tmp_path)
    try:
        # max_daily_cu=0.10: A100 2-min startup is ~0.3923 (> 0.10), T4 is ~0.0653 (<= 0.10)
        ep = await store.create_endpoint(
            endpoint_id="ep-budget",
            name="Budget Skip",
            capability="llm",
            engine="vllm",
            account_id="acc-1",
            model_name="Qwen/Qwen2.5-3B-Instruct",
            model_revision=None,
            quantization="auto",
            accelerator="A100",
            accelerator_fallback=[
                AcceleratorTierSpec(accelerator="A100", high_mem=True),
                AcceleratorTierSpec(accelerator="T4", high_mem=False),
            ],
            hunting_config=HuntingConfig(enabled=False),
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=0.10,
        )
        woken = await mgr.wake(ep.id)
        assert woken.state == "warm"
        assert woken.active_accelerator == "T4"
        assert [c["accelerator"] for c in mock.create_calls] == ["T4"]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_background_hunting_succeeds_on_second_round(tmp_path: Path) -> None:
    store, mock, mgr, _ = await _make_env(
        tmp_path,
        unavailable={"L4"},
        fail_remaining={"T4": 1},
        hunting_sleep_scale=0.0005,
    )
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-hunt-ok",
            name="Hunt Success",
            capability="llm",
            engine="vllm",
            account_id="acc-1",
            model_name="Qwen/Qwen2.5-3B-Instruct",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            accelerator_fallback=[
                AcceleratorTierSpec(accelerator="L4", high_mem=False),
                AcceleratorTierSpec(accelerator="T4", high_mem=False),
            ],
            hunting_config=HuntingConfig(
                enabled=True,
                inter_tier_cooldown_seconds=10,
                round_backoff_seconds=[60, 120],
                max_duration_seconds=1800,
            ),
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=10.0,
            lifecycle_mode="always_on",
        )
        first = await mgr.wake(ep.id)
        assert first.state == "hunting"
        assert first.hunting_attempts == 1
        assert first.daily_estimated_cu == 0.0

        await mgr.wait_hunting_tasks(timeout_seconds=5.0)
        final = await store.get_endpoint(ep.id)
        assert final is not None
        assert final.state == "warm"
        assert final.active_accelerator == "T4"
        assert final.keep_warm_active is True
        assert final.hunting_attempts == 0
        assert [c["accelerator"] for c in mock.create_calls] == ["L4", "T4", "L4", "T4"]
    finally:
        await mgr.wait_hunting_tasks()
        await store.close()


@pytest.mark.asyncio
async def test_hunting_rejects_invoke_and_cancels_cleanly_at_zero_cu(tmp_path: Path) -> None:
    store, _mock, mgr, _ = await _make_env(
        tmp_path,
        unavailable={"L4", "T4"},
        hunting_sleep_scale=0.05,  # keeps round 2 waiting ~3s so we can inspect and cancel
    )
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-hunt-cancel",
            name="Hunt Cancel",
            capability="llm",
            engine="vllm",
            account_id="acc-1",
            model_name="Qwen/Qwen2.5-3B-Instruct",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            accelerator_fallback=[
                AcceleratorTierSpec(accelerator="L4"),
                AcceleratorTierSpec(accelerator="T4"),
            ],
            hunting_config=HuntingConfig(
                enabled=True,
                inter_tier_cooldown_seconds=10,
                round_backoff_seconds=[60],
                max_duration_seconds=1800,
            ),
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=10.0,
        )
        hunted = await mgr.wake(ep.id)
        assert hunted.state == "hunting"

        # Runtime-bound PATCH while hunting must be rejected with 409
        with pytest.raises(EndpointError) as patch_exc:
            await mgr.update_endpoint(
                ep.id,
                UpdateEndpointRequest(accelerator="T4"),
            )
        assert patch_exc.value.status_code == 409
        assert patch_exc.value.error_code == "ENDPOINT_MUST_BE_SLEEPING"

        # Inference call while hunting returns 503 ENDPOINT_HUNTING
        with pytest.raises(EndpointError) as inv_exc:
            await mgr.invoke_chat(
                ep.id,
                EndpointChatRequest(messages=[{"role": "user", "content": "hi"}]),
            )
        assert inv_exc.value.status_code == 503
        assert inv_exc.value.error_code == "ENDPOINT_HUNTING"
        assert inv_exc.value.retry_after == 30

        slept = await mgr.sleep(ep.id)
        assert slept.state == "sleeping"
        assert slept.pause_reason == "manual"
        assert slept.daily_estimated_cu == 0.0
        assert slept.hunting_attempts == 0
        assert slept.hunting_started_at is None
    finally:
        await mgr.wait_hunting_tasks()
        await store.close()


@pytest.mark.asyncio
async def test_hunting_aborts_on_non_transient_auth_error(tmp_path: Path) -> None:
    store, _mock, mgr, _ = await _make_env(
        tmp_path,
        fail_error="HTTP 401 Unauthorized: oauth invalid_grant",
        hunting_sleep_scale=0.0005,
    )
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-auth-fail",
            name="Auth Fail",
            capability="image",
            engine="comfyui",
            account_id="acc-1",
            model_name="wai-anima",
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
        with pytest.raises(EndpointError) as exc_info:
            await mgr.wake(ep.id)
        assert exc_info.value.error_code == "ENDPOINT_WAKE_FAILED"
        refreshed = await store.get_endpoint(ep.id)
        assert refreshed is not None
        assert refreshed.state == "error"
        assert refreshed.pause_reason == "account_inactive"
    finally:
        await mgr.wait_hunting_tasks()
        await store.close()


@pytest.mark.asyncio
async def test_hunting_times_out_cleanly_with_hunt_timeout(tmp_path: Path) -> None:
    store, _mock, mgr, _ = await _make_env(
        tmp_path,
        unavailable={"L4"},
        hunting_sleep_scale=0.0002,
    )
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-timeout",
            name="Hunt Timeout",
            capability="image",
            engine="comfyui",
            account_id="acc-1",
            model_name="wai-anima",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            hunting_config=HuntingConfig(
                enabled=True,
                inter_tier_cooldown_seconds=10,
                round_backoff_seconds=[60],
                max_duration_seconds=60,
            ),
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=10.0,
        )
        hunted = await mgr.wake(ep.id)
        assert hunted.state == "hunting"
        await mgr.wait_hunting_tasks(timeout_seconds=5.0)
        final = await store.get_endpoint(ep.id)
        assert final is not None
        assert final.state == "sleeping"
        assert final.pause_reason == "hunt_timeout"
        assert final.daily_estimated_cu == 0.0
    finally:
        await mgr.wait_hunting_tasks()
        await store.close()


@pytest.mark.asyncio
async def test_kill_switch_stops_active_hunting_via_reap(tmp_path: Path) -> None:
    store, _mock, mgr, settings = await _make_env(
        tmp_path,
        unavailable={"L4"},
        hunting_sleep_scale=0.1,
    )
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-ks",
            name="Hunt Kill Switch",
            capability="image",
            engine="comfyui",
            account_id="acc-1",
            model_name="wai-anima",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            hunting_config=HuntingConfig(enabled=True),
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=10.0,
        )
        hunted = await mgr.wake(ep.id)
        assert hunted.state == "hunting"
        await asyncio.sleep(0.01)

        settings.gpu_kill_switch = True
        reaped = await mgr.reap_stale_endpoints()
        assert reaped >= 1
        await asyncio.sleep(0.01)
        final = await store.get_endpoint(ep.id)
        assert final is not None
        assert final.state == "sleeping"
        assert final.pause_reason == "kill_switch"
    finally:
        await mgr.wait_hunting_tasks()
        await store.close()


@pytest.mark.asyncio
async def test_colab_backend_rejected_accelerator_raises_entitlement_capacity_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "vault.key", tmp_path / "run")
    provider = ColabProvider(vault, tmp_path / "logs", colab_bin="colab")

    async def fake_run_cli(*args: object, **kwargs: object) -> ExecResult:
        return ExecResult(
            returncode=1,
            stdout="",
            stderr=(
                "[colab] Backend rejected accelerator 'G4'. You may not have quota or "
                "entitlement for this accelerator on your account. Try a different one "
                "(e.g. --gpu T4) or omit --gpu/--tpu for a CPU runtime."
            ),
        )

    monkeypatch.setattr(provider, "_run_cli", fake_run_cli)
    with pytest.raises(ProviderCapacityError) as exc_info:
        await provider.create_runtime(
            "acc-1",
            "ep-test-sess",
            "G4",
            job_id="ep-test",
            high_mem=True,
            fast_fail=True,
        )
    assert exc_info.value.confirmed_no_runtime is True
    assert exc_info.value.entitlement_rejected is True


@pytest.mark.asyncio
async def test_entitlement_rejected_tier_falls_through_without_freezing_account(
    tmp_path: Path,
) -> None:
    store, mock, mgr, _ = await _make_env(tmp_path)
    orig_create = mock.create_runtime

    async def rejecting_create(
        account_id: str,
        session_name: str,
        accelerator: str,
        *,
        job_id: str,
        cancel_event: asyncio.Event | None = None,
        high_mem: bool = False,
        fast_fail: bool = False,
    ) -> str:
        if accelerator.upper() == "G4":
            raise ProviderCapacityError(
                "colab new accelerator rejected (1): Backend rejected accelerator 'G4'",
                confirmed_no_runtime=True,
                entitlement_rejected=True,
            )
        return await orig_create(
            account_id,
            session_name,
            accelerator,
            job_id=job_id,
            cancel_event=cancel_event,
            high_mem=high_mem,
            fast_fail=fast_fail,
        )

    mock.create_runtime = rejecting_create  # type: ignore[method-assign]
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-g4-fallback",
            name="Studio G4 Fallback",
            capability="image",
            engine="comfyui",
            account_id="acc-1",
            model_name="studio/comfyui",
            model_revision=None,
            quantization="auto",
            accelerator="G4",
            accelerator_fallback=[
                AcceleratorTierSpec(accelerator="G4", high_mem=True),
                AcceleratorTierSpec(accelerator="H100", high_mem=True),
                AcceleratorTierSpec(accelerator="A100", high_mem=True),
                AcceleratorTierSpec(accelerator="L4", high_mem=True),
            ],
            hunting_config=HuntingConfig(enabled=True, inter_tier_cooldown_seconds=10),
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=100.0,
        )
        woken = await mgr.wake(ep.id)
        assert woken.state == "warm"
        assert woken.active_accelerator == "H100"
        assert woken.active_high_mem is True
        acc = await store.get_account("acc-1")
        assert acc is not None
        assert acc.status == AccountStatus.ACTIVE
    finally:
        await mgr.wait_hunting_tasks()
        await store.close()


@pytest.mark.asyncio
async def test_all_tiers_entitlement_rejected_settles_to_sleeping_without_freeze_or_hunt(
    tmp_path: Path,
) -> None:
    store, mock, mgr, _ = await _make_env(tmp_path)

    async def always_reject(
        account_id: str,
        session_name: str,
        accelerator: str,
        *,
        job_id: str,
        cancel_event: asyncio.Event | None = None,
        high_mem: bool = False,
        fast_fail: bool = False,
    ) -> str:
        raise ProviderCapacityError(
            f"colab new accelerator rejected (1): Backend rejected accelerator '{accelerator}'",
            confirmed_no_runtime=True,
            entitlement_rejected=True,
        )

    mock.create_runtime = always_reject  # type: ignore[method-assign]
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-all-rejected",
            name="All Unentitled",
            capability="image",
            engine="comfyui",
            account_id="acc-1",
            model_name="studio/comfyui",
            model_revision=None,
            quantization="auto",
            accelerator="G4",
            accelerator_fallback=[AcceleratorTierSpec(accelerator="G4", high_mem=True)],
            hunting_config=HuntingConfig(enabled=True),
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=100.0,
        )
        with pytest.raises(EndpointError) as exc_info:
            await mgr.wake(ep.id)
        assert exc_info.value.error_code == "ENDPOINT_WAKE_FAILED"
        refreshed = await store.get_endpoint(ep.id)
        assert refreshed is not None
        assert refreshed.state == "sleeping"
        assert refreshed.provider_runtime_id is None
        assert refreshed.session_name is None
        assert refreshed.daily_estimated_cu == 0.0
        acc = await store.get_account("acc-1")
        assert acc is not None
        assert acc.status == AccountStatus.ACTIVE
    finally:
        await mgr.wait_hunting_tasks()
        await store.close()


@pytest.mark.asyncio
async def test_mixed_entitlement_rejection_and_capacity_miss_still_hunts(tmp_path: Path) -> None:
    store, mock, mgr, _ = await _make_env(tmp_path, hunting_sleep_scale=0.05)

    async def mixed_create(
        account_id: str,
        session_name: str,
        accelerator: str,
        *,
        job_id: str,
        cancel_event: asyncio.Event | None = None,
        high_mem: bool = False,
        fast_fail: bool = False,
    ) -> str:
        if accelerator.upper() == "G4":
            raise ProviderCapacityError(
                "colab new accelerator rejected (1): Backend rejected accelerator 'G4'",
                confirmed_no_runtime=True,
                entitlement_rejected=True,
            )
        raise ProviderCapacityError(
            f"colab new capacity denied (1): Cannot assign {accelerator}",
            confirmed_no_runtime=True,
            entitlement_rejected=False,
        )

    mock.create_runtime = mixed_create  # type: ignore[method-assign]
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-mixed-hunt",
            name="Mixed Hunt",
            capability="image",
            engine="comfyui",
            account_id="acc-1",
            model_name="studio/comfyui",
            model_revision=None,
            quantization="auto",
            accelerator="G4",
            accelerator_fallback=[
                AcceleratorTierSpec(accelerator="G4", high_mem=True),
                AcceleratorTierSpec(accelerator="A100", high_mem=True),
            ],
            hunting_config=HuntingConfig(
                enabled=True,
                inter_tier_cooldown_seconds=10,
                round_backoff_seconds=[60],
                max_duration_seconds=1800,
            ),
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=100.0,
        )
        hunted = await mgr.wake(ep.id)
        assert hunted.state == "hunting"
        assert hunted.daily_estimated_cu == 0.0
        assert hunted.hunting_status_detail is not None
        assert "account lacks G4" in hunted.hunting_status_detail
        acc = await store.get_account("acc-1")
        assert acc is not None
        assert acc.status == AccountStatus.ACTIVE
        await mgr.sleep(ep.id)
    finally:
        await mgr.wait_hunting_tasks()
        await store.close()


@pytest.mark.asyncio
async def test_colab_http_503_with_401_or_403_in_session_hex_is_capacity_not_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: hex session IDs like 'ep-76ce7e67e6c5-cb7401d8' must not trigger HTTP 401/403."""
    from gpu_boats.endpoints import _is_non_transient_hunt_error, _is_transient_capacity_miss
    from gpu_boats.providers.base import ExecResult
    from gpu_boats.providers.colab import ColabProvider, ColabProviderError
    from gpu_boats.security import CredentialVault

    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    prov = ColabProvider(vault, tmp_path / "logs", fast_503_threshold_seconds=0.0)

    for hex_sess in ("ep-76ce7e67e6c5-cb7401d8", "ep-76ce7e67e6c5-ab403cde"):
        stderr_503 = (
            "[colab] Backend returned HTTP 503 while allocating A100. "
            "Otherwise, capacity for this runtime may be temporarily unavailable."
        )
        stdout_hex = f"[colab] Creating session '{hex_sess}'...\n"

        async def fake_run_cli(
            *_args: object,
            _out: str = stdout_hex,
            _err: str = stderr_503,
            **_kwargs: object,
        ) -> ExecResult:
            return ExecResult(returncode=1, stdout=_out, stderr=_err)

        monkeypatch.setattr(prov, "_run_cli", fake_run_cli)
        with pytest.raises(ProviderCapacityError) as exc_info:
            await prov.create_runtime(
                "acc-1", hex_sess, accelerator="A100", high_mem=True, job_id="job-1"
            )
        assert exc_info.value.confirmed_no_runtime is True
        assert exc_info.value.entitlement_rejected is False

        # Also verify endpoints.py error classifiers with session name embedded in error text
        wrapped = RuntimeError(f"session '{hex_sess}': {stderr_503}")
        is_non_trans, pause_reason = _is_non_transient_hunt_error(wrapped)
        assert is_non_trans is False
        assert pause_reason is None
        assert _is_transient_capacity_miss(wrapped) is True

    # Genuine HTTP 401/403 must still be classified as non-capacity auth errors
    for auth_err in (
        "[colab] Backend returned HTTP 401 while allocating A100 (capacity check)",
        "[colab] status=403 while allocating G4 (temporarily unavailable)",
    ):

        async def fake_run_auth(
            *_args: object,
            _err: str = auth_err,
            **_kwargs: object,
        ) -> ExecResult:
            return ExecResult(returncode=1, stdout="", stderr=_err)

        monkeypatch.setattr(prov, "_run_cli", fake_run_auth)
        with pytest.raises(ColabProviderError) as auth_exc_info:
            await prov.create_runtime(
                "acc-1", "ep-clean-1234abcd", accelerator="A100", job_id="job-2"
            )
        assert not isinstance(auth_exc_info.value, ProviderCapacityError)
        is_non_trans, pause_reason = _is_non_transient_hunt_error(auth_exc_info.value)
        assert is_non_trans is True
        assert pause_reason == "account_inactive"
        assert _is_transient_capacity_miss(auth_exc_info.value) is False


@pytest.mark.asyncio
async def test_mixed_vram_ladder_persists_tier_caps_and_clamps_context_offline(
    tmp_path: Path,
) -> None:
    """Tasks 2.1 + 2.2: A100->L4 ladder persists tier_max_model_lens and clamps ctx offline."""
    import struct

    import httpx

    from gpu_boats.endpoints import _build_remote_worker_script
    from gpu_boats.models import CreateEndpointRequest
    from gpu_boats.scheduler import Scheduler
    from gpu_boats.security import CredentialVault
    from gpu_boats.services import ControlPlaneServices, ServiceError
    from gpu_boats.templates import TemplateRegistry

    kvs: list[tuple[str, int, str | int]] = [
        ("general.architecture", 8, "qwen2"),
        ("general.type", 8, "model"),
        ("general.file_type", 4, 15),
        ("qwen2.block_count", 4, 40),
        ("qwen2.context_length", 4, 32768),
        ("qwen2.embedding_length", 4, 5120),
        ("qwen2.attention.head_count", 4, 40),
        ("qwen2.attention.head_count_kv", 4, 8),
        ("qwen2.attention.key_length", 4, 128),
        ("qwen2.attention.value_length", 4, 128),
    ]
    buf = bytearray(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 354, len(kvs)))
    for k, vt, val in kvs:
        kb = k.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)))
        buf.extend(kb)
        buf.extend(struct.pack("<I", vt))
        if vt == 8:
            vb = str(val).encode("utf-8")
            buf.extend(struct.pack("<Q", len(vb)))
            buf.extend(vb)
        else:
            buf.extend(struct.pack("<I", int(val)))
    hdr = bytes(buf)
    api_info_calls = 0

    def _hf_handler(request: httpx.Request) -> httpx.Response:
        nonlocal api_info_calls
        url = str(request.url)
        if "/api/models/org/qwen-24b-gguf" in url and "/tree/" not in url:
            api_info_calls += 1
            return httpx.Response(
                200,
                json={
                    "id": "org/qwen-24b-gguf",
                    "sha": "e" * 40,
                    "gated": False,
                    "siblings": [
                        {
                            "rfilename": "qwen-24b-Q4_K_M.gguf",
                            "size": int(16.0 * (1024**3)),
                            "lfs": {"size": int(16.0 * (1024**3)), "sha256": "f" * 64},
                        }
                    ],
                },
            )
        if "/resolve/" in url and url.endswith(".gguf"):
            return httpx.Response(206, content=hdr)
        return httpx.Response(404)

    settings = Settings(
        data_dir=tmp_path / "data",
        templates_dir=Path("templates"),
        provider_mode="mock",
    )
    store = Storage(settings.db_path)
    await store.open()
    await store.create_account(account_id="acc-mix", label="Mix", provider="colab")
    mock = MockProvider(settings.log_dir)
    reg = ProviderRegistry()
    reg.register("colab", mock)
    vault = CredentialVault(settings.vault_dir, settings.master_key_path, settings.run_root)
    mgr = EndpointManager(settings, store, reg, vault=vault, hunting_sleep_scale=0.0)
    sched = Scheduler(settings, store, reg)
    services = ControlPlaneServices(
        settings,
        store,
        reg,
        sched,
        TemplateRegistry(settings.templates_dir),
        vault=vault,
        endpoints=mgr,
    )
    services._hf_transport = httpx.MockTransport(_hf_handler)  # type: ignore[attr-defined]

    try:
        # 1. Mixed ladder A100 -> L4 with 16384 desired ctx succeeds in ONE HF probe
        ep = await services.create_endpoint(
            CreateEndpointRequest(
                id="ep-mix-24b",
                name="Mix 24B",
                capability="llm",
                engine="auto",
                account_id="acc-mix",
                model_name="org/qwen-24b-gguf",
                accelerator="A100",
                accelerator_fallback=[
                    AcceleratorTierSpec(accelerator="A100", high_mem=False),
                    AcceleratorTierSpec(accelerator="L4", high_mem=False),
                ],
                hunting_config=HuntingConfig(enabled=True, inter_tier_cooldown_seconds=10),
                max_model_len=16384,
                max_daily_cu=120.0,
            )
        )
        assert api_info_calls == 1
        assert ep.engine == "llamacpp"
        tier_caps = ep.engine_config.get("tier_max_model_lens")
        assert isinstance(tier_caps, dict)
        assert tier_caps["A100"] >= 16384
        assert 2048 <= tier_caps["L4"] < 16384

        # 2. Including T4 (hard OOM for 16 GiB weights) is deterministically rejected (422)
        with pytest.raises(ServiceError) as exc_oom:
            await services.create_endpoint(
                CreateEndpointRequest(
                    id="ep-mix-t4-oom",
                    name="Mix T4 OOM",
                    capability="llm",
                    engine="auto",
                    account_id="acc-mix",
                    model_name="org/qwen-24b-gguf",
                    accelerator="A100",
                    accelerator_fallback=[
                        AcceleratorTierSpec(accelerator="A100", high_mem=False),
                        AcceleratorTierSpec(accelerator="T4", high_mem=False),
                    ],
                    max_model_len=16384,
                )
            )
        assert exc_oom.value.status_code == 422
        assert exc_oom.value.error_code == "OOM"

        # 3. A100 503 miss -> falls back to L4 -> clamps worker max_model_len offline + engine logs
        orig_create = mock.create_runtime

        async def _a100_miss_l4_ok(
            account_id: str,
            session_name: str,
            accelerator: str,
            *,
            job_id: str = "",
            cancel_event: asyncio.Event | None = None,
            high_mem: bool = False,
            fast_fail: bool = False,
        ) -> str:
            _ = cancel_event
            if accelerator.upper() == "A100":
                raise ProviderCapacityError(
                    "colab new capacity denied (503)",
                    confirmed_no_runtime=True,
                    entitlement_rejected=False,
                )
            return await orig_create(
                account_id,
                session_name,
                accelerator,
                job_id=job_id,
                high_mem=high_mem,
                fast_fail=fast_fail,
            )

        mock.create_runtime = _a100_miss_l4_ok  # type: ignore[method-assign]
        woken = await mgr.wake(ep.id)
        assert woken.state == "warm"
        assert woken.active_accelerator == "L4"

        script = _build_remote_worker_script(woken)
        assert f'"max_model_len": {tier_caps["L4"]}' in script
        assert '"max_model_len": 16384' not in script

        logs = await mgr.get_endpoint_runtime_logs(woken)
        assert logs.engine == "llamacpp"
        assert logs.active_max_model_len == tier_caps["L4"]
        joined_logs = "\n".join(logs.control_plane_logs)
        assert "llama.cpp" in joined_logs
        assert "ComfyUI" not in joined_logs
        assert f"16384 -> {tier_caps['L4']}" in joined_logs
        await mgr.sleep(ep.id)
    finally:
        await mgr.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_async_wake_wait_false_fast_return_fast_fail_and_cancel(tmp_path: Path) -> None:
    """Task 2.3: wait=false returns warming immediately, fails fast on guards, cancels cleanly."""
    store, mock, mgr, settings = await _make_env(tmp_path)
    gate = asyncio.Event()
    started = asyncio.Event()
    orig_create = mock.create_runtime

    async def _gated_create(
        account_id: str,
        session_name: str,
        accelerator: str,
        *,
        job_id: str = "",
        high_mem: bool = False,
        fast_fail: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> str:
        started.set()
        if cancel_event is not None:
            wait_gate = asyncio.create_task(gate.wait())
            wait_cancel = asyncio.create_task(cancel_event.wait())
            _done, pending = await asyncio.wait(
                {wait_gate, wait_cancel}, return_when=asyncio.FIRST_COMPLETED
            )
            for p in pending:
                p.cancel()
            if cancel_event.is_set():
                from gpu_boats.providers.base import PreCreateValidationError

                raise PreCreateValidationError("GPU hunting cancelled")
        else:
            await gate.wait()
        return await orig_create(
            account_id,
            session_name,
            accelerator,
            job_id=job_id,
            high_mem=high_mem,
            fast_fail=fast_fail,
        )

    mock.create_runtime = _gated_create  # type: ignore[method-assign]
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-async-1",
            name="Async Always-On",
            capability="llm",
            engine="vllm",
            account_id="acc-1",
            model_name="org/model",
            model_revision=None,
            quantization="fp16",
            accelerator="L4",
            lifecycle_mode="always_on",
            idle_ttl_seconds=0,
            max_session_seconds=43200,
            max_daily_cu=120.0,
        )
        # 1. Fast fail on kill switch (synchronously before spawning any bg task)
        settings.gpu_kill_switch = True
        with pytest.raises(EndpointError) as ks_exc:
            await mgr.wake(ep.id, wait=False)
        assert ks_exc.value.error_code == "GPU_KILL_SWITCH_ACTIVE"
        assert ep.id not in mgr._async_wake_tasks
        settings.gpu_kill_switch = False

        # 2. wait=False returns warming immediately while create_runtime is still blocked
        warming = await mgr.wake(ep.id, wait=False)
        assert warming.state == "warming"
        await asyncio.wait_for(started.wait(), timeout=3.0)

        # Idempotent second wait=False returns warming without error
        again = await mgr.wake(ep.id, wait=False)
        assert again.state == "warming"

        # Release gate -> background wake completes and activates always-on keep_warm_active
        gate.set()
        for _ in range(40):
            cur = await store.get_endpoint(ep.id)
            if cur is not None and cur.state == "warm":
                break
            await asyncio.sleep(0.05)
        warm_ep = await store.get_endpoint(ep.id)
        assert warm_ep is not None
        assert warm_ep.state == "warm"
        assert warm_ep.keep_warm_active is True
        await mgr.sleep(ep.id)

        # 3. Cancel in-flight async wake via sleep() -> settles cleanly to sleeping (0 CU)
        gate.clear()
        started.clear()
        warming2 = await mgr.wake(ep.id, wait=False)
        assert warming2.state == "warming"
        await asyncio.wait_for(started.wait(), timeout=3.0)
        slept = await mgr.sleep(ep.id)
        assert slept.state == "sleeping"
        assert slept.provider_runtime_id is None
    finally:
        gate.set()
        await mgr.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_codex_async_wake_pre_alloc_orphan_shutdown_and_bootstrap_cancel(
    tmp_path: Path,
) -> None:
    """Codex P1/P2 regressions: pre-alloc immediate sleep/shutdown (0 CU, no freeze),
    orphaned warming 409, non-mock bootstrap cancel_event, engine-aware healthz logs."""
    from typing import Any, cast

    from gpu_boats.endpoints import _build_remote_worker_script
    from gpu_boats.providers.base import ExecResult, ProviderCapabilities, RemoteSession, UsageInfo

    class _FakeBootstrapProvider:
        def __init__(self) -> None:
            self.created: list[str] = []
            self.stopped: list[str] = []
            self.sessions: dict[str, tuple[str, str]] = {}
            self.block_exec = False
            self.exec_started = asyncio.Event()
            self.exec_release = asyncio.Event()

        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                name="colab",
                supports_endpoints=True,
                supports_persistent_background_process=True,
                supports_session_list=True,
                supports_named_sessions=True,
                billing_unit="CU",
                execution_model="runtime",
            )

        async def get_usage(self, account_id: str) -> UsageInfo:
            return UsageInfo(cu_balance=100.0, usage_rate_per_hr=4.82, active_assignments=0, raw="")

        async def list_sessions(self, account_id: str) -> list[RemoteSession]:
            return [
                RemoteSession(endpoint_id=rt_id, local_name=sname, hardware="L4", shape="Standard")
                for rt_id, sname in self.sessions.values()
            ]

        async def create_runtime(
            self,
            account_id: str,
            session_name: str,
            accelerator: str,
            *,
            job_id: str = "",
            cancel_event: asyncio.Event | None = None,
            high_mem: bool = False,
            fast_fail: bool = False,
        ) -> str:
            rt_id = f"m-s-boot-{len(self.created) + 1}"
            self.created.append(rt_id)
            self.sessions[rt_id] = (rt_id, session_name)
            return rt_id

        async def upload(
            self,
            account_id: str,
            session_name: str,
            local_path: Path,
            remote_path: str,
            *,
            job_id: str,
        ) -> ExecResult:
            return ExecResult(0, "", "")

        async def execute_script(
            self,
            account_id: str,
            session_name: str,
            local_script: Path,
            *,
            job_id: str,
            env_vars: dict[str, str] | None = None,
            timeout_seconds: int = 300,
            cancel_event: asyncio.Event | None = None,
        ) -> ExecResult:
            if self.block_exec:
                self.exec_started.set()
                await self.exec_release.wait()
            return ExecResult(
                0,
                'WORKER_READY:{"status":"ok","engine":"vllm","free_disk_gb":82.4,'
                '"recent_logs":["vllm server ready"]}',
                "",
            )

        async def stop_runtime(
            self, account_id: str, session_or_endpoint: str, *, job_id: str | None = None
        ) -> ExecResult:
            self.stopped.append(session_or_endpoint)
            for k, (rt_id, sname) in list(self.sessions.items()):
                if session_or_endpoint in (rt_id, sname):
                    self.sessions.pop(k, None)
            return ExecResult(0, "stopped", "")

    settings = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="colab",
    )
    store = Storage(settings.db_path)
    await store.open()
    await store.create_account(account_id="acc-b", label="Boot Colab", provider="colab")
    fake = _FakeBootstrapProvider()
    reg = ProviderRegistry({"colab": cast(Any, fake)})
    vault = CredentialVault(settings.vault_dir, settings.master_key_path, settings.run_root)
    mgr = EndpointManager(
        settings,
        store,
        reg,
        vault=vault,
        absence_verify_attempts=1,
        absence_verify_delay=0.0,
        hunting_sleep_scale=0.0,
    )
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-boot-reg",
            name="Boot Reg",
            capability="llm",
            engine="vllm",
            account_id="acc-b",
            model_name="Qwen/Qwen2.5-3B-Instruct",
            model_revision=None,
            quantization="fp16",
            accelerator="L4",
            max_model_len=8192,
            idle_ttl_seconds=1800,
            max_session_seconds=43200,
            max_daily_cu=100.0,
        )

        # 1. B-P1-2: Immediate sleep() right after wake(wait=False) before bg task runs
        #    -> 0 CU settlement, no remote stop, account stays active (NOT frozen)
        w0 = await mgr.wake(ep.id, wait=False)
        assert w0.state == "warming"
        s0 = await mgr.sleep(ep.id)
        assert s0.state == "sleeping"
        assert s0.daily_estimated_cu == 0.0
        assert fake.created == []
        assert fake.stopped == []
        acc0 = await store.get_account("acc-b")
        assert acc0 is not None and acc0.status == AccountStatus.ACTIVE

        # 2. B-P2-3: Orphaned persisted warming lease (no live _async_wake_tasks owner) -> 409
        await store.update_endpoint_state(
            ep.id, state="warming", session_name="ep-orphan-sess", bump_epoch=True
        )
        with pytest.raises(EndpointError) as orphan_exc:
            await mgr.wake(ep.id, wait=False)
        assert orphan_exc.value.status_code == 409
        assert orphan_exc.value.error_code == "ENDPOINT_CLEANUP_PENDING"
        # Reset back to sleeping for next checks
        await store.update_endpoint_state(
            ep.id, state="sleeping", clear_runtime=True
        )

        # 3. B-P2-5 & B-P2-6: Normal non-mock bootstrap emits vLLM healthz log + recent_logs script
        worker_src = _build_remote_worker_script(ep)
        compile(worker_src, "gpuboats_ep_worker_vllm.py", "exec")
        assert "'recent_logs': _recent" in worker_src
        assert "'free_disk_gb': _free_gb" in worker_src
        w1 = await mgr.wake(ep.id, wait=True)
        assert w1.state == "warm"
        logs1 = await mgr.get_endpoint_runtime_logs(w1)
        joined1 = "\n".join(logs1.control_plane_logs)
        assert "远端 vLLM Worker /healthz 校验通过" in joined1
        assert "ComfyUI" not in joined1
        assert logs1.free_disk_gb == 82.4
        assert any("vllm server ready" in ln for ln in logs1.remote_worker_logs)
        await mgr.sleep(ep.id)

        # 4. B-P1-3: Cancel during _bootstrap_remote_worker triggers clean verified rollback
        fake.block_exec = True
        fake.exec_started.clear()
        fake.exec_release.clear()
        w2 = await mgr.wake(ep.id, wait=False)
        assert w2.state == "warming"
        await asyncio.wait_for(fake.exec_started.wait(), timeout=3.0)
        s2 = await mgr.sleep(ep.id)
        fake.exec_release.set()
        assert s2.state == "sleeping"
        assert s2.provider_runtime_id is None
        acc2 = await store.get_account("acc-b")
        assert acc2 is not None and acc2.status == AccountStatus.ACTIVE
        assert len(fake.stopped) >= 2

        # 5. B-P1-4: Immediate shutdown() right after wake(wait=False) settles pre-alloc lease 0 CU
        fake.block_exec = False
        w3 = await mgr.wake(ep.id, wait=False)
        assert w3.state == "warming"
        await mgr.shutdown()
        after_sd = await store.get_endpoint(ep.id)
        assert after_sd is not None
        assert after_sd.state == "sleeping"
        assert after_sd.provider_runtime_id is None
    finally:
        fake.exec_release.set()
        await mgr.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_scheduled_and_manual_hunt_ignore_stale_hunting_timestamp_and_clear_pause_reason(
    tmp_path: Path,
) -> None:
    """Regression: stale hunting_started_at & pause_reason from an earlier session must NEVER
    cause a freshly triggered scheduled/manual hunt to time out immediately on round 1, and
    all sleep/settle/acknowledge_stopped exits must clear hunting metadata."""
    from datetime import UTC, datetime

    from gpu_boats.models import HuntingConfig, StudioScheduleConfig
    from gpu_boats.providers.base import ProviderCapacityError
    from gpu_boats.storage import now_ms

    store, mock, mgr, _settings = await _make_env(tmp_path, hunting_sleep_scale=0.005)
    create_calls = 0
    orig_create = mock.create_runtime

    async def _miss_first_then_succeed(
        account_id: str,
        session_name: str,
        accelerator: str,
        *,
        job_id: str = "",
        high_mem: bool = False,
        fast_fail: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> str:
        nonlocal create_calls
        create_calls += 1
        if create_calls == 1:
            raise ProviderCapacityError("A100 HTTP 503 capacity temporarily unavailable")
        return await orig_create(
            account_id,
            session_name,
            accelerator,
            job_id=job_id,
            high_mem=high_mem,
            fast_fail=fast_fail,
        )

    mock.create_runtime = _miss_first_then_succeed  # type: ignore[method-assign]
    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-stale-hunt-reg",
            name="Stale Hunt Regression",
            capability="llm",
            engine="llamacpp",
            account_id="acc-1",
            model_name="org/qwen-reg",
            model_revision=None,
            quantization="auto",
            accelerator="A100",
            accelerator_fallback=[AcceleratorTierSpec(accelerator="A100", high_mem=False)],
            hunting_config=HuntingConfig(
                enabled=True,
                inter_tier_cooldown_seconds=10,
                round_backoff_seconds=[60, 90, 120],
                max_duration_seconds=3600,
            ),
            schedule_config=StudioScheduleConfig(
                enabled=True,
                timezone="Asia/Singapore",
                repeat="once",
                time_hhmm="08:50",
                once_date="2026-12-23",
                behavior="hunt",
            ),
            idle_ttl_seconds=7200,
            max_session_seconds=43200,
            max_daily_cu=120.0,
        )

        # 1. Seed 12-hour-old stale hunting_started_at + stale pause_reason='hunt_timeout'
        stale_ts = now_ms() - 12 * 3600 * 1000
        await store.update_endpoint_config(ep.id, pause_reason="hunt_timeout")
        await store.update_endpoint_hunting_state(
            ep.id,
            state="sleeping",
            clear_runtime=True,
            hunting_started_at=stale_ts,
            hunting_attempts=10,
            hunting_status_detail="Round 10 missed (A100)",
        )
        seeded = await store.get_endpoint(ep.id)
        assert seeded is not None
        assert seeded.hunting_started_at == stale_ts
        assert seeded.pause_reason == "hunt_timeout"

        # 2. Scheduled wake fires at 08:50 SGT (= 00:50 UTC): must reset stale timestamp & pause
        before_trigger = now_ms()
        triggered = await mgr.tick_scheduled_wakes(
            now_utc=datetime(2026, 12, 23, 0, 50, 5, tzinfo=UTC)
        )
        assert triggered == 1

        # Wait for Round 1 (503 -> hunting with fresh timestamp) -> Round 2 (succeeds -> warm!)
        saw_fresh_hunting = False
        for _ in range(120):
            cur = await store.get_endpoint(ep.id)
            assert cur is not None
            if cur.state == "hunting":
                assert cur.hunting_started_at is not None
                assert cur.hunting_started_at >= before_trigger
                assert cur.pause_reason is None
                saw_fresh_hunting = True
            if cur.state == "warm":
                break
            await asyncio.sleep(0.02)

        warmed = await store.get_endpoint(ep.id)
        assert warmed is not None
        assert warmed.state == "warm", (
            f"Expected warm after round 2, got state={warmed.state} err={warmed.last_error}"
        )
        assert warmed.pause_reason is None
        assert warmed.hunting_started_at is None
        assert create_calls >= 2
        assert saw_fresh_hunting or create_calls == 2

        # 3. _sleep_unlocked clears any lingering hunting metadata when sleeping from warm
        await store.update_endpoint_hunting_state(
            ep.id,
            state="warm",
            hunting_started_at=stale_ts,
            hunting_attempts=7,
            hunting_status_detail="stale detail",
        )
        slept = await mgr.sleep(ep.id)
        assert slept.state == "sleeping"
        assert slept.hunting_started_at is None
        assert slept.hunting_attempts == 0
        assert slept.hunting_status_detail is None

        # 4. atomic_settle_endpoint_lifecycle(target_state='sleeping') clears hunting metadata
        await store.update_endpoint_state(
            ep.id,
            state="warming",
            session_name="ep-pre-cancel",
            bump_epoch=True,
        )
        await store.update_endpoint_hunting_state(
            ep.id,
            state="warming",
            hunting_started_at=stale_ts,
            hunting_attempts=5,
        )
        ep_pre = await store.get_endpoint(ep.id)
        assert ep_pre is not None
        settled = await store.atomic_settle_endpoint_lifecycle(
            ep.id,
            lease_epoch=ep_pre.lease_epoch,
            rate_per_hr=0.0,
            min_cu=0.0,
            target_state="sleeping",
            clear_runtime=True,
            last_error="GPU wake cancelled",
        )
        assert settled is not None
        assert settled.hunting_started_at is None
        assert settled.hunting_attempts == 0

        # 5. acknowledge_stopped clears hunting metadata too
        await store.update_endpoint_state(
            ep.id,
            state="error",
            session_name="ep-orphan-ack",
            bump_epoch=True,
        )
        await store.update_endpoint_hunting_state(
            ep.id,
            state="error",
            hunting_started_at=stale_ts,
            hunting_attempts=9,
        )
        acked = await mgr.acknowledge_stopped(ep.id, note="Verified absent in console")
        assert acked.state == "sleeping"
        assert acked.hunting_started_at is None
        assert acked.hunting_attempts == 0
    finally:
        await mgr.shutdown()
        await store.close()





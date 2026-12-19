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
            hunting_config=HuntingConfig(enabled=False, inter_tier_cooldown_seconds=3),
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
                inter_tier_cooldown_seconds=3,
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
                inter_tier_cooldown_seconds=3,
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
                inter_tier_cooldown_seconds=3,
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
            hunting_config=HuntingConfig(enabled=True, inter_tier_cooldown_seconds=3),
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
                inter_tier_cooldown_seconds=3,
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
    prov = ColabProvider(vault, tmp_path / "logs")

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


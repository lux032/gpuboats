"""Unit & integration tests for Colab session adoption, anti-ban guardrails, and egress proxy."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from gpu_boats.config import Settings
from gpu_boats.models import (
    AdoptEndpointRequest,
    HuntingConfig,
    UpdateAccountProxyRequest,
    UpdateHuntingConfigRequest,
    clamp_legacy_hunting_config,
    mask_proxy_url,
    validate_proxy_url,
)
from gpu_boats.security import CredentialVault, LogSanitizer, proxy_secret_tokens
from gpu_boats.storage import Storage, now_ms


def test_hunting_config_safe_floors_and_legacy_clamping() -> None:
    cfg = HuntingConfig()
    assert cfg.inter_tier_cooldown_seconds == 15
    assert cfg.round_backoff_seconds == [90, 180, 300, 600]

    with pytest.raises(ValidationError):
        HuntingConfig(enabled=True, round_backoff_seconds=[15, 20, 30])
    with pytest.raises(ValidationError):
        HuntingConfig(enabled=True, inter_tier_cooldown_seconds=5)
    with pytest.raises(ValidationError):
        UpdateHuntingConfigRequest(round_backoff_seconds=[30, 60])

    # Legacy aggressive DB payload must clamp smoothly without raising
    clamped = clamp_legacy_hunting_config(
        {
            "enabled": True,
            "inter_tier_cooldown_seconds": 3,
            "round_backoff_seconds": [15, 20, 30, 120],
            "max_duration_seconds": 3600,
        }
    )
    assert clamped.enabled is True
    assert clamped.inter_tier_cooldown_seconds == 10
    assert clamped.round_backoff_seconds == [60, 60, 60, 120]
    assert clamped.max_duration_seconds == 3600


def test_proxy_url_validation_masking_and_vault_encryption(tmp_path: Path) -> None:
    raw_url = "socks5h://alice:super_secret_pw99@eu-proxy.example.com:1080"
    assert validate_proxy_url(raw_url) == raw_url
    assert mask_proxy_url(raw_url) == "socks5h://eu-proxy.example.com:1080"
    assert mask_proxy_url("http://127.0.0.1:7890") == "http://127.0.0.1:7890"

    # Reject unsafe schemes, paths, control chars, missing host
    for bad in (
        "ftp://proxy.example.com:21",
        "file:///etc/passwd",
        "http://proxy.example.com:8080/path",
        "http://proxy.example.com:8080\nX-Injected: 1",
        "socks5://:1080",
        "https://proxy.example.com:99999",
    ):
        with pytest.raises(ValidationError):
            UpdateAccountProxyRequest(assign_proxy_url=bad)

    assert UpdateAccountProxyRequest(assign_proxy_url="").assign_proxy_url is None
    assert UpdateAccountProxyRequest(assign_proxy_url=None).assign_proxy_url is None

    # Vault stores encrypted ciphertext, never plaintext credentials
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    enc_path = vault.save_account_egress_proxy("acc-1", raw_url)
    raw_disk = enc_path.read_bytes()
    assert b"super_secret_pw99" not in raw_disk
    assert b"eu-proxy.example.com" not in raw_disk
    assert vault.load_account_egress_proxy("acc-1") == raw_url

    # LogSanitizer redacts full proxy URL and password substring
    sanitizer = LogSanitizer(extra_secrets=proxy_secret_tokens(raw_url))
    sanitized = sanitizer.sanitize_line(
        f"ProxyError connecting via {raw_url} (pw super_secret_pw99)"
    )
    assert "super_secret_pw99" not in sanitized
    assert raw_url not in sanitized

    vault.delete_account_egress_proxy("acc-1")
    assert vault.load_account_egress_proxy("acc-1") is None


def test_settings_default_antiban_limits() -> None:
    s = Settings()
    assert s.colab_assign_limit_1h == 10
    assert s.colab_assign_limit_24h == 40
    assert s.colab_assign_min_spacing_seconds == 30
    req = AdoptEndpointRequest(remote_endpoint_id="gpu-l4-s-ase1b0-rgqcialddtld")
    assert req.remote_endpoint_id == "gpu-l4-s-ase1b0-rgqcialddtld"


@pytest.mark.asyncio
async def test_storage_assign_rate_limiter_and_legacy_hunting_deserialization(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test.db"
    store = Storage(db_path)
    await store.open()
    try:
        await store.create_account(account_id="acc-1", provider="colab", label="Main")
        ep = await store.create_endpoint(
            endpoint_id="ep-legacy",
            name="Legacy Hunt",
            capability="llm",
            engine="llamacpp",
            account_id="acc-1",
            model_name="org/model",
            model_revision=None,
            quantization="auto",
            accelerator="A100",
            hunting_config=HuntingConfig(enabled=True),
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )
        # Inject pre-upgrade legacy aggressive hunting JSON directly into SQLite
        with sqlite3.connect(db_path) as raw_conn:
            raw_conn.execute(
                "UPDATE model_endpoints SET hunting_config_json = ? WHERE id = ?",
                (
                    '{"enabled": true, "inter_tier_cooldown_seconds": 5, '
                    '"round_backoff_seconds": [15, 20, 30], "max_duration_seconds": 3600}',
                    ep.id,
                ),
            )
            raw_conn.commit()
        loaded = await store.get_endpoint(ep.id)
        assert loaded is not None
        assert loaded.hunting_config.inter_tier_cooldown_seconds == 10
        assert loaded.hunting_config.round_backoff_seconds == [60, 60, 60]

        # Test persistent sliding-window assign rate limiter (spacing, 1h cap, 24h cap)
        base = now_ms()
        st, c1, c24, nxt = await store.atomic_try_record_assign_attempt(
            "acc-1",
            endpoint_id=ep.id,
            accelerator="A100",
            limit_1h=2,
            limit_24h=3,
            min_spacing_seconds=30,
            now_ts=base,
        )
        assert (st, c1, c24, nxt) == ("allowed", 1, 1, None)

        # Within 30s spacing -> blocked with min_spacing
        st2, _, _, nxt2 = await store.atomic_try_record_assign_attempt(
            "acc-1",
            endpoint_id=ep.id,
            accelerator="G4",
            limit_1h=2,
            limit_24h=3,
            min_spacing_seconds=30,
            now_ts=base + 10_000,
        )
        assert st2 == "min_spacing"
        assert nxt2 == base + 30_000

        # After 35s -> 2nd allowed
        st3, c1_3, c24_3, _ = await store.atomic_try_record_assign_attempt(
            "acc-1",
            endpoint_id=ep.id,
            accelerator="G4",
            limit_1h=2,
            limit_24h=3,
            min_spacing_seconds=30,
            now_ts=base + 35_000,
        )
        assert (st3, c1_3, c24_3) == ("allowed", 2, 2)

        # 3rd within same hour -> limit_1h
        st4, _, _, nxt4 = await store.atomic_try_record_assign_attempt(
            "acc-1",
            endpoint_id=ep.id,
            accelerator="L4",
            limit_1h=2,
            limit_24h=3,
            min_spacing_seconds=30,
            now_ts=base + 120_000,
        )
        assert st4 == "limit_1h"
        assert nxt4 == base + 3_600_000

        # After 1h + 10s -> 3rd allowed; 4th hits 24h cap
        t_next_hr = base + 3_610_000
        st5, c1_5, c24_5, _ = await store.atomic_try_record_assign_attempt(
            "acc-1",
            endpoint_id=ep.id,
            accelerator="L4",
            limit_1h=2,
            limit_24h=3,
            min_spacing_seconds=30,
            now_ts=t_next_hr,
        )
        assert (st5, c1_5, c24_5) == ("allowed", 2, 3)

        st6, _, _, nxt6 = await store.atomic_try_record_assign_attempt(
            "acc-1",
            endpoint_id=ep.id,
            accelerator="L4",
            limit_1h=2,
            limit_24h=3,
            min_spacing_seconds=30,
            now_ts=t_next_hr + 60_000,
        )
        assert st6 == "limit_24h"
        assert nxt6 == base + 24 * 3_600_000

        # Atomic adopt exclusivity across endpoints
        ep2 = await store.create_endpoint(
            endpoint_id="ep-two",
            name="Second EP",
            capability="llm",
            engine="llamacpp",
            account_id="acc-1",
            model_name="org/model",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )
        ad1, rec1 = await store.atomic_try_start_endpoint_adopt(
            ep.id,
            remote_endpoint_id="gpu-l4-s-ase1b0-abc123",
            session_name="ep-sess-1",
            accelerator="L4",
            high_mem=False,
            max_per_account=2,
            max_total=4,
            min_startup_cu=0.16,
            provider_mode="mock",
        )
        assert ad1 == "reserved"
        assert rec1 is not None
        assert rec1.adopted_external is True
        assert rec1.provider_runtime_id == "gpu-l4-s-ase1b0-abc123"
        assert rec1.active_accelerator == "L4"

        ad2, _ = await store.atomic_try_start_endpoint_adopt(
            ep2.id,
            remote_endpoint_id="gpu-l4-s-ase1b0-abc123",
            session_name="ep-sess-2",
            accelerator="L4",
            high_mem=False,
            max_per_account=2,
            max_total=4,
            min_startup_cu=0.16,
            provider_mode="mock",
        )
        assert ad2 == "already_bound"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_colab_provider_antiban_outcome5_fast503_412_and_proxy_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gpu_boats.providers.base import ExecResult, ProviderAbuseGuardError, ProviderCapacityError
    from gpu_boats.providers.colab import ColabProvider

    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    proxy_url = "socks5h://bob:s3cr3tPass42@eu-west4.proxy.test:1080"
    vault.save_account_egress_proxy("acc-c", proxy_url)
    prov = ColabProvider(
        vault,
        tmp_path / "logs",
        fast_503_threshold_seconds=3.0,
        fast_503_trip_count=2,
    )

    colab_log = vault.account_home_dir("acc-c") / ".config" / "colab-cli" / "colab.log"
    colab_log.parent.mkdir(parents=True, exist_ok=True)
    # Pre-existing unrelated history must not false-trigger outcome:5
    colab_log.write_text('historical line "outcome": 5 old\n', encoding="utf-8")

    captured_envs: list[dict[str, str]] = []
    next_mode = {"kind": "slow_503"}

    async def fake_run_sanitized(cmd, *, sanitizer, env, **kwargs):  # type: ignore[no-untyped-def]
        captured_envs.append(dict(env))
        # Verify sanitizer redacts proxy credentials
        assert "s3cr3tPass42" not in sanitizer.sanitize_line(f"err via {proxy_url}")
        kind = next_mode["kind"]
        if kind == "outcome_5":
            with colab_log.open("a", encoding="utf-8") as fp:
                fp.write('Response Body: {"outcome": 5, "sub": 0, "subTier": 0}\n')
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=(
                    "Backend returned HTTP 503 while allocating A100. "
                    "capacity temporarily unavailable"
                ),
            )
        if kind == "412":
            return ExecResult(
                returncode=1,
                stdout="",
                stderr="TooManyAssignmentsError: HTTP 412 Precondition Failed",
            )
        return ExecResult(
            returncode=1,
            stdout="",
            stderr=(
                    "Backend returned HTTP 503 while allocating A100. "
                    "capacity temporarily unavailable"
                ),
        )

    monkeypatch.setattr("gpu_boats.providers.colab.run_sanitized_subprocess", fake_run_sanitized)

    # 1. Slow 503 (>= 3s) -> normal ProviderCapacityError, proxy env injected
    fake_now = {"t": 100.0}

    def fake_mono() -> float:
        fake_now["t"] += 30.5 if next_mode["kind"] == "slow_503" else 0.4
        return fake_now["t"]

    monkeypatch.setattr("gpu_boats.providers.colab.time.monotonic", fake_mono)
    with pytest.raises(ProviderCapacityError):
        await prov.create_runtime("acc-c", "ep-s1", "A100", job_id="j1", fast_fail=True)
    assert captured_envs[-1]["HTTPS_PROXY"] == proxy_url
    assert captured_envs[-1]["https_proxy"] == proxy_url
    assert captured_envs[-1]["ALL_PROXY"] == proxy_url
    assert captured_envs[-1]["COLAB_CLI_ASSIGN_RETRIES"] == "0"

    # 2. First fast 503 (< 3s) -> capacity miss; second consecutive fast 503 -> abuse guard
    next_mode["kind"] = "fast_503"
    with pytest.raises(ProviderCapacityError):
        await prov.create_runtime("acc-c", "ep-s2", "A100", job_id="j2", fast_fail=True)
    with pytest.raises(ProviderAbuseGuardError) as exc_fast:
        await prov.create_runtime("acc-c", "ep-s3", "A100", job_id="j3", fast_fail=True)
    assert exc_fast.value.reason == "fast_503"

    # 3. outcome: 5 appended to colab.log -> immediate ProviderAbuseGuardError
    next_mode["kind"] = "outcome_5"
    with pytest.raises(ProviderAbuseGuardError) as exc_o5:
        await prov.create_runtime("acc-c", "ep-s4", "A100", job_id="j4", fast_fail=True)
    assert exc_o5.value.reason == "outcome_5"

    # 4. HTTP 412 -> immediate ProviderAbuseGuardError(too_many_assignments)
    next_mode["kind"] = "412"
    with pytest.raises(ProviderAbuseGuardError) as exc_412:
        await prov.create_runtime("acc-c", "ep-s5", "A100", job_id="j5", fast_fail=True)
    assert exc_412.value.reason == "too_many_assignments"


@pytest.mark.asyncio
async def test_colab_provider_adopt_runtime_and_detach_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from gpu_boats.providers.base import PreCreateValidationError, RemoteSession
    from gpu_boats.providers.colab import ColabProvider

    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    prov = ColabProvider(vault, tmp_path / "logs")

    async def fake_list_sessions(account_id: str) -> list[RemoteSession]:
        return [
            RemoteSession(
                local_name=None,
                endpoint_id="gpu-l4-s-ase1b0-browser123",
                hardware="L4",
                shape="Standard",
            )
        ]

    monkeypatch.setattr(prov, "list_sessions", fake_list_sessions)

    # Unknown remote_endpoint_id rejected cleanly
    with pytest.raises(PreCreateValidationError):
        await prov.adopt_runtime("acc-c", "ep-adopt-1", "gpu-a100-s-missing-999")

    # Adopt browser L4 writes locked stub with token_expires_at=None
    sess = await prov.adopt_runtime("acc-c", "ep-adopt-1", "gpu-l4-s-ase1b0-browser123")
    assert sess.hardware == "L4"
    sessions_file = vault.account_sessions_file("acc-c")
    data = json.loads(sessions_file.read_text(encoding="utf-8"))
    assert "ep-adopt-1" in data
    assert data["ep-adopt-1"]["endpoint"] == "gpu-l4-s-ase1b0-browser123"
    assert data["ep-adopt-1"]["token_expires_at"] is None
    assert data["ep-adopt-1"]["accelerator"] == "L4"
    assert data["ep-adopt-1"]["machine_shape"] == "STANDARD"

    # Detach removes only the local alias without touching unrelated entries
    data["other-sess"] = {"name": "other-sess", "endpoint": "gpu-t4-s-other-111"}
    sessions_file.write_text(json.dumps(data), encoding="utf-8")
    await prov.detach_session_alias(
        "acc-c", "ep-adopt-1", remote_endpoint_id="gpu-l4-s-ase1b0-browser123"
    )
    after = json.loads(sessions_file.read_text(encoding="utf-8"))
    assert "ep-adopt-1" not in after
    assert "other-sess" in after


@pytest.mark.asyncio
async def test_endpoint_manager_antiban_halt_rate_limit_and_browser_coexistence(
    tmp_path: Path,
) -> None:
    from gpu_boats.endpoints import EndpointManager
    from gpu_boats.models import AcceleratorTierSpec, ModelEndpointRecord
    from gpu_boats.notifications import TelegramNotifier
    from gpu_boats.providers.mock import MockProvider
    from gpu_boats.providers.registry import ProviderRegistry

    settings = Settings(
        data_dir=tmp_path / "data",
        provider_mode="mock",
        colab_assign_limit_1h=2,
        colab_assign_limit_24h=5,
        colab_assign_min_spacing_seconds=0,
    )
    store = Storage(tmp_path / "test.db")
    await store.open()
    await store.create_account(account_id="acc-1", provider="colab", label="Main Colab")
    mock = MockProvider(
        tmp_path / "logs",
        create_delay=0.0,
        exec_delay=0.0,
        unavailable_accelerators={"A100"},
    )
    # Browser already holds an unrelated L4 session on the same account!
    mock.inject_external_session(
        "acc-1",
        "gpu-l4-s-ase1b0-browserkeep",
        local_name=None,
        hardware="L4",
        shape="Standard",
    )
    reg = ProviderRegistry()
    reg.register("colab", mock)
    reg.register("mock", mock)
    sent_msgs: list[str] = []
    notifier = TelegramNotifier(settings, store)

    async def fake_deliver(event_kind: str, text: str) -> None:
        sent_msgs.append(f"{event_kind}:{text}")

    notifier._deliver_if_enabled = fake_deliver  # type: ignore[method-assign]
    mgr = EndpointManager(
        settings,
        store,
        reg,
        hunting_sleep_scale=0.0002,
        on_state_change=notifier.handle_endpoint_state_change,
    )

    try:
        ep1 = await store.create_endpoint(
            endpoint_id="ep-h1",
            name="Hunt One",
            capability="llm",
            engine="llamacpp",
            account_id="acc-1",
            model_name="org/m1",
            model_revision=None,
            quantization="auto",
            accelerator="A100",
            accelerator_fallback=[AcceleratorTierSpec(accelerator="A100", high_mem=False)],
            hunting_config=HuntingConfig(
                enabled=True,
                inter_tier_cooldown_seconds=10,
                round_backoff_seconds=[60, 120],
                max_duration_seconds=3600,
            ),
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )
        ep2 = await store.create_endpoint(
            endpoint_id="ep-h2",
            name="Hunt Two",
            capability="llm",
            engine="llamacpp",
            account_id="acc-1",
            model_name="org/m2",
            model_revision=None,
            quantization="auto",
            accelerator="A100",
            accelerator_fallback=[AcceleratorTierSpec(accelerator="A100", high_mem=False)],
            hunting_config=HuntingConfig(
                enabled=True,
                inter_tier_cooldown_seconds=10,
                round_backoff_seconds=[60, 120],
                max_duration_seconds=3600,
            ),
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )

        # Round 1 misses A100 with browser L4 present -> MUST enter hunting (no false freeze!)
        res1 = await mgr.wake(ep1.id)
        assert res1.state == "hunting"
        acc_after = await store.get_account("acc-1")
        assert acc_after is not None and acc_after.status.value == "active"

        # Wait briefly for background hunting to hit the 1h rate limit (limit_1h=2)
        import asyncio

        for _ in range(80):
            cur1 = await store.get_endpoint(ep1.id)
            if cur1 is not None and cur1.state == "sleeping":
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.05)
        cur1 = await store.get_endpoint(ep1.id)
        assert cur1 is not None
        assert cur1.state == "sleeping"
        assert cur1.pause_reason == "hunt_rate_limited"
        assert any("防封限频暂停蹲卡" in m for m in sent_msgs)

        # Now raise rate limit, put ep2 into hunting, and trigger outcome_5 on ep1 -> halts BOTH!
        settings.colab_assign_limit_1h = 50
        settings.colab_assign_limit_24h = 200
        res2 = await mgr.wake(ep2.id)
        assert res2.state == "hunting"
        mock.fail_create_abuse_reason = "outcome_5"
        res_abuse = await mgr.wake(ep1.id)
        assert isinstance(res_abuse, ModelEndpointRecord)
        assert res_abuse.state == "sleeping"
        assert res_abuse.pause_reason == "anti_abuse_guard"
        ep2_after = await store.get_endpoint(ep2.id)
        assert ep2_after is not None
        assert ep2_after.state == "sleeping"
        assert ep2_after.pause_reason == "anti_abuse_guard"
        await asyncio.sleep(0.02)
        assert any("反滥用防封熔断触发" in m for m in sent_msgs)
    finally:
        await mgr.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_endpoint_adoption_exclusivity_vram_rollback_and_detach_only(
    tmp_path: Path,
) -> None:
    from gpu_boats.endpoints import EndpointError, EndpointManager
    from gpu_boats.providers.mock import MockProvider
    from gpu_boats.providers.registry import ProviderRegistry

    settings = Settings(data_dir=tmp_path / "data", provider_mode="mock")
    store = Storage(tmp_path / "test.db")
    await store.open()
    await store.create_account(account_id="acc-1", provider="colab", label="Main Colab")
    mock = MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
    mock.inject_external_session(
        "acc-1",
        "gpu-l4-s-ase1b0-adopt001",
        local_name=None,
        hardware="L4",
        shape="Standard",
    )
    mock.inject_external_session(
        "acc-1",
        "gpu-t4-s-usw4b0-small002",
        local_name=None,
        hardware="T4",
        shape="Standard",
    )
    reg = ProviderRegistry()
    reg.register("colab", mock)
    reg.register("mock", mock)
    mgr = EndpointManager(settings, store, reg, hunting_sleep_scale=0.0005)

    try:
        ep = await store.create_endpoint(
            endpoint_id="ep-qwen",
            name="Qwen4",
            capability="llm",
            engine="llamacpp",
            account_id="acc-1",
            model_name="sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
            model_revision=None,
            model_file="Qwen4-35B-A3B-Cyber-Q3_K_M.gguf",
            quantization="auto",
            accelerator="A100",
            max_model_len=131072,
            engine_config={
                "expected_size_bytes": 28_613_062_496,
                "tier_max_model_lens": {"A100": 131072, "L4": 32768},
            },
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )
        ep2 = await store.create_endpoint(
            endpoint_id="ep-other",
            name="Other",
            capability="llm",
            engine="llamacpp",
            account_id="acc-1",
            model_name="org/small",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )

        # Read-only listing annotates compatibility: L4 ok (32768), T4 incompatible (OOM)
        sessions = await mgr.list_remote_sessions("acc-1", endpoint_id=ep.id)
        by_id = {s.endpoint_id: s for s in sessions}
        assert by_id["gpu-l4-s-ase1b0-adopt001"].adoptable is True
        assert by_id["gpu-l4-s-ase1b0-adopt001"].recommended_max_model_len == 32768
        assert by_id["gpu-t4-s-usw4b0-small002"].compatible is False
        assert by_id["gpu-t4-s-usw4b0-small002"].adoptable is False

        # Reject adopting incompatible T4
        with pytest.raises(EndpointError) as exc_vram:
            await mgr.adopt_endpoint(ep.id, "gpu-t4-s-usw4b0-small002", wait=True)
        assert exc_vram.value.error_code == "ADOPT_VRAM_INCOMPATIBLE"
        assert len(mock.create_calls) == 0

        # Adopt L4 with zero POST /tun/m/assign
        warm = await mgr.adopt_endpoint(ep.id, "gpu-l4-s-ase1b0-adopt001", wait=True)
        assert warm.state == "warm"
        assert warm.adopted_external is True
        assert warm.active_accelerator == "L4"
        assert warm.provider_runtime_id == "gpu-l4-s-ase1b0-adopt001"
        assert len(mock.create_calls) == 0
        assert len(mock.adopt_calls) == 1

        # Verify tier_max_model_lens persists into SQLite when preflight clamps adopted tier
        ep_clamp = await store.create_endpoint(
            endpoint_id="ep-qwen-clamp",
            name="Qwen Clamp",
            capability="llm",
            engine="vllm",
            account_id="acc-1",
            model_name="Qwen/Qwen2.5-7B-Instruct",
            model_revision=None,
            quantization="fp16",
            accelerator="A100",
            max_model_len=131072,
            engine_config={"tier_max_model_lens": {"A100": 131072}},
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )
        mock.inject_external_session(
            "acc-1",
            "gpu-l4-s-clamp-003",
            local_name=None,
            hardware="L4",
            shape="Standard",
        )
        warm_clamp = await mgr.adopt_endpoint(ep_clamp.id, "gpu-l4-s-clamp-003", wait=True)
        assert warm_clamp.state == "warm"
        persisted_clamp = await store.get_endpoint(ep_clamp.id)
        assert persisted_clamp is not None
        persisted_tiers = (persisted_clamp.engine_config or {}).get("tier_max_model_lens") or {}
        assert "L4" in persisted_tiers
        assert persisted_tiers["L4"] < 131072
        await mgr.sleep(ep_clamp.id, detach_only=True)

        # Second endpoint cannot adopt the already-bound runtime
        with pytest.raises(EndpointError) as exc_bound:
            await mgr.adopt_endpoint(ep2.id, "gpu-l4-s-ase1b0-adopt001", wait=True)
        assert exc_bound.value.error_code == "REMOTE_SESSION_ALREADY_BOUND"

        # Detach-only sleep stops worker & unbinds WITHOUT calling stop_runtime
        detached = await mgr.sleep(ep.id, detach_only=True)
        assert detached.state == "sleeping"
        assert detached.adopted_external is False
        assert detached.pause_reason == "manual"
        assert len(mock.stop_calls) == 0
        assert len(mock.detach_calls) == 2
        # Browser VM is still alive and adoptable again!
        still_live = await mock.list_sessions("acc-1")
        assert any(s.endpoint_id == "gpu-l4-s-ase1b0-adopt001" for s in still_live)

        # Re-adopt and perform default managed sleep -> calls stop_runtime and releases VM
        warm2 = await mgr.adopt_endpoint(ep.id, "gpu-l4-s-ase1b0-adopt001", wait=True)
        assert warm2.state == "warm"
        released = await mgr.sleep(ep.id, detach_only=False)
        assert released.state == "sleeping"
        assert len(mock.stop_calls) == 1
        after_stop = await mock.list_sessions("acc-1")
        assert all(s.endpoint_id != "gpu-l4-s-ase1b0-adopt001" for s in after_stop)
    finally:
        await mgr.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_api_proxy_remote_sessions_adopt_and_detach_rbac(tmp_path: Path) -> None:
    import httpx

    from gpu_boats.app import create_app

    settings = Settings(
        data_dir=tmp_path / "data",
        provider_mode="mock",
        bootstrap_api_key="gb_test_admin_key_12345",
        altcha_enabled=False,
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        services = app.state.services
        await services.storage.create_account(
            account_id="acc-api", provider="colab", label="API Colab"
        )
        # Create an endpoints:manage key (non-admin) and endpoints:invoke key
        mgr_key = await services.create_api_key(
            __import__("gpu_boats.models", fromlist=["CreateApiKeyRequest"]).CreateApiKeyRequest(
                name="ep-mgr", scopes=["endpoints:manage", "jobs:read"]
            )
        )
        inv_key = await services.create_api_key(
            __import__("gpu_boats.models", fromlist=["CreateApiKeyRequest"]).CreateApiKeyRequest(
                name="ep-inv", scopes=["endpoints:invoke"]
            )
        )
        mock_prov = services.providers.get("colab")
        mock_prov.inject_external_session(
            "acc-api",
            "gpu-a100-s-usc1f0-web999",
            local_name=None,
            hardware="A100",
            shape="High-RAM",
        )
        await services.storage.create_endpoint(
            endpoint_id="ep-api-llm",
            name="API LLM",
            capability="llm",
            engine="llamacpp",
            account_id="acc-api",
            model_name="org/demo",
            model_revision=None,
            quantization="auto",
            accelerator="A100",
            max_model_len=65536,
            engine_config={"tier_max_model_lens": {"A100": 65536}},
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )

        admin_h = {"Authorization": "Bearer gb_test_admin_key_12345"}
        mgr_h = {"Authorization": f"Bearer {mgr_key.plaintext_key}"}
        inv_h = {"Authorization": f"Bearer {inv_key.plaintext_key}"}

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as c:
            # 1. Non-admin cannot update proxy
            r_forb = await c.patch(
                "/api/v1/accounts/acc-api/proxy",
                headers=mgr_h,
                json={"assign_proxy_url": "http://eu.proxy:8080"},
            )
            assert r_forb.status_code == 403

            # 2. Admin sets proxy with credentials -> response exposes ONLY masked hint
            r_set = await c.patch(
                "/api/v1/accounts/acc-api/proxy",
                headers=admin_h,
                json={"assign_proxy_url": "socks5h://u1:secretPw999@eu.proxy.local:1080"},
            )
            assert r_set.status_code == 200
            body_set = r_set.json()
            assert body_set["assign_proxy_configured"] is True
            assert body_set["assign_proxy_hint"] == "socks5h://eu.proxy.local:1080"
            assert "secretPw999" not in r_set.text
            assert body_set["assign_limit_1h"] == 10
            assert body_set["assign_limit_24h"] == 40

            # 3. Clear proxy
            r_clr = await c.patch(
                "/api/v1/accounts/acc-api/proxy",
                headers=admin_h,
                json={"assign_proxy_url": None},
            )
            assert r_clr.status_code == 200
            assert r_clr.json()["assign_proxy_configured"] is False
            assert r_clr.json()["assign_proxy_hint"] is None

            # 4. endpoints:invoke cannot list remote sessions (403); endpoints:manage can
            assert (
                await c.get("/api/v1/accounts/acc-api/remote-sessions", headers=inv_h)
            ).status_code == 403
            r_sess = await c.get(
                "/api/v1/accounts/acc-api/remote-sessions",
                params={"endpoint_id": "ep-api-llm"},
                headers=mgr_h,
            )
            assert r_sess.status_code == 200
            items = r_sess.json()
            assert len(items) == 1
            assert items[0]["endpoint_id"] == "gpu-a100-s-usc1f0-web999"
            assert items[0]["accelerator"] == "A100"
            assert items[0]["high_mem"] is True
            assert items[0]["adoptable"] is True

            # 5. Adopt via REST API & detach-only sleep
            r_ad = await c.post(
                "/api/v1/endpoints/ep-api-llm/adopt",
                params={"wait": "true"},
                headers=mgr_h,
                json={"remote_endpoint_id": "gpu-a100-s-usc1f0-web999"},
            )
            assert r_ad.status_code == 200
            assert r_ad.json()["state"] == "warm"
            assert r_ad.json()["adopted_external"] is True
            assert r_ad.json()["active_accelerator"] == "A100"
            assert r_ad.json()["active_high_mem"] is True

            # OpenAI-compatible /models exposes active GPU & effective max_model_len
            # to invoke-only clients (e.g. pi agent dynamic context sync).
            r_models = await c.get("/api/v1/endpoints/ep-api-llm/models", headers=inv_h)
            assert r_models.status_code == 200
            m0 = r_models.json()["data"][0]
            assert m0["id"] == "org/demo"
            assert m0["max_model_len"] == 65536
            assert m0["active_accelerator"] == "A100"
            assert m0["state"] == "warm"

            r_det = await c.post(
                "/api/v1/endpoints/ep-api-llm/sleep",
                params={"detach_only": "true"},
                headers=mgr_h,
            )
            assert r_det.status_code == 200
            assert r_det.json()["state"] == "sleeping"
            # Remote browser session still present after detach_only!
            r_sess2 = await c.get("/api/v1/accounts/acc-api/remote-sessions", headers=mgr_h)
            assert len(r_sess2.json()) == 1


@pytest.mark.asyncio
async def test_codex_review_proxy_validation_redaction_and_vault_error_isolation(
    tmp_path: Path,
) -> None:
    import httpx

    from gpu_boats.app import create_app

    # 1. Omitted field, whitespace-only, and leading/trailing control chars are rejected
    with pytest.raises(ValidationError):
        UpdateAccountProxyRequest.model_validate({})
    for bad in ("   ", "\nhttp://proxy.example.com:8080", "http://proxy.example.com:8080\r\n"):
        with pytest.raises(ValidationError):
            UpdateAccountProxyRequest(assign_proxy_url=bad)

    # 2. Percent-encoded password + standalone username are both redacted
    encoded_url = "socks5h://alice_ops:p%40ssword99@eu-proxy.example.com:1080"
    san = LogSanitizer(extra_secrets=proxy_secret_tokens(encoded_url))
    out = san.sanitize_line(
        "auth failed for user alice_ops with decoded p@ssword99 and raw p%40ssword99"
    )
    assert "alice_ops" not in out
    assert "p@ssword99" not in out
    assert "p%40ssword99" not in out

    # 3. Corrupt Vault proxy blob is isolated per account in list_accounts()
    settings = Settings(
        data_dir=tmp_path / "data",
        provider_mode="mock",
        bootstrap_api_key="gb_test_admin_key_vault_err",
        altcha_enabled=False,
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        services = app.state.services
        await services.storage.create_account(account_id="acc-ok", provider="colab", label="OK")
        await services.storage.create_account(
            account_id="acc-bad", provider="colab", label="Corrupt Proxy"
        )
        services.vault.save_account_egress_proxy("acc-ok", "http://ok.proxy:8080")
        bad_blob = services.vault.save_account_egress_proxy("acc-bad", "http://bad.proxy:8080")
        bad_blob.write_bytes(b"corrupted-ciphertext")

        listed = await services.list_accounts()
        by_id = {a.id: a for a in listed}
        assert by_id["acc-ok"].assign_proxy_configured is True
        assert by_id["acc-ok"].assign_proxy_hint == "http://ok.proxy:8080"
        assert by_id["acc-bad"].assign_proxy_configured is True
        assert by_id["acc-bad"].assign_proxy_hint == "[vault error]"

        # API rejects omitted assign_proxy_url with 422 instead of clearing existing proxy
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as c:
            r_empty = await c.patch(
                "/api/v1/accounts/acc-ok/proxy",
                headers={"Authorization": "Bearer gb_test_admin_key_vault_err"},
                json={},
            )
            assert r_empty.status_code == 422
            assert services.vault.load_account_egress_proxy("acc-ok") == "http://ok.proxy:8080"


@pytest.mark.asyncio
async def test_codex_review_colab_high_mem_fallback_permit_fatal_and_sessions_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from gpu_boats.providers.base import (
        ExecResult,
        ProviderAbuseGuardError,
        ProviderCapacityError,
        ProviderRateLimitError,
    )
    from gpu_boats.providers.colab import ColabProvider, ColabProviderError

    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    colab_log = vault.account_home_dir("acc-c") / ".config" / "colab-cli" / "colab.log"
    colab_log.parent.mkdir(parents=True, exist_ok=True)

    permit_calls: list[str] = []
    fail_second_permit = {"flag": False}

    async def fake_gate(account_id: str, acc: str, ep_id: str | None, cancel_ev: object) -> None:
        permit_calls.append(acc)
        if fail_second_permit["flag"] and len(permit_calls) >= 2:
            raise ProviderRateLimitError("rate capped on fallback", account_id=account_id)

    prov = ColabProvider(
        vault,
        tmp_path / "logs",
        fast_503_threshold_seconds=3.0,
        fast_503_trip_count=2,
        assign_gate=fake_gate,
    )

    mode = {"step": "hm_fallback_rate_limited"}
    seen_envs: list[dict[str, str]] = []

    async def fake_run(cmd, *, env, **kwargs):  # type: ignore[no-untyped-def]
        seen_envs.append(dict(env))
        step = mode["step"]
        if step == "hm_fallback_rate_limited":
            return ExecResult(
                returncode=1,
                stdout="",
                stderr="Backend rejected accelerator A100. Try a different one.",
            )
        if step == "hm_outcome5_first":
            with colab_log.open("a", encoding="utf-8") as fp:
                fp.write('{"outcome": 5}\n')
            return ExecResult(
                returncode=1,
                stdout="",
                stderr="Backend rejected accelerator A100. Try a different one.",
            )
        if step == "phrase_only":
            return ExecResult(
                returncode=1,
                stdout="",
                stderr="HTTP 503 suspected abusive behavior on this account",
            )
        if step == "fast_503":
            return ExecResult(returncode=1, stdout="", stderr="HTTP 503 capacity unavailable")
        return ExecResult(returncode=1, stdout="", stderr="HTTP 401 unauthorized")

    monkeypatch.setattr("gpu_boats.providers.colab.run_sanitized_subprocess", fake_run)
    fake_t = {"v": 10.0}

    def fake_mono() -> float:
        fake_t["v"] += 0.2
        return fake_t["v"]

    monkeypatch.setattr("gpu_boats.providers.colab.time.monotonic", fake_mono)

    # 1. --high-mem fallback MUST acquire a second assign permit AND always disable CLI retries
    fail_second_permit["flag"] = True
    with pytest.raises(ProviderRateLimitError):
        await prov.create_runtime(
            "acc-c", "ep-hm1", "A100", job_id="j1", high_mem=True, fast_fail=False
        )
    assert len(permit_calls) == 2
    assert seen_envs[-1]["COLAB_CLI_ASSIGN_RETRIES"] == "0"

    # 2. outcome: 5 on first --high-mem attempt MUST raise immediately without fallback retry
    permit_calls.clear()
    fail_second_permit["flag"] = False
    mode["step"] = "hm_outcome5_first"
    with pytest.raises(ProviderAbuseGuardError) as exc_hm5:
        await prov.create_runtime("acc-c", "ep-hm2", "A100", job_id="j2", high_mem=True)
    assert exc_hm5.value.reason == "outcome_5"
    assert len(permit_calls) == 1

    # 3. Phrase-only "suspected abusive" trips anti-abuse guard without outcome number
    mode["step"] = "phrase_only"
    with pytest.raises(ProviderAbuseGuardError) as exc_phrase:
        await prov.create_runtime("acc-c", "ep-p1", "A100", job_id="j3")
    assert exc_phrase.value.reason == "outcome_5"

    # 4. Non-503 failure resets fast-503 streak
    mode["step"] = "fast_503"
    with pytest.raises(ProviderCapacityError):
        await prov.create_runtime("acc-c", "ep-f1", "A100", job_id="j4")
    mode["step"] = "auth_fail"
    with pytest.raises(ColabProviderError):
        await prov.create_runtime("acc-c", "ep-f2", "A100", job_id="j5")
    mode["step"] = "fast_503"
    # Because auth_fail reset the streak, this fast 503 is count=1 (not tripping yet!)
    with pytest.raises(ProviderCapacityError):
        await prov.create_runtime("acc-c", "ep-f3", "A100", job_id="j6")

    # 5. Corrupt sessions.json raises ColabProviderError and preserves file bytes
    sessions_file = vault.account_sessions_file("acc-c")
    sessions_file.parent.mkdir(parents=True, exist_ok=True)
    sessions_file.write_text("{corrupt-json", encoding="utf-8")
    with pytest.raises(ColabProviderError):
        await prov.detach_session_alias("acc-c", "ep-owned", remote_endpoint_id="gpu-l4-s-x-1")
    assert sessions_file.read_text(encoding="utf-8") == "{corrupt-json"

    # 6. Detach removes ONLY exact owned session_name (preserves user's ep-notebook alias)
    sessions_file.write_text(
        json.dumps(
            {
                "ep-owned": {"name": "ep-owned", "endpoint": "gpu-l4-s-x-1"},
                "ep-notebook": {"name": "ep-notebook", "endpoint": "gpu-l4-s-x-1"},
            }
        ),
        encoding="utf-8",
    )
    await prov.detach_session_alias("acc-c", "ep-owned", remote_endpoint_id="gpu-l4-s-x-1")
    remaining = json.loads(sessions_file.read_text(encoding="utf-8"))
    assert "ep-owned" not in remaining
    assert "ep-notebook" in remaining


@pytest.mark.asyncio
async def test_codex_review_assign_window_exact_boundary_and_max_release(tmp_path: Path) -> None:
    store = Storage(tmp_path / "boundary.db")
    await store.open()
    try:
        await store.create_account(account_id="acc-b", provider="colab", label="Boundary")
        t0 = now_ms()
        # 1st at t0, 2nd at t0 + 23h59m (so 24h cap expires at t0+24h, 1h cap expires at t0+24h59m)
        t1 = t0 + 23 * 3_600_000 + 59 * 60_000
        assert (
            await store.atomic_try_record_assign_attempt(
                "acc-b",
                endpoint_id=None,
                accelerator="A100",
                limit_1h=1,
                limit_24h=2,
                min_spacing_seconds=0,
                now_ts=t0,
            )
        )[0] == "allowed"
        assert (
            await store.atomic_try_record_assign_attempt(
                "acc-b",
                endpoint_id=None,
                accelerator="A100",
                limit_1h=1,
                limit_24h=2,
                min_spacing_seconds=0,
                now_ts=t1,
            )
        )[0] == "allowed"
        # At t1 + 10s, BOTH 24h (expires t0+24h) and 1h (expires t1+1h) are exceeded -> MUST return
        # max = t1 + 1h, and retrying at exact t1 + 1h MUST be allowed (half-open window)!
        st, _, _, nxt = await store.atomic_try_record_assign_attempt(
            "acc-b",
            endpoint_id=None,
            accelerator="A100",
            limit_1h=1,
            limit_24h=2,
            min_spacing_seconds=0,
            now_ts=t1 + 10_000,
        )
        assert st in ("limit_24h", "limit_1h")
        assert nxt == t1 + 3_600_000
        st_exact, _, _, _ = await store.atomic_try_record_assign_attempt(
            "acc-b",
            endpoint_id=None,
            accelerator="A100",
            limit_1h=1,
            limit_24h=2,
            min_spacing_seconds=0,
            now_ts=nxt,
        )
        assert st_exact == "allowed"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_codex_review_adoption_guards_cancel_release_detach_and_412_halt(
    tmp_path: Path,
) -> None:
    import asyncio

    import httpx

    from gpu_boats.app import create_app
    from gpu_boats.endpoints import EndpointError, EndpointManager
    from gpu_boats.models import AcceleratorTierSpec
    from gpu_boats.providers.mock import MockProvider
    from gpu_boats.providers.registry import ProviderRegistry

    settings = Settings(
        data_dir=tmp_path / "data",
        provider_mode="mock",
        colab_assign_limit_1h=50,
        colab_assign_limit_24h=200,
        colab_assign_min_spacing_seconds=0,
    )
    store = Storage(tmp_path / "test.db")
    await store.open()
    await store.create_account(account_id="acc-1", provider="colab", label="Main Colab")
    mock = MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
    mock.inject_external_session(
        "acc-1", "tpu-v5e1-s-001", local_name=None, hardware="V5E1", shape="Standard"
    )
    mock.inject_external_session(
        "acc-1", "gpu-l4-s-valid-002", local_name=None, hardware="L4", shape="Standard"
    )
    reg = ProviderRegistry()
    reg.register("colab", mock)
    reg.register("mock", mock)
    mgr = EndpointManager(settings, store, reg, hunting_sleep_scale=0.0005)

    try:
        # 1. Image endpoint rejects TPU V5E1; unknown LLM without size fails closed
        img_ep = await store.create_endpoint(
            endpoint_id="ep-img",
            name="Studio",
            capability="image",
            engine="comfyui",
            account_id="acc-1",
            model_name="comfyui",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )
        with pytest.raises(EndpointError) as exc_tpu:
            await mgr.adopt_endpoint(img_ep.id, "tpu-v5e1-s-001", wait=True)
        assert exc_tpu.value.error_code == "ADOPT_VRAM_INCOMPATIBLE"

        unk_ep = await store.create_endpoint(
            endpoint_id="ep-unk",
            name="Unknown",
            capability="llm",
            engine="llamacpp",
            account_id="acc-1",
            model_name="nonexistent/custom-unknown-999b",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )
        with pytest.raises(EndpointError) as exc_unk:
            await mgr.adopt_endpoint(unk_ep.id, "gpu-l4-s-valid-002", wait=True)
        assert exc_unk.value.error_code == "ADOPT_VRAM_INCOMPATIBLE"

        # 2. Invalid adopt request MUST NOT cancel an active hunting endpoint!
        mock.unavailable_accelerators.add("A100")
        hunt_ep = await store.create_endpoint(
            endpoint_id="ep-hunt",
            name="Hunt",
            capability="llm",
            engine="llamacpp",
            account_id="acc-1",
            model_name="Qwen/Qwen2.5-7B-Instruct",
            model_revision=None,
            quantization="auto",
            accelerator="A100",
            accelerator_fallback=[AcceleratorTierSpec(accelerator="A100", high_mem=False)],
            hunting_config=HuntingConfig(enabled=True),
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )
        h_rec = await mgr.wake(hunt_ep.id)
        assert h_rec.state == "hunting"
        with pytest.raises(EndpointError) as exc_missing:
            await mgr.adopt_endpoint(hunt_ep.id, "gpu-l4-s-vanished-999", wait=True)
        assert exc_missing.value.status_code == 409
        still_hunting = await store.get_endpoint(hunt_ep.id)
        assert still_hunting is not None and still_hunting.state == "hunting"
        await mgr.sleep(hunt_ep.id)

        # 3. Unresolved pending create blocks adopting unnamed external session
        pending_ep = await store.create_endpoint(
            endpoint_id="ep-pending",
            name="Pending",
            capability="llm",
            engine="llamacpp",
            account_id="acc-1",
            model_name="Qwen/Qwen2.5-7B-Instruct",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )
        await store.update_endpoint_state(
            pending_ep.id,
            state="warming",
            provider_runtime_id=None,
            session_name="ep-inflight-create",
        )
        with pytest.raises(EndpointError) as exc_ambig:
            await mgr.adopt_endpoint(img_ep.id, "gpu-l4-s-valid-002", wait=True)
        assert exc_ambig.value.error_code == "REMOTE_SESSION_OWNERSHIP_AMBIGUOUS"
        await store.update_endpoint_state(pending_ep.id, state="sleeping", clear_runtime=True)

        # 4. Detach fails closed (retains runtime binding in error) when worker verification fails
        warm_img = await mgr.adopt_endpoint(img_ep.id, "gpu-l4-s-valid-002", wait=True)
        assert warm_img.state == "warm"
        mock.fail_detach_worker = "simulated_worker_stuck"
        with pytest.raises(EndpointError) as exc_det_fail:
            await mgr.sleep(img_ep.id, detach_only=True)
        assert exc_det_fail.value.error_code == "DETACH_FAILED"
        retained = await store.get_endpoint(img_ep.id)
        assert retained is not None
        assert retained.state == "error"
        assert retained.provider_runtime_id == "gpu-l4-s-valid-002"
        assert retained.session_name is not None
        mock.fail_detach_worker = None

        # Retry detach now succeeds cleanly
        slept_det = await mgr.sleep(img_ep.id, detach_only=True)
        assert slept_det.state == "sleeping"

        # 5. Abuse halt (including HTTP 412) leaves healthy warm endpoint untouched!
        warm_keep = await mgr.adopt_endpoint(img_ep.id, "gpu-l4-s-valid-002", wait=True)
        await store.update_endpoint_always_on_state(
            warm_keep.id, keep_warm_active=True, clear_pause_reason=True
        )
        hunt_peer = await mgr.wake(hunt_ep.id)
        assert hunt_peer.state == "hunting"
        mock.fail_create_abuse_reason = "too_many_assignments"
        res_412 = await mgr.wake(pending_ep.id)
        assert res_412.pause_reason == "anti_abuse_guard"
        await asyncio.sleep(0.05)
        hunt_peer_after = await store.get_endpoint(hunt_ep.id)
        warm_keep_after = await store.get_endpoint(warm_keep.id)
        assert hunt_peer_after is not None and hunt_peer_after.pause_reason == "anti_abuse_guard"
        assert warm_keep_after is not None
        assert warm_keep_after.state == "warm"
        assert warm_keep_after.keep_warm_active is True
        assert warm_keep_after.pause_reason is None
    finally:
        await mgr.shutdown()
        await store.close()

    # 6. API contract status assertions: vanished session -> 409, kill-switch -> 409
    app_settings = Settings(
        data_dir=tmp_path / "api_data",
        provider_mode="mock",
        bootstrap_api_key="gb_test_contract_409",
        altcha_enabled=False,
        gpu_kill_switch=True,
    )
    app = create_app(app_settings)
    async with app.router.lifespan_context(app):
        services = app.state.services
        await services.storage.create_account(account_id="acc-k", provider="colab", label="K")
        services.providers.get("colab").inject_external_session(
            "acc-k", "gpu-l4-s-ks-001", local_name=None, hardware="L4", shape="Standard"
        )
        await services.storage.create_endpoint(
            endpoint_id="ep-ks",
            name="KS",
            capability="image",
            engine="comfyui",
            account_id="acc-k",
            model_name="comfyui",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as c:
            hdrs = {"Authorization": "Bearer gb_test_contract_409"}
            r_miss = await c.post(
                "/api/v1/endpoints/ep-ks/adopt",
                headers=hdrs,
                json={"remote_endpoint_id": "gpu-l4-s-missing-000"},
            )
            assert r_miss.status_code == 409
            r_ks = await c.post(
                "/api/v1/endpoints/ep-ks/adopt",
                headers=hdrs,
                json={"remote_endpoint_id": "gpu-l4-s-ks-001"},
            )
            assert r_ks.status_code == 409
            assert r_ks.json()["error_code"] == "GPU_KILL_SWITCH_ACTIVE"


@pytest.mark.asyncio
async def test_codex_review_adoption_managed_sleep_cancel_and_startup_budget_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from gpu_boats.endpoints import EndpointError, EndpointManager
    from gpu_boats.providers.mock import MockProvider
    from gpu_boats.providers.registry import ProviderRegistry

    settings = Settings(data_dir=tmp_path / "data", provider_mode="mock")
    store = Storage(tmp_path / "test.db")
    await store.open()
    await store.create_account(
        account_id="acc-b", provider="colab", label="Budget Colab", max_monthly_cu=0.5
    )
    await store.create_account(
        account_id="acc-c", provider="colab", label="Cancel Colab", max_monthly_cu=100.0
    )
    mock = MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
    mock.inject_external_session(
        "acc-b", "gpu-l4-s-budg-001", local_name=None, hardware="L4", shape="Standard"
    )
    mock.inject_external_session(
        "acc-c", "gpu-l4-s-canc-002", local_name=None, hardware="L4", shape="Standard"
    )
    reg = ProviderRegistry()
    reg.register("colab", mock)
    reg.register("mock", mock)
    mgr = EndpointManager(settings, store, reg, hunting_sleep_scale=0.0005)

    try:
        # 1. Startup exceeding monthly cap during adoption MUST trigger managed stop_runtime!
        ep_budg = await store.create_endpoint(
            endpoint_id="ep-budg",
            name="Budget EP",
            capability="image",
            engine="comfyui",
            account_id="acc-b",
            model_name="comfyui",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )
        orig_finalize = store.atomic_finalize_endpoint_wake

        async def overspend_finalize(*args, **kwargs):  # type: ignore[no-untyped-def]
            kwargs["monthly_startup_cu"] = 1.0
            return await orig_finalize(*args, **kwargs)

        monkeypatch.setattr(store, "atomic_finalize_endpoint_wake", overspend_finalize)
        with pytest.raises(EndpointError) as exc_mb:
            await mgr.adopt_endpoint(ep_budg.id, "gpu-l4-s-budg-001", wait=True)
        assert exc_mb.value.error_code == "MONTHLY_BUDGET_EXCEEDED"
        assert len(mock.stop_calls) == 1
        ep_budg_after = await store.get_endpoint(ep_budg.id)
        assert ep_budg_after is not None and ep_budg_after.state == "sleeping"
        monkeypatch.setattr(store, "atomic_finalize_endpoint_wake", orig_finalize)

        # 2. Managed sleep(detach_only=False) cancelling adoption bootstrap preserves binding
        # until sleep() verifies stop_runtime (so Colab does NOT keep billing CU!).
        ep_canc = await store.create_endpoint(
            endpoint_id="ep-canc",
            name="Cancel EP",
            capability="image",
            engine="comfyui",
            account_id="acc-c",
            model_name="comfyui",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=50.0,
        )
        entered_boot = asyncio.Event()
        orig_save = mgr._save_worker_token

        async def slow_save_token(*args, **kwargs):  # type: ignore[no-untyped-def]
            await orig_save(*args, **kwargs)
            entered_boot.set()
            w_ev = mgr._wake_cancel.get(ep_canc.id)
            if w_ev is not None:
                await asyncio.wait_for(w_ev.wait(), timeout=5.0)

        monkeypatch.setattr(mgr, "_save_worker_token", slow_save_token)
        mock.stop_calls.clear()
        mock.detach_calls.clear()
        warming = await mgr.adopt_endpoint(ep_canc.id, "gpu-l4-s-canc-002", wait=False)
        assert warming.state == "warming"
        await asyncio.wait_for(entered_boot.wait(), timeout=3.0)
        slept = await mgr.sleep(ep_canc.id, detach_only=False)
        assert slept.state == "sleeping"
        # Managed stop MUST have been called (not detached and leaked!)
        assert len(mock.stop_calls) == 1
        assert len(mock.detach_calls) == 0
    finally:
        await mgr.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_live_colab_circuit_breaker_defaults_streaming_reset_and_handshake_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    from collections.abc import Awaitable, Callable

    from gpu_boats.endpoints import (
        _DEFAULT_CIRCUIT_BREAKER_GRACE_SECONDS,
        _DEFAULT_CIRCUIT_BREAKER_REWAKE_COOLDOWN_SECONDS,
        _DEFAULT_FAILURE_DEDUP_SECONDS,
        EndpointError,
        EndpointManager,
    )
    from gpu_boats.models import ChatMessage, EndpointChatRequest, HuntingConfig
    from gpu_boats.providers.base import (
        ExecResult,
        ProviderCapabilities,
    )
    from gpu_boats.providers.colab import ColabProvider
    from gpu_boats.providers.mock import MockProvider
    from gpu_boats.providers.registry import ProviderRegistry

    # 1. Production default provider_mode="colab" MUST activate live circuit-breaker protections!
    live_cfg = Settings(data_dir=tmp_path / "live_cfg", provider_mode="colab")
    mock_cfg = Settings(data_dir=tmp_path / "mock_cfg", provider_mode="mock")
    store = Storage(tmp_path / "cb_live.db")
    await store.open()
    mock = MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
    reg = ProviderRegistry({"colab": mock, "mock": mock})

    live_mgr = EndpointManager(live_cfg, store, reg)
    mock_mgr = EndpointManager(mock_cfg, store, reg)
    try:
        assert live_mgr._failure_dedup_window_seconds == _DEFAULT_FAILURE_DEDUP_SECONDS
        assert live_mgr._circuit_breaker_grace_seconds == _DEFAULT_CIRCUIT_BREAKER_GRACE_SECONDS
        assert live_mgr._circuit_breaker_confirm_probe is True
        assert (
            live_mgr._circuit_breaker_rewake_cooldown_seconds
            == _DEFAULT_CIRCUIT_BREAKER_REWAKE_COOLDOWN_SECONDS
        )
        assert mock_mgr._failure_dedup_window_seconds == 0.0
        assert mock_mgr._circuit_breaker_grace_seconds == 0.0
        assert mock_mgr._circuit_breaker_confirm_probe is False
        assert mock_mgr._circuit_breaker_rewake_cooldown_seconds == 0.0
    finally:
        await live_mgr.shutdown()
        await mock_mgr.shutdown()

    # 2. Streaming [DONE] followed by immediate client disconnect MUST reset health_failures=0
    #    and MUST NOT trigger bogus remote cancel or redundant cleanup.
    stream_exit_gate = asyncio.Event()
    exec_job_ids: list[str] = []

    class _StreamingProvider(MockProvider):
        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                name="colab",
                supports_endpoints=True,
                supports_persistent_background_process=True,
            )

        async def upload(self, *args: object, **kwargs: object) -> ExecResult:
            return ExecResult(returncode=0, stdout="", stderr="")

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
            exec_job_ids.append(job_id)
            return ExecResult(returncode=0, stdout="", stderr="")

        async def execute_script_stream(
            self,
            account_id: str,
            session_name: str,
            local_script: Path,
            *,
            job_id: str,
            on_stdout_line: Callable[[str], Awaitable[None]],
            env_vars: dict[str, str] | None = None,
            timeout_seconds: int = 300,
            cancel_event: asyncio.Event | None = None,
        ) -> ExecResult:
            await on_stdout_line(
                'GPUBOATS_SSE:{"id":"c1","choices":[{"index":0,"delta":{"content":"ok"}}]}'
            )
            await on_stdout_line("GPUBOATS_DONE")
            # Simulate colab-cli taking a short moment to tear down after [DONE]
            await asyncio.wait_for(stream_exit_gate.wait(), timeout=2.0)
            return ExecResult(returncode=0, stdout="", stderr="")

    stream_prov = _StreamingProvider(tmp_path / "stream_logs", create_delay=0.0, exec_delay=0.0)
    stream_reg = ProviderRegistry({"colab": stream_prov})
    stream_cfg = Settings(data_dir=tmp_path / "stream_data", provider_mode="colab")
    stream_mgr = EndpointManager(stream_cfg, store, stream_reg)
    try:
        await store.create_account(account_id="acc-s", provider="colab", label="Stream")
        ep_s = await store.create_endpoint(
            endpoint_id="ep-stream-reset",
            name="Stream Reset",
            capability="llm",
            engine="llamacpp",
            account_id="acc-s",
            model_name="org/qwen-stream",
            model_revision=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=120.0,
        )
        t0 = now_ms()
        await store.update_endpoint_state(
            ep_s.id,
            state="warm",
            provider_runtime_id="gpu-l4-s-stream-1",
            session_name="ep-stream-sess",
            warmed_at=t0,
            last_health_at=t0,
            health_failures=2,
        )
        stream_mgr._worker_tokens[ep_s.id] = "tok-stream"
        stream_mgr._last_failure_counted_mono[ep_s.id] = (0, 12345.0)

        # Payload > 48KB forces upload path (uploaded_attempted=True)
        big_prompt = "x" * 52_000
        handle = await stream_mgr.open_chat_stream(
            ep_s.id,
            EndpointChatRequest(
                messages=[ChatMessage(role="user", content=big_prompt)],
                stream=True,
                wait=False,
            ),
        )
        chunks: list[str] = []
        async for chunk in handle:
            chunks.append(chunk)
            if chunk.strip() == "data: [DONE]":
                # Simulate pi / OpenAI SDK closing the SSE response immediately on [DONE]
                break
        await handle.aclose()
        assert any("[DONE]" in c for c in chunks)

        # health_failures MUST already be 0 even before colab exec finishes tearing down!
        after_done = await store.get_endpoint(ep_s.id)
        assert after_done is not None
        assert after_done.health_failures == 0
        assert ep_s.id not in stream_mgr._last_failure_counted_mono

        stream_exit_gate.set()
        await asyncio.sleep(0.05)
        # Neither bogus remote cancel nor redundant remote JSON cleanup should have run
        assert not any("-cancel-" in jid for jid in exec_job_ids)
        assert not any("-clean-" in jid for jid in exec_job_ids)
    finally:
        stream_exit_gate.set()
        await stream_mgr.shutdown()

    # 3. ColabProvider pre-script WebSocket handshake drop (`os.chdir('/content')` +
    #    `Connection was lost.`) retries transparently when zero stdout was emitted,
    #    and MUST NOT retry once stdout was emitted or on post-handshake failures.
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    colab_prov = ColabProvider(vault, tmp_path / "colab_logs")
    colab_prov._exec_handshake_retry_base_seconds = 0.0
    handshake_stderr = (
        "colab_cli/commands/execution.py:293 in exec_command\n"
        "  runtime.execute_code(\"os.makedirs('/content', exist_ok=True); os.chdir('/content')\")\n"
        "RuntimeError: Connection was lost.\n"
    )
    script_path = tmp_path / "demo.py"
    script_path.write_text("print('hi')\n", encoding="utf-8")

    attempts_ok = 0

    async def fake_run_cli_handshake_recover(
        account_id: str,
        args: list[str],
        *,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
        **kwargs: object,
    ) -> ExecResult:
        nonlocal attempts_ok
        attempts_ok += 1
        if attempts_ok < 3:
            return ExecResult(returncode=-15, stdout="", stderr=handshake_stderr)
        if on_stdout_line is not None:
            await on_stdout_line("GPUBOATS_DONE")
        return ExecResult(returncode=0, stdout="GPUBOATS_DONE\n", stderr="")

    monkeypatch.setattr(colab_prov, "_run_cli", fake_run_cli_handshake_recover)
    seen_lines: list[str] = []

    async def _collect(line: str) -> None:
        seen_lines.append(line)

    res_ok = await colab_prov.execute_script_stream(
        "acc-s", "sess-1", script_path, job_id="j-hs-ok", on_stdout_line=_collect
    )
    assert res_ok.returncode == 0
    assert attempts_ok == 3
    assert seen_lines == ["GPUBOATS_DONE"]

    # Must NOT retry if stdout was already emitted before disconnect
    attempts_mid = 0

    async def fake_run_cli_midstream_drop(
        account_id: str,
        args: list[str],
        *,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
        **kwargs: object,
    ) -> ExecResult:
        nonlocal attempts_mid
        attempts_mid += 1
        if on_stdout_line is not None:
            await on_stdout_line('GPUBOATS_SSE:{"partial":1}')
        return ExecResult(returncode=-15, stdout="", stderr=handshake_stderr)

    monkeypatch.setattr(colab_prov, "_run_cli", fake_run_cli_midstream_drop)
    mid_lines: list[str] = []

    async def _collect_mid(line: str) -> None:
        mid_lines.append(line)

    res_mid = await colab_prov.execute_script_stream(
        "acc-s", "sess-1", script_path, job_id="j-hs-mid", on_stdout_line=_collect_mid
    )
    assert res_mid.returncode == -15
    assert attempts_mid == 1
    assert len(mid_lines) == 1

    # 4. Anti-auto-hunting guards: anti_abuse_guard / hunt_rate_limited pause, adopted
    #    detach/circuit-breaker drop, and post-circuit-breaker cooldown block implicit invoke wake.
    guard_mock = MockProvider(tmp_path / "guard_logs", create_delay=0.0, exec_delay=0.0)
    guard_mock.inject_external_session(
        "acc-g", "gpu-l4-s-guard-001", local_name=None, hardware="L4", shape="Standard"
    )
    guard_mock.inject_external_session(
        "acc-g", "gpu-l4-s-guard-002", local_name=None, hardware="L4", shape="Standard"
    )
    guard_reg = ProviderRegistry({"colab": guard_mock, "mock": guard_mock})
    guard_mgr = EndpointManager(
        mock_cfg,
        store,
        guard_reg,
        hunting_sleep_scale=0.0005,
        circuit_breaker_grace_seconds=0.0,
        circuit_breaker_confirm_probe=False,
        circuit_breaker_rewake_cooldown_seconds=60.0,
    )
    try:
        await store.create_account(account_id="acc-g", provider="colab", label="Guard")
        ep_g = await store.create_endpoint(
            endpoint_id="ep-guard-hunt",
            name="Guard Hunt",
            capability="llm",
            engine="vllm",
            account_id="acc-g",
            model_name="Qwen/Qwen2.5-3B-Instruct",
            model_revision=None,
            quantization="fp16",
            accelerator="A100",
            hunting_config=HuntingConfig(enabled=True),
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=120.0,
        )

        # 4a. anti_abuse_guard on scale_to_zero MUST block invoke auto-wake
        await store.update_endpoint_config(ep_g.id, pause_reason="anti_abuse_guard")
        with pytest.raises(EndpointError) as exc_ab:
            await guard_mgr.invoke_chat(
                ep_g.id,
                EndpointChatRequest(messages=[ChatMessage(role="user", content="hi")], wait=True),
            )
        assert exc_ab.value.error_code == "ENDPOINT_PAUSED"
        assert len(guard_mock.create_calls) == 0

        # 4b. Adopt -> detach_only=True MUST block implicit invoke auto-wake (no colab assign!)
        await store.update_endpoint_config(ep_g.id, clear_pause_reason=True)
        warm_ad = await guard_mgr.adopt_endpoint(ep_g.id, "gpu-l4-s-guard-001", wait=True)
        assert warm_ad.state == "warm" and warm_ad.adopted_external is True
        await guard_mgr.sleep(ep_g.id, detach_only=True)
        with pytest.raises(EndpointError) as exc_det:
            await guard_mgr.invoke_chat(
                ep_g.id,
                EndpointChatRequest(messages=[ChatMessage(role="user", content="hi")], wait=True),
            )
        assert exc_det.value.error_code == "ENDPOINT_PAUSED"
        assert len(guard_mock.create_calls) == 0

        # 4c. Re-adopt clears guard; circuit-breaker drop on adopted VM blocks client retry wake!
        warm_ad2 = await guard_mgr.adopt_endpoint(ep_g.id, "gpu-l4-s-guard-002", wait=True)
        assert warm_ad2.state == "warm"
        for _ in range(3):
            await guard_mgr._record_worker_failure(warm_ad2, "ENDPOINT_INVOKE_FAILED")
        for _ in range(50):
            cur_g = await store.get_endpoint(ep_g.id)
            if cur_g is not None and cur_g.state == "sleeping":
                break
            await asyncio.sleep(0.02)
        assert (await store.get_endpoint(ep_g.id)) is not None
        with pytest.raises(EndpointError) as exc_cb:
            await guard_mgr.invoke_chat(
                ep_g.id,
                EndpointChatRequest(messages=[ChatMessage(role="user", content="hi")], wait=True),
            )
        assert exc_cb.value.error_code == "ENDPOINT_PAUSED"
        assert len(guard_mock.create_calls) == 0

        # Explicit wake() clears both guards and proceeds normally
        woken = await guard_mgr.wake(ep_g.id)
        assert woken.state == "warm"
        assert len(guard_mock.create_calls) == 1
    finally:
        await guard_mgr.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_adopt_hardware_fit_preserves_128k_target_when_kv_fits_and_clamps_on_blocker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gpu_boats.endpoints as ep_mod
    from gpu_boats.endpoints import EndpointManager
    from gpu_boats.models import EndpointPreflightFinding, EndpointPreflightResponse
    from gpu_boats.providers.mock import MockProvider
    from gpu_boats.providers.registry import ProviderRegistry

    cfg = Settings(data_dir=tmp_path / "fit_data", provider_mode="mock")
    store = Storage(tmp_path / "fit.db")
    await store.open()
    mock = MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
    mgr = EndpointManager(cfg, store, ProviderRegistry({"colab": mock, "mock": mock}))
    try:
        await store.create_account(account_id="acc-f", provider="colab", label="Fit")
        ep = await store.create_endpoint(
            endpoint_id="ep-l4-128k",
            name="L4 128K",
            capability="llm",
            engine="llamacpp",
            account_id="acc-f",
            model_name="sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
            model_revision=None,
            model_file="Qwen4-35B-A3B-Cyber-Q3_K_M.gguf",
            quantization="auto",
            accelerator="A100",
            max_model_len=131072,
            engine_config={"parallel_slots": 1, "kv_cache_type": "q8_0", "flash_attn": True},
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=120.0,
        )

        # Case 1: Target 131072 fits cleanly with slots=1 + kv=q8_0 -> MUST keep 131072!
        seen_ctx_targets: list[int | None] = []

        async def _pf_fit_128k(req: object) -> EndpointPreflightResponse:
            ctx = getattr(req, "max_model_len", None)
            seen_ctx_targets.append(ctx)
            return EndpointPreflightResponse(
                status="warning",
                verification_status="risky",
                model_name=ep.model_name,
                capability="llm",
                accelerator="L4",
                requested_engine="llamacpp",
                resolved_engine="llamacpp",
                requested_quantization="auto",
                recommended_quantization="auto",
                estimated_total_vram_gb=18.56,
                usable_vram_gb=22.5,
                recommended_max_model_len=131072 if ctx == 131072 else 32768,
                hf_reachable=True,
            )

        monkeypatch.setattr(ep_mod, "preflight_endpoint_model", _pf_fit_128k)
        ok, rec, reason = await mgr._evaluate_adopted_hardware_fit(ep, "L4", False)
        assert ok is True and reason is None
        assert rec == 131072
        assert seen_ctx_targets == [131072]

        # Case 2: Target 131072 triggers context blocker -> retries at recommended 65536 and clamps!
        seen_ctx_targets.clear()

        async def _pf_clamp_64k(req: object) -> EndpointPreflightResponse:
            ctx = getattr(req, "max_model_len", None)
            seen_ctx_targets.append(ctx)
            if ctx == 131072:
                return EndpointPreflightResponse(
                    status="incompatible",
                    verification_status="incompatible",
                    model_name=ep.model_name,
                    capability="llm",
                    accelerator="L4",
                    requested_engine="llamacpp",
                    resolved_engine="llamacpp",
                    requested_quantization="auto",
                    recommended_quantization="auto",
                    estimated_total_vram_gb=23.4,
                    usable_vram_gb=22.5,
                    recommended_max_model_len=65536,
                    hf_reachable=True,
                    blockers=[
                        EndpointPreflightFinding(
                            code="VRAM_EXCEEDED", message="128K exceeds L4 VRAM"
                        )
                    ],
                )
            return EndpointPreflightResponse(
                status="warning",
                verification_status="risky",
                model_name=ep.model_name,
                capability="llm",
                accelerator="L4",
                requested_engine="llamacpp",
                resolved_engine="llamacpp",
                requested_quantization="auto",
                recommended_quantization="auto",
                estimated_total_vram_gb=19.7,
                usable_vram_gb=22.5,
                recommended_max_model_len=65536,
                hf_reachable=True,
            )

        monkeypatch.setattr(ep_mod, "preflight_endpoint_model", _pf_clamp_64k)
        ok2, rec2, reason2 = await mgr._evaluate_adopted_hardware_fit(ep, "L4", False)
        assert ok2 is True and reason2 is None
        assert rec2 == 65536
        assert seen_ctx_targets == [131072, 65536]
    finally:
        await mgr.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_detach_worker_script_handles_zombie_worker_and_orphaned_engine_process(
    tmp_path: Path,
) -> None:
    """Real subprocess regression test for Colab Jupyter-kernel zombie bug & orphan engine cleanup.

    On Colab, ``colab exec`` runs inside a persistent Jupyter kernel that never reaps spawned
    children. When ``detach_worker.py`` sends SIGTERM to ``gpuboats_ep_worker.py``, the worker
    exits into Linux ``Z`` (zombie) state. ``os.kill(pid, 0)`` still succeeds on zombies, which
    previously caused ``DETACH_ERROR: worker pid X refused to exit`` 100% of the time.
    """
    import asyncio
    import dataclasses
    import json
    import os
    import sys

    from gpu_boats.endpoints import EndpointManager
    from gpu_boats.providers.base import ExecResult, ProviderCapabilities
    from gpu_boats.providers.mock import MockProvider
    from gpu_boats.providers.registry import ProviderRegistry

    workdir = tmp_path / "remote_content"
    workdir.mkdir()

    def _read_start_ticks(pid: int) -> str | None:
        st = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        rp = st.rfind(")")
        fields = st[rp + 2 :].split()
        return fields[19] if len(fields) > 19 else None

    def _read_proc_state(pid: int) -> str:
        st = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        return st[st.rfind(")") + 2 :].split()[0]

    # Create a fake gpuboats_ep_worker.py that exits immediately on SIGTERM WITHOUT
    # cleaning up its separate-session child engine (simulating worst-case orphan engine).
    fake_worker_py = workdir / "gpuboats_ep_worker.py"
    fake_worker_py.write_text(
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "while True:\n"
        "    time.sleep(0.5)\n",
        encoding="utf-8",
    )

    # Simulate Colab's persistent Jupyter kernel: a parent process that spawns
    # gpuboats_ep_worker.py and intentionally NEVER calls waitpid() on it, so once
    # detach_worker.py SIGTERMs the worker, Linux holds the worker PID in 'Z' (zombie) state!
    fake_kernel_py = workdir / "fake_jupyter_kernel.py"
    fake_kernel_py.write_text(
        "import json, os, subprocess, sys, time\n"
        "w = subprocess.Popen(\n"
        "    [sys.executable, '-u', sys.argv[1]],\n"
        "    start_new_session=True,\n"
        "    cwd=sys.argv[2],\n"
        ")\n"
        "print(json.dumps({'pid': w.pid, 'pgid': os.getpgid(w.pid)}), flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    class _LocalSubprocColabProvider(MockProvider):
        def capabilities(self) -> ProviderCapabilities:
            return dataclasses.replace(super().capabilities(), name="colab")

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
            run_env = dict(os.environ)
            run_env["GPUBOATS_WORKDIR"] = str(workdir)
            if env_vars:
                run_env.update(env_vars)
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                str(local_script),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=run_env,
            )
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
            return ExecResult(
                returncode=proc.returncode or 0,
                stdout=out_b.decode("utf-8", errors="replace"),
                stderr=err_b.decode("utf-8", errors="replace"),
            )

    cfg = Settings(data_dir=tmp_path / "z_data", provider_mode="mock")
    store = Storage(tmp_path / "z.db")
    await store.open()
    prov = _LocalSubprocColabProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
    mgr = EndpointManager(cfg, store, ProviderRegistry({"colab": prov, "mock": prov}))

    kernel_proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        str(fake_kernel_py),
        str(fake_worker_py),
        str(workdir),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert kernel_proc.stdout is not None
    raw_k = await asyncio.wait_for(kernel_proc.stdout.readline(), timeout=5.0)
    k_info = json.loads(raw_k.decode("utf-8"))
    worker_pid = int(k_info["pid"])
    worker_pgid = int(k_info["pgid"])

    # Spawn an independent separate-session engine child (like llama-server)
    engine_proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import time; time.sleep(60)",
        start_new_session=True,
        cwd=str(workdir),
    )
    try:
        await store.create_account(account_id="acc-z", provider="colab", label="Zombie")
        ep = await store.create_endpoint(
            endpoint_id="ep-zombie",
            name="Zombie Test",
            capability="llm",
            engine="llamacpp",
            account_id="acc-z",
            model_name="org/demo",
            model_revision=None,
            model_file=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=50.0,
        )
        (workdir / ".gpuboats_ep_token").write_text("tok-zombie-123", encoding="utf-8")
        (workdir / ".gpuboats_ep_worker.pid").write_text(str(worker_pid), encoding="utf-8")
        (workdir / ".gpuboats_ep_worker.meta.json").write_text(
            json.dumps(
                {
                    "pid": worker_pid,
                    "pgid": worker_pgid,
                    "endpoint_id": ep.id,
                    "lease_epoch": ep.lease_epoch,
                    "worker_port": ep.worker_port,
                    "start_ticks": _read_start_ticks(worker_pid),
                }
            ),
            encoding="utf-8",
        )
        (workdir / ".gpuboats_ep_engine.meta.json").write_text(
            json.dumps(
                {
                    "pid": engine_proc.pid,
                    "pgid": os.getpgid(engine_proc.pid),
                    "endpoint_id": ep.id,
                    "lease_epoch": ep.lease_epoch,
                    "start_ticks": _read_start_ticks(engine_proc.pid),
                }
            ),
            encoding="utf-8",
        )

        # Even though fake_jupyter_kernel NEVER reaps worker_pid (so it enters Linux 'Z'
        # zombie state where os.kill(pid, 0) still succeeds!), detach MUST succeed and ALSO
        # terminate the surviving separate-session child engine!
        ok, msg = await mgr._terminate_remote_worker_only(
            prov, ep, "sess-zombie", job_id="ep-zombie-detach"
        )
        assert ok is True, f"Detach failed unexpectedly: {msg}"
        assert msg == "DETACHED_VERIFIED"
        assert not (workdir / ".gpuboats_ep_token").exists()
        assert not (workdir / ".gpuboats_ep_worker.pid").exists()
        assert not (workdir / ".gpuboats_ep_worker.meta.json").exists()
        assert not (workdir / ".gpuboats_ep_engine.meta.json").exists()
        # Verify worker truly turned into Linux zombie 'Z' under fake_jupyter_kernel!
        assert _read_proc_state(worker_pid) == "Z"
        # Orphaned child engine was also cleanly terminated
        assert await asyncio.wait_for(engine_proc.wait(), timeout=2.0) is not None
    finally:
        for p in (kernel_proc, engine_proc):
            if p.returncode is None:
                p.kill()
            await p.wait()
        await mgr.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_launcher_double_spawn_and_detach_round_trip(tmp_path: Path) -> None:
    """Real launcher.py -> detached worker -> detach_worker.py round trip."""
    import asyncio
    import contextlib
    import dataclasses
    import json
    import os
    import shutil
    import socket
    import sys

    from gpu_boats.endpoints import EndpointManager
    from gpu_boats.providers.base import ExecResult, ProviderCapabilities
    from gpu_boats.providers.mock import MockProvider
    from gpu_boats.providers.registry import ProviderRegistry

    workdir = tmp_path / "remote_launch"
    workdir.mkdir()

    # Reserve a free localhost port for the tiny HTTP /healthz stub worker
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        free_port = int(sock.getsockname()[1])

    stub_worker_src = (
        "import json, os, signal, sys\n"
        "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
        "from pathlib import Path\n"
        "base = Path(os.environ['GPUBOATS_WORKDIR'])\n"
        "tok = (base / '.gpuboats_ep_token').read_text(encoding='utf-8').strip()\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): return\n"
        "    def do_GET(self):\n"
        "        if self.path == '/healthz' and self.headers.get('X-Worker-Token') == tok:\n"
        "            body = json.dumps({'ok': True, 'ppid': os.getppid()}).encode()\n"
        "            self.send_response(200)\n"
        "            self.send_header('Content-Type', 'application/json')\n"
        "            self.send_header('Content-Length', str(len(body)))\n"
        "            self.end_headers()\n"
        "            self.wfile.write(body)\n"
        "        else:\n"
        "            self.send_response(403)\n"
        "            self.end_headers()\n"
        f"srv = ThreadingHTTPServer(('127.0.0.1', {free_port}), H)\n"
        "srv.daemon_threads = True\n"
        "srv.serve_forever()\n"
    )

    class _LocalBootProvider(MockProvider):
        def capabilities(self) -> ProviderCapabilities:
            return dataclasses.replace(super().capabilities(), name="colab")

        async def upload(
            self,
            account_id: str,
            session_name: str,
            local_path: Path,
            remote_path: str,
            *,
            job_id: str,
        ) -> ExecResult:
            dest = workdir / Path(remote_path).name
            if dest.name == "gpuboats_ep_worker.py":
                dest.write_text(stub_worker_src, encoding="utf-8")
            else:
                shutil.copyfile(local_path, dest)
            return ExecResult(returncode=0, stdout="uploaded", stderr="")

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
            run_env = dict(os.environ)
            run_env["GPUBOATS_WORKDIR"] = str(workdir)
            if env_vars:
                run_env.update(env_vars)
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                str(local_script),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=run_env,
            )
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
            return ExecResult(
                returncode=proc.returncode or 0,
                stdout=out_b.decode("utf-8", errors="replace"),
                stderr=err_b.decode("utf-8", errors="replace"),
            )

    cfg = Settings(data_dir=tmp_path / "l_data", provider_mode="mock")
    store = Storage(tmp_path / "l.db")
    await store.open()
    prov = _LocalBootProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
    mgr = EndpointManager(cfg, store, ProviderRegistry({"colab": prov, "mock": prov}))
    spawned_pid: int | None = None
    try:
        await store.create_account(account_id="acc-l", provider="colab", label="Launch")
        ep = await store.create_endpoint(
            endpoint_id="ep-launch-rt",
            name="Launch Roundtrip",
            capability="llm",
            engine="llamacpp",
            account_id="acc-l",
            model_name="org/demo",
            model_revision=None,
            model_file=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=50.0,
        )
        ep = ep.model_copy(update={"worker_port": free_port})
        await mgr._bootstrap_remote_worker(
            prov,
            ep,
            "sess-launch",
            worker_token="tok-launch-123",
            job_id="ep-launch-boot",
        )
        meta = json.loads((workdir / ".gpuboats_ep_worker.meta.json").read_text("utf-8"))
        spawned_pid = int(meta["pid"])
        assert spawned_pid > 1
        assert meta["endpoint_id"] == ep.id
        assert meta["lease_epoch"] == ep.lease_epoch
        assert meta["start_ticks"] is not None

        ok, msg = await mgr._terminate_remote_worker_only(
            prov, ep, "sess-launch", job_id="ep-launch-detach"
        )
        assert ok is True, f"Detach failed: {msg}"
        assert msg == "DETACHED_VERIFIED"
        assert not (workdir / ".gpuboats_ep_worker.meta.json").exists()
        assert not (workdir / ".gpuboats_ep_token").exists()
        spawned_pid = None
    finally:
        if spawned_pid is not None:
            with contextlib.suppress(OSError):
                os.kill(spawned_pid, 9)
        await mgr.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_reap_preserves_browser_vm_on_detach_failed_and_adopted_warming(
    tmp_path: Path,
) -> None:
    """Reaper must never call `colab stop` on detach-failed or interrupted adopted warming."""
    from gpu_boats.endpoints import EndpointError, EndpointManager
    from gpu_boats.providers.mock import MockProvider
    from gpu_boats.providers.registry import ProviderRegistry

    cfg = Settings(data_dir=tmp_path / "r_data", provider_mode="mock")
    store = Storage(tmp_path / "r.db")
    await store.open()
    mock = MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
    mock.inject_external_session(
        "acc-r",
        "gpu-l4-s-preserve-001",
        local_name=None,
        hardware="L4",
        shape="Standard",
    )
    mgr = EndpointManager(cfg, store, ProviderRegistry({"colab": mock, "mock": mock}))
    try:
        await store.create_account(account_id="acc-r", provider="colab", label="Reap Guard")
        ep = await store.create_endpoint(
            endpoint_id="ep-reap-preserve",
            name="Reap Preserve",
            capability="image",
            engine="comfyui",
            account_id="acc-r",
            model_name="studio/comfyui",
            model_revision=None,
            model_file=None,
            quantization="auto",
            accelerator="L4",
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=120.0,
        )
        warm = await mgr.adopt_endpoint(ep.id, "gpu-l4-s-preserve-001", wait=True)
        assert warm.state == "warm" and warm.adopted_external is True

        # 1. Simulate DETACH_FAILED (binding retained in error state)
        mock.fail_detach_worker = "simulated_zombie_or_blip"
        with pytest.raises(EndpointError) as exc_det:
            await mgr.sleep(ep.id, detach_only=True)
        assert exc_det.value.error_code == "DETACH_FAILED"

        # Background reaper ticks (both regular and startup include_warming=True)
        # MUST NOT invoke stop_runtime on the user's browser VM!
        reaped1 = await mgr.reap_stale_endpoints(include_warming=False)
        reaped2 = await mgr.reap_stale_endpoints(include_warming=True)
        assert reaped1 == 0
        assert reaped2 == 0
        assert len(mock.stop_calls) == 0
        cur = await store.get_endpoint(ep.id)
        assert cur is not None
        assert cur.state == "error"
        assert cur.provider_runtime_id == "gpu-l4-s-preserve-001"
        live_sessions = await mock.list_sessions("acc-r")
        assert any(s.endpoint_id == "gpu-l4-s-preserve-001" for s in live_sessions)

        # Retry detach now succeeds cleanly without calling stop_runtime
        mock.fail_detach_worker = None
        detached = await mgr.sleep(ep.id, detach_only=True)
        assert detached.state == "sleeping"
        assert len(mock.stop_calls) == 0

        # 2. Simulate Control Plane restart while an adopted endpoint was mid-'warming'
        # (no live _async_wake_tasks in memory): startup reaper MUST detach-only, never stop!
        await mock.adopt_runtime("acc-r", "ep-reap-adopt-warm", "gpu-l4-s-preserve-001")
        await store.update_endpoint_state(
            ep.id,
            state="warming",
            provider_runtime_id="gpu-l4-s-preserve-001",
            session_name="ep-reap-adopt-warm",
            adopted_external=True,
        )
        reaped_warm = await mgr.reap_stale_endpoints(include_warming=True)
        assert reaped_warm == 1
        assert len(mock.stop_calls) == 0
        assert len(mock.detach_calls) >= 2
        live_after_warm = await mock.list_sessions("acc-r")
        assert any(s.endpoint_id == "gpu-l4-s-preserve-001" for s in live_after_warm)
        final_ep = await store.get_endpoint(ep.id)
        assert final_ep is not None and final_ep.state == "sleeping"
    finally:
        await mgr.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_colab_provider_bounded_kernel_pool_reuse_concurrency_eviction_and_detach(
    tmp_path: Path,
) -> None:
    """Verify bounded Colab Jupyter kernel pooling eliminates per-exec kernel leaks.

    Covers:
    1. Sequential `colab exec` reuses 1 pooled kernel and 1 in-memory proxy token (zero token
       persisted to disk, zero proxy token leaked in logs).
    2. Concurrent `colab exec` calls get distinct kernels (zero FIFO deadlock), and kernels
       beyond `max_pooled_kernels` are immediately shut down via DELETE /api/kernels/{id}.
    3. Stale/dead pooled kernel (404 / 'appears to be lost (404/401)') auto-evicts and retries
       transparently on a fresh kernel.
    4. Timed-out `colab exec` evicts and shuts down the wedged kernel so it cannot jam reuse.
    5. `detach_session_alias` shuts down all GPU.Boats-tracked kernels before removing alias.
    """
    import asyncio
    import json
    import os
    import stat

    from gpu_boats.providers.colab import ColabProvider
    from gpu_boats.security import CredentialVault

    vault_dir = tmp_path / "vault"
    run_root = tmp_path / "run"
    log_dir = tmp_path / "logs"
    vault = CredentialVault(vault_dir, tmp_path / "master.key", run_root)
    counter_file = tmp_path / "fake_colab_state.json"
    counter_file.write_text(
        json.dumps(
            {
                "next_kid": 1,
                "kernel_creates": [],
                "token_refreshes": 0,
                "exec_kernels": [],
                "dead_kids": [],
            }
        ),
        encoding="utf-8",
    )
    fake_colab = tmp_path / "fake_colab.py"
    fake_colab.write_text(
        "#!/usr/bin/env python3\n"
        "import fcntl, json, os, pathlib, sys, time\n"
        f"COUNTER = pathlib.Path({str(counter_file)!r})\n"
        "args = sys.argv[1:]\n"
        "if args[:2] == ['--auth', 'oauth2']:\n"
        "    args = args[2:]\n"
        "cmd = args[0] if args else ''\n"
        "sess_file = pathlib.Path(os.environ['HOME']) / '.config' / 'colab-cli' / 'sessions.json'\n"
        "def _bump(fn):\n"
        "    with open(str(COUNTER) + '.lock', 'a+') as lf:\n"
        "        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)\n"
        "        data = json.loads(COUNTER.read_text('utf-8'))\n"
        "        out = fn(data)\n"
        "        COUNTER.write_text(json.dumps(data), 'utf-8')\n"
        "        return out\n"
        "if cmd == 'sessions':\n"
        "    print('[?] gpu-l4-s-pool-001 | Hardware: L4 | Shape: Standard')\n"
        "    sys.exit(0)\n"
        "if cmd == 'exec':\n"
        "    sname = args[args.index('--session') + 1]\n"
        "    script_p = pathlib.Path(args[args.index('--file') + 1])\n"
        "    sdata = json.loads(sess_file.read_text('utf-8'))\n"
        "    entry = sdata[sname]\n"
        "    if not entry.get('token') or not entry.get('token_expires_at'):\n"
        "        def _tok(d):\n"
        "            d['token_refreshes'] += 1\n"
        "        _bump(_tok)\n"
        "        entry['token'] = 'secret-proxy-tok-999999'\n"
        "        entry['url'] = 'https://8080-gpu-l4-s-pool-001.asia-southeast1.prod.r.colab.dev'\n"
        "        entry['token_expires_at'] = '2099-01-01T00:00:00Z'\n"
        "    kid = entry.get('kernel_id')\n"
        "    dead_now = _bump(lambda d: kid in d.get('dead_kids', []))\n"
        "    if kid and dead_now:\n"
        "        sdata.pop(sname, None)\n"
        "        sess_file.write_text(json.dumps(sdata), 'utf-8')\n"
        "        print(f\"[colab] Session '{sname}' appears to be lost (404/401). Cleaning up.\")\n"
        "        sys.exit(1)\n"
        "    if not kid:\n"
        "        def _new_k(d):\n"
        "            k = f'kid-{d[\"next_kid\"]}'\n"
        "            d['next_kid'] += 1\n"
        "            d['kernel_creates'].append(k)\n"
        "            return k\n"
        "        kid = _bump(_new_k)\n"
        "        entry['kernel_id'] = kid\n"
        "        entry['session_id'] = f'sid-{kid}'\n"
        "    _bump(lambda d: d['exec_kernels'].append(kid))\n"
        "    sess_file.write_text(json.dumps(sdata), 'utf-8')\n"
        "    src = script_p.read_text('utf-8')\n"
        "    if 'SLEEP_LONG' in src:\n"
        "        time.sleep(5.0)\n"
        "    elif 'SLEEP_CONC' in src:\n"
        "        time.sleep(0.35)\n"
        "    print(f'USED_KID:{kid} TOK_ECHO:{entry[\"token\"]}', flush=True)\n"
        "    sys.exit(0)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    os.chmod(fake_colab, stat.S_IRWXU)

    shutdown_calls: list[tuple[str, str, str, str | None]] = []

    async def _record_shutdown(
        url: str, token: str, kid: str, egress_proxy: str | None
    ) -> None:
        shutdown_calls.append((url, token, kid, egress_proxy))

    prov = ColabProvider(
        vault=vault,
        log_dir=log_dir,
        colab_bin=str(fake_colab),
        max_pooled_kernels=2,
        kernel_shutdown_fn=_record_shutdown,
    )
    prov._exec_handshake_retry_base_seconds = 0.0

    # Adopt browser session (starts with kernel_id=None, token="")
    await prov.adopt_runtime("acc-pool", "sess-pool", "gpu-l4-s-pool-001")
    script_ok = tmp_path / "ok.py"
    script_ok.write_text("print('ok')\n", encoding="utf-8")

    # 1. Five sequential `colab exec` calls -> ONLY 1 kernel created & 1 proxy token refresh!
    for i in range(5):
        r = await prov.execute_script("acc-pool", "sess-pool", script_ok, job_id=f"seq-{i}")
        assert r.returncode == 0
        assert "USED_KID:kid-1" in r.stdout

    st1 = json.loads(counter_file.read_text("utf-8"))
    assert st1["kernel_creates"] == ["kid-1"]
    assert st1["token_refreshes"] == 1
    assert shutdown_calls == []

    # Persistent sessions.json keeps non-secret kernel_id & NEVER persists proxy token!
    persisted = json.loads(vault.account_sessions_file("acc-pool").read_text("utf-8"))
    assert persisted["sess-pool"]["kernel_id"] == "kid-1"
    assert persisted["sess-pool"]["token"] == ""
    # Proxy token must be redacted from saved subprocess logs
    seq1_log = (log_dir / "seq-1.log").read_text("utf-8")
    assert "secret-proxy-tok-999999" not in seq1_log

    # 2. Three concurrent `colab exec` calls -> 3 distinct kernels (zero deadlock), and the
    # 3rd overflow kernel beyond max_pooled_kernels=2 is immediately shut down on completion!
    script_conc = tmp_path / "conc.py"
    script_conc.write_text("# SLEEP_CONC\n", encoding="utf-8")
    r_conc = await asyncio.gather(
        prov.execute_script("acc-pool", "sess-pool", script_conc, job_id="conc-0"),
        prov.execute_script("acc-pool", "sess-pool", script_conc, job_id="conc-1"),
        prov.execute_script("acc-pool", "sess-pool", script_conc, job_id="conc-2"),
    )
    assert all(r.returncode == 0 for r in r_conc)
    used_concurrent = [
        line.split("USED_KID:")[1].split()[0]
        for r in r_conc
        for line in r.stdout.splitlines()
        if "USED_KID:" in line
    ]
    assert len(set(used_concurrent)) == 3
    assert len(shutdown_calls) == 1  # Exactly 1 overflow kernel shut down!
    overflow_kid = shutdown_calls[0][2]
    assert overflow_kid in used_concurrent
    assert len(prov._idle_kernels[("acc-pool", "sess-pool")]) == 2

    # 3. Stale pooled kernel (404 / 'appears to be lost (404/401)') auto-evicts and retries!
    surviving_idle = [k.kernel_id for k in prov._idle_kernels[("acc-pool", "sess-pool")]]
    st_mut = json.loads(counter_file.read_text("utf-8"))
    st_mut["dead_kids"] = list(surviving_idle)
    counter_file.write_text(json.dumps(st_mut), "utf-8")

    r_heal = await prov.execute_script("acc-pool", "sess-pool", script_ok, job_id="heal-1")
    assert r_heal.returncode == 0
    healed_kid = next(
        line.split("USED_KID:")[1].split()[0]
        for line in r_heal.stdout.splitlines()
        if "USED_KID:" in line
    )
    assert healed_kid not in surviving_idle

    # 4. Timed-out `colab exec` evicts & shuts down the wedged kernel so next call gets fresh one!
    shutdown_before_to = len(shutdown_calls)
    script_slow = tmp_path / "slow.py"
    script_slow.write_text("# SLEEP_LONG\n", encoding="utf-8")
    r_to = await prov._run_cli(
        "acc-pool",
        ["exec", "--session", "sess-pool", "--file", str(script_slow), "--timeout", "1.0"],
        job_id="timeout-1",
        cmd_timeout=1.0,
        concurrent_env=True,
    )
    assert r_to.timed_out is True
    assert len(shutdown_calls) == shutdown_before_to + 1
    assert shutdown_calls[-1][2] == healed_kid
    assert all(
        k.kernel_id != healed_kid for k in prov._idle_kernels.get(("acc-pool", "sess-pool"), ())
    )

    # 5. Re-warm one pooled kernel, then detach_session_alias shuts down all tracked kernels!
    r_final = await prov.execute_script("acc-pool", "sess-pool", script_ok, job_id="pre-detach")
    assert r_final.returncode == 0
    final_kid = next(
        line.split("USED_KID:")[1].split()[0]
        for line in r_final.stdout.splitlines()
        if "USED_KID:" in line
    )
    shutdown_before_det = len(shutdown_calls)
    await prov.detach_session_alias(
        "acc-pool", "sess-pool", remote_endpoint_id="gpu-l4-s-pool-001"
    )
    deleted_on_detach = {call[2] for call in shutdown_calls[shutdown_before_det:]}
    assert final_kid in deleted_on_detach
    persisted_after = json.loads(vault.account_sessions_file("acc-pool").read_text("utf-8"))
    assert "sess-pool" not in persisted_after
    assert ("acc-pool", "sess-pool") not in prov._idle_kernels
    assert ("acc-pool", "sess-pool") not in prov._session_proxy_cache


@pytest.mark.asyncio
async def test_streaming_done_preserves_pooled_kernel_and_delete_sends_bearer_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test for two streaming kernel-leak bugs:
    1. `api.py` `_release_stream()` must NOT set `cancel_event` after `data: [DONE]` so the
       exiting `colab exec` process returns its healthy kernel to the pool instead of SIGTERMing.
    2. `ColabProvider._shutdown_remote_kernel` must include `Authorization: Bearer <token>`
       alongside `X-Colab-Runtime-Proxy-Token` so Jupyter Server accepts DELETE /api/kernels/{id}.
    """
    import asyncio
    from collections.abc import Awaitable, Callable

    import httpx

    from gpu_boats.app import create_app
    from gpu_boats.providers.base import ExecResult
    from gpu_boats.providers.colab import ColabProvider
    from gpu_boats.security import CredentialVault

    # Part 1: Verify real HTTP DELETE headers include Authorization: Bearer + Proxy Token
    captured_reqs: list[tuple[str, dict[str, str]]] = []

    class _FakeAsyncClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def __aenter__(self) -> _FakeAsyncClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def delete(self, url: str, *, headers: dict[str, str]) -> httpx.Response:
            captured_reqs.append((url, dict(headers)))
            return httpx.Response(204)

    vault = CredentialVault(tmp_path / "v", tmp_path / "m.key", tmp_path / "r")
    prov_del = ColabProvider(vault=vault, log_dir=tmp_path / "l")
    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    await prov_del._shutdown_remote_kernel(
        "https://8080-gpu-a100-hm-euw4a0-demo.europe-west4.prod.r.colab.dev",
        "proxy-tok-abc",
        "kid-delete-1",
    )
    assert len(captured_reqs) == 1
    del_url, del_headers = captured_reqs[0]
    assert del_url.endswith("/api/kernels/kid-delete-1")
    assert del_headers["Authorization"] == "Bearer proxy-tok-abc"
    assert del_headers["X-Colab-Runtime-Proxy-Token"] == "proxy-tok-abc"
    assert del_headers["X-Colab-Client-Agent"] == "colab-cli"

    # Part 2: Streaming `[DONE]` through FastAPI `/chat/completions` must NOT fire cancel_event
    monkeypatch.undo()
    cfg = Settings(
        data_dir=tmp_path / "api_stream_data",
        provider_mode="mock",
        bootstrap_api_key="adm-stream-key",
    )
    app = create_app(cfg, start_scheduler=False)
    observed_cancelled: list[bool] = []

    async with app.router.lifespan_context(app):
        services = app.state.services
        ep_mgr = services._require_endpoints()
        mock_prov = services.providers.get("colab")
        await services.storage.create_account(
            account_id="acc-s", provider="colab", label="Stream"
        )
        ep = await services.storage.create_endpoint(
            endpoint_id="ep-stream-done",
            name="Stream Done",
            capability="llm",
            engine="llamacpp",
            account_id="acc-s",
            model_name="org/demo",
            model_revision=None,
            model_file=None,
            quantization="auto",
            accelerator="A100",
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=120.0,
        )
        await ep_mgr.wake(ep.id)

        async def _fake_stream_exec(
            account_id: str,
            session_name: str,
            local_script: Path,
            *,
            job_id: str,
            on_stdout_line: Callable[[str], Awaitable[None]],
            timeout_seconds: int = 300,
            cancel_event: asyncio.Event | None = None,
        ) -> ExecResult:
            await on_stdout_line('GPUBOATS_SSE:{"choices":[{"delta":{"content":"hi"}}]}\n')
            await on_stdout_line("GPUBOATS_DONE\n")
            # Simulate colab exec taking 150ms after GPUBOATS_DONE to close WS & flush state
            await asyncio.sleep(0.15)
            was_cancelled = bool(cancel_event is not None and cancel_event.is_set())
            observed_cancelled.append(was_cancelled)
            return ExecResult(
                returncode=-15 if was_cancelled else 0,
                stdout="",
                stderr="",
                cancelled=was_cancelled,
            )

        # Force non-mock stream path on the warm endpoint
        orig_caps = mock_prov.capabilities
        import dataclasses

        monkeypatch.setattr(
            mock_prov,
            "capabilities",
            lambda: dataclasses.replace(orig_caps(), name="colab"),
        )
        monkeypatch.setattr(mock_prov, "execute_script_stream", _fake_stream_exec, raising=False)
        ep_mgr._worker_tokens[ep.id] = "tok-stream"

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/endpoints/{ep.id}/chat/completions",
                headers={"Authorization": "Bearer adm-stream-key"},
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert resp.status_code == 200
            assert "data: [DONE]" in resp.text

        # Wait for detached stream reaper to observe _fake_stream_exec clean completion
        for _ in range(30):
            if observed_cancelled:
                break
            await asyncio.sleep(0.02)
        assert observed_cancelled == [False]


@pytest.mark.asyncio
async def test_startup_reap_preserves_adopted_warm_browser_vm_on_probe_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup /healthz failure on an adopted warm endpoint must never call `colab stop`.

    1. First startup probe failure defers one reaper tick via `_unverified_startup_endpoints`
       and recovers in place if the next tick succeeds.
    2. Persistent startup probe failure while the browser VM is still listed detaches only
       (browser VM stays alive; zero `stop_runtime` calls).
    3. Persistent startup probe failure when the browser VM is genuinely gone cleans up to
       `sleeping` cleanly without sticking in `DETACH_FAILED`.
    """
    import dataclasses

    from gpu_boats.endpoints import EndpointManager
    from gpu_boats.providers.mock import MockProvider
    from gpu_boats.providers.registry import ProviderRegistry

    cfg = Settings(data_dir=tmp_path / "sr_data", provider_mode="mock")
    vault = CredentialVault(
        cfg.data_dir / "vault", cfg.data_dir / "master.key", tmp_path / "sr_run"
    )
    store = Storage(tmp_path / "sr.db")
    await store.open()
    mock = MockProvider(tmp_path / "logs", create_delay=0.0, exec_delay=0.0)
    orig_caps = mock.capabilities

    async def _seed_adopted_warm(ep_id: str, rt_id: str) -> None:
        mock.inject_external_session(
            "acc-sr", rt_id, local_name=None, hardware="A100", shape="High-RAM"
        )
        await store.create_endpoint(
            endpoint_id=ep_id,
            name=ep_id,
            capability="image",
            engine="comfyui",
            account_id="acc-sr",
            model_name="studio/comfyui",
            model_revision=None,
            model_file=None,
            quantization="auto",
            accelerator="A100",
            idle_ttl_seconds=3600,
            max_session_seconds=43200,
            max_daily_cu=120.0,
        )
        init_mgr = EndpointManager(
            cfg, store, ProviderRegistry({"colab": mock, "mock": mock}), vault=vault
        )
        try:
            warm = await init_mgr.adopt_endpoint(ep_id, rt_id, wait=True)
            assert warm.state == "warm" and warm.adopted_external is True
        finally:
            await init_mgr.shutdown()

    try:
        await store.create_account(account_id="acc-sr", provider="colab", label="SR")

        # Scenario 1: Transient startup probe failure recovers on second tick (zero stop/detach)
        await _seed_adopted_warm("ep-sr-recover", "gpu-a100-hm-sr-001")
        monkeypatch.setattr(
            mock, "capabilities", lambda: dataclasses.replace(orig_caps(), name="colab")
        )
        mgr1 = EndpointManager(
            cfg, store, ProviderRegistry({"colab": mock, "mock": mock}), vault=vault
        )
        probe_seq = iter(["failed", "ok"])

        async def _probe_1(*_a: object, **_kw: object) -> str:
            return next(probe_seq)

        monkeypatch.setattr(mgr1, "_probe_remote_healthz", _probe_1)
        try:
            assert await mgr1.reap_stale_endpoints(include_warming=True) == 0
            assert "ep-sr-recover" in mgr1._unverified_startup_endpoints
            assert len(mock.stop_calls) == 0
            assert len(mock.detach_calls) == 0
            ep_mid = await store.get_endpoint("ep-sr-recover")
            assert ep_mid is not None and ep_mid.state == "warm"

            # Next tick succeeds -> endpoint stays warm and token cached
            assert await mgr1.reap_stale_endpoints(include_warming=False) == 0
            assert "ep-sr-recover" not in mgr1._unverified_startup_endpoints
            assert "ep-sr-recover" in mgr1._worker_tokens
            assert len(mock.stop_calls) == 0
        finally:
            await mgr1.shutdown()

        # Scenario 2: Persistent probe failure while browser VM is still alive -> detach only
        monkeypatch.setattr(mock, "capabilities", orig_caps)
        await _seed_adopted_warm("ep-sr-detach", "gpu-a100-hm-sr-002")
        monkeypatch.setattr(
            mock, "capabilities", lambda: dataclasses.replace(orig_caps(), name="colab")
        )
        mgr2 = EndpointManager(
            cfg, store, ProviderRegistry({"colab": mock, "mock": mock}), vault=vault
        )

        async def _probe_always_fail(*_a: object, **_kw: object) -> str:
            return "failed"

        async def _detach_worker_ok(*_a: object, **_kw: object) -> tuple[bool, str | None]:
            return True, None

        monkeypatch.setattr(mgr2, "_probe_remote_healthz", _probe_always_fail)
        monkeypatch.setattr(mgr2, "_terminate_remote_worker_only", _detach_worker_ok)
        # Keep Scenario 1 endpoint sleeping so it does not interfere
        await store.update_endpoint_state("ep-sr-recover", state="sleeping", clear_runtime=True)
        try:
            assert await mgr2.reap_stale_endpoints(include_warming=True) == 0
            assert len(mock.stop_calls) == 0
            # Second tick fails again -> detaches without calling stop_runtime!
            reaped2 = await mgr2.reap_stale_endpoints(include_warming=False)
            assert reaped2 == 1
            assert len(mock.stop_calls) == 0
            assert len(mock.detach_calls) == 1
            ep_det = await store.get_endpoint("ep-sr-detach")
            assert ep_det is not None and ep_det.state == "sleeping"
            sessions_live = await mock.list_sessions("acc-sr")
            assert any(s.endpoint_id == "gpu-a100-hm-sr-002" for s in sessions_live)
        finally:
            await mgr2.shutdown()

        # Scenario 2b: Persistent probe failure AND unreachable detach -> DETACH_FAILED
        # (binding retained, browser VM still preserved, zero stop_runtime calls even on next tick)
        monkeypatch.setattr(mock, "capabilities", orig_caps)
        await _seed_adopted_warm("ep-sr-detach-fail", "gpu-a100-hm-sr-002b")
        monkeypatch.setattr(
            mock, "capabilities", lambda: dataclasses.replace(orig_caps(), name="colab")
        )
        mgr2b = EndpointManager(
            cfg, store, ProviderRegistry({"colab": mock, "mock": mock}), vault=vault
        )

        async def _detach_worker_unreachable(
            *_a: object, **_kw: object
        ) -> tuple[bool, str | None]:
            return False, "jupyter ws unreachable"

        monkeypatch.setattr(mgr2b, "_probe_remote_healthz", _probe_always_fail)
        monkeypatch.setattr(mgr2b, "_terminate_remote_worker_only", _detach_worker_unreachable)
        try:
            assert await mgr2b.reap_stale_endpoints(include_warming=True) == 0
            assert await mgr2b.reap_stale_endpoints(include_warming=False) == 0
            assert await mgr2b.reap_stale_endpoints(include_warming=False) == 0
            assert len(mock.stop_calls) == 0
            ep_df = await store.get_endpoint("ep-sr-detach-fail")
            assert ep_df is not None
            assert ep_df.state == "error"
            assert "DETACH_FAILED" in (ep_df.last_error or "")
            assert ep_df.provider_runtime_id == "gpu-a100-hm-sr-002b"
            await store.update_endpoint_state(
                "ep-sr-detach-fail", state="sleeping", clear_runtime=True
            )
        finally:
            await mgr2b.shutdown()

        # Scenario 3: Persistent probe failure when remote VM was genuinely reclaimed -> sleeps
        monkeypatch.setattr(mock, "capabilities", orig_caps)
        await _seed_adopted_warm("ep-sr-gone", "gpu-a100-hm-sr-003")
        # Remove the remote VM to simulate Google 12h reclamation during downtime
        mock._sessions.get("acc-sr", {}).pop("gpu-a100-hm-sr-003", None)
        monkeypatch.setattr(
            mock, "capabilities", lambda: dataclasses.replace(orig_caps(), name="colab")
        )
        mgr3 = EndpointManager(
            cfg, store, ProviderRegistry({"colab": mock, "mock": mock}), vault=vault
        )
        monkeypatch.setattr(mgr3, "_probe_remote_healthz", _probe_always_fail)
        try:
            assert await mgr3.reap_stale_endpoints(include_warming=True) == 0
            reaped3 = await mgr3.reap_stale_endpoints(include_warming=False)
            assert reaped3 == 1
            ep_gone = await store.get_endpoint("ep-sr-gone")
            assert ep_gone is not None and ep_gone.state == "sleeping"
            assert ep_gone.provider_runtime_id is None
        finally:
            await mgr3.shutdown()
    finally:
        await store.close()

"""Targeted regression suite covering all verified ZCode GLM-5.4 P1-1..7 and P2-A..E fixes."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import importlib.util
import json
import os
import signal
import stat
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib import error as urlerror

import pytest
from httpx import ASGITransport, AsyncClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.models import AccountStatus, CleanupState, JobStatus, RuntimeState
from gpu_boats.providers import (
    AutoDLProvider,
    ColabProvider,
    CompShareProvider,
    ExecResult,
    KaggleProvider,
    MockProvider,
    ModalProvider,
    PreCreateValidationError,
    ProviderCapabilities,
    RemoteSession,
    RunPodProvider,
    SSHProvider,
    UsageInfo,
    WhoamiInfo,
    ensure_runpod_ssh_keypair,
)
from gpu_boats.providers._exec import run_sanitized_subprocess
from gpu_boats.providers._ssh_transport import (
    SSHTarget,
    _build_scp_base_args,
    _build_ssh_base_args,
)
from gpu_boats.providers.colab import ColabProviderError
from gpu_boats.providers.ssh import SSHConfig
from gpu_boats.scheduler import Scheduler
from gpu_boats.security import AltchaCrypto, AltchaError, AuthCrypto, CredentialVault, LogSanitizer
from gpu_boats.storage import Storage, now_ms

REPO_ROOT = Path(__file__).resolve().parent.parent
_LOCAL_URL = "http://127.0.0.1:8000"


def _load_python_sdk_module() -> Any:
    client_path = REPO_ROOT / "examples" / "integrations" / "python" / "gpu_boats_client.py"
    spec = importlib.util.spec_from_file_location("gpu_boats_sdk_zcode_test", client_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# P1-1 & P1-5: _exec.py spawn failure + detached grandchild bounded pipe drain
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_1_exec_missing_binary_raises_file_not_found_not_unbound_local(
    tmp_path: Path,
) -> None:
    """Spawn failure before wait_task assignment MUST surface FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        await run_sanitized_subprocess(
            ["/nonexistent/gpu-boats-definitely-missing-bin"],
            sanitizer=LogSanitizer(),
            log_dir=tmp_path / "logs",
            job_id="job-missing-bin",
            timeout_seconds=10,
        )


@pytest.mark.asyncio
async def test_p1_5_exec_detached_grandchild_holding_pipe_drains_bounded(
    tmp_path: Path,
) -> None:
    """Detached grandchild keeping stdout fd open MUST NOT hang past bounded drain."""
    pid_file = tmp_path / "grandchild.pid"
    script = (
        "import pathlib, subprocess, sys; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'], "
        "start_new_session=True); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8'); "
        "print('parent_done', flush=True)"
    )
    t0 = time.monotonic()
    try:
        res = await run_sanitized_subprocess(
            [sys.executable, "-c", script],
            sanitizer=LogSanitizer(),
            log_dir=tmp_path / "logs",
            job_id="job-detached-gc",
            timeout_seconds=25,
        )
        elapsed = time.monotonic() - t0
        assert res.returncode == 0
        assert "parent_done" in res.stdout
        # Normal-exit pipe drain is capped at 5s instead of hanging for 20s
        assert elapsed < 9.0, f"Detached grandchild held pipe for {elapsed:.2f}s"
    finally:
        if pid_file.exists():
            with contextlib.suppress(Exception):
                os.kill(int(pid_file.read_text(encoding="utf-8").strip()), signal.SIGKILL)


# ---------------------------------------------------------------------------
# P1-2 & P2-C: LogSanitizer JSON/dict key quotes & same-line END...BEGIN PEM
# ---------------------------------------------------------------------------


def test_p1_2_and_p2_c_log_sanitizer_json_quotes_and_same_line_pem() -> None:
    san = LogSanitizer()
    json_line = '{"password": "super_secret_123", "api_key": "tok_xyz_999"}\n'
    out_json = san.sanitize_line(json_line)
    assert "super_secret_123" not in out_json
    assert "tok_xyz_999" not in out_json

    dict_line = "{'access_token': 'my_tok_456', 'client_secret': 'cs_abc_789'}\n"
    out_dict = san.sanitize_line(dict_line)
    assert "my_tok_456" not in out_dict
    assert "cs_abc_789" not in out_dict

    # Same-line END...BEGIN PEM state machine must stay inside PEM block!
    assert san.sanitize_line("-----BEGIN PRIVATE KEY-----\n") == "[REDACTED_PEM_BLOCK]\n"
    assert san.sanitize_line("first_secret_key_line\n") == "[REDACTED_PEM_LINE]\n"
    assert (
        san.sanitize_line("-----END PRIVATE KEY----------BEGIN RSA PRIVATE KEY-----\n")
        == "[REDACTED_PEM_LINE]\n"
    )
    assert san.sanitize_line("second_secret_key_line_must_redact\n") == "[REDACTED_PEM_LINE]\n"
    assert san.sanitize_line("-----END RSA PRIVATE KEY-----\n") == "[REDACTED_PEM_LINE]\n"
    assert san.sanitize_line("safe_trailing_line\n") == "safe_trailing_line\n"

    san2 = LogSanitizer()
    san2.observe_discarded_line_prefix(
        "-----BEGIN PRIVATE KEY-----abc-----END PRIVATE KEY----------BEGIN EC PRIVATE KEY-----"
    )
    assert san2.sanitize_line("leaked_if_buggy\n") == "[REDACTED_PEM_LINE]\n"


# ---------------------------------------------------------------------------
# P1-2 & P1-7: Colab pre-create validation + 6-char secret threshold
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_2_and_p1_7_colab_precreate_validation_and_6char_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    prov = ColabProvider(vault, tmp_path / "logs")
    cli_calls: list[dict[str, Any]] = []

    async def _fake_run_cli(
        account_id: str,
        args: list[str],
        *,
        job_id: str | None = None,
        cmd_timeout: float = 120.0,
        cancel_event: asyncio.Event | None = None,
        extra_secrets: list[str] | None = None,
        **_kwargs: Any,
    ) -> ExecResult:
        cli_calls.append(
            {"account_id": account_id, "args": args, "extra_secrets": list(extra_secrets or [])}
        )
        if args and args[0] == "new":
            return ExecResult(returncode=1, stdout="", stderr="transient cli crash")
        return ExecResult(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(prov, "_run_cli", _fake_run_cli)

    # Pre-create cancel -> PreCreateValidationError (zero CLI call, no account freeze)
    ev = asyncio.Event()
    ev.set()
    with pytest.raises(PreCreateValidationError):
        await prov.create_runtime("acc-1", "boats-abc", "T4", job_id="j1", cancel_event=ev)
    assert cli_calls == []

    # Unsupported accelerator -> PreCreateValidationError (zero CLI call)
    with pytest.raises(PreCreateValidationError):
        await prov.create_runtime("acc-1", "boats-abc", "RTX9999", job_id="j2")
    assert cli_calls == []

    # Invalid session name -> PreCreateValidationError (zero CLI call)
    with pytest.raises(PreCreateValidationError):
        await prov.create_runtime("acc-1", "bad session!", "T4", job_id="j3")
    assert cli_calls == []

    # Mid-create CLI failure STILL raises ColabProviderError (fail-closed)
    with pytest.raises(ColabProviderError):
        await prov.create_runtime("acc-1", "boats-abc", "T4", job_id="j4")
    assert len(cli_calls) == 1

    # 6-char secret in env_vars MUST be forwarded to extra_secrets (aligned with LogSanitizer)
    script = tmp_path / "s.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    await prov.execute_script(
        "acc-1",
        "boats-abc",
        script,
        job_id="j5",
        env_vars={"SHORT_OK": "12345", "SIX_SECRET": "sec123"},
    )
    assert "sec123" in cli_calls[-1]["extra_secrets"]
    assert "12345" not in cli_calls[-1]["extra_secrets"]


# ---------------------------------------------------------------------------
# P1-3: Kaggle stop_runtime absent reconciliation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_3_kaggle_stop_runtime_absent_reconciles_to_rc0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    prov = KaggleProvider(
        vault, tmp_path / "logs", tmp_path / "staging", installation_id="inst01"
    )
    stage_dir = tmp_path / "staging" / "acc-k" / "boats-k1"
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "runner.py").write_text("print(1)\n", encoding="utf-8")
    prov._session_meta[("acc-k", "boats-k1")] = {
        "kernel_ref": "alice/gb-inst01-boats-k1",
        "stage_dir": str(stage_dir),
        "pushed": True,
    }
    prov._ref_to_session[("acc-k", "alice/gb-inst01-boats-k1")] = "boats-k1"

    async def _status_404(*_args: Any, **_kwargs: Any) -> ExecResult:
        return ExecResult(returncode=1, stdout="", stderr="404 Not Found")

    monkeypatch.setattr(prov, "_run_cli", _status_404)

    # When list_sessions fails -> still fail closed!
    async def _list_err(_account_id: str) -> list[RemoteSession]:
        raise RuntimeError("network down")

    monkeypatch.setattr(prov, "list_sessions", _list_err)
    fail_res = await prov.stop_runtime("acc-k", "alice/gb-inst01-boats-k1", job_id="jk1")
    assert fail_res.returncode == 1
    assert "KAGGLE_STATUS_VERIFY_FAILED" in fail_res.stderr
    assert stage_dir.exists()

    # When list_sessions succeeds and confirms kernel absent -> rc=0 and staging deleted!
    async def _list_empty(_account_id: str) -> list[RemoteSession]:
        return []

    monkeypatch.setattr(prov, "list_sessions", _list_empty)
    ok_res = await prov.stop_runtime("acc-k", "alice/gb-inst01-boats-k1", job_id="jk1")
    assert ok_res.returncode == 0
    assert ok_res.stdout == "absent:alice/gb-inst01-boats-k1"
    assert not stage_dir.exists()


# ---------------------------------------------------------------------------
# P1-4 & P2-C: AutoDL / RunPod / CompShare / Modal idempotent stop + Modal cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_4_autodl_idempotent_stop_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    prov = AutoDLProvider(vault, tmp_path / "logs")

    # Case 1: power_off fails because instance was already deleted out-of-band
    async def _fail_power_off(_acc: str, path: str, _body: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError(f"404 on {path}")

    async def _list_empty(_acc: str) -> list[dict[str, Any]]:
        return []

    monkeypatch.setattr(prov, "_post_api", _fail_power_off)
    monkeypatch.setattr(prov, "_list_raw_instances", _list_empty)
    r1 = await prov.stop_runtime("acc-a", "uuid-gone")
    assert r1.returncode == 0
    assert "already_released:uuid-gone" in r1.stdout

    # Case 2: power_off fails because instance is ALREADY shutdown -> proceeds to release!
    called_paths: list[str] = []

    async def _power_off_fail_release_ok(
        _acc: str, path: str, _body: dict[str, Any]
    ) -> dict[str, Any]:
        called_paths.append(path)
        if path.endswith("/power_off"):
            raise RuntimeError("already shutdown")
        return {}

    async def _list_shutdown(_acc: str) -> list[dict[str, Any]]:
        return [{"uuid": "uuid-off", "status": "shutdown"}]

    monkeypatch.setattr(prov, "_post_api", _power_off_fail_release_ok)
    monkeypatch.setattr(prov, "_list_raw_instances", _list_shutdown)
    r2 = await prov.stop_runtime("acc-a", "uuid-off")
    assert r2.returncode == 0
    assert any(p.endswith("/release") for p in called_paths)

    # Case 3: release fails because instance became released concurrently
    async def _power_off_ok_release_fail(
        _acc: str, path: str, _body: dict[str, Any]
    ) -> dict[str, Any]:
        if path.endswith("/release"):
            raise RuntimeError("already released")
        return {}

    calls = {"n": 0}

    async def _list_transition(_acc: str) -> list[dict[str, Any]]:
        calls["n"] += 1
        if calls["n"] == 1:
            return [{"uuid": "uuid-rel", "status": "shutdown"}]
        return [{"uuid": "uuid-rel", "status": "released"}]

    monkeypatch.setattr(prov, "_post_api", _power_off_ok_release_fail)
    monkeypatch.setattr(prov, "_list_raw_instances", _list_transition)
    r3 = await prov.stop_runtime("acc-a", "uuid-rel")
    assert r3.returncode == 0
    assert "already_released:uuid-rel" in r3.stdout


@pytest.mark.asyncio
async def test_p1_4_runpod_compshare_modal_idempotent_stop_and_modal_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")

    # RunPod
    rp = RunPodProvider(vault, tmp_path / "logs")

    async def _rp_fail_gql(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("pod not found")

    async def _rp_list_empty(_acc: str) -> list[RemoteSession]:
        return []

    monkeypatch.setattr(rp, "_graphql", _rp_fail_gql)
    monkeypatch.setattr(rp, "list_sessions", _rp_list_empty)
    rp_ok = await rp.stop_runtime("acc-rp", "pod-gone")
    assert rp_ok.returncode == 0
    assert "already_terminated:pod-gone" in rp_ok.stdout

    # RunPod still present -> re-raises (fail-closed)
    async def _rp_list_present(_acc: str) -> list[RemoteSession]:
        return [RemoteSession(local_name="s", endpoint_id="pod-live", hardware="GPU", shape="RUN")]

    monkeypatch.setattr(rp, "list_sessions", _rp_list_present)
    with pytest.raises(RuntimeError, match="pod not found"):
        await rp.stop_runtime("acc-rp", "pod-live")

    # CompShare
    cs = CompShareProvider(vault, tmp_path / "logs", installation_id="inst01")

    async def _cs_fail_cli(*_args: Any, **_kwargs: Any) -> ExecResult:
        return ExecResult(returncode=1, stdout="", stderr="instance not found")

    async def _cs_list_empty(_acc: str) -> list[RemoteSession]:
        return []

    monkeypatch.setattr(cs, "_run_cli", _cs_fail_cli)
    monkeypatch.setattr(cs, "list_sessions", _cs_list_empty)
    cs_ok = await cs.stop_runtime("acc-cs", "uhost-gone")
    assert cs_ok.returncode == 0
    assert "already_deleted:uhost-gone" in cs_ok.stdout

    # Modal: idempotent stop + 20MB log cap + extra_secrets forwarded to _call_bridge
    mp = ModalProvider(vault, tmp_path / "logs", installation_id="inst01")
    vault.save_account_secret_json(
        "acc-m",
        "modal",
        {"token_id": "ak-test12345", "token_secret": "as-secret12345"},
    )
    bridge_secrets_seen: list[list[str]] = []

    async def _fake_bridge(
        _acc: str,
        payload: dict[str, Any],
        *,
        extra_secrets: list[str] | None = None,
        **_kwargs: Any,
    ) -> tuple[dict[str, Any], ExecResult]:
        bridge_secrets_seen.append(list(extra_secrets or []))
        if payload.get("action") == "terminate":
            raise RuntimeError("sandbox already gone")
        return {"ok": True, "returncode": 0, "stdout": "done", "stderr": ""}, ExecResult(
            returncode=0, stdout="{}", stderr=""
        )

    async def _mp_list_empty(_acc: str) -> list[RemoteSession]:
        return []

    monkeypatch.setattr(mp, "_call_bridge", _fake_bridge)
    monkeypatch.setattr(mp, "list_sessions", _mp_list_empty)
    mp._session_sandbox_ids[("acc-m", "boats-m1")] = "sb-123"
    script = tmp_path / "m.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    await mp.execute_script(
        "acc-m",
        "boats-m1",
        script,
        job_id="jm1",
        env_vars={"MY_SECRET": "topsecret_val_99"},
    )
    assert "topsecret_val_99" in bridge_secrets_seen[-1]

    mp_stop = await mp.stop_runtime("acc-m", "sb-123")
    assert mp_stop.returncode == 0
    assert "already_terminated:sb-123" in mp_stop.stdout

    # Log cap enforcement in ModalProvider._append_sanitized_job_log
    import gpu_boats.providers.modal_provider as modal_mod

    monkeypatch.setattr(modal_mod, "_MAX_LOG_FILE_BYTES", 80)
    mp._append_sanitized_job_log(
        "job-cap-test",
        "\n".join(f"line-{i}-" + "x" * 30 for i in range(10)),
        LogSanitizer(),
    )
    log_text = (tmp_path / "logs" / "job-cap-test.log").read_text(encoding="utf-8")
    assert "truncated at 20MB limit" in log_text


# ---------------------------------------------------------------------------
# P2-C: OpenSSH hardening flags across _ssh_transport, ssh.py, runpod.py + 0600 log
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_c_openssh_hardening_flags_and_runpod_0600_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = SSHTarget(
        host="203.0.113.10",
        port=2222,
        user="root",
        private_key_pem="dummy",
        known_hosts="203.0.113.10 ssh-ed25519 AAAA",
        remote_root="/workspace/gpu-boats",
    )
    expected_tokens = {
        "-F",
        "/dev/null",
        "ControlMaster=no",
        "ControlPath=none",
        "PermitLocalCommand=no",
        "ClearAllForwardings=yes",
    }
    for argv in (
        _build_ssh_base_args("ssh", target, tmp_path / "k", tmp_path / "kh"),
        _build_scp_base_args("scp", target, tmp_path / "k", tmp_path / "kh"),
    ):
        assert expected_tokens.issubset(set(argv))

    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "run")
    ssh_prov = SSHProvider(vault, tmp_path / "logs")
    cfg = SSHConfig(
        host="198.51.100.5",
        port=22,
        user="ubuntu",
        private_key_pem="dummy",
        known_hosts="198.51.100.5 ssh-ed25519 AAAA",
        remote_root="/workspace/gpu-boats",
        python_bin="python3",
    )
    assert expected_tokens.issubset(
        set(ssh_prov._base_ssh_args(cfg, tmp_path / "k", tmp_path / "kh"))
    )
    assert expected_tokens.issubset(
        set(ssh_prov._base_scp_args(cfg, tmp_path / "k", tmp_path / "kh"))
    )

    # Verify RunPod SSH/SCP argv & 0o600 unconfigured log file
    rp = RunPodProvider(vault, tmp_path / "logs")
    vault.save_account_secret_json("rp-no-ssh", "runpod", {"api_key": "rp_test_123456"})
    res_unconf = await rp.execute_script(
        "rp-no-ssh", "boats-1", tmp_path / "noop.py", job_id="job-rp-0600"
    )
    assert res_unconf.returncode == 1
    rp_log = tmp_path / "logs" / "job-rp-0600.log"
    assert rp_log.exists()
    assert stat.S_IMODE(rp_log.stat().st_mode) == 0o600

    rp_creds = ensure_runpod_ssh_keypair({"api_key": "rp_test_123456"})
    vault.save_account_secret_json(
        "rp-ssh",
        "runpod",
        {
            "api_key": "rp_test_123456",
            "ssh_private_key_pem": rp_creds["ssh_private_key_pem"],
            "ssh_public_key": rp_creds["ssh_public_key"],
            "ssh_known_hosts": "[198.51.100.8]:22022 ssh-ed25519 AAAA",
        },
    )
    captured_argvs: list[list[str]] = []

    async def _fake_wait_ssh(*_a: Any, **_kw: Any) -> tuple[str, int]:
        return ("198.51.100.8", 22022)

    async def _fake_exec(argv: list[str], **_kw: Any) -> ExecResult:
        captured_argvs.append(list(argv))
        return ExecResult(returncode=0, stdout="ok", stderr="")

    import gpu_boats.providers.runpod as rp_mod

    monkeypatch.setattr(rp, "_wait_for_pod_ssh", _fake_wait_ssh)
    monkeypatch.setattr(rp_mod, "run_sanitized_subprocess", _fake_exec)

    await rp._run_pod_ssh("rp-ssh", "pod-1", "echo hi", job_id="j-rp-1")
    up_file = tmp_path / "in.txt"
    up_file.write_text("hello\n", encoding="utf-8")
    await rp.upload("rp-ssh", "boats-1", up_file, "/content/in.txt", job_id="j-rp-2")
    await rp.download("rp-ssh", "boats-1", "/content/in.txt", tmp_path / "out.txt", job_id="j-rp-3")

    assert len(captured_argvs) >= 4
    for argv in captured_argvs:
        assert expected_tokens.issubset(set(argv)), f"Missing SSH hardening in {argv}"


# ---------------------------------------------------------------------------
# P2-A: Non-ASCII hmac.compare_digest inputs across ALTCHA, API key, CSRF, setup, SDK
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_a_non_ascii_hmac_inputs_never_raise_type_error(tmp_path: Path) -> None:
    # 1. ALTCHA non-ASCII challenge / signature -> AltchaError (400), NOT TypeError (500)
    hmac_key = b"k" * 32
    ch = AltchaCrypto.create_challenge(hmac_key, tier=0, ttl_seconds=60)
    bad_payload_obj = {
        "algorithm": "SHA-256",
        "challenge": "非ASCII挑战",
        "number": 0,
        "salt": ch["salt"],
        "signature": "非ASCII签名",
    }
    bad_b64 = base64.b64encode(json.dumps(bad_payload_obj).encode("utf-8")).decode("ascii")
    with pytest.raises(AltchaError):
        AltchaCrypto.verify_payload(bad_b64, hmac_key)

    # 2. AuthCrypto.verify_api_key with non-ASCII expected_hash -> False
    assert AuthCrypto.verify_api_key("gb_test_key", "非ASCII哈希") is False

    # 3. Python SDK verify_webhook_signature with non-ASCII signature -> False
    sdk_mod = _load_python_sdk_module()
    assert (
        sdk_mod.GpuBoatsClient.verify_webhook_signature(
            "secret-key", str(int(time.time())), "sha256=非ASCII签名", b"{}"
        )
        is False
    )

    # 4 & 5. FastAPI setup_token & CSRF checks with non-ASCII inputs -> 403 (NEVER 500/TypeError)
    app_settings = Settings(
        data_dir=tmp_path / "api_data",
        provider_mode="mock",
        cookie_secure="never",
    )
    app = create_app(app_settings)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url=_LOCAL_URL) as client,
    ):
        setup_token = app_settings.setup_token_path.read_text(encoding="utf-8").strip()
        ch0 = (await client.get("/api/v1/auth/challenge")).json()
        p0 = AltchaCrypto.solve_challenge(ch0)
        r_bad_setup = await client.post(
            "/api/v1/auth/setup",
            json={
                "username": "admin",
                "display_name": "Admin",
                "password": "StrongPassword!2026",
                "setup_token": "非ASCII初始化口令",
                "altcha_payload": p0,
            },
            headers={"Origin": _LOCAL_URL},
        )
        assert r_bad_setup.status_code == 403

        ch1 = (await client.get("/api/v1/auth/challenge")).json()
        p1 = AltchaCrypto.solve_challenge(ch1)
        r_setup = await client.post(
            "/api/v1/auth/setup",
            json={
                "username": "admin",
                "display_name": "Admin",
                "password": "StrongPassword!2026",
                "setup_token": setup_token,
                "altcha_payload": p1,
            },
            headers={"Origin": _LOCAL_URL},
        )
        assert r_setup.status_code == 201, r_setup.text

        # Raw latin-1 header bytes decode to non-ASCII str in ASGI, triggering TypeError in
        # unencoded str hmac.compare_digest (P2-A)
        r_csrf = await client.post(
            "/api/v1/auth/logout",
            headers=[
                (b"origin", _LOCAL_URL.encode("ascii")),
                (b"x-csrf-token", b"caf\xe9-non-ascii-token"),
            ],
        )
        assert r_csrf.status_code == 403


# ---------------------------------------------------------------------------
# P2-B: Scheduler heartbeat transient error, CancelledError -> INTERRUPTED, reconciler claim
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_b_scheduler_heartbeat_resilience_and_shutdown_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        data_dir=tmp_path / "sched_data",
        provider_mode="mock",
        heartbeat_interval_seconds=0.05,
        poll_interval_seconds=0.05,
    )
    storage = Storage(settings.db_path)
    await storage.open()
    try:
        vault = CredentialVault(settings.vault_dir, settings.master_key_path, settings.run_root)
        mock_prov = MockProvider(settings.log_dir, exec_delay=0.18)
        sched = Scheduler(settings, storage, mock_prov, vault=vault)

        await storage.create_account(
            account_id="acc-1", label="Acc 1", provider="colab", max_monthly_cu=50.0
        )

        # Part A: transient heartbeat error must NOT crash _execute_claimed_job
        orig_hb = storage.heartbeat
        hb_attempts = {"n": 0}

        async def _flaky_hb(*args: Any, **kwargs: Any) -> bool:
            hb_attempts["n"] += 1
            if hb_attempts["n"] == 1:
                raise RuntimeError("transient sqlite busy")
            return await orig_hb(*args, **kwargs)

        monkeypatch.setattr(storage, "heartbeat", _flaky_hb)

        job1, _ = await storage.submit_job(
            account_id="acc-1",
            idempotency_key="zcode-hb-1",
            payload={"script_content": "print('ok')", "accelerator": "T4"},
            timeout_seconds=30,
            max_cu_budget=1.0,
            estimated_cu=0.1,
            provider_mode="mock",
        )
        claimed1 = await storage.claim_next_job(
            settings.worker_id, settings.lease_ttl_ms, provider_mode="mock"
        )
        assert claimed1 is not None and claimed1.id == job1.id
        await sched._execute_claimed_job(claimed1)
        final1 = await storage.get_job(job1.id)
        assert final1 is not None
        assert final1.status == JobStatus.SUCCEEDED
        assert hb_attempts["n"] >= 1

        # Part B: CancelledError during execution -> INTERRUPTED / SHUTDOWN_INTERRUPTED
        monkeypatch.setattr(storage, "heartbeat", orig_hb)
        started_exec = asyncio.Event()

        class _SlowCancelProvider:
            def capabilities(self) -> ProviderCapabilities:
                return ProviderCapabilities(name="colab", accelerators=("T4",))

            async def whoami(self, account_id: str) -> WhoamiInfo:
                return WhoamiInfo(provider="colab", email="a@b.c", expires_in=3600, raw="")

            async def get_usage(self, account_id: str) -> UsageInfo:
                return UsageInfo(
                    cu_balance=100.0,
                    usage_rate_per_hr=1.0,
                    active_assignments=0,
                    raw="",
                )

            async def list_sessions(self, account_id: str) -> list[RemoteSession]:
                return []

            async def create_runtime(
                self,
                account_id: str,
                session_name: str,
                accelerator: str,
                *,
                job_id: str,
                cancel_event: asyncio.Event | None = None,
            ) -> str:
                return f"m-s-{session_name}"

            async def upload(
                self,
                account_id: str,
                session_name: str,
                local_path: Path,
                remote_path: str,
                *,
                job_id: str,
            ) -> ExecResult:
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
                started_exec.set()
                await asyncio.sleep(30)
                return ExecResult(returncode=0, stdout="", stderr="")

            async def download(
                self,
                account_id: str,
                session_name: str,
                remote_path: str,
                local_path: Path,
                *,
                job_id: str,
                max_bytes: int | None = None,
            ) -> ExecResult:
                return ExecResult(returncode=0, stdout="", stderr="")

            async def stop_runtime(
                self, account_id: str, session_or_endpoint: str, *, job_id: str | None = None
            ) -> ExecResult:
                return ExecResult(returncode=0, stdout="stopped", stderr="")

        slow_prov = _SlowCancelProvider()

        async def _get_slow(_account_id: str) -> Any:
            return slow_prov

        monkeypatch.setattr(sched, "_provider_for_account", _get_slow)

        job2, _ = await storage.submit_job(
            account_id="acc-1",
            idempotency_key="zcode-cancel-2",
            payload={"script_content": "print('slow')", "accelerator": "T4"},
            timeout_seconds=30,
            max_cu_budget=1.0,
            estimated_cu=0.1,
            provider_mode="mock",
        )
        claimed2 = await storage.claim_next_job(
            settings.worker_id, settings.lease_ttl_ms, provider_mode="mock"
        )
        assert claimed2 is not None and claimed2.id == job2.id
        task = asyncio.create_task(sched._execute_claimed_job(claimed2))
        await asyncio.wait_for(started_exec.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        final2 = await storage.get_job(job2.id)
        assert final2 is not None
        assert final2.status == JobStatus.INTERRUPTED
        assert final2.error_code == "SHUTDOWN_INTERRUPTED"
        assert final2.runtime_cleanup_state == CleanupState.RELEASED

        # Part C: Reconciler skips freezing account when runtime release claim is held elsewhere
        job3, _ = await storage.submit_job(
            account_id="acc-1",
            idempotency_key="zcode-claim-3",
            payload={"script_content": "print('held')", "accelerator": "T4"},
            timeout_seconds=30,
            max_cu_budget=1.0,
            estimated_cu=0.1,
            provider_mode="mock",
        )
        claimed3 = await storage.claim_next_job("dead-worker", 10, provider_mode="mock")
        assert claimed3 is not None and claimed3.id == job3.id
        rt3 = await storage.write_ahead_runtime(
            account_id="acc-1",
            job_id=job3.id,
            attempt_token="boats-held-rt",
            worker_id="dead-worker",
            lease_epoch=claimed3.lease_epoch,
            accelerator="T4",
            provider_mode="mock",
        )
        await storage.bind_provider_runtime_id(
            rt3.id,
            "m-s-held",
            worker_id="dead-worker",
            lease_epoch=claimed3.lease_epoch,
        )
        claim_status, _ = await storage.claim_runtime_release(rt3.id, owner="other-cleaner")
        assert claim_status == "claimed"
        assert storage._conn is not None
        await storage._conn.execute(
            "UPDATE jobs SET lease_expires_at = ? WHERE id = ?",
            (now_ms() - 5000, job3.id),
        )
        await storage._conn.commit()

        await sched.reconcile_once()
        acc1 = await storage.get_account("acc-1")
        assert acc1 is not None
        assert acc1.status == AccountStatus.ACTIVE
        rt3_after = await storage.get_runtime(rt3.id)
        assert rt3_after is not None
        assert rt3_after.state != RuntimeState.UNKNOWN
    finally:
        await storage.close()


# ---------------------------------------------------------------------------
# P2-D: Python SDK blocks 302 redirect & bounds slow body when max_retry_seconds=0
# ---------------------------------------------------------------------------


def test_p2_d_python_sdk_blocks_redirect_and_bounds_zero_retry_deadline() -> None:
    sdk_mod = _load_python_sdk_module()

    # 1. Redirect target server MUST never be contacted
    target_hits: list[str] = []

    class _TargetHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            target_hits.append(self.headers.get("Authorization", ""))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[]}')

        def log_message(self, format: str, *args: Any) -> None:
            return None

    target_srv = ThreadingHTTPServer(("127.0.0.1", 0), _TargetHandler)
    target_port = target_srv.server_address[1]
    t_target = threading.Thread(target=target_srv.serve_forever, daemon=True)
    t_target.start()

    class _RedirectHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/steal")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return None

    redir_srv = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    redir_port = redir_srv.server_address[1]
    t_redir = threading.Thread(target=redir_srv.serve_forever, daemon=True)
    t_redir.start()

    # 2. Trickling body server for max_retry_seconds=0 test
    stop_trickle = threading.Event()

    class _TrickleHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"data":')
            self.wfile.flush()
            for _ in range(60):
                if stop_trickle.is_set():
                    break
                time.sleep(0.04)
                try:
                    self.wfile.write(b" ")
                    self.wfile.flush()
                except OSError:
                    break

        def log_message(self, format: str, *args: Any) -> None:
            return None

    trickle_srv = ThreadingHTTPServer(("127.0.0.1", 0), _TrickleHandler)
    trickle_port = trickle_srv.server_address[1]
    t_trickle = threading.Thread(target=trickle_srv.serve_forever, daemon=True)
    t_trickle.start()

    try:
        c_redir = sdk_mod.GpuBoatsClient(
            f"http://127.0.0.1:{redir_port}", "gb_secret_bearer", timeout=2.0, max_retry_seconds=2.0
        )
        with pytest.raises(urlerror.HTTPError) as exc_info:
            c_redir.embeddings("ep-1", ["hi"])
        assert exc_info.value.code == 302
        assert target_hits == [], "302 redirect target MUST NOT receive Authorization header"

        c_zero = sdk_mod.GpuBoatsClient(
            f"http://127.0.0.1:{trickle_port}",
            "gb_secret_bearer",
            timeout=0.28,
            max_retry_seconds=0.0,
        )
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            c_zero.embeddings("ep-1", ["hi"])
        dt = time.monotonic() - t0
        assert dt < 1.2, f"max_retry_seconds=0 slow body exceeded timeout bound: {dt:.2f}s"
    finally:
        stop_trickle.set()
        for srv in (redir_srv, target_srv, trickle_srv):
            srv.shutdown()
            srv.server_close()

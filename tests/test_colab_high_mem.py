"""Unit tests for Colab --high-mem / fast-fail and MockProvider fallback simulation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from gpu_boats.providers.base import ExecResult, PreCreateValidationError
from gpu_boats.providers.colab import ColabProvider
from gpu_boats.providers.mock import MockProvider
from gpu_boats.security import CredentialVault


@pytest.mark.asyncio
async def test_colab_create_runtime_passes_high_mem_and_fast_fail_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "homes", tmp_path / "shm")
    provider = ColabProvider(vault, tmp_path / "logs")

    captured: dict[str, Any] = {}

    async def fake_run_cli(
        account_id: str,
        args: list[str],
        *,
        job_id: str | None = None,
        cmd_timeout: float = 120.0,
        cancel_event: Any = None,
        extra_secrets: list[str] | None = None,
        concurrent_env: bool = False,
        on_stdout_line: Any = None,
        log_stdout_to_disk: bool = True,
        extra_env: dict[str, str] | None = None,
    ) -> ExecResult:
        del (
            job_id,
            cmd_timeout,
            cancel_event,
            extra_secrets,
            concurrent_env,
            on_stdout_line,
            log_stdout_to_disk,
        )
        captured["args"] = args
        captured["extra_env"] = extra_env
        sess_file = vault.account_sessions_file(account_id)
        sess_file.parent.mkdir(parents=True, exist_ok=True)
        sess_file.write_text(
            json.dumps({"ep-a100": {"endpoint": "m-s-a100-xyz"}}),
            encoding="utf-8",
        )
        return ExecResult(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(provider, "_run_cli", fake_run_cli)

    rt_id = await provider.create_runtime(
        "acc-1",
        "ep-a100",
        "A100",
        job_id="job-1",
        high_mem=True,
        fast_fail=True,
    )
    assert rt_id == "m-s-a100-xyz"
    assert captured["args"] == ["new", "--session", "ep-a100", "--gpu", "A100", "--high-mem"]
    assert captured["extra_env"] == {"COLAB_CLI_ASSIGN_RETRIES": "0"}


@pytest.mark.asyncio
async def test_colab_create_runtime_rejects_high_mem_on_cpu(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "homes", tmp_path / "shm")
    provider = ColabProvider(vault, tmp_path / "logs")
    with pytest.raises(PreCreateValidationError, match="high_mem is only supported"):
        await provider.create_runtime(
            "acc-1",
            "ep-cpu",
            "CPU",
            job_id="job-1",
            high_mem=True,
        )


@pytest.mark.asyncio
async def test_mock_provider_unavailable_and_remaining_failures(tmp_path: Path) -> None:
    mock = MockProvider(
        tmp_path / "logs",
        create_delay=0.0,
        unavailable_accelerators={"L4"},
        fail_create_remaining={"A100": 1},
    )
    with pytest.raises(RuntimeError, match="No L4 GPU"):
        await mock.create_runtime("acc-1", "s1", "L4", job_id="j1", fast_fail=True)

    with pytest.raises(RuntimeError, match="A100 capacity unavailable"):
        await mock.create_runtime("acc-1", "s2", "A100", job_id="j2", high_mem=True, fast_fail=True)

    rt_id = await mock.create_runtime(
        "acc-1", "s3", "A100", job_id="j3", high_mem=True, fast_fail=True
    )
    assert rt_id.startswith("m-s-mock-")
    assert len(mock.create_calls) == 3
    assert mock.create_calls[-1]["high_mem"] is True
    assert mock.create_calls[-1]["fast_fail"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu", ["G4", "H100", "L4"])
async def test_colab_single_shape_gpus_omit_high_mem_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gpu: str
) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "homes", tmp_path / "shm")
    provider = ColabProvider(vault, tmp_path / "logs")
    calls: list[list[str]] = []

    async def fake_run_cli(account_id: str, args: list[str], **kwargs: Any) -> ExecResult:
        del kwargs
        calls.append(list(args))
        sess_file = vault.account_sessions_file(account_id)
        sess_file.parent.mkdir(parents=True, exist_ok=True)
        sess_file.write_text(
            json.dumps({f"ep-{gpu.lower()}": {"endpoint": f"m-s-{gpu.lower()}-ok"}}),
            encoding="utf-8",
        )
        return ExecResult(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(provider, "_run_cli", fake_run_cli)
    rt_id = await provider.create_runtime(
        "acc-1",
        f"ep-{gpu.lower()}",
        gpu,
        job_id="job-1",
        high_mem=True,
        fast_fail=True,
    )
    assert rt_id == f"m-s-{gpu.lower()}-ok"
    assert calls == [["new", "--session", f"ep-{gpu.lower()}", "--gpu", gpu]]


@pytest.mark.asyncio
async def test_colab_high_mem_http_400_retries_once_without_high_mem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "homes", tmp_path / "shm")
    provider = ColabProvider(vault, tmp_path / "logs")
    calls: list[list[str]] = []

    async def fake_run_cli(account_id: str, args: list[str], **kwargs: Any) -> ExecResult:
        del kwargs
        calls.append(list(args))
        if "--high-mem" in args:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=(
                    "[colab] Backend rejected accelerator 'A100'. You may not have quota or "
                    "entitlement for this accelerator on your account."
                ),
            )
        sess_file = vault.account_sessions_file(account_id)
        sess_file.parent.mkdir(parents=True, exist_ok=True)
        sess_file.write_text(
            json.dumps({"ep-a100": {"endpoint": "m-s-a100-std"}}),
            encoding="utf-8",
        )
        return ExecResult(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(provider, "_run_cli", fake_run_cli)
    rt_id = await provider.create_runtime(
        "acc-1",
        "ep-a100",
        "A100",
        job_id="job-1",
        high_mem=True,
        fast_fail=True,
    )
    assert rt_id == "m-s-a100-std"
    assert calls == [
        ["new", "--session", "ep-a100", "--gpu", "A100", "--high-mem"],
        ["new", "--session", "ep-a100", "--gpu", "A100"],
    ]


@pytest.mark.asyncio
async def test_run_sanitized_subprocess_aborts_hung_process_on_fatal_stderr(
    tmp_path: Path,
) -> None:
    import sys
    import time

    from gpu_boats.providers._exec import run_sanitized_subprocess
    from gpu_boats.security import LogSanitizer

    t0 = time.monotonic()
    res = await run_sanitized_subprocess(
        [
            sys.executable,
            "-c",
            "import sys, time; sys.stderr.write('RuntimeError: Connection was lost.\\n'); "
            "sys.stderr.flush(); time.sleep(30)",
        ],
        sanitizer=LogSanitizer(),
        log_dir=tmp_path / "logs",
        job_id="hang-test",
        timeout_seconds=30,
        fatal_stderr_patterns=("RuntimeError: Connection was lost.",),
        fatal_stderr_grace_seconds=0.2,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0
    assert res.timed_out is False
    assert res.returncode != 0
    assert "RuntimeError: Connection was lost." in res.stderr


@pytest.mark.asyncio
async def test_colab_download_retries_transient_ws_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    vault = CredentialVault(tmp_path / "vault", tmp_path / "homes", tmp_path / "shm")
    provider = ColabProvider(vault, tmp_path / "logs")
    calls: list[str] = []

    async def fast_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    async def fake_run_cli(account_id: str, args: list[str], **kwargs: Any) -> ExecResult:
        del account_id, kwargs
        cmd = args[0]
        calls.append(cmd)
        if cmd == "exec" and calls.count("exec") == 1:
            return ExecResult(
                returncode=-15, stdout="", stderr="RuntimeError: Connection was lost."
            )
        if cmd == "exec":
            return ExecResult(returncode=0, stdout="128\n", stderr="")
        if cmd == "download" and calls.count("download") == 1:
            return ExecResult(
                returncode=-15, stdout="", stderr="RuntimeError: Connection was lost."
            )
        await asyncio.to_thread(Path(args[-1]).write_bytes, b"x" * 128)
        return ExecResult(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(provider, "_run_cli", fake_run_cli)
    out_file = tmp_path / "out.png"
    res = await provider.download(
        "acc-1",
        "sess-1",
        "/content/gpuboats_out/test_0.png",
        out_file,
        job_id="dl-retry",
        max_bytes=1024,
    )
    assert res.returncode == 0
    assert out_file.read_bytes() == b"x" * 128
    assert calls == ["exec", "exec", "download", "download"]

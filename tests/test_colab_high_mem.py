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

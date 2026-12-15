"""Google Colab Provider wrapping google-colab-cli 0.8.1."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from pathlib import Path

from gpu_boats.providers._exec import run_sanitized_subprocess
from gpu_boats.providers.base import (
    ExecResult,
    PreCreateValidationError,
    ProviderCapabilities,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
)
from gpu_boats.providers.parsers import (
    lookup_endpoint_in_sessions_json,
    parse_sessions,
    parse_usage,
    parse_whoami,
)
from gpu_boats.security import CredentialVault, LogSanitizer

_SAFE_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SAFE_SESSION_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_COLAB_ALLOWED_ACCELERATORS = frozenset(
    {"CPU", "T4", "L4", "G4", "A100", "H100", "V5E1", "V6E1"}
)
_BLOCKED_EXEC_ENV_KEYS = frozenset(
    {
        "GPUBOATS_WORKDIR",
        "PYTHONSAFEPATH",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "PYTHONINSPECT",
    }
)


class ColabProviderError(RuntimeError):
    """Raised on non-zero or unparseable google-colab-cli invocations."""


class ColabProvider:
    """Adapter for official google-colab-cli 0.8.1 with isolated encrypted credentials."""

    def __init__(
        self,
        vault: CredentialVault,
        log_dir: Path,
        colab_bin: str = "colab",
    ) -> None:
        self.vault = vault
        self.log_dir = log_dir
        self.colab_bin = colab_bin

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="colab",
            supports_endpoints=True,
            supports_persistent_background_process=True,
            billing_unit="CU",
            execution_model="runtime",
        )

    async def _run_cli(
        self,
        account_id: str,
        args: list[str],
        *,
        job_id: str | None = None,
        cmd_timeout: float = 120.0,
        cancel_event: asyncio.Event | None = None,
        extra_secrets: list[str] | None = None,
    ) -> ExecResult:
        exe = shutil.which(self.colab_bin) or self.colab_bin
        self.log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.log_dir, 0o700)
        sanitizer = LogSanitizer(extra_secrets or None)

        async with self.vault.isolated_env(account_id) as (_run_dir, env):
            return await run_sanitized_subprocess(
                [exe, "--auth", "oauth2", *args],
                sanitizer=sanitizer,
                log_dir=self.log_dir,
                job_id=job_id,
                timeout_seconds=max(1, int(cmd_timeout)),
                cancel_event=cancel_event,
                env=env,
            )

    async def whoami(self, account_id: str) -> WhoamiInfo:
        res = await self._run_cli(account_id, ["whoami"], cmd_timeout=30.0)
        if res.returncode != 0:
            raise ColabProviderError(f"colab whoami failed ({res.returncode}): {res.stderr}")
        return parse_whoami(res.stdout)

    async def get_usage(self, account_id: str) -> UsageInfo:
        res = await self._run_cli(account_id, ["usage"], cmd_timeout=30.0)
        if res.returncode != 0:
            raise ColabProviderError(f"colab usage failed ({res.returncode}): {res.stderr}")
        return parse_usage(res.stdout)

    async def list_sessions(self, account_id: str) -> list[RemoteSession]:
        res = await self._run_cli(account_id, ["sessions"], cmd_timeout=30.0)
        if res.returncode != 0:
            raise ColabProviderError(f"colab sessions failed ({res.returncode}): {res.stderr}")
        return parse_sessions(res.stdout)

    async def create_runtime(
        self,
        account_id: str,
        session_name: str,
        accelerator: str,
        *,
        job_id: str,
        cancel_event: asyncio.Event | None = None,
    ) -> str:
        # Pre-create validation/cancellation happens strictly before invoking `colab new`,
        # so zero remote runtime can exist (P1-7); mid-create failure stays fail-closed.
        if cancel_event is not None and cancel_event.is_set():
            raise PreCreateValidationError("Cancelled before Colab runtime creation")
        if not _SAFE_SESSION_NAME_RE.match(session_name):
            raise PreCreateValidationError(f"Invalid Colab session name: {session_name!r}")
        acc = accelerator.upper()
        if acc not in _COLAB_ALLOWED_ACCELERATORS:
            raise PreCreateValidationError(f"Unsupported Colab accelerator: {accelerator}")

        args = ["new", "--session", session_name]
        if acc in ("T4", "L4", "G4", "A100", "H100"):
            args.extend(["--gpu", acc])
        elif acc in ("V5E1", "V6E1"):
            args.extend(["--tpu", acc])

        res = await self._run_cli(
            account_id, args, job_id=job_id, cmd_timeout=180.0, cancel_event=cancel_event
        )
        if res.cancelled:
            raise ColabProviderError("create_runtime cancelled")
        if res.returncode != 0:
            raise ColabProviderError(f"colab new failed ({res.returncode}): {res.stderr}")

        endpoint = lookup_endpoint_in_sessions_json(
            self.vault.account_sessions_file(account_id), session_name
        )
        if endpoint is not None:
            return endpoint
        # Fallback: query `colab sessions` to match local_name
        for sess in await self.list_sessions(account_id):
            if sess.local_name == session_name:
                return sess.endpoint_id
        raise ColabProviderError(
            f"Runtime created for {session_name} but remote m-s-... endpoint not found"
        )

    async def upload(
        self,
        account_id: str,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        job_id: str,
    ) -> ExecResult:
        return await self._run_cli(
            account_id,
            ["upload", "--session", session_name, str(local_path), remote_path],
            job_id=job_id,
            cmd_timeout=120.0,
        )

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
        args = [
            "exec",
            "--session",
            session_name,
            "--file",
            str(local_script),
            "--timeout",
            str(float(timeout_seconds)),
        ]
        secret_vals: list[str] = []
        for k, v in (env_vars or {}).items():
            if not _SAFE_ENV_KEY_RE.match(k):
                raise ValueError(f"Unsafe environment variable key for Colab: {k!r}")
            if k in _BLOCKED_EXEC_ENV_KEYS:
                continue
            args.extend(["--env", f"{k}={v}"])
            if len(v) >= 6:
                secret_vals.append(v)
        return await self._run_cli(
            account_id,
            args,
            job_id=job_id,
            cmd_timeout=float(timeout_seconds + 30),
            cancel_event=cancel_event,
            extra_secrets=secret_vals,
        )

    async def download(
        self,
        account_id: str,
        session_name: str,
        remote_path: str,
        local_path: Path,
        *,
        job_id: str,
    ) -> ExecResult:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        return await self._run_cli(
            account_id,
            ["download", "--session", session_name, remote_path, str(local_path)],
            job_id=job_id,
            cmd_timeout=120.0,
        )

    async def stop_runtime(
        self,
        account_id: str,
        session_or_endpoint: str,
        *,
        job_id: str | None = None,
    ) -> ExecResult:
        return await self._run_cli(
            account_id,
            ["stop", "--session", session_or_endpoint],
            job_id=job_id,
            cmd_timeout=60.0,
        )

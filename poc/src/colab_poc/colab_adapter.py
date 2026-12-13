"""Async adapter for google-colab-cli 0.8.1 with isolated encrypted credentials."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from dataclasses import dataclass
from pathlib import Path

from colab_poc.credentials import CredentialVault, LogSanitizer


@dataclass(slots=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


class GPUBudgetLimitError(Exception):
    """Raised when POC GPU launch hard limit is exceeded."""


class ColabAdapter:
    """Wraps google-colab-cli 0.8.1 via create_subprocess_exec (no shell=True)."""

    def __init__(
        self,
        vault: CredentialVault,
        log_dir: Path,
        colab_bin: str = "colab",
        max_gpu_launches: int = 1,
    ) -> None:
        self.vault = vault
        self.log_dir = log_dir
        self.colab_bin = colab_bin
        self.max_gpu_launches = max_gpu_launches
        self._gpu_launches = 0

    async def run_cmd(
        self,
        account_id: str,
        args: list[str],
        *,
        job_id: str | None = None,
        cmd_timeout: float = 120.0,
        extra_secrets: list[str] | None = None,
    ) -> CommandResult:
        self.log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.log_dir, 0o700)
        sanitizer = LogSanitizer(extra_secrets=extra_secrets)
        log_path = self.log_dir / f"{job_id}.log" if job_id else None

        with self.vault.isolated_env(account_id) as (_run_dir, env):
            cmd = [self.colab_bin, "--auth", "oauth2", *args]
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                start_new_session=True,
            )

            stdout_lines: list[str] = []
            stderr_lines: list[str] = []

            async def _pump(
                stream: asyncio.StreamReader | None,
                sink: list[str],
                prefix: str,
            ) -> None:
                if stream is None:
                    return
                while True:
                    raw = await stream.readline()
                    if not raw:
                        break
                    clean = sanitizer.sanitize_line(raw.decode("utf-8", errors="replace"))
                    sink.append(clean)
                    if log_path is not None:
                        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                        try:
                            os.write(fd, f"[{prefix}] {clean}".encode())
                        finally:
                            os.close(fd)

            try:
                await asyncio.wait_for(
                    asyncio.gather(
                        _pump(proc.stdout, stdout_lines, "OUT"),
                        _pump(proc.stderr, stderr_lines, "ERR"),
                        proc.wait(),
                    ),
                    timeout=cmd_timeout,
                )
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                await proc.wait()
                return CommandResult(
                    returncode=124,
                    stdout="".join(stdout_lines),
                    stderr="".join(stderr_lines) + "\n[COLAB_ADAPTER_TIMEOUT]\n",
                )

            return CommandResult(
                returncode=proc.returncode or 0,
                stdout="".join(stdout_lines),
                stderr="".join(stderr_lines),
            )

    async def whoami(self, account_id: str) -> CommandResult:
        return await self.run_cmd(account_id, ["whoami"], cmd_timeout=30.0)

    async def usage(self, account_id: str) -> CommandResult:
        return await self.run_cmd(account_id, ["usage"], cmd_timeout=30.0)

    async def sessions(self, account_id: str) -> CommandResult:
        return await self.run_cmd(account_id, ["sessions"], cmd_timeout=30.0)

    async def new_session(
        self,
        account_id: str,
        session_name: str,
        *,
        gpu: str | None = None,
        job_id: str | None = None,
    ) -> CommandResult:
        args = ["new", "--session", session_name]
        if gpu and gpu.upper() != "CPU":
            allow_multi = os.environ.get("COLAB_POC_ALLOW_MULTI_GPU") == "1"
            if not allow_multi and self._gpu_launches >= self.max_gpu_launches:
                raise GPUBudgetLimitError(
                    f"POC hard limit reached ({self.max_gpu_launches} GPU launch)"
                )
            self._gpu_launches += 1
            args.extend(["--gpu", gpu.upper()])
        return await self.run_cmd(account_id, args, job_id=job_id, cmd_timeout=180.0)

    async def upload(
        self,
        account_id: str,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        job_id: str | None = None,
    ) -> CommandResult:
        return await self.run_cmd(
            account_id,
            ["upload", "--session", session_name, str(local_path), remote_path],
            job_id=job_id,
            cmd_timeout=120.0,
        )

    async def exec_file(
        self,
        account_id: str,
        session_name: str,
        local_script: Path,
        *,
        env_vars: dict[str, str] | None = None,
        idle_timeout: float = 300.0,
        hard_timeout: float = 600.0,
        job_id: str | None = None,
    ) -> CommandResult:
        args = [
            "exec",
            "--session",
            session_name,
            "--file",
            str(local_script),
            "--timeout",
            str(idle_timeout),
        ]
        for k, v in (env_vars or {}).items():
            args.extend(["--env", f"{k}={v}"])
        return await self.run_cmd(account_id, args, job_id=job_id, cmd_timeout=hard_timeout)

    async def download(
        self,
        account_id: str,
        session_name: str,
        remote_path: str,
        local_path: Path,
        *,
        job_id: str | None = None,
    ) -> CommandResult:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        return await self.run_cmd(
            account_id,
            ["download", "--session", session_name, remote_path, str(local_path)],
            job_id=job_id,
            cmd_timeout=120.0,
        )

    async def stop_session(
        self,
        account_id: str,
        session_name: str,
        *,
        job_id: str | None = None,
    ) -> CommandResult:
        return await self.run_cmd(
            account_id,
            ["stop", "--session", session_name],
            job_id=job_id,
            cmd_timeout=60.0,
        )

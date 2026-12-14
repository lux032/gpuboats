"""Google Colab Provider wrapping google-colab-cli 0.8.1."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
from pathlib import Path

from colab_casa.providers.base import (
    ExecResult,
    ProviderCapabilities,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
)
from colab_casa.providers.parsers import (
    lookup_endpoint_in_sessions_json,
    parse_sessions,
    parse_usage,
    parse_whoami,
)
from colab_casa.security import CredentialVault, LogSanitizer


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
    ) -> ExecResult:
        exe = shutil.which(self.colab_bin) or self.colab_bin
        self.log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.log_dir, 0o700)
        sanitizer = LogSanitizer()
        log_path = self.log_dir / f"{job_id}.log" if job_id else None

        async with self.vault.isolated_env(account_id) as (_run_dir, env):
            proc = await asyncio.create_subprocess_exec(
                exe,
                "--auth",
                "oauth2",
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                start_new_session=True,
            )

            stdout_lines: list[str] = []
            stderr_lines: list[str] = []

            async def _pump(
                stream: asyncio.StreamReader | None, sink: list[str], prefix: str
            ) -> None:
                if stream is None:
                    return
                buf = ""
                total_chars = 0
                max_capture = 1_048_576
                while True:
                    chunk = await stream.read(8192)
                    if not chunk:
                        break
                    buf += chunk.decode("utf-8", errors="replace")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        clean = sanitizer.sanitize_line(line + "\n")
                        if total_chars < max_capture:
                            sink.append(clean)
                            total_chars += len(clean)
                        if log_path is not None:
                            fd = os.open(
                                log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600
                            )
                            try:
                                os.write(fd, f"[{prefix}] {clean}".encode())
                            finally:
                                os.close(fd)
                if buf:
                    clean = sanitizer.sanitize_line(buf)
                    if total_chars < max_capture:
                        sink.append(clean)
                    if log_path is not None:
                        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                        try:
                            os.write(fd, f"[{prefix}] {clean}\n".encode())
                        finally:
                            os.close(fd)

            pump_task = asyncio.gather(
                _pump(proc.stdout, stdout_lines, "OUT"),
                _pump(proc.stderr, stderr_lines, "ERR"),
                proc.wait(),
            )

            cancelled = False
            timed_out = False

            async def _watch_cancel() -> None:
                if cancel_event is None:
                    return
                await cancel_event.wait()
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)

            cancel_watcher = asyncio.create_task(_watch_cancel()) if cancel_event else None
            try:
                await asyncio.wait_for(pump_task, timeout=cmd_timeout)
            except TimeoutError:
                timed_out = True
            finally:
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    with contextlib.suppress(Exception):
                        await proc.wait()
                if cancel_watcher is not None:
                    cancel_watcher.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await cancel_watcher
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True

            return ExecResult(
                returncode=124 if timed_out else (proc.returncode or 0),
                stdout="".join(stdout_lines),
                stderr="".join(stderr_lines),
                timed_out=timed_out,
                cancelled=cancelled,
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
        args = ["new", "--session", session_name]
        acc = accelerator.upper()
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
        for k, v in (env_vars or {}).items():
            args.extend(["--env", f"{k}={v}"])
        return await self._run_cli(
            account_id,
            args,
            job_id=job_id,
            cmd_timeout=float(timeout_seconds + 30),
            cancel_event=cancel_event,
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

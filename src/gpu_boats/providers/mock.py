"""Deterministic in-memory MockProvider for zero-CU CI and fault-injection testing."""

from __future__ import annotations

import asyncio
import os
import secrets
from pathlib import Path
from typing import Any

from gpu_boats.providers.base import (
    ComputeProvider,
    ExecResult,
    PreCreateValidationError,
    ProviderAbuseGuardError,
    ProviderCapabilities,
    ProviderCapacityError,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
)
from gpu_boats.security import LogSanitizer


class MockProvider:
    """In-memory ComputeProvider supporting configurable delays and fault injection."""

    def __init__(
        self,
        log_dir: Path,
        *,
        cu_balance: float = 1000.0,
        create_delay: float = 0.01,
        exec_delay: float = 0.02,
        fail_stop: bool = False,
        fail_exec: bool = False,
        unavailable_accelerators: set[str] | None = None,
        fail_create_remaining: dict[str, int] | None = None,
        fail_create_error: str | None = None,
        fail_create_abuse_reason: str | None = None,
        fail_detach_alias: str | None = None,
        fail_detach_worker: str | None = None,
    ) -> None:
        self.log_dir = log_dir
        self.cu_balance = cu_balance
        self.create_delay = create_delay
        self.exec_delay = exec_delay
        self.fail_stop = fail_stop
        self.fail_exec = fail_exec
        self.unavailable_accelerators: set[str] = {
            a.upper() for a in (unavailable_accelerators or set())
        }
        self.fail_create_remaining: dict[str, int] = {
            k.upper(): int(v) for k, v in (fail_create_remaining or {}).items()
        }
        self.fail_create_error = fail_create_error
        self.fail_create_abuse_reason = fail_create_abuse_reason
        self.fail_detach_alias = fail_detach_alias
        self.fail_detach_worker = fail_detach_worker
        self.create_calls: list[dict[str, Any]] = []
        self.adopt_calls: list[dict[str, Any]] = []
        self.detach_calls: list[dict[str, Any]] = []
        self.stop_calls: list[dict[str, Any]] = []
        # account_id -> {endpoint_id: RemoteSession}
        self._sessions: dict[str, dict[str, RemoteSession]] = {}
        # (account_id, endpoint_id) -> simulated hardware telemetry dict
        self._hardware_probes: dict[tuple[str, str], dict[str, Any]] = {}

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="mock",
            supports_endpoints=True,
            supports_persistent_background_process=True,
            supports_high_mem=True,
            billing_unit="CU",
            execution_model="runtime",
        )

    def inject_external_session(
        self,
        account_id: str,
        endpoint_id: str,
        *,
        local_name: str | None = None,
        hardware: str = "T4",
        shape: str = "Standard",
        hardware_probe: dict[str, Any] | None = None,
    ) -> None:
        """Simulate an untracked `[?]` or external session on the remote backend."""
        self._sessions.setdefault(account_id, {})[endpoint_id] = RemoteSession(
            local_name=local_name,
            endpoint_id=endpoint_id,
            hardware=hardware,
            shape=shape,
        )
        if hardware_probe is not None:
            self._hardware_probes[(account_id, endpoint_id)] = dict(hardware_probe)

    async def probe_runtime_hardware(
        self,
        account_id: str,
        remote_endpoint_id: str,
    ) -> dict[str, Any] | None:
        """Return injected simulated hardware telemetry for tests."""
        return self._hardware_probes.get((account_id, remote_endpoint_id))

    async def adopt_runtime(
        self,
        account_id: str,
        session_name: str,
        remote_endpoint_id: str,
    ) -> RemoteSession:
        self.adopt_calls.append(
            {
                "account_id": account_id,
                "session_name": session_name,
                "remote_endpoint_id": remote_endpoint_id,
            }
        )
        acct_map = self._sessions.get(account_id, {})
        sess = acct_map.get(remote_endpoint_id)
        if sess is None:
            raise PreCreateValidationError(
                f"Remote mock session '{remote_endpoint_id}' not found on account '{account_id}'"
            )
        adopted = RemoteSession(
            local_name=session_name,
            endpoint_id=sess.endpoint_id,
            hardware=sess.hardware,
            shape=sess.shape,
        )
        acct_map[remote_endpoint_id] = adopted
        return adopted

    async def detach_session_alias(
        self,
        account_id: str,
        session_name: str,
        *,
        remote_endpoint_id: str | None = None,
    ) -> None:
        self.detach_calls.append(
            {
                "account_id": account_id,
                "session_name": session_name,
                "remote_endpoint_id": remote_endpoint_id,
            }
        )
        if self.fail_detach_alias:
            raise RuntimeError(self.fail_detach_alias)
        acct_map = self._sessions.get(account_id, {})
        for ep_id, sess in list(acct_map.items()):
            if sess.local_name == session_name and (
                remote_endpoint_id is None or ep_id == remote_endpoint_id
            ):
                acct_map[ep_id] = RemoteSession(
                    local_name=None,
                    endpoint_id=sess.endpoint_id,
                    hardware=sess.hardware,
                    shape=sess.shape,
                )

    def _write_log(self, job_id: str | None, line: str) -> None:
        if not job_id:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        clean = LogSanitizer().sanitize_line(line)
        log_path = self.log_dir / f"{job_id}.log"
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, f"[OUT] {clean}\n".encode())
        finally:
            os.close(fd)

    async def whoami(self, account_id: str) -> WhoamiInfo:
        return WhoamiInfo(
            provider="oauth2",
            email=f"{account_id}@mock.local",
            expires_in="59m",
            raw=f"Email: {account_id}@mock.local",
        )

    async def get_usage(self, account_id: str) -> UsageInfo:
        active = len(self._sessions.get(account_id, {}))
        return UsageInfo(
            cu_balance=self.cu_balance,
            usage_rate_per_hr=1.96 * active,
            active_assignments=active,
            raw=f"Current balance: {self.cu_balance:.2f} compute units",
        )

    async def list_sessions(self, account_id: str) -> list[RemoteSession]:
        return list(self._sessions.get(account_id, {}).values())

    async def create_runtime(
        self,
        account_id: str,
        session_name: str,
        accelerator: str,
        *,
        job_id: str,
        cancel_event: asyncio.Event | None = None,
        high_mem: bool = False,
        fast_fail: bool = False,
    ) -> str:
        acc = accelerator.upper()
        self.create_calls.append(
            {
                "account_id": account_id,
                "session_name": session_name,
                "accelerator": acc,
                "high_mem": high_mem,
                "fast_fail": fast_fail,
            }
        )
        self._write_log(
            job_id,
            f"[mock] Creating session '{session_name}' ({acc}"
            f"{' high-mem' if high_mem else ''})...",
        )
        if cancel_event is not None:
            try:
                await asyncio.wait_for(cancel_event.wait(), timeout=self.create_delay)
                raise PreCreateValidationError("create_runtime cancelled")
            except TimeoutError:
                pass
        else:
            await asyncio.sleep(self.create_delay)
        if self.fail_create_abuse_reason:
            raise ProviderAbuseGuardError(
                f"Simulated Colab anti-abuse guard ({self.fail_create_abuse_reason})",
                reason=self.fail_create_abuse_reason,
                confirmed_no_runtime=True,
            )
        if self.fail_create_error:
            raise RuntimeError(self.fail_create_error)
        if acc in self.unavailable_accelerators:
            raise ProviderCapacityError(
                f"colab new capacity denied (1): No {acc} GPU backend currently available",
                confirmed_no_runtime=True,
            )
        rem = self.fail_create_remaining.get(acc, 0)
        if rem > 0:
            self.fail_create_remaining[acc] = rem - 1
            raise ProviderCapacityError(
                f"colab new capacity denied (1): {acc} capacity unavailable (remaining={rem})",
                confirmed_no_runtime=True,
            )
        endpoint = f"m-s-mock-{secrets.token_hex(6)}"
        self._sessions.setdefault(account_id, {})[endpoint] = RemoteSession(
            local_name=session_name,
            endpoint_id=endpoint,
            hardware=acc,
            shape="High-RAM" if high_mem else "Standard",
        )
        self._write_log(job_id, f"[mock] Session READY ({endpoint}).")
        return endpoint

    async def upload(
        self,
        account_id: str,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        job_id: str,
    ) -> ExecResult:
        self._write_log(job_id, f"[mock] Uploaded {local_path.name} -> {remote_path}")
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
        self._write_log(job_id, f"[mock] Executing {local_script.name} on {session_name}")
        if cancel_event is not None:
            try:
                await asyncio.wait_for(cancel_event.wait(), timeout=self.exec_delay)
                self._write_log(job_id, "[mock] Execution cancelled via cancel_event")
                return ExecResult(returncode=137, stdout="", stderr="cancelled", cancelled=True)
            except TimeoutError:
                pass
        else:
            await asyncio.sleep(self.exec_delay)
        if self.fail_exec:
            self._write_log(job_id, "[mock] Simulated execution failure")
            return ExecResult(returncode=1, stdout="", stderr="mock_exec_error")
        self._write_log(job_id, "[mock] Execution succeeded")
        return ExecResult(returncode=0, stdout="ok\n", stderr="")

    async def execute_script_stream(
        self,
        account_id: str,
        session_name: str,
        local_script: Path,
        *,
        job_id: str,
        on_stdout_line: Any,
        env_vars: dict[str, str] | None = None,
        timeout_seconds: int = 300,
        cancel_event: asyncio.Event | None = None,
    ) -> ExecResult:
        res = await self.execute_script(
            account_id,
            session_name,
            local_script,
            job_id=job_id,
            env_vars=env_vars,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
        )
        if res.returncode == 0 and on_stdout_line is not None:
            for line in res.stdout.splitlines(keepends=True):
                await on_stdout_line(line)
        return res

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
        payload = '{"status":"ok","provider":"mock"}\n'
        if max_bytes is not None and len(payload.encode("utf-8")) > max_bytes:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=f"ARTIFACT_TOO_LARGE: mock payload exceeds max_bytes={max_bytes}",
            )
        await asyncio.to_thread(local_path.parent.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(local_path.write_text, payload, "utf-8")
        self._write_log(job_id, f"[mock] Downloaded {remote_path}")
        return ExecResult(returncode=0, stdout="downloaded", stderr="")

    async def stop_runtime(
        self,
        account_id: str,
        session_or_endpoint: str,
        *,
        job_id: str | None = None,
    ) -> ExecResult:
        self.stop_calls.append(
            {"account_id": account_id, "session_or_endpoint": session_or_endpoint}
        )
        if self.fail_stop:
            self._write_log(job_id, f"[mock] Failed to stop {session_or_endpoint}")
            return ExecResult(returncode=1, stdout="", stderr="mock_stop_error")
        acct_map = self._sessions.get(account_id, {})
        to_remove = [
            ep
            for ep, s in acct_map.items()
            if ep == session_or_endpoint or s.local_name == session_or_endpoint
        ]
        for ep in to_remove:
            del acct_map[ep]
        self._write_log(job_id, f"[mock] Stopped {session_or_endpoint}")
        return ExecResult(returncode=0, stdout="Session terminated.", stderr="")


class MockIsolatedProvider:
    """Fail-closed wrapper isolating real cloud/SSH providers while provider_mode='mock'.

    Preserves the underlying provider's declared capabilities for UI/API inspection,
    but blocks ALL real remote operations so mock mode can never allocate billed GPUs
    or falsely confirm release of real live runtimes.
    """

    def __init__(self, wrapped: ComputeProvider) -> None:
        self._wrapped = wrapped

    def capabilities(self) -> ProviderCapabilities:
        return self._wrapped.capabilities()

    def _block(self, op: str) -> RuntimeError:
        name = self._wrapped.capabilities().name
        return RuntimeError(
            f"MOCK_MODE_ISOLATED: real provider '{name}' cannot perform '{op}' "
            "while GPU_BOATS_PROVIDER_MODE=mock"
        )

    async def whoami(self, account_id: str) -> WhoamiInfo:
        raise self._block("whoami")

    async def get_usage(self, account_id: str) -> UsageInfo:
        raise self._block("get_usage")

    async def list_sessions(self, account_id: str) -> list[RemoteSession]:
        raise self._block("list_sessions")

    async def create_runtime(
        self,
        account_id: str,
        session_name: str,
        accelerator: str,
        *,
        job_id: str,
        cancel_event: asyncio.Event | None = None,
        high_mem: bool = False,
        fast_fail: bool = False,
    ) -> str:
        raise self._block("create_runtime")

    async def upload(
        self,
        account_id: str,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        job_id: str,
    ) -> ExecResult:
        raise self._block("upload")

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
        raise self._block("execute_script")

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
        raise self._block("download")

    async def stop_runtime(
        self,
        account_id: str,
        session_or_endpoint: str,
        *,
        job_id: str | None = None,
    ) -> ExecResult:
        raise self._block("stop_runtime")

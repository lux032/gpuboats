"""SSH Remote GPU/CPU ComputeProvider using strict OpenSSH/SCP + tmpfs key unsealing."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shlex
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from colab_casa.providers.base import (
    ExecResult,
    ProviderCapabilities,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
)
from colab_casa.security import CredentialVault, LogSanitizer

_SAFE_HOST_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9.-]{0,252}$")
_SAFE_USER_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")
_SAFE_SESSION_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SAFE_ROOT_RE = re.compile(r"^/[a-zA-Z0-9._/-]{1,200}$")
_SAFE_BIN_RE = re.compile(r"^[a-zA-Z0-9._/-]{1,128}$")
_SAFE_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


@dataclass(frozen=True, slots=True)
class SSHConfig:
    host: str
    user: str
    port: int
    private_key_pem: str
    known_hosts: str
    remote_root: str
    python_bin: str


def validate_ssh_credentials(raw: dict[str, Any]) -> SSHConfig:
    """Validate SSH account credentials before encrypting or invoking OpenSSH."""
    host = str(raw.get("host", "")).strip()
    user = str(raw.get("user", "")).strip()
    port = int(raw.get("port", 22))
    private_key_pem = str(raw.get("private_key_pem", ""))
    known_hosts = str(raw.get("known_hosts", "")).strip()
    default_root = f"/home/{user}/.cache/colab-casa-sessions" if user else "/var/lib/colab-casa"
    remote_root = str(raw.get("remote_root", default_root)).strip()
    python_bin = str(raw.get("python_bin", "python3")).strip()

    if not _SAFE_HOST_RE.match(host):
        raise ValueError("Invalid SSH host")
    if not _SAFE_USER_RE.match(user):
        raise ValueError("Invalid SSH user")
    if port < 1 or port > 65535:
        raise ValueError("SSH port must be between 1 and 65535")
    if "PRIVATE KEY-----" not in private_key_pem:
        raise ValueError("SSH private_key_pem must be a PEM-encoded private key")
    if not known_hosts:
        raise ValueError("SSH known_hosts entry is required for strict host key verification")
    if not _SAFE_ROOT_RE.match(remote_root) or ".." in remote_root:
        raise ValueError("Invalid SSH remote_root path")
    if not _SAFE_BIN_RE.match(python_bin) or ".." in python_bin:
        raise ValueError("Invalid SSH python_bin")

    return SSHConfig(
        host=host,
        user=user,
        port=port,
        private_key_pem=private_key_pem,
        known_hosts=known_hosts,
        remote_root=remote_root.rstrip("/") or default_root,
        python_bin=python_bin,
    )


def _validate_session_name(name: str) -> str:
    cleaned = name.strip()
    if cleaned.startswith("ssh:"):
        cleaned = cleaned.rsplit(":", 1)[-1]
    if not _SAFE_SESSION_RE.match(cleaned):
        raise ValueError(f"Invalid SSH session name: {name!r}")
    return cleaned


def _map_remote_path(session_dir: str, remote_path: str) -> str:
    """Map /content/<rel> or relative paths strictly inside the isolated session_dir."""
    rel = remote_path.strip()
    if rel.startswith("/content/"):
        rel = rel[len("/content/") :]
    rel = rel.lstrip("/")
    if not rel or ".." in rel or "\x00" in rel:
        raise ValueError(f"Invalid remote file path: {remote_path!r}")
    return f"{session_dir}/{rel}"


class SSHProvider:
    """ComputeProvider executing isolated jobs on remote Linux/macOS GPU/CPU hosts via SSH."""

    def __init__(
        self,
        vault: CredentialVault,
        log_dir: Path,
        *,
        ssh_bin: str = "ssh",
        scp_bin: str = "scp",
    ) -> None:
        self.vault = vault
        self.log_dir = log_dir
        self.ssh_bin = ssh_bin
        self.scp_bin = scp_bin

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="ssh",
            supports_usage_query=False,
            supports_session_list=True,
            supports_named_sessions=True,
            supports_gpu_selection=False,
            supports_file_transfer=True,
            accelerators=("CPU", "T4", "L4", "A100", "H100", "RTX3090", "RTX4090", "MPS"),
        )

    def _load_config(self, account_id: str) -> SSHConfig:
        raw = self.vault.load_account_secret_json(account_id, "ssh")
        return validate_ssh_credentials(raw)

    def _base_ssh_args(self, cfg: SSHConfig, key_path: Path, kh_path: Path) -> list[str]:
        return [
            self.ssh_bin,
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "ConnectTimeout=15",
            "-i",
            str(key_path),
            "-o",
            f"UserKnownHostsFile={kh_path}",
            "-p",
            str(cfg.port),
            f"{cfg.user}@{cfg.host}",
        ]

    def _base_scp_args(self, cfg: SSHConfig, key_path: Path, kh_path: Path) -> list[str]:
        return [
            self.scp_bin,
            "-B",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "ConnectTimeout=15",
            "-i",
            str(key_path),
            "-o",
            f"UserKnownHostsFile={kh_path}",
            "-P",
            str(cfg.port),
        ]

    async def _run_proc(
        self,
        argv: list[str],
        *,
        sanitizer: LogSanitizer,
        job_id: str | None = None,
        timeout_seconds: int = 120,
        cancel_event: asyncio.Event | None = None,
    ) -> ExecResult:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        log_fp = None
        if job_id is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            log_path = self.log_dir / f"{job_id}.log"
            log_fp = log_path.open("a", encoding="utf-8")

        async def _pump(
            stream: asyncio.StreamReader | None, bucket: list[str], prefix: str
        ) -> None:
            if stream is None:
                return
            while True:
                raw = await stream.readline()
                if not raw:
                    break
                clean = sanitizer.sanitize_line(raw.decode("utf-8", errors="replace"))
                bucket.append(clean)
                if log_fp is not None:
                    log_fp.write(f"{prefix}{clean}")
                    log_fp.flush()

        async def _terminate_group() -> None:
            if proc.returncode is not None:
                return
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)

        timed_out = False
        cancelled = False
        try:
            pumps = asyncio.gather(
                _pump(proc.stdout, stdout_lines, ""),
                _pump(proc.stderr, stderr_lines, "[stderr] "),
            )
            wait_task = asyncio.create_task(proc.wait())
            if cancel_event is not None:
                cancel_task = asyncio.create_task(cancel_event.wait())
                done, pending = await asyncio.wait(
                    {wait_task, cancel_task},
                    timeout=timeout_seconds,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                if not done:
                    timed_out = True
                    await _terminate_group()
                elif cancel_task in done and cancel_event.is_set():
                    cancelled = True
                    await _terminate_group()
            else:
                try:
                    await asyncio.wait_for(wait_task, timeout=timeout_seconds)
                except TimeoutError:
                    timed_out = True
                    await _terminate_group()
            await pumps
        finally:
            if log_fp is not None:
                log_fp.close()

        return ExecResult(
            returncode=proc.returncode if proc.returncode is not None else -1,
            stdout="".join(stdout_lines),
            stderr="".join(stderr_lines),
            timed_out=timed_out,
            cancelled=cancelled,
        )

    async def _run_ssh(
        self,
        account_id: str,
        remote_cmd: str,
        *,
        job_id: str | None = None,
        timeout_seconds: int = 120,
        cancel_event: asyncio.Event | None = None,
    ) -> ExecResult:
        cfg = self._load_config(account_id)
        sanitizer = LogSanitizer([cfg.private_key_pem])
        secret_files = {
            "id_key": cfg.private_key_pem.encode("utf-8"),
            "known_hosts": (cfg.known_hosts + "\n").encode("utf-8"),
        }
        async with self.vault.unseal_secret_files(account_id, secret_files) as paths:
            argv = [
                *self._base_ssh_args(cfg, paths["id_key"], paths["known_hosts"]),
                remote_cmd,
            ]
            return await self._run_proc(
                argv,
                sanitizer=sanitizer,
                job_id=job_id,
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
            )

    async def whoami(self, account_id: str) -> WhoamiInfo:
        cfg = self._load_config(account_id)
        res = await self._run_ssh(account_id, "whoami && hostname", timeout_seconds=30)
        if res.returncode != 0:
            raise RuntimeError(f"SSH whoami failed: {res.stderr.strip()}")
        return WhoamiInfo(
            provider="ssh",
            email=f"{cfg.user}@{cfg.host}",
            expires_in=None,
            raw=res.stdout.strip(),
        )

    async def get_usage(self, account_id: str) -> UsageInfo:
        sessions = await self.list_sessions(account_id)
        return UsageInfo(
            cu_balance=0.0,
            usage_rate_per_hr=0.0,
            active_assignments=len(sessions),
            raw="ssh: self-hosted (no CU metering)",
        )

    async def list_sessions(self, account_id: str) -> list[RemoteSession]:
        cfg = self._load_config(account_id)
        cmd = f"mkdir -p {shlex.quote(cfg.remote_root)} && ls -1 {shlex.quote(cfg.remote_root)}"
        res = await self._run_ssh(account_id, cmd, timeout_seconds=30)
        if res.returncode != 0:
            raise RuntimeError(f"SSH list_sessions failed: {res.stderr.strip()}")
        sessions: list[RemoteSession] = []
        for line in res.stdout.splitlines():
            name = line.strip()
            if not name or not _SAFE_SESSION_RE.match(name):
                continue
            sessions.append(
                RemoteSession(
                    local_name=name,
                    endpoint_id=f"ssh:{cfg.host}:{name}",
                    hardware="SSH",
                    shape="remote",
                )
            )
        return sessions

    async def create_runtime(
        self,
        account_id: str,
        session_name: str,
        accelerator: str,
        *,
        job_id: str,
        cancel_event: asyncio.Event | None = None,
    ) -> str:
        cfg = self._load_config(account_id)
        safe_session = _validate_session_name(session_name)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        cmd = f"mkdir -p {shlex.quote(session_dir)}"
        res = await self._run_ssh(
            account_id, cmd, job_id=job_id, timeout_seconds=60, cancel_event=cancel_event
        )
        if res.returncode != 0:
            raise RuntimeError(f"SSH create_runtime failed: {res.stderr.strip()}")
        return f"ssh:{cfg.host}:{safe_session}"

    async def upload(
        self,
        account_id: str,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        job_id: str,
    ) -> ExecResult:
        cfg = self._load_config(account_id)
        safe_session = _validate_session_name(session_name)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        target_remote = _map_remote_path(session_dir, remote_path)
        parent_remote = target_remote.rsplit("/", 1)[0]
        mk_res = await self._run_ssh(
            account_id, f"mkdir -p {shlex.quote(parent_remote)}", job_id=job_id, timeout_seconds=30
        )
        if mk_res.returncode != 0:
            return mk_res
        sanitizer = LogSanitizer([cfg.private_key_pem])
        secret_files = {
            "id_key": cfg.private_key_pem.encode("utf-8"),
            "known_hosts": (cfg.known_hosts + "\n").encode("utf-8"),
        }
        async with self.vault.unseal_secret_files(account_id, secret_files) as paths:
            argv = [
                *self._base_scp_args(cfg, paths["id_key"], paths["known_hosts"]),
                str(local_path),
                f"{cfg.user}@{cfg.host}:{target_remote}",
            ]
            return await self._run_proc(
                argv, sanitizer=sanitizer, job_id=job_id, timeout_seconds=180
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
        up = await self.upload(account_id, session_name, local_script, "run.py", job_id=job_id)
        if up.returncode != 0:
            return up
        cfg = self._load_config(account_id)
        safe_session = _validate_session_name(session_name)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        env_assignments: list[str] = []
        for k, v in (env_vars or {}).items():
            if not _SAFE_ENV_KEY_RE.match(k):
                raise ValueError(f"Unsafe environment variable key for SSH execution: {k!r}")
            env_assignments.append(f"{k}={shlex.quote(v)}")
        env_prefix = ("env " + " ".join(env_assignments) + " ") if env_assignments else ""
        remote_cmd = (
            f"cd {shlex.quote(session_dir)} && "
            f"exec {env_prefix}{shlex.quote(cfg.python_bin)} -u "
            f"{shlex.quote(f'{session_dir}/run.py')}"
        )
        return await self._run_ssh(
            account_id,
            remote_cmd,
            job_id=job_id,
            timeout_seconds=timeout_seconds,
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
        cfg = self._load_config(account_id)
        safe_session = _validate_session_name(session_name)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        src_remote = _map_remote_path(session_dir, remote_path)
        local_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        sanitizer = LogSanitizer([cfg.private_key_pem])
        secret_files = {
            "id_key": cfg.private_key_pem.encode("utf-8"),
            "known_hosts": (cfg.known_hosts + "\n").encode("utf-8"),
        }
        async with self.vault.unseal_secret_files(account_id, secret_files) as paths:
            argv = [
                *self._base_scp_args(cfg, paths["id_key"], paths["known_hosts"]),
                f"{cfg.user}@{cfg.host}:{src_remote}",
                str(local_path),
            ]
            return await self._run_proc(
                argv, sanitizer=sanitizer, job_id=job_id, timeout_seconds=180
            )

    async def stop_runtime(
        self,
        account_id: str,
        session_or_endpoint: str,
        *,
        job_id: str | None = None,
    ) -> ExecResult:
        cfg = self._load_config(account_id)
        safe_session = _validate_session_name(session_or_endpoint)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        qdir = shlex.quote(session_dir)
        qpat = shlex.quote(f"{session_dir}/run.py")
        cmd = (
            f"pkill -TERM -u $(id -u) -f {qpat} 2>/dev/null || true; "
            f"sleep 1; "
            f"pkill -KILL -u $(id -u) -f {qpat} 2>/dev/null || true; "
            f"if pgrep -u $(id -u) -f {qpat} >/dev/null 2>&1; then "
            f"echo 'REMOTE_PROCESS_STILL_ALIVE' >&2; exit 1; fi; "
            f"rm -rf {qdir}"
        )
        return await self._run_ssh(account_id, cmd, job_id=job_id, timeout_seconds=60)

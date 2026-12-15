"""SSH Remote GPU/CPU ComputeProvider using strict OpenSSH/SCP + tmpfs key unsealing."""

from __future__ import annotations

import asyncio
import re
import secrets
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gpu_boats.providers._exec import run_sanitized_subprocess
from gpu_boats.providers.base import (
    ExecResult,
    ProviderCapabilities,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
)
from gpu_boats.security import CredentialVault, LogSanitizer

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
    default_root = f"/home/{user}/.cache/gpu-boats-sessions" if user else "/var/lib/gpu-boats"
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
            supports_endpoints=True,
            supports_persistent_background_process=True,
            billing_unit="SELF_HOSTED",
            execution_model="runtime",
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
        return await run_sanitized_subprocess(
            argv,
            sanitizer=sanitizer,
            log_dir=self.log_dir,
            job_id=job_id,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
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
        inv_id = secrets.token_hex(6)
        remote_script_name = f"run-{inv_id}.py"
        up = await self.upload(
            account_id, session_name, local_script, remote_script_name, job_id=job_id
        )
        if up.returncode != 0:
            return up
        cfg = self._load_config(account_id)
        safe_session = _validate_session_name(session_name)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        env_assignments: list[str] = [f"GPUBOATS_WORKDIR={shlex.quote(session_dir)}"]
        for k, v in (env_vars or {}).items():
            if not _SAFE_ENV_KEY_RE.match(k):
                raise ValueError(f"Unsafe environment variable key for SSH execution: {k!r}")
            if k == "GPUBOATS_WORKDIR":
                continue
            env_assignments.append(f"{k}={shlex.quote(v)}")
        env_prefix = "env " + " ".join(env_assignments) + " "
        pgid_dir = f"{cfg.remote_root}/.pgids/{safe_session}"
        pgid_file = f"{pgid_dir}/{inv_id}.pgid"
        remote_cmd = (
            f"mkdir -p {shlex.quote(pgid_dir)} && chmod 700 {shlex.quote(pgid_dir)} && "
            f"cd {shlex.quote(session_dir)} && "
            f"setsid sh -c 'echo $$ > \"$1\"; shift; exec \"$@\"' _ "
            f"{shlex.quote(pgid_file)} {env_prefix}{shlex.quote(cfg.python_bin)} -u "
            f"{shlex.quote(f'{session_dir}/{remote_script_name}')}"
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

    @staticmethod
    def _build_stop_python_script() -> str:
        """Return a self-contained Python cleanup script run on the remote SSH host.

        Identifies session processes strictly per-PID via:
        1. NUL-delimited `GPUBOATS_WORKDIR=<session_dir>` in `/proc/<pid>/environ`, OR
        2. exact `<session_dir>` / `<session_dir>/...` boundary in `/proc/<pid>/cwd`, OR
        3. exact `<session_dir>/` path boundary in `/proc/<pid>/cmdline`.

        Never signals an unverified process group (`killpg`), preventing collateral kills on
        shared or reused PGIDs and `/sessions/abc` vs `/sessions/abc2` prefix collisions while
        reliably terminating `SIGTERM`-ignoring and scrubbed-env `setsid()` grandchildren.
        """
        return (
            "import os, pathlib, shutil, signal, sys, time\n"
            "session_dir, pgid_dir, pgid_legacy = sys.argv[1], sys.argv[2], sys.argv[3]\n"
            "norm_dir = session_dir.rstrip('/')\n"
            "uid = os.getuid()\n"
            "self_pids = {os.getpid(), os.getppid()}\n"
            "env_needle = b'\\x00GPUBOATS_WORKDIR=' + norm_dir.encode('utf-8') + b'\\x00'\n"
            "path_prefix = (norm_dir + '/').encode('utf-8')\n"
            "cwd_prefix = norm_dir + '/'\n"
            "def find_pids():\n"
            "    found = set()\n"
            "    for ent in os.listdir('/proc'):\n"
            "        if not ent.isdigit():\n"
            "            continue\n"
            "        pid = int(ent)\n"
            "        if pid in self_pids:\n"
            "            continue\n"
            "        pdir = pathlib.Path('/proc') / ent\n"
            "        try:\n"
            "            if pdir.stat().st_uid != uid:\n"
            "                continue\n"
            "            env_raw = b'\\x00' + (pdir / 'environ').read_bytes() + b'\\x00'\n"
            "            if env_needle in env_raw:\n"
            "                found.add(pid)\n"
            "                continue\n"
            "            cwd = os.readlink(str(pdir / 'cwd'))\n"
            "            if cwd == norm_dir or cwd.startswith(cwd_prefix):\n"
            "                found.add(pid)\n"
            "                continue\n"
            "            cmd_raw = (pdir / 'cmdline').read_bytes()\n"
            "            args = [a for a in cmd_raw.split(b'\\x00') if a]\n"
            "            if any(\n"
            "                a.startswith(path_prefix)\n"
            "                or (b'=' in a and a.split(b'=', 1)[1].startswith(path_prefix))\n"
            "                for a in args\n"
            "            ):\n"
            "                found.add(pid)\n"
            "        except OSError:\n"
            "            continue\n"
            "    return found\n"
            "def signal_pids(pids, sig):\n"
            "    for pid in pids:\n"
            "        try:\n"
            "            os.kill(pid, sig)\n"
            "        except OSError:\n"
            "            pass\n"
            "pids = find_pids()\n"
            "if pids:\n"
            "    signal_pids(pids, signal.SIGTERM)\n"
            "    deadline = time.monotonic() + 1.0\n"
            "    while time.monotonic() < deadline and find_pids():\n"
            "        time.sleep(0.05)\n"
            "    rem = find_pids()\n"
            "    if rem:\n"
            "        signal_pids(rem, signal.SIGKILL)\n"
            "        deadline2 = time.monotonic() + 1.0\n"
            "        while time.monotonic() < deadline2 and find_pids():\n"
            "            time.sleep(0.05)\n"
            "    if find_pids():\n"
            "        sys.stderr.write('REMOTE_PROCESS_STILL_ALIVE\\n')\n"
            "        sys.exit(1)\n"
            "shutil.rmtree(pgid_dir, ignore_errors=True)\n"
            "try:\n"
            "    os.remove(pgid_legacy)\n"
            "except FileNotFoundError:\n"
            "    pass\n"
            "shutil.rmtree(session_dir, ignore_errors=True)\n"
            "if os.path.exists(session_dir):\n"
            "    sys.stderr.write('REMOTE_SESSION_DIR_REMAINS\\n')\n"
            "    sys.exit(1)\n"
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
        pgid_dir = f"{cfg.remote_root}/.pgids/{safe_session}"
        pgid_legacy = f"{cfg.remote_root}/.pgids/{safe_session}.pgid"
        script = self._build_stop_python_script()
        cmd = (
            f"{shlex.quote(cfg.python_bin)} -c {shlex.quote(script)} "
            f"{shlex.quote(session_dir)} {shlex.quote(pgid_dir)} {shlex.quote(pgid_legacy)}"
        )
        return await self._run_ssh(account_id, cmd, job_id=job_id, timeout_seconds=60)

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
from gpu_boats.providers._ssh_transport import (
    build_stdin_env_runner_cmd,
    enforce_local_file_max_bytes,
    parse_remote_byte_size,
    remote_file_size_check_cmd,
)
from gpu_boats.providers.base import (
    ExecResult,
    PreCreateValidationError,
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
_SAFE_REMOTE_SEG_RE = re.compile(r"^[A-Za-z0-9._@+-]{1,255}$")


@dataclass(frozen=True, slots=True)
class SSHConfig:
    host: str
    user: str
    port: int
    private_key_pem: str
    known_hosts: str
    remote_root: str
    python_bin: str


def validate_ssh_credentials(
    raw: dict[str, Any], *, require_exec_params: bool = True
) -> SSHConfig:
    """Validate SSH account credentials before encrypting or invoking OpenSSH."""
    host = str(raw.get("host", "")).strip()
    user = str(raw.get("user", "")).strip()
    raw_port = raw.get("port", 22)
    if isinstance(raw_port, bool):
        raise ValueError("SSH port must be an integer between 1 and 65535")
    try:
        port = int(raw_port)
    except (TypeError, ValueError) as exc:
        raise ValueError("SSH port must be an integer between 1 and 65535") from exc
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
        if require_exec_params:
            raise ValueError("Invalid SSH python_bin")
        python_bin = "python3"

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


def _map_remote_path(
    session_dir: str, remote_path: str, *, allow_exec_dir: bool = False
) -> str:
    """Map /content/<rel> or relative paths strictly inside the isolated session_dir."""
    rel = remote_path.strip()
    if rel.startswith("/content/"):
        rel = rel[len("/content/") :]
    rel = rel.lstrip("/")
    parts = [p for p in rel.split("/") if p]
    if not parts or any(p in {".", ".."} for p in parts) or "\x00" in rel:
        raise ValueError(f"Invalid remote file path: {remote_path!r}")
    if any(not _SAFE_REMOTE_SEG_RE.match(p) for p in parts):
        raise ValueError(f"Unsafe characters in remote file path: {remote_path!r}")
    if not allow_exec_dir and parts[0] in {".gb_exec", ".pgids"}:
        raise ValueError(f"Reserved internal directory in remote path: {remote_path!r}")
    return f"{session_dir}/{'/'.join(parts)}"


class SSHProvider:
    """ComputeProvider executing isolated jobs on remote Linux GPU/CPU hosts via SSH."""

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

    def _load_config(self, account_id: str, *, require_exec_params: bool = True) -> SSHConfig:
        raw = self.vault.load_account_secret_json(account_id, "ssh")
        return validate_ssh_credentials(raw, require_exec_params=require_exec_params)

    def _base_ssh_args(self, cfg: SSHConfig, key_path: Path, kh_path: Path) -> list[str]:
        return [
            self.ssh_bin,
            "-F",
            "/dev/null",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "ControlMaster=no",
            "-o",
            "ControlPath=none",
            "-o",
            "PermitLocalCommand=no",
            "-o",
            "ClearAllForwardings=yes",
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
            "-F",
            "/dev/null",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "ControlMaster=no",
            "-o",
            "ControlPath=none",
            "-o",
            "PermitLocalCommand=no",
            "-o",
            "ClearAllForwardings=yes",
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
        stdin_bytes: bytes | None = None,
        capture_raw_stdout: bool = False,
    ) -> ExecResult:
        return await run_sanitized_subprocess(
            argv,
            sanitizer=sanitizer,
            log_dir=self.log_dir,
            job_id=job_id,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
            stdin_bytes=stdin_bytes,
            capture_raw_stdout=capture_raw_stdout,
        )

    async def _run_ssh(
        self,
        account_id: str,
        remote_cmd: str,
        *,
        job_id: str | None = None,
        timeout_seconds: int = 120,
        cancel_event: asyncio.Event | None = None,
        extra_secrets: list[str] | None = None,
        stdin_bytes: bytes | None = None,
        capture_raw_stdout: bool = False,
        require_exec_params: bool = True,
    ) -> ExecResult:
        cfg = self._load_config(account_id, require_exec_params=require_exec_params)
        sanitizer = LogSanitizer([cfg.private_key_pem, *(extra_secrets or [])])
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
                stdin_bytes=stdin_bytes,
                capture_raw_stdout=capture_raw_stdout,
            )

    async def whoami(self, account_id: str) -> WhoamiInfo:
        cfg = self._load_config(account_id, require_exec_params=False)
        res = await self._run_ssh(
            account_id, "whoami && hostname", timeout_seconds=30, require_exec_params=False
        )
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
        cfg = self._load_config(account_id, require_exec_params=False)
        cmd = f"mkdir -p {shlex.quote(cfg.remote_root)} && ls -1 {shlex.quote(cfg.remote_root)}"
        res = await self._run_ssh(
            account_id, cmd, timeout_seconds=30, require_exec_params=False
        )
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
        high_mem: bool = False,
        fast_fail: bool = False,
    ) -> str:
        del high_mem, fast_fail
        if cancel_event is not None and cancel_event.is_set():
            raise PreCreateValidationError("Cancelled before SSH runtime creation")
        try:
            cfg = self._load_config(account_id)
            safe_session = _validate_session_name(session_name)
        except Exception as exc:
            raise PreCreateValidationError(str(exc)) from exc
        session_dir = f"{cfg.remote_root}/{safe_session}"
        cmd = f"mkdir -p {shlex.quote(session_dir)}"
        try:
            res = await self._run_ssh(
                account_id, cmd, job_id=job_id, timeout_seconds=60, cancel_event=cancel_event
            )
        except (FileNotFoundError, PermissionError) as exc:
            raise PreCreateValidationError(
                f"SSH binary unavailable before runtime creation: {exc}"
            ) from exc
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
        _allow_exec_dir: bool = False,
    ) -> ExecResult:
        cfg = self._load_config(account_id)
        safe_session = _validate_session_name(session_name)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        target_remote = _map_remote_path(
            session_dir, remote_path, allow_exec_dir=_allow_exec_dir
        )
        parent_remote = target_remote.rsplit("/", 1)[0]
        mkdir_cmd = f"mkdir -p {shlex.quote(parent_remote)}"
        if _allow_exec_dir:
            mkdir_cmd += f" && chmod 700 {shlex.quote(parent_remote)}"
        mk_res = await self._run_ssh(
            account_id, mkdir_cmd, job_id=job_id, timeout_seconds=30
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
                "--",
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
        remote_script_name = f".gb_exec/run-{inv_id}.py"
        up = await self.upload(
            account_id,
            session_name,
            local_script,
            remote_script_name,
            job_id=job_id,
            _allow_exec_dir=True,
        )
        if up.returncode != 0:
            return up
        cfg = self._load_config(account_id)
        safe_session = _validate_session_name(session_name)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        remote_script_abs = f"{session_dir}/{remote_script_name}"
        pgid_file = f"{cfg.remote_root}/.pgids/{safe_session}/{inv_id}.pgid"
        remote_cmd, env_stdin, secret_vals = build_stdin_env_runner_cmd(
            session_dir=session_dir,
            remote_script_abs=remote_script_abs,
            python_bin=cfg.python_bin,
            env_vars=env_vars,
            pgid_file=pgid_file,
            use_setsid=True,
        )
        return await self._run_ssh(
            account_id,
            remote_cmd,
            job_id=job_id,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
            extra_secrets=secret_vals,
            stdin_bytes=env_stdin,
        )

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
        cfg = self._load_config(account_id)
        safe_session = _validate_session_name(session_name)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        src_remote = _map_remote_path(session_dir, remote_path)
        if max_bytes is not None:
            sz_res = await self._run_ssh(
                account_id,
                remote_file_size_check_cmd(src_remote),
                job_id=job_id,
                timeout_seconds=30,
                capture_raw_stdout=True,
            )
            if sz_res.returncode != 0:
                return sz_res
            remote_size = parse_remote_byte_size(sz_res.stdout)
            if remote_size is None:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=f"REMOTE_SIZE_CHECK_FAILED: unable to parse size for {remote_path}",
                )
            if remote_size > max_bytes:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=(
                        f"ARTIFACT_TOO_LARGE: remote file ({remote_size} bytes) "
                        f"exceeds max_bytes={max_bytes}"
                    ),
                )
        local_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        sanitizer = LogSanitizer([cfg.private_key_pem])
        secret_files = {
            "id_key": cfg.private_key_pem.encode("utf-8"),
            "known_hosts": (cfg.known_hosts + "\n").encode("utf-8"),
        }
        async with self.vault.unseal_secret_files(account_id, secret_files) as paths:
            argv = [
                *self._base_scp_args(cfg, paths["id_key"], paths["known_hosts"]),
                "--",
                f"{cfg.user}@{cfg.host}:{src_remote}",
                str(local_path),
            ]
            res = await self._run_proc(
                argv, sanitizer=sanitizer, job_id=job_id, timeout_seconds=180
            )
            oversized = await asyncio.to_thread(
                enforce_local_file_max_bytes, local_path, max_bytes
            )
            if oversized is not None:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=(
                        f"ARTIFACT_TOO_LARGE: downloaded file ({oversized} bytes) "
                        f"exceeds max_bytes={max_bytes}"
                    ),
                )
            return res

    @staticmethod
    def _build_stop_python_script() -> str:
        """Return a self-contained Python cleanup script run on the remote SSH host.

        Identifies session processes strictly per-PID via:
        1. NUL-delimited `GPUBOATS_WORKDIR=<dir>` (both raw & `realpath`) in `/proc/<pid>/environ`,
        2. exact `realpath(session_dir)` boundary in `/proc/<pid>/cwd`, or
        3. exact `<dir>/` boundary in `/proc/<pid>/cmdline`.

        Uses `os.pidfd_open` + `signal.pidfd_send_signal` (when available on Linux) so PID
        identity is pinned before `/proc` inspection and signalling, eliminating PID-reuse TOCTOU.
        """
        return (
            "import errno, os, pathlib, shutil, signal, sys, time\n"
            "session_dir, pgid_dir, pgid_legacy = sys.argv[1], sys.argv[2], sys.argv[3]\n"
            "raw_dir = session_dir.rstrip('/')\n"
            "real_dir = os.path.realpath(session_dir).rstrip('/')\n"
            "dirs = {raw_dir, real_dir}\n"
            "uid = os.getuid()\n"
            "self_pids = {os.getpid(), os.getppid()}\n"
            "env_needles = {\n"
            "    b'\\x00GPUBOATS_WORKDIR=' + d.encode('utf-8') + b'\\x00' for d in dirs\n"
            "}\n"
            "path_prefixes = tuple((d + '/').encode('utf-8') for d in dirs)\n"
            "cwd_prefix = real_dir + '/'\n"
            "use_pidfd = False\n"
            "if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):\n"
            "    try:\n"
            "        _probe = os.pidfd_open(os.getpid(), 0)\n"
            "        os.close(_probe)\n"
            "        use_pidfd = True\n"
            "    except OSError as _pe:\n"
            "        if _pe.errno not in (errno.ENOSYS, errno.EPERM, errno.EINVAL):\n"
            "            sys.stderr.write(f'PIDFD_PROBE_FAILED:{_pe.errno}\\n')\n"
            "            sys.exit(1)\n"
            "def _proc_starttime(pdir):\n"
            "    raw = (pdir / 'stat').read_bytes()\n"
            "    rp = raw.rfind(b')')\n"
            "    if rp < 0:\n"
            "        return None\n"
            "    fields = raw[rp + 2:].split()\n"
            "    return fields[19] if len(fields) > 19 else None\n"
            "def _matches_proc(pdir):\n"
            "    if pdir.stat().st_uid != uid:\n"
            "        return False\n"
            "    try:\n"
            "        env_raw = b'\\x00' + (pdir / 'environ').read_bytes() + b'\\x00'\n"
            "        if any(n in env_raw for n in env_needles):\n"
            "            return True\n"
            "    except PermissionError:\n"
            "        pass\n"
            "    try:\n"
            "        cwd = os.readlink(str(pdir / 'cwd'))\n"
            "        if cwd == real_dir or cwd.startswith(cwd_prefix):\n"
            "            return True\n"
            "    except PermissionError:\n"
            "        pass\n"
            "    cmd_raw = (pdir / 'cmdline').read_bytes()\n"
            "    args = [a for a in cmd_raw.split(b'\\x00') if a]\n"
            "    return any(\n"
            "        a.startswith(path_prefixes)\n"
            "        or (b'=' in a and a.split(b'=', 1)[1].startswith(path_prefixes))\n"
            "        for a in args\n"
            "    )\n"
            "def find_and_signal(sig=None):\n"
            "    found = 0\n"
            "    for ent in os.listdir('/proc'):\n"
            "        if not ent.isdigit():\n"
            "            continue\n"
            "        pid = int(ent)\n"
            "        if pid in self_pids:\n"
            "            continue\n"
            "        pdir = pathlib.Path('/proc') / ent\n"
            "        fd = None\n"
            "        try:\n"
            "            if pdir.stat().st_uid != uid:\n"
            "                continue\n"
            "            if use_pidfd:\n"
            "                try:\n"
            "                    fd = os.pidfd_open(pid, 0)\n"
            "                except OSError as exc:\n"
            "                    if exc.errno in (errno.ESRCH, errno.ENOENT):\n"
            "                        continue\n"
            "                    sys.stderr.write(f'PIDFD_OPEN_FAILED:{pid}:{exc.errno}\\n')\n"
            "                    sys.exit(1)\n"
            "            st_before = None if fd is not None else _proc_starttime(pdir)\n"
            "            if not _matches_proc(pdir):\n"
            "                continue\n"
            "            found += 1\n"
            "            if sig is not None:\n"
            "                try:\n"
            "                    if fd is not None:\n"
            "                        signal.pidfd_send_signal(fd, sig)\n"
            "                    else:\n"
            "                        if _proc_starttime(pdir) != st_before:\n"
            "                            continue\n"
            "                        os.kill(pid, sig)\n"
            "                except OSError as sexc:\n"
            "                    if sexc.errno in (errno.ESRCH, errno.ENOENT):\n"
            "                        continue\n"
            "                    sys.stderr.write(f'SIGNAL_FAILED:{pid}:{sexc.errno}\\n')\n"
            "                    sys.exit(1)\n"
            "        except OSError as exc:\n"
            "            if exc.errno in (errno.ESRCH, errno.ENOENT):\n"
            "                continue\n"
            "            sys.stderr.write(f'PROC_INSPECT_FAILED:{pid}:{exc.errno}\\n')\n"
            "            sys.exit(1)\n"
            "        finally:\n"
            "            if fd is not None:\n"
            "                try:\n"
            "                    os.close(fd)\n"
            "                except OSError:\n"
            "                    pass\n"
            "    return found\n"
            "if find_and_signal(signal.SIGTERM):\n"
            "    deadline = time.monotonic() + 1.0\n"
            "    while time.monotonic() < deadline and find_and_signal(None):\n"
            "        time.sleep(0.05)\n"
            "    if find_and_signal(signal.SIGKILL):\n"
            "        deadline2 = time.monotonic() + 1.0\n"
            "        while time.monotonic() < deadline2 and find_and_signal(None):\n"
            "            time.sleep(0.05)\n"
            "    if find_and_signal(None):\n"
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
        cfg = self._load_config(account_id, require_exec_params=False)
        safe_session = _validate_session_name(session_or_endpoint)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        pgid_dir = f"{cfg.remote_root}/.pgids/{safe_session}"
        pgid_legacy = f"{cfg.remote_root}/.pgids/{safe_session}.pgid"
        script = self._build_stop_python_script()
        cmd = (
            f"{shlex.quote(cfg.python_bin)} -c {shlex.quote(script)} "
            f"{shlex.quote(session_dir)} {shlex.quote(pgid_dir)} {shlex.quote(pgid_legacy)}"
        )
        return await self._run_ssh(
            account_id, cmd, job_id=job_id, timeout_seconds=60, require_exec_params=False
        )

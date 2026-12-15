"""Shared strict OpenSSH / SCP transport helper for cloud & self-hosted GPU providers."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import secrets
import shlex
from dataclasses import dataclass
from pathlib import Path

from gpu_boats.providers._exec import run_sanitized_subprocess
from gpu_boats.providers.base import ExecResult
from gpu_boats.security import CredentialVault, LogSanitizer

_SAFE_USER_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")
_SAFE_SESSION_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SAFE_ROOT_RE = re.compile(r"^/[a-zA-Z0-9._/-]{1,200}$")
_SAFE_BIN_RE = re.compile(r"^[a-zA-Z0-9._/-]{1,128}$")
_SAFE_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SAFE_HOST_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9.-]{0,252}$")
_SAFE_REMOTE_SEG_RE = re.compile(r"^[A-Za-z0-9._@+-]{1,255}$")
_STDIN_ENV_RUNNER_CODE = (
    "import json, os, subprocess, sys; "
    "sc, py, pg = sys.argv[1], sys.argv[2], sys.argv[3]; "
    "pg and open(pg, 'w', encoding='utf-8').write(str(os.getpid()) + '\\n'); "
    "env = dict(os.environ); "
    "raw = sys.stdin.buffer.read(); "
    "env.update({str(k): str(v) for k, v in json.loads(raw.decode('utf-8')).items()}) "
    "if raw.strip() else None; "
    "cmd = ([py, '-P', '-u', sc] "
    "if subprocess.run([py, '-P', '-c', ''], stderr=subprocess.DEVNULL).returncode == 0 "
    "else [py, '-u', sc]); "
    "rc = 1\n"
    "try:\n"
    "    rc = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL).returncode\n"
    "finally:\n"
    "    try:\n"
    "        os.unlink(sc)\n"
    "    except OSError:\n"
    "        pass\n"
    "sys.exit(rc)\n"
)


@dataclass(frozen=True, slots=True)
class SSHTarget:
    host: str
    port: int
    user: str
    private_key_pem: str
    known_hosts: str | None
    remote_root: str
    python_bin: str = "python3"


def validate_session_name(name: str) -> str:
    cleaned = name.strip()
    if not _SAFE_SESSION_RE.match(cleaned):
        raise ValueError(f"Invalid session name: {name!r}")
    return cleaned


def validate_remote_root(root: str) -> str:
    cleaned = root.strip()
    if not _SAFE_ROOT_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid remote_root path: {root!r}")
    return cleaned.rstrip("/") or "/workspace/gpu-boats"


def validate_python_bin(python_bin: str) -> str:
    cleaned = python_bin.strip()
    if not _SAFE_BIN_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid python_bin: {python_bin!r}")
    return cleaned


def validate_ssh_user(user: str) -> str:
    cleaned = user.strip()
    if not _SAFE_USER_RE.match(cleaned):
        raise ValueError(f"Invalid ssh_user: {user!r}")
    return cleaned


def validate_cloud_ssh_host(
    host: str,
    *,
    allowed_domain_suffixes: tuple[str, ...] = (),
) -> str:
    """Validate cloud SSH proxy host/IP and block loopback, private RFC1918, and 169.254."""
    cleaned = host.strip().lower().rstrip(".")
    if not cleaned:
        raise ValueError("Cloud SSH host cannot be empty")
    try:
        ip_obj = ipaddress.ip_address(cleaned)
    except ValueError:
        if not _SAFE_HOST_RE.match(cleaned):
            raise ValueError(f"Invalid cloud SSH hostname: {host!r}") from None
        if allowed_domain_suffixes and not any(
            cleaned == sfx.lstrip(".") or cleaned.endswith(sfx)
            for sfx in allowed_domain_suffixes
        ):
            raise ValueError(
                f"Cloud SSH host {host!r} is not within allowed domains {allowed_domain_suffixes}"
            ) from None
        return cleaned

    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        raise ValueError(f"Blocked non-public cloud SSH IP address: {host!r}")
    return str(ip_obj)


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


def map_remote_path(
    session_dir: str, remote_path: str, *, allow_exec_dir: bool = False
) -> str:
    """Map /content/<rel> or relative paths strictly inside session_dir."""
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


def remote_file_size_check_cmd(remote_abs_path: str) -> str:
    """Return a POSIX-portable command that prints the byte size of remote_abs_path."""
    return f"sh -c 'wc -c < \"$1\"' _ {shlex.quote(remote_abs_path)}"


def parse_remote_byte_size(stdout: str) -> int | None:
    """Parse integer byte count emitted by remote_file_size_check_cmd."""
    tok = stdout.strip().split()
    if not tok:
        return None
    try:
        size = int(tok[-1])
        return size if size >= 0 else None
    except ValueError:
        return None


def enforce_local_file_max_bytes(local_path: Path, max_bytes: int | None) -> int | None:
    """Sync helper: if local_path exceeds max_bytes, unlink it and return actual byte size."""
    if max_bytes is None or not local_path.exists():
        return None
    actual = local_path.stat().st_size
    if actual > max_bytes:
        local_path.unlink(missing_ok=True)
        return actual
    return None


def build_stdin_env_runner_cmd(
    *,
    session_dir: str,
    remote_script_abs: str,
    python_bin: str,
    env_vars: dict[str, str] | None,
    pgid_file: str | None = None,
    use_setsid: bool = False,
) -> tuple[str, bytes, list[str]]:
    """Build remote execution command passing env_vars via stdin JSON, never argv (Pi P1-5)."""
    payload_env: dict[str, str] = {}
    secret_vals: list[str] = []
    for k, v in (env_vars or {}).items():
        if not _SAFE_ENV_KEY_RE.match(k):
            raise ValueError(f"Invalid env_var key for remote execution: {k!r}")
        if k in _BLOCKED_EXEC_ENV_KEYS:
            continue
        payload_env[k] = v
        if len(v) >= 6:
            secret_vals.append(v)
    payload_env["GPUBOATS_WORKDIR"] = session_dir
    payload_env["PYTHONSAFEPATH"] = "1"

    stdin_bytes = json.dumps(payload_env, ensure_ascii=False).encode("utf-8")
    py_q = shlex.quote(python_bin)
    sc_q = shlex.quote(remote_script_abs)
    pg_q = shlex.quote(pgid_file or "")
    code_q = shlex.quote(_STDIN_ENV_RUNNER_CODE)
    runner = f"{py_q} -c {code_q} {sc_q} {py_q} {pg_q}"
    if use_setsid:
        runner = f"setsid {runner}"
    prefix = ""
    if pgid_file:
        pgid_dir = pgid_file.rsplit("/", 1)[0]
        prefix = f"mkdir -p {shlex.quote(pgid_dir)} && chmod 700 {shlex.quote(pgid_dir)} && "
    remote_cmd = f"{prefix}cd {shlex.quote(session_dir)} && {runner}"
    return remote_cmd, stdin_bytes, secret_vals


def format_scp_host(host: str) -> str:
    try:
        ip_obj = ipaddress.ip_address(host)
        return f"[{host}]" if ip_obj.version == 6 else host
    except ValueError:
        return host


def _build_ssh_base_args(
    ssh_bin: str,
    target: SSHTarget,
    key_path: Path,
    kh_path: Path,
) -> list[str]:
    strict_mode = "yes" if target.known_hosts else "accept-new"
    return [
        ssh_bin,
        "-F",
        "/dev/null",
        "-o",
        "BatchMode=yes",
        "-o",
        "GlobalKnownHostsFile=/dev/null",
        "-o",
        f"StrictHostKeyChecking={strict_mode}",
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
        str(target.port),
        f"{target.user}@{target.host}",
    ]


def _build_scp_base_args(
    scp_bin: str,
    target: SSHTarget,
    key_path: Path,
    kh_path: Path,
) -> list[str]:
    strict_mode = "yes" if target.known_hosts else "accept-new"
    return [
        scp_bin,
        "-B",
        "-F",
        "/dev/null",
        "-o",
        "GlobalKnownHostsFile=/dev/null",
        "-o",
        f"StrictHostKeyChecking={strict_mode}",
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
        str(target.port),
    ]


async def ssh_probe_ready(
    vault: CredentialVault,
    log_dir: Path,
    account_id: str,
    target: SSHTarget,
    *,
    session_dir: str,
    job_id: str,
    ssh_bin: str = "ssh",
    sanitizer: LogSanitizer | None = None,
    timeout_seconds: int = 20,
    cancel_event: asyncio.Event | None = None,
    tofu_known_hosts: Path | None = None,
) -> ExecResult:
    """Verify SSH connectivity and prepare isolated session directory."""
    san = sanitizer or LogSanitizer([target.private_key_pem])
    secret_files: dict[str, bytes] = {
        "id_key": target.private_key_pem.encode("utf-8"),
    }
    if target.known_hosts is not None or tofu_known_hosts is None:
        secret_files["known_hosts"] = (target.known_hosts or "").encode("utf-8")
    remote_cmd = f"mkdir -p {shlex.quote(session_dir)} && echo GPUBOATS_SSH_READY"
    async with vault.unseal_secret_files(account_id, secret_files) as paths:
        kh = (
            paths["known_hosts"]
            if target.known_hosts is not None or tofu_known_hosts is None
            else tofu_known_hosts
        )
        argv = [*_build_ssh_base_args(ssh_bin, target, paths["id_key"], kh), remote_cmd]
        return await run_sanitized_subprocess(
            argv,
            sanitizer=san,
            log_dir=log_dir,
            job_id=job_id,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
        )


async def scp_upload_file(
    vault: CredentialVault,
    log_dir: Path,
    account_id: str,
    target: SSHTarget,
    *,
    session_dir: str,
    local_path: Path,
    remote_path: str,
    job_id: str,
    ssh_bin: str = "ssh",
    scp_bin: str = "scp",
    sanitizer: LogSanitizer | None = None,
    timeout_seconds: int = 180,
    tofu_known_hosts: Path | None = None,
    _allow_exec_dir: bool = False,
) -> ExecResult:
    """Create parent directory and upload a file strictly inside session_dir."""
    dest = map_remote_path(session_dir, remote_path, allow_exec_dir=_allow_exec_dir)
    parent = dest.rsplit("/", 1)[0]
    mkdir_cmd = f"mkdir -p {shlex.quote(parent)}"
    if _allow_exec_dir:
        mkdir_cmd += f" && chmod 700 {shlex.quote(parent)}"
    san = sanitizer or LogSanitizer([target.private_key_pem])
    secret_files: dict[str, bytes] = {
        "id_key": target.private_key_pem.encode("utf-8"),
    }
    if target.known_hosts is not None or tofu_known_hosts is None:
        secret_files["known_hosts"] = (target.known_hosts or "").encode("utf-8")
    async with vault.unseal_secret_files(account_id, secret_files) as paths:
        kh = (
            paths["known_hosts"]
            if target.known_hosts is not None or tofu_known_hosts is None
            else tofu_known_hosts
        )
        mkdir_argv = [
            *_build_ssh_base_args(ssh_bin, target, paths["id_key"], kh),
            mkdir_cmd,
        ]
        mk_res = await run_sanitized_subprocess(
            mkdir_argv,
            sanitizer=san,
            log_dir=log_dir,
            job_id=job_id,
            timeout_seconds=30,
        )
        if mk_res.returncode != 0:
            return mk_res
        scp_argv = [
            *_build_scp_base_args(scp_bin, target, paths["id_key"], kh),
            "--",
            str(local_path),
            f"{target.user}@{format_scp_host(target.host)}:{dest}",
        ]
        return await run_sanitized_subprocess(
            scp_argv,
            sanitizer=san,
            log_dir=log_dir,
            job_id=job_id,
            timeout_seconds=timeout_seconds,
        )


async def scp_download_file(
    vault: CredentialVault,
    log_dir: Path,
    account_id: str,
    target: SSHTarget,
    *,
    session_dir: str,
    remote_path: str,
    local_path: Path,
    job_id: str,
    ssh_bin: str = "ssh",
    scp_bin: str = "scp",
    sanitizer: LogSanitizer | None = None,
    timeout_seconds: int = 180,
    tofu_known_hosts: Path | None = None,
    max_bytes: int | None = None,
) -> ExecResult:
    """Download a file from inside session_dir to local_path with pre-download size cap."""
    src = map_remote_path(session_dir, remote_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    san = sanitizer or LogSanitizer([target.private_key_pem])
    secret_files: dict[str, bytes] = {
        "id_key": target.private_key_pem.encode("utf-8"),
    }
    if target.known_hosts is not None or tofu_known_hosts is None:
        secret_files["known_hosts"] = (target.known_hosts or "").encode("utf-8")
    async with vault.unseal_secret_files(account_id, secret_files) as paths:
        kh = (
            paths["known_hosts"]
            if target.known_hosts is not None or tofu_known_hosts is None
            else tofu_known_hosts
        )
        if max_bytes is not None:
            size_argv = [
                *_build_ssh_base_args(ssh_bin, target, paths["id_key"], kh),
                remote_file_size_check_cmd(src),
            ]
            sz_res = await run_sanitized_subprocess(
                size_argv,
                sanitizer=san,
                log_dir=log_dir,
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
        scp_argv = [
            *_build_scp_base_args(scp_bin, target, paths["id_key"], kh),
            "--",
            f"{target.user}@{format_scp_host(target.host)}:{src}",
            str(local_path),
        ]
        res = await run_sanitized_subprocess(
            scp_argv,
            sanitizer=san,
            log_dir=log_dir,
            job_id=job_id,
            timeout_seconds=timeout_seconds,
        )
        oversized = await asyncio.to_thread(enforce_local_file_max_bytes, local_path, max_bytes)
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


async def ssh_execute_script(
    vault: CredentialVault,
    log_dir: Path,
    account_id: str,
    target: SSHTarget,
    *,
    session_dir: str,
    local_script: Path,
    job_id: str,
    env_vars: dict[str, str] | None = None,
    timeout_seconds: int = 300,
    cancel_event: asyncio.Event | None = None,
    ssh_bin: str = "ssh",
    scp_bin: str = "scp",
    sanitizer: LogSanitizer | None = None,
    tofu_known_hosts: Path | None = None,
) -> ExecResult:
    """Upload a script into isolated .gb_exec/ dir and run it with strictly escaped env_vars."""
    san = sanitizer or LogSanitizer([target.private_key_pem])
    inv_id = secrets.token_hex(6)
    remote_script_rel = f".gb_exec/run-{inv_id}.py"
    remote_script_abs = f"{session_dir}/{remote_script_rel}"
    up_res = await scp_upload_file(
        vault,
        log_dir,
        account_id,
        target,
        session_dir=session_dir,
        local_path=local_script,
        remote_path=remote_script_rel,
        job_id=job_id,
        ssh_bin=ssh_bin,
        scp_bin=scp_bin,
        sanitizer=san,
        timeout_seconds=60,
        tofu_known_hosts=tofu_known_hosts,
        _allow_exec_dir=True,
    )
    if up_res.returncode != 0:
        return up_res

    remote_cmd, env_stdin, secret_vals = build_stdin_env_runner_cmd(
        session_dir=session_dir,
        remote_script_abs=remote_script_abs,
        python_bin=target.python_bin,
        env_vars=env_vars,
    )
    secret_files: dict[str, bytes] = {
        "id_key": target.private_key_pem.encode("utf-8"),
    }
    if target.known_hosts is not None or tofu_known_hosts is None:
        secret_files["known_hosts"] = (target.known_hosts or "").encode("utf-8")
    async with vault.unseal_secret_files(account_id, secret_files) as paths:
        kh = (
            paths["known_hosts"]
            if target.known_hosts is not None or tofu_known_hosts is None
            else tofu_known_hosts
        )
        argv = [*_build_ssh_base_args(ssh_bin, target, paths["id_key"], kh), remote_cmd]
        return await run_sanitized_subprocess(
            argv,
            sanitizer=san,
            log_dir=log_dir,
            job_id=job_id,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
            stdin_bytes=env_stdin,
            extra_secrets=secret_vals,
        )

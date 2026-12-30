"""Google Colab Provider wrapping google-colab-cli 0.8.1."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import secrets
import shutil
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx
from cryptography.exceptions import InvalidTag

from gpu_boats.providers._exec import run_sanitized_subprocess
from gpu_boats.providers._ssh_transport import (
    enforce_local_file_max_bytes,
    parse_remote_byte_size,
)
from gpu_boats.providers.base import (
    ExecResult,
    PreCreateValidationError,
    ProviderAbuseGuardError,
    ProviderCapabilities,
    ProviderCapacityError,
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
from gpu_boats.security import CredentialVault, LogSanitizer, proxy_secret_tokens

logger = logging.getLogger(__name__)

_SAFE_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SAFE_SESSION_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SAFE_ENDPOINT_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]*-[a-zA-Z0-9-]+$")
_SAFE_REMOTE_SEG_RE = re.compile(r"^[A-Za-z0-9._@+-]{1,255}$")
_HTTP_AUTH_STATUS_RE = re.compile(
    r"(?:http(?:/[0-9.]+)?\s+|status(?:\s+code)?[\s:=]+|\berror\s+)(?:401|403)\b"
    r"|(?<![0-9a-fA-F_-])(?:401|403)(?![0-9a-fA-F_-])",
    re.IGNORECASE,
)
_COLAB_OUTCOME_5_RE = re.compile(
    r'"outcome"\s*:\s*5\b|suspected abusive|account has been blocked',
    re.IGNORECASE,
)
_HTTP_503_RE = re.compile(
    r"(?:http(?:/[0-9.]+)?\s+|status(?:\s+code)?[\s:=]+|\berror\s+)503\b|service unavailable",
    re.IGNORECASE,
)
_HTTP_412_RE = re.compile(
    r"(?:http(?:/[0-9.]+)?\s+|status(?:\s+code)?[\s:=]+|\berror\s+)412\b"
    r"|toomanyassignmentserror|too many assignments|precondition failed",
    re.IGNORECASE,
)
_COLAB_LOG_DELTA_MAX_BYTES = 65_536
_COLAB_FAST_503_THRESHOLD_SECONDS = 3.0
_COLAB_FAST_503_TRIP_COUNT = 2
_COLAB_MAX_POOLED_KERNELS = 4
_COLAB_EVICTED_HISTORY_MAX = 64
_SAFE_KERNEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SAFE_COLAB_RUNTIME_HOST_SUFFIXES = (
    ".colab.dev",
    ".googleusercontent.com",
    ".google.com",
)
_COLAB_ALLOWED_ACCELERATORS = frozenset(
    {"CPU", "T4", "L4", "G4", "A100", "H100", "V5E1", "V6E1"}
)
# Colab GPUs that only exist in a single unified high-memory machine shape:
# google-colab-cli 0.8.1 only strips `shape=hm` for {L4, V5E1, V6E1}, so passing
# `--high-mem` with G4 or H100 sends `shape=hm` and triggers HTTP 400 rejection.
_COLAB_SINGLE_SHAPE_GPUS = frozenset({"L4", "G4", "H100"})
# Upstream google-colab-cli 0.8.1 (execution.py:293-305) raises before its
# `finally: runtime.stop()` block when the initial Jupyter WebSocket drops,
# leaking non-daemon jupyter_kernel_client threads so Python hangs at exit.
_COLAB_FATAL_STDERR_HANG_PATTERNS = (
    "RuntimeError: Connection was lost.",
    "Kernel dead before the code finished.",
    "Kernel restarting before the code finished.",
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


def _validate_colab_remote_path(remote_path: str) -> str:
    cleaned = remote_path.strip()
    if not cleaned or "\x00" in cleaned or cleaned.startswith("-"):
        raise ValueError(f"Invalid Colab remote path: {remote_path!r}")
    is_abs = cleaned.startswith("/")
    rel = cleaned.lstrip("/")
    parts = [p for p in rel.split("/") if p]
    if not parts or any(p in {".", ".."} for p in parts):
        raise ValueError(f"Invalid Colab remote path: {remote_path!r}")
    if any(not _SAFE_REMOTE_SEG_RE.match(p) or p.startswith("-") for p in parts):
        raise ValueError(f"Unsafe characters in Colab remote path: {remote_path!r}")
    return f"/{'/'.join(parts)}" if is_abs else "/".join(parts)


def _write_ephemeral_colab_script(run_root: Path, prefix: str, source: str) -> Path:
    run_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(run_root, 0o700)
    tmp_path = run_root / f"{prefix}-{secrets.token_hex(8)}.py"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(source)
    except Exception:
        _wipe_colab_wrapper(tmp_path)
        raise
    return tmp_path


def _write_colab_env_wrapper(
    run_root: Path, local_script: Path, clean_env: dict[str, str]
) -> Path:
    orig_src = local_script.read_text(encoding="utf-8")
    env_json = json.dumps(clean_env, ensure_ascii=False)
    wrapper_src = (
        "import json as _gb_json, os as _gb_os\n"
        f"_gb_os.environ.update(_gb_json.loads({env_json!r}))\n"
        "del _gb_json, _gb_os\n"
        f"_gb_src = {orig_src!r}\n"
        "try:\n"
        f"    exec(compile(_gb_src, {local_script.name!r}, 'exec'), "
        f"{{'__name__': '__main__', '__file__': {local_script.name!r}}})\n"
        "finally:\n"
        "    del _gb_src\n"
    )
    return _write_ephemeral_colab_script(run_root, "colab-exec", wrapper_src)


def _write_colab_stat_probe(run_root: Path, remote_path: str) -> Path:
    probe_src = (
        "import os, sys\n"
        f"_p = {remote_path!r}\n"
        "if not os.path.isfile(_p):\n"
        "    sys.exit(2)\n"
        "print(os.path.getsize(_p), flush=True)\n"
    )
    return _write_ephemeral_colab_script(run_root, "colab-stat", probe_src)


def _wipe_colab_wrapper(tmp_wrapper: Path) -> None:
    if not tmp_wrapper.exists():
        return
    with contextlib.suppress(OSError):
        size = tmp_wrapper.stat().st_size
        if size > 0:
            with tmp_wrapper.open("r+b") as fp:
                fp.write(b"\x00" * size)
                fp.flush()
    with contextlib.suppress(OSError):
        tmp_wrapper.unlink(missing_ok=True)


class ColabProviderError(RuntimeError):
    """Raised on non-zero or unparseable google-colab-cli invocations."""


def _is_transient_colab_ws_error(res: ExecResult) -> bool:
    """True when google-colab-cli hit a transient WebSocket drop (often SIGTERM=-15)."""
    if res.cancelled or res.returncode == 0:
        return False
    stderr = res.stderr or ""
    return res.returncode == -15 or any(
        pat in stderr for pat in _COLAB_FATAL_STDERR_HANG_PATTERNS
    )


def _is_pre_script_colab_ws_handshake_error(res: ExecResult) -> bool:
    """True when google-colab-cli dropped its Jupyter WebSocket during built-in `/content`
    setup before executing the user's `--file` script (100% idempotent to retry)."""
    if res.cancelled or res.returncode == 0 or (res.stdout or "").strip():
        return False
    stderr = res.stderr or ""
    if not any(pat in stderr for pat in _COLAB_FATAL_STDERR_HANG_PATTERNS):
        return False
    return (
        "execution.py" in stderr
        and "os.makedirs('/content'" in stderr
        and "os.chdir('/content')" in stderr
    )


def _is_colab_auth_or_session_lost_error(res: ExecResult) -> bool:
    if res.returncode == 0:
        return False
    combined = f"{res.stdout or ''}\n{res.stderr or ''}".lower()
    return (
        "appears to be lost (404/401)" in combined
        or "401 client error" in combined
        or "403 client error" in combined
        or "404 client error" in combined
        or ("session '" in combined and "' not found" in combined)
    )


def _is_colab_kernel_transport_error(res: ExecResult) -> bool:
    """True when a colab exec call ended due to kernel/WebSocket/HTTP transport failure
    (meaning the leased Jupyter kernel may be dead, wedged, or mid-execution)."""
    if res.cancelled or res.timed_out:
        return True
    if res.returncode == 0:
        return False
    if res.returncode == -15:
        return True
    combined = f"{res.stdout or ''}\n{res.stderr or ''}"
    low = combined.lower()
    if any(pat in combined for pat in _COLAB_FATAL_STDERR_HANG_PATTERNS):
        return True
    return any(
        tok in low
        for tok in (
            "appears to be lost (404/401)",
            "kernel does not exist",
            "404 client error",
            "401 client error",
            "403 client error",
            "500 server error",
            "502 server error",
            "503 server error",
            "504 server error",
            "readtimeout",
            "connecttimeout",
            "connectionerror",
            "httperror:",
            "timeout waiting for ",
        )
    )


def _is_stale_pooled_kernel_error(res: ExecResult, *, saw_stream_output: bool = False) -> bool:
    """True when a leased pooled kernel failed before executing any user script output."""
    if res.cancelled or res.returncode == 0 or saw_stream_output:
        return False
    stdout = (res.stdout or "").strip()
    if stdout and "appears to be lost (404/401)" not in stdout.lower():
        return False
    combined = f"{stdout}\n{res.stderr or ''}"
    low = combined.lower()
    if any(pat in combined for pat in _COLAB_FATAL_STDERR_HANG_PATTERNS):
        return True
    return any(
        tok in low
        for tok in (
            "appears to be lost (404/401)",
            "404 client error",
            "401 client error",
            "kernel does not exist",
            "readtimeout",
            "connecttimeout",
        )
    )


def _is_safe_colab_runtime_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.lower().rstrip(".")
    return any(host == s.lstrip(".") or host.endswith(s) for s in _SAFE_COLAB_RUNTIME_HOST_SUFFIXES)


def _extract_session_arg(args: list[str]) -> str | None:
    for idx, arg in enumerate(args):
        if arg == "--session" and idx + 1 < len(args):
            cand = args[idx + 1].strip()
            return cand or None
        if arg.startswith("--session="):
            cand = arg.split("=", 1)[1].strip()
            return cand or None
    return None


def _valid_kernel_id(val: object) -> str | None:
    if isinstance(val, str):
        s = val.strip()
        if s and _SAFE_KERNEL_ID_RE.match(s):
            return s
    return None


@dataclass(frozen=True, slots=True)
class _PooledKernel:
    kernel_id: str
    session_id: str | None = None
    endpoint: str | None = None


@dataclass(frozen=True, slots=True)
class _CachedRuntimeProxy:
    endpoint: str
    url: str
    token: str
    token_expires_at: str | None = None


def normalize_colab_hardware(hardware: str) -> str:
    """Normalize Colab `Hardware:` display text into a canonical GPU.Boats accelerator."""
    raw = hardware.strip().upper()
    if raw in _COLAB_ALLOWED_ACCELERATORS:
        return raw
    for token in ("H100", "A100", "G4", "L4", "T4", "V6E1", "V5E1", "CPU"):
        if re.search(rf"(?<![A-Z0-9]){token}(?![A-Z0-9])", raw):
            return token
    if "BLACKWELL" in raw or "PRO 6000" in raw or "PRO6000" in raw:
        return "G4"
    return raw or "CPU"


def is_colab_high_mem_shape(shape: str) -> bool:
    low = shape.strip().lower()
    return "high" in low or low == "hm"


def _read_colab_log_delta(log_path: Path, prev_offset: int) -> str:
    """Read bounded newly appended bytes from colab.log for outcome:5 sniffing."""
    try:
        if not log_path.is_file():
            return ""
        cur_size = log_path.stat().st_size
        if cur_size <= 0:
            return ""
        start = prev_offset if 0 <= prev_offset <= cur_size else 0
        to_read = min(_COLAB_LOG_DELTA_MAX_BYTES, cur_size - start)
        if to_read <= 0:
            return ""
        with log_path.open("rb") as fp:
            fp.seek(start)
            data = fp.read(to_read)
        return data.decode("utf-8", errors="replace")
    except OSError:
        return ""


def _write_sessions_json_entry(
    sessions_path: Path,
    *,
    session_name: str,
    entry: dict[str, object] | None,
    expected_endpoint: str | None = None,
) -> None:
    """Atomically add or remove a single session alias in colab-cli sessions.json.

    Caller MUST hold `vault.account_lock(account_id)` so no colab CLI process or concurrent
    reader/writer touches `sessions.json` while this runs. Refuses to clobber an unreadable
    or corrupt `sessions.json` file (only initializes `{}` when the file is absent).
    """
    sessions_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    data: dict[str, object]
    if sessions_path.exists():
        try:
            loaded = json.loads(sessions_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ColabProviderError(
                f"Refusing to overwrite unreadable/corrupt sessions.json ({sessions_path}): {exc}"
            ) from exc
        if not isinstance(loaded, dict):
            raise ColabProviderError(
                f"Refusing to overwrite unexpected non-object sessions.json ({sessions_path})"
            )
        data = loaded
    else:
        data = {}

    if entry is None:
        existing = data.get(session_name)
        if isinstance(existing, dict):
            stored_ep = existing.get("endpoint")
            if expected_endpoint is None or stored_ep == expected_endpoint:
                data.pop(session_name, None)
        elif expected_endpoint is None:
            data.pop(session_name, None)
    else:
        data[session_name] = entry

    payload = json.dumps(data, indent=2).encode("utf-8")
    tmp_path = sessions_path.with_name(f".{sessions_path.name}.{secrets.token_hex(6)}.tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, sessions_path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    with contextlib.suppress(OSError):
        os.chmod(sessions_path, 0o600)


def _read_session_entry_sync(
    sessions_path: Path, session_name: str
) -> dict[str, object] | None:
    if not sessions_path.is_file():
        return None
    with contextlib.suppress(OSError, json.JSONDecodeError):
        loaded = json.loads(sessions_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            cand = loaded.get(session_name)
            if isinstance(cand, dict):
                return cand
    return None


def _patch_persistent_session_metadata(
    sessions_path: Path,
    *,
    session_name: str,
    expected_endpoint: str | None,
    url: str | None = None,
    kernel_id: str | None = None,
    session_id: str | None = None,
    set_kernel_if_missing: bool = False,
    clear_kernel_id: str | None = None,
) -> None:
    """Atomically sync non-secret session metadata (kernel_id/session_id/url) to disk.

    Never writes runtime proxy tokens to persistent disk. Caller MUST hold
    `vault.account_lock(account_id)`.
    """
    if not sessions_path.is_file():
        return
    try:
        loaded = json.loads(sessions_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(loaded, dict):
        return
    entry = loaded.get(session_name)
    if not isinstance(entry, dict):
        return
    stored_ep = entry.get("endpoint")
    if expected_endpoint and stored_ep != expected_endpoint:
        return
    changed = False
    if url and not entry.get("url"):
        entry["url"] = url
        changed = True
    if clear_kernel_id is not None and entry.get("kernel_id") == clear_kernel_id:
        entry["kernel_id"] = None
        entry["session_id"] = None
        changed = True
    if set_kernel_if_missing and kernel_id and not entry.get("kernel_id"):
        entry["kernel_id"] = kernel_id
        if session_id:
            entry["session_id"] = session_id
        changed = True
    if not changed:
        return
    payload = json.dumps(loaded, indent=2).encode("utf-8")
    tmp_path = sessions_path.with_name(f".{sessions_path.name}.{secrets.token_hex(6)}.tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, sessions_path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    with contextlib.suppress(OSError):
        os.chmod(sessions_path, 0o600)


class ColabProvider:
    """Adapter for official google-colab-cli 0.8.1 with isolated encrypted credentials."""

    def __init__(
        self,
        vault: CredentialVault,
        log_dir: Path,
        colab_bin: str = "colab",
        *,
        fast_503_threshold_seconds: float = _COLAB_FAST_503_THRESHOLD_SECONDS,
        fast_503_trip_count: int = _COLAB_FAST_503_TRIP_COUNT,
        assign_gate: (
            Callable[[str, str, str | None, asyncio.Event | None], Awaitable[None]] | None
        ) = None,
        max_pooled_kernels: int = _COLAB_MAX_POOLED_KERNELS,
        kernel_shutdown_fn: (
            Callable[[str, str, str, str | None], Awaitable[None]] | None
        ) = None,
    ) -> None:
        self.vault = vault
        self.log_dir = log_dir
        self.colab_bin = colab_bin
        self._fast_503_threshold_seconds = max(0.0, float(fast_503_threshold_seconds))
        self._fast_503_trip_count = max(1, int(fast_503_trip_count))
        self._fast_503_counts: dict[str, int] = {}
        self._last_alloc_telemetry: dict[str, tuple[str, float]] = {}
        self._assign_gate = assign_gate
        self._exec_handshake_retry_base_seconds: float = 1.0
        self._max_pooled_kernels = max(1, int(max_pooled_kernels))
        self._kernel_shutdown_fn = kernel_shutdown_fn
        self._idle_kernels: dict[tuple[str, str], deque[_PooledKernel]] = {}
        self._leased_kernels: dict[tuple[str, str], set[str]] = {}
        self._known_kernels: dict[tuple[str, str], set[str]] = {}
        self._evicted_kernels: dict[tuple[str, str], deque[str]] = {}
        self._session_proxy_cache: dict[tuple[str, str], _CachedRuntimeProxy] = {}

    def _mark_kernel_evicted(self, key: tuple[str, str], kernel_id: str) -> None:
        dq = self._evicted_kernels.setdefault(key, deque(maxlen=_COLAB_EVICTED_HISTORY_MAX))
        if kernel_id not in dq:
            dq.append(kernel_id)
        known = self._known_kernels.get(key)
        if known is not None:
            known.discard(kernel_id)

    def _prepare_concurrent_session_snapshot(
        self,
        account_id: str,
        session_name: str,
        snap_sessions: Path,
        *,
        lease_kernel: bool,
    ) -> tuple[_PooledKernel | None, list[str]]:
        """Inject cached runtime proxy info and an exclusively leased kernel into tmpfs."""
        if not snap_sessions.is_file():
            return (None, [])
        try:
            loaded = json.loads(snap_sessions.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return (None, [])
        if not isinstance(loaded, dict):
            return (None, [])
        entry = loaded.get(session_name)
        if not isinstance(entry, dict):
            return (None, [])

        key = (account_id, session_name)
        raw_ep = entry.get("endpoint")
        endpoint = raw_ep.strip() if isinstance(raw_ep, str) and raw_ep.strip() else None
        changed = False
        extra_secret_tokens: list[str] = []

        # 1. Inject in-memory runtime proxy cache into ephemeral tmpfs snapshot
        cached_proxy = self._session_proxy_cache.get(key)
        if (
            cached_proxy is not None
            and (endpoint is None or cached_proxy.endpoint == endpoint)
            and cached_proxy.token
            and cached_proxy.url
        ):
            snap_tok = entry.get("token")
            snap_exp = entry.get("token_expires_at")
            should_inject_proxy = (
                not isinstance(snap_tok, str)
                or not snap_tok
                or not snap_exp
                or (
                    cached_proxy.token_expires_at is not None
                    and isinstance(snap_exp, str)
                    and cached_proxy.token_expires_at > snap_exp
                )
            )
            if should_inject_proxy:
                entry["token"] = cached_proxy.token
                entry["url"] = cached_proxy.url
                entry["token_expires_at"] = cached_proxy.token_expires_at
                changed = True
            extra_secret_tokens.append(cached_proxy.token)
        elif isinstance(entry.get("token"), str) and entry["token"]:
            extra_secret_tokens.append(entry["token"])

        # 2. Lease an idle pooled kernel exclusively for `colab exec` (never share a busy kernel)
        leased: _PooledKernel | None = None
        if lease_kernel:
            leased_set = self._leased_kernels.setdefault(key, set())
            known_set = self._known_kernels.setdefault(key, set())
            evicted = self._evicted_kernels.get(key)
            idle_dq = self._idle_kernels.get(key)
            if idle_dq:
                while idle_dq:
                    cand = idle_dq.popleft()
                    if endpoint and cand.endpoint and cand.endpoint != endpoint:
                        continue
                    if cand.kernel_id in leased_set:
                        continue
                    if evicted is not None and cand.kernel_id in evicted:
                        continue
                    leased = cand
                    break
            if leased is None:
                disk_kid = _valid_kernel_id(entry.get("kernel_id"))
                disk_sid = entry.get("session_id")
                if (
                    disk_kid is not None
                    and disk_kid not in leased_set
                    and (evicted is None or disk_kid not in evicted)
                ):
                    leased = _PooledKernel(
                        kernel_id=disk_kid,
                        session_id=disk_sid if isinstance(disk_sid, str) else None,
                        endpoint=endpoint,
                    )
            if leased is not None:
                leased_set.add(leased.kernel_id)
                known_set.add(leased.kernel_id)
                if entry.get("kernel_id") != leased.kernel_id:
                    entry["kernel_id"] = leased.kernel_id
                    changed = True
                if leased.session_id and entry.get("session_id") != leased.session_id:
                    entry["session_id"] = leased.session_id
                    changed = True
            else:
                # Concurrent call with no idle pooled kernel: force fresh kernel_id=None
                # so it never blocks behind an active streaming cell in a leased kernel.
                if entry.get("kernel_id") is not None or entry.get("session_id") is not None:
                    entry["kernel_id"] = None
                    entry["session_id"] = None
                    changed = True

        if changed:
            payload = json.dumps(loaded, indent=2).encode("utf-8")
            fd = os.open(snap_sessions, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, payload)
            finally:
                os.close(fd)
        return (leased, extra_secret_tokens)

    async def _shutdown_remote_kernel(
        self,
        base_url: str,
        runtime_token: str,
        kernel_id: str,
        *,
        egress_proxy: str | None = None,
    ) -> None:
        """Best-effort DELETE /api/kernels/{id} to prevent Colab VM kernel/RAM exhaustion."""
        valid_kid = _valid_kernel_id(kernel_id)
        if valid_kid is None or not runtime_token or not base_url:
            return
        if self._kernel_shutdown_fn is not None:
            with contextlib.suppress(Exception):
                await self._kernel_shutdown_fn(base_url, runtime_token, valid_kid, egress_proxy)
            return
        if not _is_safe_colab_runtime_url(base_url):
            return
        target = f"{base_url.rstrip('/')}/api/kernels/{valid_kid}"
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {runtime_token}",
            "X-Colab-Runtime-Proxy-Token": runtime_token,
            "X-Colab-Client-Agent": "colab-cli",
        }
        with contextlib.suppress(Exception):
            async with httpx.AsyncClient(timeout=5.0, proxy=egress_proxy) as client:
                resp = await client.delete(target, headers=headers)
                if resp.status_code not in (200, 204, 404):
                    logger.warning(
                        "Colab kernel shutdown DELETE returned HTTP %d for kernel %s",
                        resp.status_code,
                        valid_kid[:16],
                    )

    async def _harvest_concurrent_session_snapshot(
        self,
        account_id: str,
        session_name: str,
        snap_sessions: Path,
        *,
        leased_kernel: _PooledKernel | None,
        res: ExecResult | None,
        lease_kernel: bool,
        egress_proxy: str | None,
    ) -> None:
        """Harvest refreshed proxy token & recycle/evict/cap pooled Jupyter kernels."""
        key = (account_id, session_name)
        leased_set = self._leased_kernels.get(key)
        if leased_set is not None and leased_kernel is not None:
            leased_set.discard(leased_kernel.kernel_id)

        snap_entry = _read_session_entry_sync(snap_sessions, session_name)

        endpoint: str | None = leased_kernel.endpoint if leased_kernel is not None else None
        snap_url: str | None = None
        snap_tok: str | None = None
        snap_exp: str | None = None
        observed_kid: str | None = None
        observed_sid: str | None = None
        if snap_entry is not None:
            raw_ep = snap_entry.get("endpoint")
            if isinstance(raw_ep, str) and raw_ep.strip():
                endpoint = raw_ep.strip()
            raw_url = snap_entry.get("url")
            if isinstance(raw_url, str) and raw_url.strip():
                snap_url = raw_url.strip()
            raw_tok = snap_entry.get("token")
            if isinstance(raw_tok, str) and raw_tok.strip():
                snap_tok = raw_tok.strip()
            raw_exp = snap_entry.get("token_expires_at")
            if isinstance(raw_exp, str) and raw_exp.strip():
                snap_exp = raw_exp.strip()
            observed_kid = _valid_kernel_id(snap_entry.get("kernel_id"))
            raw_sid = snap_entry.get("session_id")
            if isinstance(raw_sid, str) and raw_sid.strip():
                observed_sid = raw_sid.strip()

        # Update or evict in-memory proxy cache
        if res is not None and _is_colab_auth_or_session_lost_error(res):
            self._session_proxy_cache.pop(key, None)
        elif endpoint and snap_url and snap_tok:
            self._session_proxy_cache[key] = _CachedRuntimeProxy(
                endpoint=endpoint,
                url=snap_url,
                token=snap_tok,
                token_expires_at=snap_exp,
            )

        cached_proxy = self._session_proxy_cache.get(key)
        shutdown_url = snap_url or (cached_proxy.url if cached_proxy else None)
        shutdown_tok = snap_tok or (cached_proxy.token if cached_proxy else None)

        if not lease_kernel:
            return

        effective_kid = observed_kid or (leased_kernel.kernel_id if leased_kernel else None)
        effective_sid = observed_sid or (leased_kernel.session_id if leased_kernel else None)
        if effective_kid is None:
            return

        kernel_healthy = res is not None and not _is_colab_kernel_transport_error(res)
        if kernel_healthy:
            self._known_kernels.setdefault(key, set()).add(effective_kid)
            idle_dq = self._idle_kernels.setdefault(key, deque())
            already_pooled = any(k.kernel_id == effective_kid for k in idle_dq)
            if not already_pooled and len(idle_dq) < self._max_pooled_kernels:
                idle_dq.append(
                    _PooledKernel(
                        kernel_id=effective_kid,
                        session_id=effective_sid,
                        endpoint=endpoint,
                    )
                )
                # Persist non-secret primary kernel_id/url once (skip lock if already populated)
                if endpoint:
                    sessions_file = self.vault.account_sessions_file(account_id)
                    with contextlib.suppress(Exception):
                        async with self.vault.account_lock(account_id):
                            await asyncio.to_thread(
                                _patch_persistent_session_metadata,
                                sessions_file,
                                session_name=session_name,
                                expected_endpoint=endpoint,
                                url=snap_url,
                                kernel_id=effective_kid,
                                session_id=effective_sid,
                                set_kernel_if_missing=True,
                            )
            elif not already_pooled:
                # Overflow kernel beyond bounded pool cap: shut down immediately so VM stays lean
                self._mark_kernel_evicted(key, effective_kid)
                sessions_file = self.vault.account_sessions_file(account_id)
                replacement_kid = idle_dq[0].kernel_id if idle_dq else None
                replacement_sid = idle_dq[0].session_id if idle_dq else None
                with contextlib.suppress(Exception):
                    async with self.vault.account_lock(account_id):
                        await asyncio.to_thread(
                            _patch_persistent_session_metadata,
                            sessions_file,
                            session_name=session_name,
                            expected_endpoint=endpoint,
                            kernel_id=replacement_kid,
                            session_id=replacement_sid,
                            set_kernel_if_missing=replacement_kid is not None,
                            clear_kernel_id=effective_kid,
                        )
                if shutdown_url and shutdown_tok:
                    await self._shutdown_remote_kernel(
                        shutdown_url,
                        shutdown_tok,
                        effective_kid,
                        egress_proxy=egress_proxy,
                    )
        else:
            self._mark_kernel_evicted(key, effective_kid)
            # Clear dead kernel_id from persistent sessions.json if it matched
            sessions_file = self.vault.account_sessions_file(account_id)
            with contextlib.suppress(Exception):
                async with self.vault.account_lock(account_id):
                    await asyncio.to_thread(
                        _patch_persistent_session_metadata,
                        sessions_file,
                        session_name=session_name,
                        expected_endpoint=endpoint,
                        clear_kernel_id=effective_kid,
                    )
            is_404_gone = res is not None and (
                "404 client error" in (res.stderr or "").lower()
                or "kernel does not exist" in (res.stderr or "").lower()
            )
            if not is_404_gone and shutdown_url and shutdown_tok:
                await self._shutdown_remote_kernel(
                    shutdown_url,
                    shutdown_tok,
                    effective_kid,
                    egress_proxy=egress_proxy,
                )

    def _clear_session_pool_state(
        self,
        account_id: str,
        session_or_endpoint: str,
    ) -> None:
        direct_key = (account_id, session_or_endpoint)
        keys_to_clear: set[tuple[str, str]] = {direct_key}
        for k, proxy in list(self._session_proxy_cache.items()):
            if k[0] == account_id and proxy.endpoint == session_or_endpoint:
                keys_to_clear.add(k)
        for k, dq in list(self._idle_kernels.items()):
            if k[0] == account_id and any(item.endpoint == session_or_endpoint for item in dq):
                keys_to_clear.add(k)
        for k in keys_to_clear:
            self._idle_kernels.pop(k, None)
            self._leased_kernels.pop(k, None)
            self._known_kernels.pop(k, None)
            self._evicted_kernels.pop(k, None)
            self._session_proxy_cache.pop(k, None)

    @property
    def has_assign_gate(self) -> bool:
        return self._assign_gate is not None

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="colab",
            supports_endpoints=True,
            supports_persistent_background_process=True,
            supports_high_mem=True,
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
        concurrent_env: bool = False,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
        log_stdout_to_disk: bool = True,
        extra_env: dict[str, str] | None = None,
        leased_kernel_out: list[bool] | None = None,
    ) -> ExecResult:
        exe = shutil.which(self.colab_bin) or self.colab_bin
        self.log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.log_dir, 0o700)
        proxy_url = self.vault.load_account_egress_proxy(account_id)
        all_secrets = list(extra_secrets or [])
        if proxy_url:
            all_secrets.extend(proxy_secret_tokens(proxy_url))

        env_ctx = (
            self.vault.isolated_readonly_env(account_id)
            if concurrent_env
            else self.vault.isolated_env(account_id)
        )
        is_alloc = bool(args and args[0] == "new")
        is_exec = bool(args and args[0] == "exec")
        sess_name = _extract_session_arg(args) if concurrent_env else None
        colab_log_path = (
            self.vault.account_home_dir(account_id) / ".config" / "colab-cli" / "colab.log"
        )
        async with env_ctx as (run_dir, env):
            leased_kernel: _PooledKernel | None = None
            snap_sessions = run_dir / "home" / ".config" / "colab-cli" / "sessions.json"
            if concurrent_env and sess_name:
                leased_kernel, cached_tokens = self._prepare_concurrent_session_snapshot(
                    account_id,
                    sess_name,
                    snap_sessions,
                    lease_kernel=is_exec,
                )
                if cached_tokens:
                    all_secrets.extend(cached_tokens)
                if leased_kernel_out is not None:
                    leased_kernel_out[0] = leased_kernel is not None
            sanitizer = LogSanitizer(all_secrets or None)
            if proxy_url:
                env = {
                    **env,
                    "HTTPS_PROXY": proxy_url,
                    "HTTP_PROXY": proxy_url,
                    "ALL_PROXY": proxy_url,
                    "https_proxy": proxy_url,
                    "http_proxy": proxy_url,
                    "all_proxy": proxy_url,
                }
            if extra_env:
                env = {**env, **extra_env}
            prev_offset = 0
            if is_alloc:
                with contextlib.suppress(OSError):
                    if colab_log_path.is_file():
                        prev_offset = colab_log_path.stat().st_size
            t_start = time.monotonic()
            res: ExecResult | None = None
            try:
                res = await run_sanitized_subprocess(
                    [exe, "--auth", "oauth2", *args],
                    sanitizer=sanitizer,
                    log_dir=self.log_dir,
                    job_id=job_id,
                    timeout_seconds=max(1, int(cmd_timeout)),
                    cancel_event=cancel_event,
                    env=env,
                    on_stdout_line=on_stdout_line,
                    log_stdout_to_disk=log_stdout_to_disk,
                    fatal_stderr_patterns=_COLAB_FATAL_STDERR_HANG_PATTERNS,
                )
                if is_alloc:
                    elapsed_s = max(0.0, time.monotonic() - t_start)
                    log_delta = (
                        await asyncio.to_thread(_read_colab_log_delta, colab_log_path, prev_offset)
                        if res.returncode != 0
                        else ""
                    )
                    self._last_alloc_telemetry[account_id] = (log_delta, elapsed_s)
                return res
            finally:
                if concurrent_env and sess_name:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(
                            self._harvest_concurrent_session_snapshot(
                                account_id,
                                sess_name,
                                snap_sessions,
                                leased_kernel=leased_kernel,
                                res=res,
                                lease_kernel=is_exec,
                                egress_proxy=proxy_url,
                            )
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
        high_mem: bool = False,
        fast_fail: bool = False,
        assign_permit: Callable[[str], Awaitable[None]] | None = None,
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
            if high_mem and acc not in _COLAB_SINGLE_SHAPE_GPUS:
                args.append("--high-mem")
        elif acc in ("V5E1", "V6E1"):
            if high_mem:
                raise PreCreateValidationError(
                    f"high_mem is only supported for Colab GPU accelerators, not {acc}"
                )
            args.extend(["--tpu", acc])
        elif high_mem:
            raise PreCreateValidationError(
                f"high_mem is only supported for Colab GPU accelerators, not {acc}"
            )

        # Always disable CLI-internal retries so every POST /tun/m/assign is metered and
        # paced by GPU.Boats anti-abuse guards (even when fast_fail=False).
        _ = fast_fail
        extra_env = {"COLAB_CLI_ASSIGN_RETRIES": "0"}

        async def _acquire_permit() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise PreCreateValidationError("Cancelled before Colab runtime creation")
            if assign_permit is not None:
                await assign_permit(acc)
            elif self._assign_gate is not None:
                await self._assign_gate(account_id, acc, None, cancel_event)

        async def _invoke_assign(cli_args: list[str]) -> tuple[ExecResult, str, float]:
            await _acquire_permit()
            self._last_alloc_telemetry.pop(account_id, None)
            colab_log_path = (
                self.vault.account_home_dir(account_id) / ".config" / "colab-cli" / "colab.log"
            )
            fallback_offset = 0
            with contextlib.suppress(OSError):
                if colab_log_path.is_file():
                    fallback_offset = colab_log_path.stat().st_size
            t_fallback = time.monotonic()
            try:
                cli_res = await self._run_cli(
                    account_id,
                    cli_args,
                    job_id=job_id,
                    cmd_timeout=180.0,
                    cancel_event=cancel_event,
                    extra_env=extra_env,
                )
            except (FileNotFoundError, PermissionError, InvalidTag) as exc:
                raise PreCreateValidationError(
                    f"Colab CLI or vault unavailable before runtime creation: {exc}"
                ) from exc
            telem = self._last_alloc_telemetry.pop(account_id, None)
            if telem is not None:
                return cli_res, telem[0], telem[1]
            # Fallback for unit tests that monkeypatch `_run_cli` directly.
            fb_elapsed = max(0.0, time.monotonic() - t_fallback)
            fb_delta = (
                await asyncio.to_thread(_read_colab_log_delta, colab_log_path, fallback_offset)
                if cli_res.returncode != 0
                else ""
            )
            return cli_res, fb_delta, fb_elapsed

        def _classify_rejection(result: ExecResult) -> tuple[bool, bool, str]:
            err_detail = f"{result.stderr}\n{result.stdout}".strip()
            low = err_detail.lower()
            auth_or_quota = bool(_HTTP_AUTH_STATUS_RE.search(err_detail)) or any(
                tok in low
                for tok in (
                    "unauthorized",
                    "forbidden",
                    "invalid_grant",
                    "auth_expired",
                    "oauth",
                    "insufficient compute units",
                    "out of compute units",
                    "quota exhausted",
                    "0.00 compute units",
                )
            )
            acc_rejected = not auth_or_quota and any(
                tok in low
                for tok in (
                    "backend rejected accelerator",
                    "not have quota or entitlement for this accelerator",
                    "no quota or entitlement for this accelerator",
                    "accelerator not supported",
                    "unsupported accelerator",
                    "try a different one",
                )
            )
            return auth_or_quota, acc_rejected, low

        def _check_fatal_or_fast_503(
            result: ExecResult, log_delta: str, elapsed_s: float
        ) -> None:
            err_text = f"{result.stderr}\n{result.stdout}".strip()
            if _COLAB_OUTCOME_5_RE.search(log_delta) or _COLAB_OUTCOME_5_RE.search(err_text):
                self._fast_503_counts[account_id] = 0
                raise ProviderAbuseGuardError(
                    "Colab anti-abuse block detected (outcome: 5 / suspected abusive); "
                    "halting hunting for this account",
                    reason="outcome_5",
                    confirmed_no_runtime=True,
                )
            if _HTTP_412_RE.search(err_text) or _HTTP_412_RE.search(log_delta):
                self._fast_503_counts[account_id] = 0
                raise ProviderAbuseGuardError(
                    "Colab HTTP 412 TooManyAssignments: active GPU runtime slot cap reached; "
                    "halting hunting",
                    reason="too_many_assignments",
                    confirmed_no_runtime=True,
                )
            is_http_503 = bool(_HTTP_503_RE.search(err_text) or _HTTP_503_RE.search(log_delta))
            if is_http_503:
                if elapsed_s < self._fast_503_threshold_seconds:
                    cnt = self._fast_503_counts.get(account_id, 0) + 1
                    self._fast_503_counts[account_id] = cnt
                    if cnt >= self._fast_503_trip_count:
                        self._fast_503_counts[account_id] = 0
                        raise ProviderAbuseGuardError(
                            f"Colab returned {cnt} consecutive fast HTTP 503 responses "
                            f"(<{self._fast_503_threshold_seconds:.1f}s, latest {elapsed_s:.2f}s); "
                            "triggering anti-abuse circuit breaker",
                            reason="fast_503",
                            confirmed_no_runtime=True,
                        )
                else:
                    self._fast_503_counts[account_id] = 0
            else:
                # Reset consecutive fast-503 streak on any non-503 outcome.
                self._fast_503_counts[account_id] = 0

        res, log_delta, elapsed_s = await _invoke_assign(args)

        if (
            res.returncode != 0
            and not res.cancelled
            and not res.timed_out
            and "--high-mem" in args
        ):
            # Classify fatal abuse / 412 / fast-503 BEFORE considering High-RAM fallback so
            # an outcome:5 signal on the first attempt can never be discarded.
            _check_fatal_or_fast_503(res, log_delta, elapsed_s)
            _, first_acc_rejected, _ = _classify_rejection(res)
            if first_acc_rejected and not (cancel_event is not None and cancel_event.is_set()):
                # Colab /tun/m/assign returns HTTP 400 when `shape=hm` is invalid for a tier;
                # google-colab-cli 0.8.1 surfaces every HTTP 400 as "Backend rejected accelerator".
                # Retry once without `--high-mem`, acquiring a fresh assign permit first.
                fallback_args = [a for a in args if a != "--high-mem"]
                res, log_delta, elapsed_s = await _invoke_assign(fallback_args)
                if res.returncode != 0 and not res.cancelled and not res.timed_out:
                    _check_fatal_or_fast_503(res, log_delta, elapsed_s)
        elif res.returncode != 0 and not res.cancelled and not res.timed_out:
            _check_fatal_or_fast_503(res, log_delta, elapsed_s)

        if res.cancelled:
            self._fast_503_counts[account_id] = 0
            raise ColabProviderError("create_runtime cancelled")
        if res.timed_out:
            self._fast_503_counts[account_id] = 0
            raise ColabProviderError(f"colab new timed out: {res.stderr}")
        if res.returncode != 0:
            is_auth_or_quota, is_accelerator_rejected, low = _classify_rejection(res)
            if is_accelerator_rejected:
                raise ProviderCapacityError(
                    f"colab new accelerator rejected ({res.returncode}): {res.stderr}",
                    confirmed_no_runtime=True,
                    entitlement_rejected=True,
                )
            is_capacity_denial = not is_auth_or_quota and any(
                tok in low
                for tok in (
                    "cannot assign",
                    "could not assign",
                    "cannot connect to gpu backend",
                    "no gpu",
                    "gpu unavailable",
                    "backend currently available",
                    "capacity",
                    "temporarily unavailable",
                    "too many requests",
                    "rate limit",
                    "resource exhausted",
                    "usage limit",
                    "currently unavailable",
                )
            )
            if is_capacity_denial:
                raise ProviderCapacityError(
                    f"colab new capacity denied ({res.returncode}): {res.stderr}",
                    confirmed_no_runtime=True,
                )
            raise ColabProviderError(f"colab new failed ({res.returncode}): {res.stderr}")

        self._fast_503_counts[account_id] = 0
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
            f"Runtime created for {session_name} but remote Colab endpoint not found"
        )

    async def adopt_runtime(
        self,
        account_id: str,
        session_name: str,
        remote_endpoint_id: str,
    ) -> RemoteSession:
        """Bind an already-running external/browser Colab runtime with zero POST /tun/m/assign."""
        if not _SAFE_SESSION_NAME_RE.match(session_name):
            raise PreCreateValidationError(f"Invalid Colab session name: {session_name!r}")
        cleaned_ep = remote_endpoint_id.strip()
        if not _SAFE_ENDPOINT_ID_RE.match(cleaned_ep):
            raise PreCreateValidationError(
                f"Invalid Colab remote endpoint ID: {remote_endpoint_id!r}"
            )
        sessions = await self.list_sessions(account_id)
        matched = next((s for s in sessions if s.endpoint_id == cleaned_ep), None)
        if matched is None:
            raise PreCreateValidationError(
                f"Remote Colab session '{cleaned_ep}' was not found on account '{account_id}'"
            )
        acc = normalize_colab_hardware(matched.hardware)
        high_mem = is_colab_high_mem_shape(matched.shape)
        variant = "TPU" if acc in ("V5E1", "V6E1") else ("DEFAULT" if acc == "CPU" else "GPU")
        stub_entry: dict[str, object] = {
            "name": session_name,
            "token": "",
            "url": "",
            "endpoint": matched.endpoint_id,
            "token_expires_at": None,
            "variant": variant,
            "accelerator": "NONE" if acc == "CPU" else acc,
            "machine_shape": "HIGH_RAM" if high_mem else "STANDARD",
            "kernel_id": None,
            "session_id": None,
            "last_execution": None,
            "running": None,
        }
        async with self.vault.account_lock(account_id):
            await asyncio.to_thread(
                _write_sessions_json_entry,
                self.vault.account_sessions_file(account_id),
                session_name=session_name,
                entry=stub_entry,
            )
        return matched

    async def detach_session_alias(
        self,
        account_id: str,
        session_name: str,
        *,
        remote_endpoint_id: str | None = None,
    ) -> None:
        """Remove owned local colab-cli alias and shut down only GPU.Boats-tracked kernels."""
        key = (account_id, session_name)
        tracked_kids: set[str] = set()
        idle_dq = self._idle_kernels.pop(key, None)
        if idle_dq:
            for item in idle_dq:
                tracked_kids.add(item.kernel_id)
        known = self._known_kernels.pop(key, None)
        if known:
            tracked_kids.update(known)
        self._leased_kernels.pop(key, None)
        self._evicted_kernels.pop(key, None)
        cached_proxy = self._session_proxy_cache.pop(key, None)

        shutdown_url: str | None = cached_proxy.url if cached_proxy else None
        shutdown_tok: str | None = cached_proxy.token if cached_proxy else None
        sessions_file = self.vault.account_sessions_file(account_id)
        entry = _read_session_entry_sync(sessions_file, session_name)
        if entry is not None and (
            remote_endpoint_id is None or entry.get("endpoint") == remote_endpoint_id
        ):
            disk_kid = _valid_kernel_id(entry.get("kernel_id"))
            if disk_kid:
                tracked_kids.add(disk_kid)
            raw_url = entry.get("url")
            if not shutdown_url and isinstance(raw_url, str) and raw_url:
                shutdown_url = raw_url
            raw_tok = entry.get("token")
            if not shutdown_tok and isinstance(raw_tok, str) and raw_tok:
                shutdown_tok = raw_tok

        if tracked_kids and shutdown_url and shutdown_tok:
            target_url = shutdown_url
            target_tok = shutdown_tok
            egress_proxy = self.vault.load_account_egress_proxy(account_id)
            await asyncio.gather(
                *(
                    self._shutdown_remote_kernel(
                        target_url,
                        target_tok,
                        kid,
                        egress_proxy=egress_proxy,
                    )
                    for kid in sorted(tracked_kids)
                ),
                return_exceptions=True,
            )

        async with self.vault.account_lock(account_id):
            await asyncio.to_thread(
                _write_sessions_json_entry,
                sessions_file,
                session_name=session_name,
                entry=None,
                expected_endpoint=remote_endpoint_id,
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
        safe_remote = _validate_colab_remote_path(remote_path)
        res = ExecResult(returncode=1, stdout="", stderr="upload not attempted")
        for attempt in range(1, 4):
            res = await self._run_cli(
                account_id,
                ["upload", "--session", session_name, str(local_path), safe_remote],
                job_id=job_id,
                cmd_timeout=120.0,
                concurrent_env=True,
            )
            if res.returncode == 0 or not _is_transient_colab_ws_error(res) or attempt == 3:
                return res
            await asyncio.sleep(2.0 * attempt)
        return res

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
        return await self._execute_script_impl(
            account_id,
            session_name,
            local_script,
            job_id=job_id,
            env_vars=env_vars,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
            concurrent_env=True,
        )

    async def execute_script_stream(
        self,
        account_id: str,
        session_name: str,
        local_script: Path,
        *,
        job_id: str,
        on_stdout_line: Callable[[str], Awaitable[None]],
        env_vars: dict[str, str] | None = None,
        timeout_seconds: int = 300,
        cancel_event: asyncio.Event | None = None,
    ) -> ExecResult:
        """Stream stdout line-by-line without logging inference payloads to disk."""
        return await self._execute_script_impl(
            account_id,
            session_name,
            local_script,
            job_id=job_id,
            env_vars=env_vars,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
            concurrent_env=True,
            on_stdout_line=on_stdout_line,
            log_stdout_to_disk=False,
        )

    async def _execute_script_impl(
        self,
        account_id: str,
        session_name: str,
        local_script: Path,
        *,
        job_id: str,
        env_vars: dict[str, str] | None = None,
        timeout_seconds: int = 300,
        cancel_event: asyncio.Event | None = None,
        concurrent_env: bool = True,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
        log_stdout_to_disk: bool = True,
    ) -> ExecResult:
        clean_env: dict[str, str] = {}
        secret_vals: list[str] = []
        for k, v in (env_vars or {}).items():
            if not _SAFE_ENV_KEY_RE.match(k):
                raise ValueError(f"Unsafe environment variable key for Colab: {k!r}")
            if k in _BLOCKED_EXEC_ENV_KEYS:
                continue
            clean_env[k] = v
            if len(v) >= 6:
                secret_vals.append(v)

        tmp_wrapper: Path | None = None
        exec_file = local_script
        try:
            if clean_env:
                tmp_wrapper = await asyncio.to_thread(
                    _write_colab_env_wrapper, self.vault.run_root, local_script, clean_env
                )
                exec_file = tmp_wrapper

            args = [
                "exec",
                "--session",
                session_name,
                "--file",
                str(exec_file),
                "--timeout",
                str(float(timeout_seconds)),
            ]
            saw_stream_output = False
            tracked_cb: Callable[[str], Awaitable[None]] | None = None
            if on_stdout_line is not None:
                user_cb = on_stdout_line

                async def _tracked_cb(line: str) -> None:
                    nonlocal saw_stream_output
                    saw_stream_output = True
                    await user_cb(line)

                tracked_cb = _tracked_cb

            res = ExecResult(returncode=1, stdout="", stderr="exec not attempted")
            for attempt in range(1, 4):
                leased_flag = [False]
                res = await self._run_cli(
                    account_id,
                    args,
                    job_id=job_id,
                    cmd_timeout=float(timeout_seconds + 30),
                    cancel_event=cancel_event,
                    extra_secrets=secret_vals,
                    concurrent_env=concurrent_env,
                    on_stdout_line=tracked_cb,
                    log_stdout_to_disk=log_stdout_to_disk,
                    leased_kernel_out=leased_flag,
                )
                stale_pooled = leased_flag[0] and _is_stale_pooled_kernel_error(
                    res, saw_stream_output=saw_stream_output
                )
                pre_ws_drop = _is_pre_script_colab_ws_handshake_error(res)
                if (
                    res.returncode == 0
                    or saw_stream_output
                    or attempt == 3
                    or (cancel_event is not None and cancel_event.is_set())
                    or not (pre_ws_drop or stale_pooled)
                ):
                    return res
                delay_s = (
                    0.0
                    if stale_pooled
                    else (self._exec_handshake_retry_base_seconds * attempt)
                )
                if delay_s > 0:
                    if cancel_event is not None:
                        try:
                            await asyncio.wait_for(cancel_event.wait(), timeout=delay_s)
                            return res
                        except TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(delay_s)
            return res
        finally:
            if tmp_wrapper is not None:
                await asyncio.to_thread(_wipe_colab_wrapper, tmp_wrapper)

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
        safe_remote = _validate_colab_remote_path(remote_path)
        if max_bytes is not None:
            if max_bytes < 0:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=f"ARTIFACT_TOO_LARGE: invalid negative max_bytes={max_bytes}",
                )
            probe_path: Path | None = None
            sz_res = ExecResult(returncode=1, stdout="", stderr="stat probe not attempted")
            try:
                probe_path = await asyncio.to_thread(
                    _write_colab_stat_probe, self.vault.run_root, safe_remote
                )
                for attempt in range(1, 4):
                    sz_res = await self._run_cli(
                        account_id,
                        [
                            "exec",
                            "--session",
                            session_name,
                            "--file",
                            str(probe_path),
                            "--timeout",
                            "30.0",
                        ],
                        job_id=job_id,
                        cmd_timeout=45.0,
                        concurrent_env=True,
                    )
                    if (
                        sz_res.returncode == 0
                        or not _is_transient_colab_ws_error(sz_res)
                        or attempt == 3
                    ):
                        break
                    await asyncio.sleep(2.0 * attempt)
            finally:
                if probe_path is not None:
                    await asyncio.to_thread(_wipe_colab_wrapper, probe_path)
            if sz_res.returncode != 0:
                return ExecResult(
                    returncode=sz_res.returncode,
                    stdout="",
                    stderr=(
                        "ARTIFACT_SIZE_CHECK_FAILED: unable to verify remote Colab file size "
                        f"before download: {sz_res.stderr[:240]}"
                    ),
                )
            remote_size = parse_remote_byte_size(sz_res.stdout)
            if remote_size is None:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=(
                        "ARTIFACT_SIZE_CHECK_FAILED: unparseable remote Colab file size "
                        "before download"
                    ),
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
        res = ExecResult(returncode=1, stdout="", stderr="download not attempted")
        for attempt in range(1, 4):
            if attempt > 1:
                await asyncio.to_thread(local_path.unlink, missing_ok=True)
            res = await self._run_cli(
                account_id,
                ["download", "--session", session_name, safe_remote, str(local_path)],
                job_id=job_id,
                cmd_timeout=120.0,
                concurrent_env=True,
            )
            if res.returncode == 0 or not _is_transient_colab_ws_error(res) or attempt == 3:
                break
            await asyncio.sleep(2.0 * attempt)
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

    async def stop_runtime(
        self,
        account_id: str,
        session_or_endpoint: str,
        *,
        job_id: str | None = None,
    ) -> ExecResult:
        self._clear_session_pool_state(account_id, session_or_endpoint)
        return await self._run_cli(
            account_id,
            ["stop", "--session", session_or_endpoint],
            job_id=job_id,
            cmd_timeout=60.0,
        )

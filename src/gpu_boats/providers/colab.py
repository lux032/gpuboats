"""Google Colab Provider wrapping google-colab-cli 0.8.1."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import secrets
import shutil
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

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
        f"exec(compile(_gb_src, {local_script.name!r}, 'exec'), "
        f"{{'__name__': '__main__', '__file__': {local_script.name!r}}})\n"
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
    ) -> ExecResult:
        exe = shutil.which(self.colab_bin) or self.colab_bin
        self.log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.log_dir, 0o700)
        proxy_url = self.vault.load_account_egress_proxy(account_id)
        all_secrets = list(extra_secrets or [])
        if proxy_url:
            all_secrets.extend(proxy_secret_tokens(proxy_url))
        sanitizer = LogSanitizer(all_secrets or None)

        env_ctx = (
            self.vault.isolated_readonly_env(account_id)
            if concurrent_env
            else self.vault.isolated_env(account_id)
        )
        is_alloc = bool(args and args[0] == "new")
        colab_log_path = (
            self.vault.account_home_dir(account_id) / ".config" / "colab-cli" / "colab.log"
        )
        async with env_ctx as (_run_dir, env):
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
        """Remove only the owned local colab-cli sessions.json alias (keep remote VM alive)."""
        async with self.vault.account_lock(account_id):
            await asyncio.to_thread(
                _write_sessions_json_entry,
                self.vault.account_sessions_file(account_id),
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
                )
                if (
                    res.returncode == 0
                    or saw_stream_output
                    or attempt == 3
                    or (cancel_event is not None and cancel_event.is_set())
                    or not _is_pre_script_colab_ws_handshake_error(res)
                ):
                    return res
                delay_s = self._exec_handshake_retry_base_seconds * attempt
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
        return await self._run_cli(
            account_id,
            ["stop", "--session", session_or_endpoint],
            job_id=job_id,
            cmd_timeout=60.0,
        )

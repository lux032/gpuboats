"""Shared safe subprocess runner with streaming log sanitization, isolated env, and PG kill."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import IO, Any

from gpu_boats.providers.base import ExecResult
from gpu_boats.security import LogSanitizer

_MAX_LINE_BUFFER = 65_536
_OVERLAP_CHARS = 1024
_MAX_CAPTURE_CHARS = 262_144
_MAX_RAW_CAPTURE_CHARS = 4 * 1024 * 1024  # 4 MB cap for structured machine JSON channels
_MAX_LOG_FILE_BYTES = 20 * 1024 * 1024
_BASE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "SSL_CERT_FILE", "SSL_CERT_DIR")


class StreamSanitizerPump:
    """Deterministic raw-overlap streaming sanitizer (never re-buffers redacted text, R-10)."""

    def __init__(
        self,
        sanitizer: LogSanitizer,
        *,
        max_line_buffer: int = _MAX_LINE_BUFFER,
        min_overlap_chars: int = _OVERLAP_CHARS,
    ) -> None:
        self._sanitizer = sanitizer
        self._max_line_buffer = max(256, max_line_buffer)
        self._overlap_chars = max(min_overlap_chars, sanitizer.max_extra_secret_len + 128)
        self._buf = bytearray()
        self._discarding_long_line = False
        self._discard_tail = ""

    def feed(self, chunk: bytes) -> list[str]:
        if not chunk:
            return []
        emitted: list[str] = []
        data = chunk
        if self._discarding_long_line:
            nl_pos = data.find(b"\n")
            if nl_pos == -1:
                # Track sliding tail across discarded chunks so a PEM BEGIN/END marker
                # straddling the discard chunk boundary STILL activates PEM state (P1-07 A, F-09).
                disc_text = data.decode("utf-8", errors="replace")
                window = self._discard_tail + disc_text
                self._sanitizer.observe_discarded_line_prefix(window)
                self._discard_tail = window[-64:]
                return []
            disc_text = data[:nl_pos].decode("utf-8", errors="replace")
            self._sanitizer.observe_discarded_line_prefix(self._discard_tail + disc_text)
            self._discard_tail = ""
            self._discarding_long_line = False
            data = data[nl_pos + 1 :]
            if not data:
                return []

        self._buf.extend(data)
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                raw_line = bytes(self._buf[: nl + 1])
                del self._buf[: nl + 1]
                emitted.append(
                    self._sanitizer.sanitize_line(raw_line.decode("utf-8", errors="replace"))
                )
            elif len(self._buf) >= self._max_line_buffer:
                complete_bytes, utf8_tail = _split_complete_utf8(self._buf)
                raw_text = complete_bytes.decode("utf-8", errors="replace")
                proposed_cut = len(raw_text) - self._overlap_chars
                safe_cut = (
                    self._sanitizer.find_safe_raw_split(raw_text, proposed_cut)
                    if proposed_cut > 0
                    else 0
                )
                if safe_cut > 0:
                    # Emit sanitized safe prefix; keep UN-SANITIZED RAW tail so cross-boundary
                    # regex tokens & long custom secrets retain full match context.
                    emitted.append(self._sanitizer.sanitize_line(raw_text[:safe_cut]))
                    retained_raw = raw_text[safe_cut:].encode("utf-8", errors="replace")
                    self._buf = bytearray(retained_raw) + utf8_tail
                    if len(self._buf) >= self._max_line_buffer:
                        # Retained raw token still fills buffer -> preserve PEM state & fail closed
                        tail_str = raw_text[safe_cut:]
                        self._sanitizer.observe_discarded_line_prefix(tail_str)
                        self._discard_tail = tail_str[-64:]
                        emitted.append("[LONG_LINE_TRUNCATED]\n")
                        self._buf.clear()
                        self._discarding_long_line = True
                        break
                else:
                    # Unbroken secret/PEM/token spans entire buffer -> preserve PEM state & discard
                    self._sanitizer.observe_discarded_line_prefix(raw_text)
                    self._discard_tail = raw_text[-64:]
                    emitted.append("[LONG_LINE_TRUNCATED]\n")
                    self._buf.clear()
                    self._discarding_long_line = True
                    break
            else:
                break
        return emitted

    def finish(self) -> list[str]:
        if self._discarding_long_line or not self._buf:
            self._buf.clear()
            return []
        raw_tail = bytes(self._buf).decode("utf-8", errors="replace")
        self._buf.clear()
        return [self._sanitizer.sanitize_line(raw_tail)]


def _split_complete_utf8(data: bytearray) -> tuple[bytes, bytearray]:
    """Keep any trailing incomplete UTF-8 multibyte sequence in the buffer."""
    if not data:
        return b"", bytearray()
    trim = 0
    for i in range(1, min(4, len(data)) + 1):
        b = data[-i]
        if (b & 0x80) == 0:
            break
        if (b & 0xC0) == 0xC0:
            expected = 2 if (b & 0xE0) == 0xC0 else (3 if (b & 0xF0) == 0xE0 else 4)
            if i < expected:
                trim = i
            break
    if trim:
        return bytes(data[:-trim]), bytearray(data[-trim:])
    return bytes(data), bytearray()


def build_isolated_env(
    extra: dict[str, str] | None = None,
    *,
    home: Path | None = None,
    xdg_config: Path | None = None,
    xdg_cache: Path | None = None,
    xdg_data: Path | None = None,
) -> dict[str, str]:
    """Construct a minimal subprocess environment without inheriting host cloud credentials."""
    env: dict[str, str] = {}
    for key in _BASE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env.setdefault("LANG", "C.UTF-8")
    if home is not None:
        env["HOME"] = str(home)
    if xdg_config is not None:
        env["XDG_CONFIG_HOME"] = str(xdg_config)
    if xdg_cache is not None:
        env["XDG_CACHE_HOME"] = str(xdg_cache)
    if xdg_data is not None:
        env["XDG_DATA_HOME"] = str(xdg_data)
    if extra:
        for k, v in extra.items():
            if "\x00" in k or "\x00" in v:
                raise ValueError(f"NUL byte forbidden in environment variable {k!r}")
            env[k] = v
    return env


async def run_sanitized_subprocess(
    argv: list[str],
    *,
    sanitizer: LogSanitizer,
    log_dir: Path,
    job_id: str | None = None,
    timeout_seconds: int = 120,
    cancel_event: asyncio.Event | None = None,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    stdin_bytes: bytes | None = None,
    extra_secrets: list[str] | None = None,
    capture_raw_stdout: bool = False,
    on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
    log_stdout_to_disk: bool = True,
    fatal_stderr_patterns: tuple[str, ...] = (),
    fatal_stderr_grace_seconds: float = 2.0,
) -> ExecResult:
    """Execute argv without a shell, streaming sanitized logs with concurrent stdin & PG kill."""
    log_fp: IO[str] | None = None
    log_written = 0
    if job_id is not None:
        await asyncio.to_thread(log_dir.mkdir, 0o700, True, True)
        log_path = log_dir / f"{job_id}.log"
        if log_path.exists():
            log_written = log_path.stat().st_size
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        log_fp = os.fdopen(fd, "a", encoding="utf-8")

    proc: asyncio.subprocess.Process | None = None
    io_tasks: asyncio.Future[list[Any]] | None = None
    wait_task: asyncio.Task[int] | None = None
    cancel_task: asyncio.Task[bool] | None = None
    fatal_abort_task: asyncio.Task[None] | None = None
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    raw_stdout_chunks: list[bytes] = []
    raw_stdout_bytes = 0
    capture_sizes = {"out": 0, "err": 0}
    log_truncated = log_written >= _MAX_LOG_FILE_BYTES
    timed_out = False
    cancelled = False

    combined_secrets = list(sanitizer._extra)
    if extra_secrets:
        combined_secrets.extend(s for s in extra_secrets if s)
    # Dedicated stateful sanitizer per stream so stderr cannot reset stdout PEM state
    stream_sanitizers = {
        "out": LogSanitizer(combined_secrets),
        "err": LogSanitizer(combined_secrets),
    }

    async def _abort_hung_after_fatal_stderr() -> None:
        await asyncio.sleep(max(0.05, fatal_stderr_grace_seconds))
        if proc is not None and proc.returncode is None:
            await _terminate_group()

    def _emit_clean(clean: str, bucket: list[str], prefix: str, key: str) -> None:
        nonlocal log_written, log_truncated, fatal_abort_task
        if (
            key == "err"
            and fatal_stderr_patterns
            and fatal_abort_task is None
            and any(pat in clean for pat in fatal_stderr_patterns)
        ):
            fatal_abort_task = asyncio.create_task(_abort_hung_after_fatal_stderr())
        if capture_sizes[key] < _MAX_CAPTURE_CHARS:
            rem = _MAX_CAPTURE_CHARS - capture_sizes[key]
            piece = clean[:rem]
            bucket.append(piece)
            capture_sizes[key] += len(piece)
        if (
            log_fp is not None
            and not log_truncated
            and not (capture_raw_stdout and key == "out")
            and (log_stdout_to_disk or key != "out")
        ):
            out_line = f"{prefix}{clean}"
            encoded_len = len(out_line.encode("utf-8", errors="replace"))
            if log_written + encoded_len > _MAX_LOG_FILE_BYTES:
                log_fp.write("\n[LOG_TRUNCATED_MAX_BYTES]\n")
                log_fp.flush()
                log_truncated = True
            else:
                log_fp.write(out_line)
                log_fp.flush()
                log_written += encoded_len

    async def _pump(
        stream: asyncio.StreamReader | None, bucket: list[str], prefix: str, key: str
    ) -> None:
        nonlocal raw_stdout_bytes
        if stream is None:
            return
        if on_stdout_line is not None and key == "out":
            line_buf = bytearray()
            while True:
                chunk = await stream.read(4096)
                if not chunk:
                    break
                line_buf.extend(chunk)
                while True:
                    nl = line_buf.find(b"\n")
                    if nl == -1:
                        break
                    raw_line = bytes(line_buf[: nl + 1]).decode("utf-8", errors="replace")
                    del line_buf[: nl + 1]
                    await on_stdout_line(raw_line)
                if len(line_buf) > 1_048_576:
                    # Drop pathological unbounded line without OOM
                    line_buf.clear()
            if line_buf:
                await on_stdout_line(bytes(line_buf).decode("utf-8", errors="replace"))
            return
        if capture_raw_stdout and key == "out":
            while True:
                chunk = await stream.read(16_384)
                if not chunk:
                    break
                if raw_stdout_bytes < _MAX_RAW_CAPTURE_CHARS:
                    rem = _MAX_RAW_CAPTURE_CHARS - raw_stdout_bytes
                    piece = chunk[:rem]
                    raw_stdout_chunks.append(piece)
                    raw_stdout_bytes += len(piece)
            return

        pump = StreamSanitizerPump(stream_sanitizers[key])
        while True:
            chunk = await stream.read(8192)
            if not chunk:
                break
            for clean_piece in pump.feed(chunk):
                _emit_clean(clean_piece, bucket, prefix, key)
        for clean_piece in pump.finish():
            _emit_clean(clean_piece, bucket, prefix, key)

    async def _feed_stdin(writer: asyncio.StreamWriter | None) -> None:
        if writer is None:
            return
        try:
            if stdin_bytes:
                writer.write(stdin_bytes)
                await writer.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    async def _terminate_group() -> None:
        if proc is None or proc.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGTERM)
        if proc.returncode is None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=2.0)
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=2.0)

    try:
        stdin_pipe = (
            asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL
        )
        # Default to minimal whitelisted env so Control Plane secrets never leak to children (P2-13)
        effective_env = env if env is not None else build_isolated_env()
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=stdin_pipe,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=effective_env,
            cwd=str(cwd) if cwd is not None else None,
            start_new_session=True,
        )
        coros: list[Any] = [
            _pump(proc.stdout, stdout_lines, "", "out"),
            _pump(proc.stderr, stderr_lines, "[stderr] ", "err"),
        ]
        if stdin_bytes is not None:
            coros.append(_feed_stdin(proc.stdin))
        io_tasks = asyncio.gather(*coros)

        wait_task = asyncio.create_task(proc.wait())
        if cancel_event is not None:
            cancel_task = asyncio.create_task(cancel_event.wait())
            done, pending = await asyncio.wait(
                {wait_task, cancel_task},
                timeout=max(1, timeout_seconds),
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await p
            if not done:
                timed_out = True
                await _terminate_group()
            elif cancel_task in done and cancel_event.is_set():
                cancelled = True
                await _terminate_group()
        else:
            try:
                await asyncio.wait_for(wait_task, timeout=max(1, timeout_seconds))
            except TimeoutError:
                timed_out = True
                await _terminate_group()
        if io_tasks is not None:
            # Always bound pipe drain after process exit so detached grandchildren holding
            # inherited stdio fds cannot hang the single worker forever (P1-5).
            drain_timeout = 2.0 if (timed_out or cancelled) else 5.0
            if cancel_event is not None and not (timed_out or cancelled):
                drain_cancel = asyncio.create_task(cancel_event.wait())
                cancel_task = drain_cancel
                done_io, pending_io = await asyncio.wait(
                    {io_tasks, drain_cancel},
                    timeout=drain_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if drain_cancel in pending_io:
                    drain_cancel.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await drain_cancel
                if io_tasks not in done_io:
                    if drain_cancel in done_io and cancel_event.is_set():
                        cancelled = True
                    await _terminate_group()
                    io_tasks.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await io_tasks
            else:
                try:
                    await asyncio.wait_for(io_tasks, timeout=drain_timeout)
                except TimeoutError:
                    await _terminate_group()
                    io_tasks.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await io_tasks
    except BaseException:
        await _terminate_group()
        # Cancel & await wait_task and cancel_task cleanly so zero background tasks leak (P2-08)
        for bg_t in (fatal_abort_task, cancel_task, wait_task):
            if bg_t is not None and not bg_t.done():
                bg_t.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await bg_t
        if io_tasks is not None and not io_tasks.done():
            io_tasks.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await io_tasks
        raise
    finally:
        if fatal_abort_task is not None and not fatal_abort_task.done():
            fatal_abort_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await fatal_abort_task
        if log_fp is not None:
            log_fp.close()

    if capture_raw_stdout:
        stdout_text = b"".join(raw_stdout_chunks).decode("utf-8", errors="replace")
    else:
        stdout_text = "".join(stdout_lines)

    return ExecResult(
        returncode=proc.returncode if proc is not None and proc.returncode is not None else -1,
        stdout=stdout_text,
        stderr="".join(stderr_lines),
        timed_out=timed_out,
        cancelled=cancelled,
    )

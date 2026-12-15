"""Shared safe subprocess runner with streaming log sanitization, isolated env, and PG kill."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from pathlib import Path
from typing import IO, Any

from gpu_boats.providers.base import ExecResult
from gpu_boats.security import LogSanitizer

_MAX_LINE_BUFFER = 65_536
_OVERLAP_CHARS = 512
_MAX_CAPTURE_CHARS = 262_144
_MAX_RAW_CAPTURE_CHARS = 4 * 1024 * 1024  # 4 MB cap for structured machine JSON channels
_MAX_LOG_FILE_BYTES = 20 * 1024 * 1024
_BASE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "SSL_CERT_FILE", "SSL_CERT_DIR")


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

    def _emit_clean(clean: str, bucket: list[str], prefix: str, key: str) -> None:
        nonlocal log_written, log_truncated
        if capture_sizes[key] < _MAX_CAPTURE_CHARS:
            rem = _MAX_CAPTURE_CHARS - capture_sizes[key]
            piece = clean[:rem]
            bucket.append(piece)
            capture_sizes[key] += len(piece)
        if log_fp is not None and not log_truncated and not (capture_raw_stdout and key == "out"):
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

    def _emit_line(line: str, bucket: list[str], prefix: str, key: str) -> None:
        clean = stream_sanitizers[key].sanitize_line(line)
        _emit_clean(clean, bucket, prefix, key)

    async def _pump(
        stream: asyncio.StreamReader | None, bucket: list[str], prefix: str, key: str
    ) -> None:
        nonlocal raw_stdout_bytes
        if stream is None:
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

        buf = bytearray()
        while True:
            chunk = await stream.read(8192)
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                nl = buf.find(b"\n")
                if nl != -1:
                    raw_line = bytes(buf[: nl + 1])
                    del buf[: nl + 1]
                    _emit_line(raw_line.decode("utf-8", errors="replace"), bucket, prefix, key)
                elif len(buf) >= _MAX_LINE_BUFFER:
                    # Sanitize the entire window FIRST, then emit only the confirmed-safe
                    # prefix while retaining the trailing _OVERLAP_CHARS so secrets spanning
                    # chunk boundaries are NEVER split unredacted (P1-15).
                    complete_bytes, utf8_tail = _split_complete_utf8(buf)
                    window_text = complete_bytes.decode("utf-8", errors="replace")
                    sanitized_window = stream_sanitizers[key].sanitize_line(window_text)
                    if len(sanitized_window) > _OVERLAP_CHARS:
                        emit_len = len(sanitized_window) - _OVERLAP_CHARS
                        # Avoid splitting right inside a "[REDACTED]" marker
                        marker = "[REDACTED]"
                        win_start = max(0, emit_len - len(marker))
                        m_idx = sanitized_window.find(marker, win_start, emit_len + len(marker))
                        if m_idx != -1 and m_idx < emit_len < m_idx + len(marker):
                            emit_len = m_idx
                        if emit_len > 0:
                            _emit_clean(sanitized_window[:emit_len], bucket, prefix, key)
                        retained = sanitized_window[emit_len:].encode("utf-8", errors="replace")
                        buf = bytearray(retained) + utf8_tail
                    else:
                        buf = bytearray(sanitized_window.encode("utf-8", errors="replace"))
                        buf.extend(utf8_tail)
                        break
                else:
                    break
        if buf:
            _emit_line(bytes(buf).decode("utf-8", errors="replace"), bucket, prefix, key)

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
        if proc is None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGTERM)
        if proc.returncode is None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=2.0)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        if proc.returncode is None:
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
            try:
                await asyncio.wait_for(
                    io_tasks, timeout=2.0 if (timed_out or cancelled) else None
                )
            except TimeoutError:
                await _terminate_group()
                io_tasks.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await io_tasks
    except BaseException:
        await _terminate_group()
        if io_tasks is not None and not io_tasks.done():
            io_tasks.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await io_tasks
        raise
    finally:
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

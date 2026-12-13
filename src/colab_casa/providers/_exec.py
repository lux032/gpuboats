"""Shared safe subprocess runner with streaming log sanitization and process-group kill."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from pathlib import Path
from typing import IO

from colab_casa.providers.base import ExecResult
from colab_casa.security import LogSanitizer

_MAX_LINE_BUFFER = 65_536


async def run_sanitized_subprocess(
    argv: list[str],
    *,
    sanitizer: LogSanitizer,
    log_dir: Path,
    job_id: str | None = None,
    timeout_seconds: int = 120,
    cancel_event: asyncio.Event | None = None,
) -> ExecResult:
    """Execute argv without a shell, streaming sanitized output to disk with bounded kill."""
    log_fp: IO[str] | None = None
    if job_id is not None:
        await asyncio.to_thread(log_dir.mkdir, 0o700, True, True)
        log_path = log_dir / f"{job_id}.log"
        log_fp = log_path.open("a", encoding="utf-8")

    proc: asyncio.subprocess.Process | None = None
    pumps: asyncio.Future[tuple[None, None]] | None = None
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    timed_out = False
    cancelled = False

    def _emit_line(line: str, bucket: list[str], prefix: str) -> None:
        clean = sanitizer.sanitize_line(line)
        bucket.append(clean)
        if log_fp is not None:
            log_fp.write(f"{prefix}{clean}")
            log_fp.flush()

    async def _pump(
        stream: asyncio.StreamReader | None, bucket: list[str], prefix: str
    ) -> None:
        if stream is None:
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
                    _emit_line(raw_line.decode("utf-8", errors="replace"), bucket, prefix)
                elif len(buf) >= _MAX_LINE_BUFFER:
                    raw_part = bytes(buf[:_MAX_LINE_BUFFER])
                    del buf[:_MAX_LINE_BUFFER]
                    _emit_line(raw_part.decode("utf-8", errors="replace"), bucket, prefix)
                else:
                    break
        if buf:
            _emit_line(bytes(buf).decode("utf-8", errors="replace"), bucket, prefix)

    async def _terminate_group() -> None:
        if proc is None:
            return
        # Always signal the entire process group even if the leader already exited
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
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        pumps = asyncio.gather(
            _pump(proc.stdout, stdout_lines, ""),
            _pump(proc.stderr, stderr_lines, "[stderr] "),
        )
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
        try:
            await asyncio.wait_for(pumps, timeout=2.0 if (timed_out or cancelled) else None)
        except TimeoutError:
            await _terminate_group()
            pumps.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pumps
    except BaseException:
        await _terminate_group()
        if pumps is not None and not pumps.done():
            pumps.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pumps
        raise
    finally:
        if log_fp is not None:
            log_fp.close()

    return ExecResult(
        returncode=proc.returncode if proc is not None and proc.returncode is not None else -1,
        stdout="".join(stdout_lines),
        stderr="".join(stderr_lines),
        timed_out=timed_out,
        cancelled=cancelled,
    )

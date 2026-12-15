"""Standalone Modal 1.7.0 SDK bridge executed in an isolated subprocess with JSON stdin/stdout.

This script intentionally has ZERO imports from `gpu_boats` so it can be executed by an
isolated Python environment (e.g. `uv tool` / venv where `modal>=1.7.0` is installed) using:
    <modal_python_bin> /path/to/_modal_bridge.py
"""

from __future__ import annotations

import contextlib
import importlib
import itertools
import json
import os
import secrets
import signal
import sys
import threading
from typing import Any, NoReturn


def _emit(payload: dict[str, Any], code: int = 0) -> NoReturn:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    sys.stdout.flush()
    raise SystemExit(code)


def _handle_whoami(modal: Any, req: dict[str, Any]) -> dict[str, Any]:
    """Strictly read-only auth check: lists at most 1 tagged sandbox without creating an App."""
    inst_id = str(req.get("installation_id") or "default")
    tags = {"managed_by": "gpu-boats", "installation_id": inst_id}
    env_name = req.get("environment") or None
    kwargs: dict[str, Any] = {"tags": tags}
    if env_name:
        kwargs["environment_name"] = env_name
    _ = list(itertools.islice(modal.Sandbox.list(**kwargs), 1))
    return {"ok": True, "read_only": True}


def _handle_list_sessions(modal: Any, req: dict[str, Any]) -> dict[str, Any]:
    inst_id = str(req.get("installation_id") or "default")
    account_id = str(req.get("account_id") or "")
    env_name = req.get("environment") or None
    tags = {"managed_by": "gpu-boats", "installation_id": inst_id}
    if account_id:
        tags["account_id"] = account_id
    kwargs: dict[str, Any] = {"tags": tags}
    if env_name:
        kwargs["environment_name"] = env_name

    sessions: list[dict[str, Any]] = []
    for sb in modal.Sandbox.list(**kwargs):
        raw_id = getattr(sb, "object_id", None)
        if not isinstance(raw_id, str) or not raw_id.strip():
            # Fail closed: require strict non-empty string object_id (P1-08, R-04, G-13)
            raise RuntimeError(
                "Modal Sandbox.list() returned a sandbox without valid string object_id"
            )
        sb_id = raw_id.strip()
        poll = None
        if hasattr(sb, "poll"):
            try:
                poll = sb.poll()
            except Exception:
                poll = None
        if poll is not None:
            continue
        sb_tags: dict[str, Any] = {}
        if hasattr(sb, "get_tags"):
            try:
                sb_tags = dict(sb.get_tags() or {})
            except Exception:
                sb_tags = {}
        sessions.append(
            {
                "endpoint_id": sb_id,
                "local_name": sb_tags.get("session_name"),
                "hardware": sb_tags.get("accelerator") or "MODAL",
                "shape": "running",
            }
        )
    return {"ok": True, "sessions": sessions}


def _handle_create_runtime(modal: Any, req: dict[str, Any]) -> dict[str, Any]:
    app_name = str(req.get("app_name") or "gpu-boats")
    env_name = req.get("environment") or None
    lookup_kwargs: dict[str, Any] = {"create_if_missing": True}
    if env_name:
        lookup_kwargs["environment_name"] = env_name
    app = modal.App.lookup(app_name, **lookup_kwargs)

    default_image = str(req.get("default_image") or "debian_slim")
    if default_image == "debian_slim":
        image = modal.Image.debian_slim(python_version="3.12")
    else:
        image = modal.Image.from_registry(default_image, add_python="3.12")

    gpu = req.get("gpu") or None
    timeout = int(req.get("timeout") or 3600)
    idle_timeout = int(req.get("idle_timeout") or 300)
    tags = {
        "managed_by": "gpu-boats",
        "installation_id": str(req.get("installation_id") or "default"),
        "account_id": str(req.get("account_id") or ""),
        "session_name": str(req.get("session_name") or ""),
        "accelerator": str(req.get("accelerator") or "CPU"),
    }
    sb_kwargs: dict[str, Any] = {
        "app": app,
        "image": image,
        "timeout": timeout,
        "idle_timeout": idle_timeout,
        "tags": tags,
    }
    if gpu is not None:
        sb_kwargs["gpu"] = gpu
    sb = modal.Sandbox.create(**sb_kwargs)
    return {"ok": True, "sandbox_id": str(sb.object_id)}


def _handle_upload(modal: Any, req: dict[str, Any]) -> dict[str, Any]:
    sb = modal.Sandbox.from_id(str(req["sandbox_id"]))
    local_path = str(req["local_path"])
    remote_path = str(req["remote_path"])
    parent = os.path.dirname(remote_path)
    if parent:
        sb.filesystem.make_directory(parent, create_parents=True)
    sb.filesystem.copy_from_local(local_path, remote_path)
    return {"ok": True, "remote_path": remote_path}


def _handle_download(modal: Any, req: dict[str, Any]) -> dict[str, Any]:
    sb = modal.Sandbox.from_id(str(req["sandbox_id"]))
    remote_path = str(req["remote_path"])
    local_path = str(req["local_path"])
    raw_max = req.get("max_bytes")
    max_bytes = int(raw_max) if raw_max is not None else (256 * 1024 * 1024)
    if max_bytes < 0:
        raise ValueError(f"Invalid negative max_bytes: {max_bytes}")
    st = sb.filesystem.stat(remote_path)
    raw_size = getattr(st, "size", None)
    if raw_size is None:
        raise ValueError(
            f"ARTIFACT_TOO_LARGE: unable to determine remote size for '{remote_path}'"
        )
    size = int(raw_size)
    if size < 0:
        raise ValueError(f"Invalid negative remote file size ({size}B) for '{remote_path}'")
    if size > max_bytes:
        raise ValueError(f"Remote file '{remote_path}' ({size}B) exceeds max_bytes ({max_bytes}B)")
    sb.filesystem.copy_to_local(remote_path, local_path)
    return {"ok": True, "size_bytes": size}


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


# Cap EACH stream by JSON-encoded UTF-8 byte budget (512 KiB each -> guaranteed well under
# parent 4 MiB JSON capture cap even with 3-byte/4-byte Unicode & JSON escaping — §4.5).
_MAX_STREAM_CAPTURE_BYTES = 512 * 1024


def _json_encoded_bytes(text: str) -> int:
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8")) - 2


def _truncate_to_json_bytes(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    if _json_encoded_bytes(text) <= max_bytes:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _json_encoded_bytes(text[:mid]) <= max_bytes:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def _drain_stream(stream: Any, dest: list[str], state: dict[str, Any]) -> None:
    total_bytes = 0
    try:
        read_fn = getattr(stream, "read", None)
        if callable(read_fn):
            while True:
                chunk = read_fn(65_536)
                if not chunk:
                    break
                text = (
                    chunk.decode("utf-8", errors="replace")
                    if isinstance(chunk, (bytes, bytearray))
                    else str(chunk)
                )
                if total_bytes < _MAX_STREAM_CAPTURE_BYTES:
                    chunk_bytes = _json_encoded_bytes(text)
                    remaining = _MAX_STREAM_CAPTURE_BYTES - total_bytes
                    if chunk_bytes <= remaining:
                        dest.append(text)
                        total_bytes += chunk_bytes
                    else:
                        piece = _truncate_to_json_bytes(text, remaining)
                        if piece:
                            dest.append(piece)
                            total_bytes += _json_encoded_bytes(piece)
                        total_bytes = _MAX_STREAM_CAPTURE_BYTES
                        state["truncated"] = True
                else:
                    state["truncated"] = True
        else:
            for line in stream:
                text = str(line)
                if total_bytes < _MAX_STREAM_CAPTURE_BYTES:
                    line_bytes = _json_encoded_bytes(text)
                    remaining = _MAX_STREAM_CAPTURE_BYTES - total_bytes
                    if line_bytes <= remaining:
                        dest.append(text)
                        total_bytes += line_bytes
                    else:
                        piece = _truncate_to_json_bytes(text, remaining)
                        if piece:
                            dest.append(piece)
                            total_bytes += _json_encoded_bytes(piece)
                        total_bytes = _MAX_STREAM_CAPTURE_BYTES
                        state["truncated"] = True
                else:
                    state["truncated"] = True
    except Exception as exc:
        state["error"] = f"{type(exc).__name__}: {exc}"


def _handle_exec(modal: Any, req: dict[str, Any]) -> dict[str, Any]:
    sb = modal.Sandbox.from_id(str(req["sandbox_id"]))
    session_dir = str(req["session_dir"])
    local_script = str(req["local_script"])
    inv_id = secrets.token_hex(6)
    exec_dir = f"{session_dir}/.gb_exec"
    remote_script = f"{exec_dir}/run-{inv_id}.py"
    python_bin = str(req.get("python_bin") or "python3")
    timeout = int(req.get("timeout") or 300)
    raw_env = dict(req.get("env_vars") or {})
    env_vars = {k: v for k, v in raw_env.items() if k not in _BLOCKED_EXEC_ENV_KEYS}
    env_vars["GPUBOATS_WORKDIR"] = session_dir
    env_vars["PYTHONSAFEPATH"] = "1"

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        with contextlib.suppress(Exception):
            sb.terminate(wait=True)
        raise SystemExit(143)

    prev_sigterm = None
    install_signal = threading.current_thread() is threading.main_thread()
    if install_signal:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_sigterm)

    try:
        sb.filesystem.make_directory(session_dir, create_parents=True)
        sb.filesystem.make_directory(exec_dir, create_parents=True)
        sb.filesystem.copy_from_local(local_script, remote_script)
        try:
            proc = sb.exec(
                python_bin,
                "-u",
                remote_script,
                env=env_vars,
                workdir=session_dir,
                timeout=timeout,
            )
            out_chunks: list[str] = []
            err_chunks: list[str] = []
            out_state: dict[str, Any] = {"truncated": False, "error": None}
            err_state: dict[str, Any] = {"truncated": False, "error": None}
            t_out = threading.Thread(
                target=_drain_stream, args=(proc.stdout, out_chunks, out_state), daemon=True
            )
            t_err = threading.Thread(
                target=_drain_stream, args=(proc.stderr, err_chunks, err_state), daemon=True
            )
            t_out.start()
            t_err.start()
            rc = int(proc.wait())
            t_out.join(timeout=5.0)
            t_err.join(timeout=5.0)
            if t_out.is_alive():
                out_state["truncated"] = True
                out_state["error"] = (
                    out_state["error"] or "stdout reader thread timed out after wait()"
                )
            if t_err.is_alive():
                err_state["truncated"] = True
                err_state["error"] = (
                    err_state["error"] or "stderr reader thread timed out after wait()"
                )
        finally:
            with contextlib.suppress(Exception):
                sb.filesystem.remove(remote_script)
    finally:
        if install_signal and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)

    stdout_text = "".join(out_chunks)
    stderr_text = "".join(err_chunks)
    if out_state["truncated"]:
        stdout_text += "\n...[TRUNCATED BY GPU.BOATS MODAL BRIDGE]...\n"
    if err_state["truncated"]:
        stderr_text += "\n...[TRUNCATED BY GPU.BOATS MODAL BRIDGE]...\n"
    stream_errors = [
        _truncate_to_json_bytes(str(e), 512)
        for e in (out_state["error"], err_state["error"])
        if e
    ]
    if stream_errors:
        err_summary = "; ".join(stream_errors)
        stderr_text += f"\n[BRIDGE_STREAM_ERROR: {err_summary}]\n"
        # Reader crash/timeout means captured output is incomplete: return ok=False (§4.5)
        return {
            "ok": False,
            "error": f"Stream reader failed: {err_summary}",
            "returncode": rc if rc != 0 else 1,
            "stdout": stdout_text,
            "stderr": stderr_text,
            "truncated": bool(out_state["truncated"] or err_state["truncated"]),
            "stream_error": True,
        }
    return {
        "ok": True,
        "returncode": rc,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "truncated": bool(out_state["truncated"] or err_state["truncated"]),
    }


def _handle_terminate(modal: Any, req: dict[str, Any]) -> dict[str, Any]:
    sb_id = str(req["sandbox_id"])
    sb = modal.Sandbox.from_id(sb_id)
    sb.terminate(wait=True)
    return {"ok": True, "terminated": sb_id}


def main() -> None:
    raw = sys.stdin.read()
    if not raw.strip():
        _emit({"ok": False, "error": "Empty bridge request on stdin"}, code=2)
    try:
        req = json.loads(raw)
    except Exception as exc:
        _emit({"ok": False, "error": f"Invalid bridge JSON request: {exc}"}, code=2)

    try:
        modal = importlib.import_module("modal")
    except Exception as exc:
        _emit(
            {
                "ok": False,
                "error": f"Modal SDK unavailable in configured Python environment: {exc}",
            },
            code=3,
        )

    action = str(req.get("action") or "")
    handlers = {
        "whoami": _handle_whoami,
        "list_sessions": _handle_list_sessions,
        "create_runtime": _handle_create_runtime,
        "upload": _handle_upload,
        "download": _handle_download,
        "exec": _handle_exec,
        "terminate": _handle_terminate,
    }
    handler = handlers.get(action)
    if handler is None:
        _emit({"ok": False, "error": f"Unsupported modal bridge action: {action!r}"}, code=2)

    try:
        result = handler(modal, req)
    except Exception as exc:
        _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, code=1)
    _emit(result, code=0)


if __name__ == "__main__":
    main()

"""Modal Serverless Sandbox ComputeProvider using isolated `modal 1.7.0` bridge subprocess."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gpu_boats.providers._exec import build_isolated_env, run_sanitized_subprocess
from gpu_boats.providers._ssh_transport import (
    enforce_local_file_max_bytes,
    map_remote_path,
    validate_python_bin,
    validate_remote_root,
    validate_session_name,
)
from gpu_boats.providers.base import (
    CreateRolledBackError,
    ExecResult,
    PreCreateValidationError,
    ProviderCapabilities,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
)
from gpu_boats.security import CredentialVault, LogSanitizer

_SAFE_APP_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_SAFE_IMAGE_RE = re.compile(r"^[a-zA-Z0-9._:/@-]{2,200}$")
_MAX_LOG_FILE_BYTES = 20 * 1024 * 1024  # 20 MB per-job log cap (P2-C)
_SAFE_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")

MODAL_GPU_MAP: dict[str, str | None] = {
    "CPU": None,
    "T4": "T4",
    "L4": "L4",
    "A10G": "A10G",
    "L40S": "L40S",
    "A100": "A100-80GB",
    "H100": "H100",
    "H200": "H200",
}


@dataclass(frozen=True, slots=True)
class ModalConfig:
    token_id: str
    token_secret: str
    app_name: str = "gpu-boats"
    environment: str = ""
    default_image: str = "debian_slim"
    idle_timeout_seconds: int = 300
    max_timeout_seconds: int = 7500
    remote_root: str = "/workspace/gpu-boats"
    python_bin: str = "python3"


def validate_modal_credentials(
    raw: dict[str, Any], *, require_exec_params: bool = True
) -> ModalConfig:
    """Validate Modal API token pair and sandbox safety limits."""
    token_id = str(raw.get("token_id", "")).strip()
    token_secret = str(raw.get("token_secret", "")).strip()
    if len(token_id) < 8:
        raise ValueError("Modal token_id is required (min 8 characters)")
    if len(token_secret) < 8:
        raise ValueError("Modal token_secret is required (min 8 characters)")

    environment = str(raw.get("environment", "")).strip()
    if environment and not _SAFE_APP_RE.match(environment):
        raise ValueError("Invalid Modal environment format")

    if not require_exec_params:
        return ModalConfig(
            token_id=token_id,
            token_secret=token_secret,
            environment=environment,
        )

    app_name = str(raw.get("app_name", "gpu-boats")).strip()
    if not _SAFE_APP_RE.match(app_name):
        raise ValueError("Invalid Modal app_name format")

    default_image = str(raw.get("default_image", "debian_slim")).strip()
    if not _SAFE_IMAGE_RE.match(default_image) or ".." in default_image:
        raise ValueError("Invalid Modal default_image format")

    try:
        idle_timeout = int(raw.get("idle_timeout_seconds", 300))
    except (TypeError, ValueError) as exc:
        raise ValueError("Modal idle_timeout_seconds must be an integer") from exc
    if not (60 <= idle_timeout <= 3600):
        raise ValueError("Modal idle_timeout_seconds must be between 60 and 3600")

    try:
        max_timeout = int(raw.get("max_timeout_seconds", 7500))
    except (TypeError, ValueError) as exc:
        raise ValueError("Modal max_timeout_seconds must be an integer") from exc
    if not (300 <= max_timeout <= 86_400):
        raise ValueError("Modal max_timeout_seconds must be between 300 and 86400")

    remote_root = validate_remote_root(str(raw.get("remote_root", "/workspace/gpu-boats")))
    python_bin = validate_python_bin(str(raw.get("python_bin", "python3")))

    return ModalConfig(
        token_id=token_id,
        token_secret=token_secret,
        app_name=app_name,
        environment=environment,
        default_image=default_image,
        idle_timeout_seconds=idle_timeout,
        max_timeout_seconds=max_timeout,
        remote_root=remote_root,
        python_bin=python_bin,
    )


class ModalProvider:
    """ComputeProvider executing Sandboxes on Modal via isolated JSON bridge subprocess."""

    def __init__(
        self,
        vault: CredentialVault,
        log_dir: Path,
        *,
        modal_python_bin: str = "python3",
        bridge_script: Path | None = None,
        installation_id: str = "default",
        max_download_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.vault = vault
        self.log_dir = log_dir
        self.modal_python_bin = modal_python_bin
        self.bridge_script = bridge_script or (
            Path(__file__).resolve().with_name("_modal_bridge.py")
        )
        self.installation_id = re.sub(r"[^a-zA-Z0-9_-]", "", installation_id)[:16] or "default"
        self.max_download_bytes = max_download_bytes
        self._session_sandbox_ids: dict[tuple[str, str], str] = {}

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="modal",
            supports_usage_query=False,
            supports_session_list=True,
            supports_named_sessions=True,
            supports_gpu_selection=True,
            supports_file_transfer=True,
            supports_endpoints=True,
            supports_persistent_background_process=True,
            billing_unit="USD",
            execution_model="runtime",
            accelerators=tuple(MODAL_GPU_MAP.keys()),
        )

    def _load_config(
        self, account_id: str, *, require_exec_params: bool = True
    ) -> ModalConfig:
        raw = self.vault.load_account_secret_json(account_id, "modal")
        return validate_modal_credentials(raw, require_exec_params=require_exec_params)

    @contextmanager
    def _isolated_env(self, cfg: ModalConfig) -> Generator[dict[str, str]]:
        """Isolate HOME/XDG in tmpfs so host ~/.modal.toml is never read or modified."""
        self.vault.run_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp_root = Path(tempfile.mkdtemp(prefix="modal-", dir=str(self.vault.run_root)))
        try:
            home_dir = tmp_root / "home"
            xdg_cfg = tmp_root / "xdg_config"
            for d in (home_dir, xdg_cfg):
                d.mkdir(mode=0o700, parents=True, exist_ok=True)
            extra = {
                "MODAL_TOKEN_ID": cfg.token_id,
                "MODAL_TOKEN_SECRET": cfg.token_secret,
            }
            if cfg.environment:
                extra["MODAL_ENVIRONMENT"] = cfg.environment
            yield build_isolated_env(extra, home=home_dir, xdg_config=xdg_cfg)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    async def _call_bridge(
        self,
        account_id: str,
        payload: dict[str, Any],
        *,
        job_id: str | None = None,
        timeout_seconds: int = 120,
        cancel_event: asyncio.Event | None = None,
        raise_on_timeout_or_cancel: bool = True,
        extra_secrets: list[str] | None = None,
        require_exec_params: bool = True,
        allow_stream_error: bool = False,
    ) -> tuple[dict[str, Any], ExecResult]:
        cfg = self._load_config(account_id, require_exec_params=require_exec_params)
        all_secrets = [cfg.token_id, cfg.token_secret, *(extra_secrets or [])]
        sanitizer = LogSanitizer(all_secrets)
        stdin_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        argv = [self.modal_python_bin, str(self.bridge_script)]
        with self._isolated_env(cfg) as env:
            res = await run_sanitized_subprocess(
                argv,
                sanitizer=sanitizer,
                log_dir=self.log_dir,
                job_id=job_id,
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
                env=env,
                stdin_bytes=stdin_bytes,
                extra_secrets=all_secrets,
                capture_raw_stdout=True,
            )
        if res.cancelled or res.timed_out:
            if raise_on_timeout_or_cancel:
                kind = "cancelled" if res.cancelled else f"timed out after {timeout_seconds}s"
                raise RuntimeError(
                    f"Modal bridge {payload.get('action')} {kind}"
                )
            return {"ok": False}, res
        try:
            parsed = json.loads(res.stdout.strip() or "{}")
            if not isinstance(parsed, dict):
                raise ValueError("Modal bridge returned non-object JSON")
        except Exception as exc:
            clean_err = sanitizer.sanitize_line(res.stderr or res.stdout)[:300]
            raise RuntimeError(
                f"Modal bridge invalid JSON response (rc={res.returncode}): {exc}; {clean_err}"
            ) from exc
        if res.returncode != 0 or not parsed.get("ok"):
            if allow_stream_error and parsed.get("stream_error"):
                return parsed, res
            err_msg = sanitizer.sanitize_line(
                str(parsed.get("error") or res.stderr or f"rc={res.returncode}")
            )[:400]
            raise RuntimeError(f"Modal bridge error ({payload.get('action')}): {err_msg}")
        return parsed, res

    def _append_sanitized_job_log(
        self, job_id: str | None, text: str, sanitizer: LogSanitizer, prefix: str = ""
    ) -> None:
        if not job_id or not text:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.log_dir, 0o700)
        log_path = self.log_dir / f"{job_id}.log"
        existing_bytes = log_path.stat().st_size if log_path.exists() else 0
        if existing_bytes >= _MAX_LOG_FILE_BYTES:
            return
        remaining = _MAX_LOG_FILE_BYTES - existing_bytes
        chunks: list[bytes] = []
        written = 0
        truncated = False
        for line in text.splitlines():
            encoded = f"{prefix}{sanitizer.sanitize_line(line)}\n".encode(
                "utf-8", errors="replace"
            )
            if written + len(encoded) > remaining:
                truncated = True
                break
            chunks.append(encoded)
            written += len(encoded)
        if truncated:
            chunks.append(b"[... log output truncated at 20MB limit ...]\n")
        if not chunks:
            return
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, b"".join(chunks))
        finally:
            os.close(fd)

    async def whoami(self, account_id: str) -> WhoamiInfo:
        cfg = self._load_config(account_id, require_exec_params=False)
        await self._call_bridge(
            account_id,
            {
                "action": "whoami",
                "installation_id": self.installation_id,
                "environment": cfg.environment,
            },
            timeout_seconds=30,
            require_exec_params=False,
        )
        return WhoamiInfo(
            provider="modal",
            email=None,
            expires_in=None,
            raw=f"modal_app={cfg.app_name} read_only=true",
        )

    async def get_usage(self, account_id: str) -> UsageInfo:
        sessions = await self.list_sessions(account_id)
        return UsageInfo(
            cu_balance=0.0,
            usage_rate_per_hr=0.0,
            active_assignments=len(sessions),
            raw=f"modal_active_sandboxes={len(sessions)}",
            billing_unit="USD",
        )

    async def list_sessions(self, account_id: str) -> list[RemoteSession]:
        cfg = self._load_config(account_id, require_exec_params=False)
        data, _ = await self._call_bridge(
            account_id,
            {
                "action": "list_sessions",
                "installation_id": self.installation_id,
                "account_id": account_id,
                "environment": cfg.environment,
            },
            timeout_seconds=45,
            require_exec_params=False,
        )
        if "sessions" not in data or not isinstance(data["sessions"], list):
            raise RuntimeError("Modal list_sessions bridge response missing 'sessions' array")
        sessions: list[RemoteSession] = []
        for item in data["sessions"]:
            if not isinstance(item, dict):
                raise RuntimeError("Modal list_sessions entry is not an object")
            raw_eid = item.get("endpoint_id")
            if not isinstance(raw_eid, str) or not raw_eid.strip():
                raise RuntimeError(f"Modal list_sessions entry missing valid endpoint_id: {item!r}")
            eid = raw_eid.strip()
            sessions.append(
                RemoteSession(
                    local_name=str(item["local_name"]) if item.get("local_name") else None,
                    endpoint_id=eid,
                    hardware=str(item.get("hardware") or "MODAL"),
                    shape=str(item.get("shape") or "running"),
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
            raise PreCreateValidationError("Cancelled before Modal Sandbox creation")
        acc_upper = accelerator.upper()
        if acc_upper not in MODAL_GPU_MAP:
            raise PreCreateValidationError(f"Unsupported Modal accelerator: {accelerator}")

        try:
            cfg = self._load_config(account_id)
            safe_session = validate_session_name(session_name)
        except Exception as exc:
            raise PreCreateValidationError(str(exc)) from exc
        # Dynamic timeout respects cfg.max_timeout_seconds (up to 7500s+) instead of 3600s cap
        sandbox_timeout = max(cfg.max_timeout_seconds, cfg.idle_timeout_seconds + 300)
        try:
            data, res = await self._call_bridge(
                account_id,
                {
                    "action": "create_runtime",
                    "app_name": cfg.app_name,
                    "environment": cfg.environment,
                    "default_image": cfg.default_image,
                    "gpu": MODAL_GPU_MAP[acc_upper],
                    "accelerator": acc_upper,
                    "timeout": sandbox_timeout,
                    "idle_timeout": cfg.idle_timeout_seconds,
                    "installation_id": self.installation_id,
                    "account_id": account_id,
                    "session_name": safe_session,
                },
                job_id=job_id,
                timeout_seconds=180,
                cancel_event=cancel_event,
                raise_on_timeout_or_cancel=False,
            )
        except (FileNotFoundError, PermissionError) as exc:
            raise PreCreateValidationError(
                f"Modal Python interpreter unavailable before Sandbox creation: {exc}"
            ) from exc
        if res.cancelled or res.timed_out:
            rolled_back = False
            try:
                rolled_back = await asyncio.shield(
                    self._cleanup_by_session_name(account_id, safe_session, job_id=job_id)
                )
            except BaseException:
                rolled_back = False
            kind = "Cancelled" if res.cancelled else "Timed out"
            if rolled_back:
                raise CreateRolledBackError(
                    f"{kind} during Modal Sandbox creation (remote rollback confirmed)"
                )
            raise RuntimeError(f"{kind} during Modal Sandbox creation")
        sb_id = str(data.get("sandbox_id") or "").strip()
        if not sb_id:
            raise RuntimeError("Modal bridge create_runtime returned empty sandbox_id")
        self._session_sandbox_ids[(account_id, safe_session)] = sb_id
        return sb_id

    async def _cleanup_by_session_name(
        self, account_id: str, safe_session: str, *, job_id: str
    ) -> bool:
        """Terminate any materialized sandbox for safe_session; return True only if confirmed."""
        try:
            sessions = await self.list_sessions(account_id)
        except Exception:
            return False
        matched = [s for s in sessions if s.local_name == safe_session]
        if not matched:
            return False
        for s in matched:
            try:
                stop_res = await self.stop_runtime(account_id, s.endpoint_id, job_id=job_id)
            except Exception:
                return False
            if stop_res.returncode != 0:
                return False
        try:
            after = await self.list_sessions(account_id)
        except Exception:
            return False
        return not any(s.local_name == safe_session for s in after)

    async def _resolve_sandbox_id(self, account_id: str, session_name: str) -> str:
        cached = self._session_sandbox_ids.get((account_id, session_name))
        if cached:
            return cached
        sessions = await self.list_sessions(account_id)
        for s in sessions:
            if s.local_name == session_name or s.endpoint_id == session_name:
                self._session_sandbox_ids[(account_id, session_name)] = s.endpoint_id
                return s.endpoint_id
        return session_name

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
        safe_session = validate_session_name(session_name)
        sb_id = await self._resolve_sandbox_id(account_id, safe_session)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        dest = map_remote_path(session_dir, remote_path)
        try:
            await self._call_bridge(
                account_id,
                {
                    "action": "upload",
                    "sandbox_id": sb_id,
                    "local_path": str(local_path),
                    "remote_path": dest,
                },
                job_id=job_id,
                timeout_seconds=180,
            )
            return ExecResult(returncode=0, stdout=f"uploaded:{dest}", stderr="")
        except Exception as exc:
            return ExecResult(returncode=1, stdout="", stderr=str(exc)[:400])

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
        cfg = self._load_config(account_id)
        safe_session = validate_session_name(session_name)
        sb_id = await self._resolve_sandbox_id(account_id, safe_session)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        clean_env: dict[str, str] = {}
        for k, v in (env_vars or {}).items():
            if not _SAFE_ENV_KEY_RE.match(k):
                raise ValueError(f"Unsafe environment variable key for Modal: {k!r}")
            clean_env[k] = v

        env_secrets = [v for v in clean_env.values() if len(v) >= 6]
        try:
            data, res = await self._call_bridge(
                account_id,
                {
                    "action": "exec",
                    "sandbox_id": sb_id,
                    "session_dir": session_dir,
                    "local_script": str(local_script),
                    "python_bin": cfg.python_bin,
                    "env_vars": clean_env,
                    "timeout": timeout_seconds,
                },
                job_id=job_id,
                timeout_seconds=timeout_seconds + 30,
                cancel_event=cancel_event,
                raise_on_timeout_or_cancel=False,
                extra_secrets=env_secrets,
                allow_stream_error=True,
            )
        except Exception as exc:
            return ExecResult(returncode=1, stdout="", stderr=str(exc)[:400])

        if res.cancelled:
            # Single release owner (P1-02): do NOT call stop_runtime() here; the scheduler's
            # exclusive release cleanup owns remote sandbox termination + absence verification.
            return ExecResult(
                returncode=137,
                stdout="",
                stderr="MODAL_EXEC_CANCELLED",
                cancelled=True,
            )
        if res.timed_out:
            return ExecResult(
                returncode=124,
                stdout="",
                stderr=f"MODAL_EXEC_TIMEOUT ({timeout_seconds}s)",
                timed_out=True,
            )

        raw_out = str(data.get("stdout") or "")
        raw_err = str(data.get("stderr") or "")
        all_secrets = [cfg.token_id, cfg.token_secret, *env_secrets]
        out_san = LogSanitizer(all_secrets)
        err_san = LogSanitizer(all_secrets)
        out_text = "\n".join(out_san.sanitize_line(ln) for ln in raw_out.splitlines())
        err_text = "\n".join(err_san.sanitize_line(ln) for ln in raw_err.splitlines())
        self._append_sanitized_job_log(job_id, raw_out, LogSanitizer(all_secrets))
        self._append_sanitized_job_log(
            job_id, raw_err, LogSanitizer(all_secrets), prefix="[stderr] "
        )
        return ExecResult(
            returncode=int(data.get("returncode", 1)),
            stdout=out_text,
            stderr=err_text,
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
        safe_session = validate_session_name(session_name)
        sb_id = await self._resolve_sandbox_id(account_id, safe_session)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        src = map_remote_path(session_dir, remote_path)
        local_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        effective_max = (
            min(self.max_download_bytes, max_bytes)
            if max_bytes is not None
            else self.max_download_bytes
        )
        try:
            await self._call_bridge(
                account_id,
                {
                    "action": "download",
                    "sandbox_id": sb_id,
                    "remote_path": src,
                    "local_path": str(local_path),
                    "max_bytes": effective_max,
                },
                job_id=job_id,
                timeout_seconds=180,
            )
            oversized = await asyncio.to_thread(
                enforce_local_file_max_bytes, local_path, effective_max
            )
            if oversized is not None:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=(
                        f"ARTIFACT_TOO_LARGE: downloaded file ({oversized} bytes) "
                        f"exceeds max_bytes={effective_max}"
                    ),
                )
            return ExecResult(returncode=0, stdout=f"downloaded:{src}", stderr="")
        except Exception as exc:
            msg = str(exc)[:400]
            if "exceeds max_bytes" in msg or "ARTIFACT_TOO_LARGE" in msg:
                return ExecResult(returncode=1, stdout="", stderr=f"ARTIFACT_TOO_LARGE: {msg}")
            return ExecResult(returncode=1, stdout="", stderr=msg)

    async def stop_runtime(
        self,
        account_id: str,
        session_or_endpoint: str,
        *,
        job_id: str | None = None,
    ) -> ExecResult:
        sb_id = self._session_sandbox_ids.get(
            (account_id, session_or_endpoint), session_or_endpoint
        )
        already_gone = False
        try:
            await self._call_bridge(
                account_id,
                {"action": "terminate", "sandbox_id": sb_id},
                job_id=job_id,
                timeout_seconds=60,
                require_exec_params=False,
            )
        except Exception as exc:
            # Verify via authoritative list_sessions whether sandbox already terminated (P1-4)
            try:
                sessions = await self.list_sessions(account_id)
            except Exception:
                sessions = None
            if sessions is not None and not any(
                s.endpoint_id == sb_id or s.local_name == session_or_endpoint
                for s in sessions
            ):
                already_gone = True
            else:
                return ExecResult(returncode=1, stdout="", stderr=str(exc)[:400])

        for key in [
            k for k, v in self._session_sandbox_ids.items() if k[0] == account_id and v == sb_id
        ]:
            self._session_sandbox_ids.pop(key, None)
        prefix = "already_terminated" if already_gone else "terminated"
        return ExecResult(returncode=0, stdout=f"{prefix}:{sb_id}", stderr="")

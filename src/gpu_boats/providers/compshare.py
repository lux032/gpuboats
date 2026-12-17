"""CompShare (优云智算) ComputeProvider wrapping verified `compshare-cli --json` in isolated env."""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import shlex
import shutil
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gpu_boats.providers._exec import build_isolated_env, run_sanitized_subprocess
from gpu_boats.providers._ssh_transport import (
    build_stdin_env_runner_cmd,
    enforce_local_file_max_bytes,
    map_remote_path,
    parse_remote_byte_size,
    remote_file_size_check_cmd,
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

_SAFE_TOKEN_RE = re.compile(r"^[a-zA-Z0-9._:/-]{1,128}$")
_SAFE_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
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

COMPSHARE_GPU_MAP: dict[str, str] = {
    "RTX4090": "RTX4090",
    "RTX3090": "RTX3090",
    "L40S": "L40S",
    "A100": "A100",
    "H100": "H100",
    "H200": "H200",
    "PRO6000": "PRO6000",
}


@dataclass(frozen=True, slots=True)
class CompShareConfig:
    public_key: str
    private_key: str
    region: str = "cn-wlcb"
    zone: str = ""
    default_image: str = ""
    max_price: float | None = None
    remote_root: str = "/workspace/gpu-boats"
    python_bin: str = "python3"
    prefer_modelscope_mirror: bool = True


def validate_compshare_credentials(
    raw: dict[str, Any], *, require_exec_params: bool = True
) -> CompShareConfig:
    """Validate CompShare (优云智算) API key pair and optional region/pricing guardrails."""
    public_key = str(raw.get("public_key", "")).strip()
    private_key = str(raw.get("private_key", "")).strip()
    if len(public_key) < 6:
        raise ValueError("CompShare public_key is required (min 6 characters)")
    if len(private_key) < 6:
        raise ValueError("CompShare private_key is required (min 6 characters)")

    if not require_exec_params:
        return CompShareConfig(public_key=public_key, private_key=private_key)

    region = str(raw.get("region", "cn-wlcb")).strip()
    if not _SAFE_TOKEN_RE.match(region) or ".." in region:
        raise ValueError("Invalid CompShare region format")

    zone = str(raw.get("zone", "")).strip()
    if zone and (not _SAFE_TOKEN_RE.match(zone) or ".." in zone):
        raise ValueError("Invalid CompShare zone format")

    default_image = str(raw.get("default_image", "")).strip()
    if default_image and (not _SAFE_TOKEN_RE.match(default_image) or ".." in default_image):
        raise ValueError("Invalid CompShare default_image format")

    raw_max_price = raw.get("max_price")
    max_price: float | None = None
    if raw_max_price is not None and str(raw_max_price).strip() != "":
        try:
            max_price = float(raw_max_price)
        except (TypeError, ValueError) as exc:
            raise ValueError("CompShare max_price must be a positive number") from exc
        if max_price <= 0:
            raise ValueError("CompShare max_price must be > 0")

    remote_root = validate_remote_root(str(raw.get("remote_root", "/workspace/gpu-boats")))
    python_bin = validate_python_bin(str(raw.get("python_bin", "python3")))
    prefer_mirror = bool(raw.get("prefer_modelscope_mirror", True))

    return CompShareConfig(
        public_key=public_key,
        private_key=private_key,
        region=region,
        zone=zone,
        default_image=default_image,
        max_price=max_price,
        remote_root=remote_root,
        python_bin=python_bin,
        prefer_modelscope_mirror=prefer_mirror,
    )


def _extract_json_payload(stdout: str) -> Any:
    text = stdout.strip()
    if not text:
        raise ValueError("Empty JSON output from compshare CLI")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Handle CLI notices printed before the JSON object/array
        for start_char in ("{", "["):
            idx = text.find(start_char)
            if idx != -1:
                try:
                    return json.loads(text[idx:])
                except json.JSONDecodeError:
                    continue
        raise


def _extract_items(payload: Any, *, strict: bool = False) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        if strict and any(not isinstance(x, dict) for x in payload):
            raise RuntimeError("CompShare list payload contains non-object entry")
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ("data", "instances", "items", "list", "UHostSet", "DataSet"):
            if key not in payload:
                continue
            val = payload[key]
            if isinstance(val, list):
                if strict and any(not isinstance(x, dict) for x in val):
                    raise RuntimeError(f"CompShare '{key}' list contains non-object entry")
                return [x for x in val if isinstance(x, dict)]
            if isinstance(val, dict):
                return _extract_items(val, strict=strict)
    if strict:
        raise RuntimeError("CompShare instance list payload has unrecognized schema")
    return []


class CompShareProvider:
    """ComputeProvider wrapping `compshare --json` with per-call tmpfs HOME/XDG isolation."""

    def __init__(
        self,
        vault: CredentialVault,
        log_dir: Path,
        *,
        compshare_bin: str = "compshare",
        installation_id: str = "default",
        ready_timeout_seconds: int = 240,
    ) -> None:
        self.vault = vault
        self.log_dir = log_dir
        self.compshare_bin = compshare_bin
        self.installation_id = re.sub(r"[^a-zA-Z0-9_-]", "", installation_id)[:16] or "default"
        self.ready_timeout_seconds = ready_timeout_seconds
        self._session_instance_ids: dict[tuple[str, str], str] = {}

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="compshare",
            supports_usage_query=False,
            supports_session_list=True,
            supports_named_sessions=True,
            supports_gpu_selection=True,
            supports_file_transfer=True,
            supports_endpoints=True,
            supports_persistent_background_process=True,
            billing_unit="CNY",
            execution_model="runtime",
            accelerators=tuple(COMPSHARE_GPU_MAP.keys()),
        )

    def _name_prefix(self) -> str:
        return f"gb-{self.installation_id}-"

    def _tagged_name(self, session_name: str) -> str:
        return f"{self._name_prefix()}{validate_session_name(session_name)}"

    def _extract_owned_session_name(self, raw_name: str | None) -> str | None:
        if not raw_name:
            return None
        prefix = self._name_prefix()
        if raw_name.startswith(prefix):
            return raw_name[len(prefix) :] or None
        return None

    def _load_config(
        self, account_id: str, *, require_exec_params: bool = True
    ) -> CompShareConfig:
        raw = self.vault.load_account_secret_json(account_id, "compshare")
        return validate_compshare_credentials(raw, require_exec_params=require_exec_params)

    @contextmanager
    def _isolated_cli_env(self, cfg: CompShareConfig) -> Generator[dict[str, str]]:
        """Create an isolated tmpfs HOME/XDG directory so ~/.config/compshare is never touched."""
        self.vault.run_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp_root = Path(tempfile.mkdtemp(prefix="cs-", dir=str(self.vault.run_root)))
        try:
            home_dir = tmp_root / "home"
            xdg_cfg = tmp_root / "xdg_config"
            xdg_cache = tmp_root / "xdg_cache"
            for d in (home_dir, xdg_cfg, xdg_cache):
                d.mkdir(mode=0o700, parents=True, exist_ok=True)
            env = build_isolated_env(
                {
                    "COMPSHARE_PUBLIC_KEY": cfg.public_key,
                    "COMPSHARE_PRIVATE_KEY": cfg.private_key,
                },
                home=home_dir,
                xdg_config=xdg_cfg,
                xdg_cache=xdg_cache,
            )
            yield env
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    async def _run_cli(
        self,
        account_id: str,
        args: list[str],
        *,
        job_id: str | None = None,
        timeout_seconds: int = 120,
        cancel_event: asyncio.Event | None = None,
        capture_raw_stdout: bool = True,
        json_mode: bool = True,
        extra_secrets: list[str] | None = None,
        stdin_bytes: bytes | None = None,
        require_exec_params: bool = True,
    ) -> ExecResult:
        cfg = self._load_config(account_id, require_exec_params=require_exec_params)
        all_secrets = [cfg.public_key, cfg.private_key, *(extra_secrets or [])]
        sanitizer = LogSanitizer(all_secrets)
        argv = (
            [self.compshare_bin, "--json", *args]
            if json_mode
            else [self.compshare_bin, *args]
        )
        with self._isolated_cli_env(cfg) as env:
            return await run_sanitized_subprocess(
                argv,
                sanitizer=sanitizer,
                log_dir=self.log_dir,
                job_id=job_id,
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
                env=env,
                stdin_bytes=stdin_bytes,
                extra_secrets=all_secrets,
                capture_raw_stdout=capture_raw_stdout,
            )

    async def whoami(self, account_id: str) -> WhoamiInfo:
        res = await self._run_cli(
            account_id, ["doctor"], timeout_seconds=30, require_exec_params=False
        )
        if res.returncode != 0:
            raise RuntimeError(f"CompShare doctor failed (rc={res.returncode}): {res.stderr[:300]}")
        return WhoamiInfo(
            provider="compshare",
            email=None,
            expires_in=None,
            raw="compshare_doctor_ok",
        )

    async def get_usage(self, account_id: str) -> UsageInfo:
        sessions = await self.list_sessions(account_id)
        return UsageInfo(
            cu_balance=0.0,
            usage_rate_per_hr=0.0,
            active_assignments=len(sessions),
            raw=f"compshare_active_instances={len(sessions)}",
            billing_unit="CNY",
        )

    async def list_sessions(self, account_id: str) -> list[RemoteSession]:
        res = await self._run_cli(
            account_id,
            ["instance", "list", "--all"],
            timeout_seconds=45,
            require_exec_params=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"CompShare instance list failed (rc={res.returncode}): {res.stderr[:300]}"
            )
        payload = _extract_json_payload(res.stdout)
        items = _extract_items(payload, strict=True)
        sessions: list[RemoteSession] = []
        for item in items:
            state = str(
                item.get("State") or item.get("state") or item.get("status") or ""
            ).lower()
            if state in {"deleted", "terminated", "released"}:
                continue
            inst_id = str(
                item.get("UHostId") or item.get("id") or item.get("instance_id") or ""
            ).strip()
            if not inst_id:
                raise RuntimeError(
                    f"CompShare non-terminal instance (state={state!r}) missing UHostId/id"
                )
            raw_name = str(item.get("Name") or item.get("name") or "").strip() or None
            owned = self._extract_owned_session_name(raw_name)
            gpu = str(item.get("GpuType") or item.get("gpu") or item.get("gpu_type") or "GPU")
            sessions.append(
                RemoteSession(
                    local_name=owned,
                    endpoint_id=inst_id,
                    hardware=gpu,
                    shape=state or "running",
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
            raise PreCreateValidationError("Cancelled before CompShare instance creation")
        gpu = COMPSHARE_GPU_MAP.get(accelerator.upper())
        if gpu is None:
            raise PreCreateValidationError(f"Unsupported CompShare accelerator: {accelerator}")

        try:
            cfg = self._load_config(account_id)
            safe_session = validate_session_name(session_name)
        except Exception as exc:
            raise PreCreateValidationError(str(exc)) from exc
        tagged_name = self._tagged_name(safe_session)
        args = [
            "instance",
            "create",
            "--gpu",
            gpu,
            "--count",
            "1",
            "--region",
            cfg.region,
            "--name",
            tagged_name,
            "--no-us3",
            "--no-cfs",
            "--yes",
            "--wait",
            "--timeout",
            str(self.ready_timeout_seconds),
        ]
        if cfg.zone:
            args.extend(["--zone", cfg.zone])
        if cfg.default_image:
            args.extend(["--image", cfg.default_image])
        if cfg.max_price is not None:
            args.extend(["--max-price", str(cfg.max_price)])

        try:
            res = await self._run_cli(
                account_id,
                args,
                job_id=job_id,
                timeout_seconds=self.ready_timeout_seconds + 30,
                cancel_event=cancel_event,
                capture_raw_stdout=True,
            )
        except (FileNotFoundError, PermissionError) as exc:
            raise PreCreateValidationError(
                f"CompShare CLI unavailable before instance creation: {exc}"
            ) from exc
        if res.cancelled or res.timed_out or res.returncode != 0:
            rolled_back = False
            try:
                rolled_back = await asyncio.shield(
                    self._cleanup_by_session_name(account_id, safe_session, job_id=job_id)
                )
            except BaseException:
                rolled_back = False
            if res.cancelled:
                detail = "Cancelled during CompShare instance creation"
            elif res.timed_out:
                detail = f"Timed out after {self.ready_timeout_seconds}s during CompShare creation"
            else:
                detail = (
                    f"CompShare instance create failed (rc={res.returncode}): "
                    f"{res.stderr[:300]}"
                )
            if rolled_back:
                raise CreateRolledBackError(f"{detail} (remote rollback confirmed)")
            raise RuntimeError(detail)

        payload = _extract_json_payload(res.stdout)
        inst_id = self._extract_created_id(payload)
        if not inst_id:
            # Fallback: look up by our unique installation_id-scoped name
            sessions = await self.list_sessions(account_id)
            matched = next((s for s in sessions if s.local_name == safe_session), None)
            if matched is None:
                raise RuntimeError("CompShare instance create returned no instance ID")
            inst_id = matched.endpoint_id

        self._session_instance_ids[(account_id, safe_session)] = inst_id
        return inst_id

    @staticmethod
    def _extract_created_id(payload: Any) -> str:
        if isinstance(payload, dict):
            for key in ("UHostId", "id", "instance_id", "InstanceId"):
                val = payload.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            for container_key in ("data", "instance", "result"):
                nested = payload.get(container_key)
                if isinstance(nested, dict):
                    found = CompShareProvider._extract_created_id(nested)
                    if found:
                        return found
                elif isinstance(nested, list) and nested:
                    found = CompShareProvider._extract_created_id(nested[0])
                    if found:
                        return found
        return ""

    async def _cleanup_by_session_name(
        self, account_id: str, safe_session: str, *, job_id: str
    ) -> bool:
        """Stop any materialized instance for safe_session; return True ONLY if confirmed gone."""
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

    async def _resolve_instance_id(self, account_id: str, session_name: str) -> str:
        cached = self._session_instance_ids.get((account_id, session_name))
        if cached:
            return cached
        sessions = await self.list_sessions(account_id)
        for s in sessions:
            if s.local_name == session_name or s.endpoint_id == session_name:
                self._session_instance_ids[(account_id, session_name)] = s.endpoint_id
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
        _allow_exec_dir: bool = False,
    ) -> ExecResult:
        cfg = self._load_config(account_id)
        safe_session = validate_session_name(session_name)
        inst_id = await self._resolve_instance_id(account_id, safe_session)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        dest = map_remote_path(session_dir, remote_path, allow_exec_dir=_allow_exec_dir)
        parent = dest.rsplit("/", 1)[0]

        mk_cmd = (
            ["instance", "ssh", inst_id, "--", "sh", "-c",
             f"mkdir -p {shlex.quote(parent)} && chmod 700 {shlex.quote(parent)}"]
            if _allow_exec_dir
            else ["instance", "ssh", inst_id, "--", "mkdir", "-p", parent]
        )
        mk = await self._run_cli(
            account_id,
            mk_cmd,
            job_id=job_id,
            timeout_seconds=45,
            capture_raw_stdout=False,
            json_mode=False,
        )
        if mk.returncode != 0:
            return mk

        return await self._run_cli(
            account_id,
            ["instance", "cp", inst_id, str(local_path), f":{dest}"],
            job_id=job_id,
            timeout_seconds=180,
            capture_raw_stdout=False,
            json_mode=False,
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
        cfg = self._load_config(account_id)
        safe_session = validate_session_name(session_name)
        inst_id = await self._resolve_instance_id(account_id, safe_session)
        session_dir = f"{cfg.remote_root}/{safe_session}"

        inv_id = secrets.token_hex(6)
        remote_script_rel = f".gb_exec/run-{inv_id}.py"
        remote_script_abs = f"{session_dir}/{remote_script_rel}"
        up = await self.upload(
            account_id,
            safe_session,
            local_script,
            remote_script_rel,
            job_id=job_id,
            _allow_exec_dir=True,
        )
        if up.returncode != 0:
            return up

        merged_env = dict(env_vars or {})
        if cfg.prefer_modelscope_mirror:
            merged_env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            merged_env.setdefault("MODELSCOPE_CACHE", "/workspace/.cache/modelscope")

        remote_shell, env_stdin, secret_vals = build_stdin_env_runner_cmd(
            session_dir=session_dir,
            remote_script_abs=remote_script_abs,
            python_bin=cfg.python_bin,
            env_vars=merged_env,
        )
        return await self._run_cli(
            account_id,
            ["instance", "ssh", inst_id, "--", "sh", "-c", remote_shell],
            job_id=job_id,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
            capture_raw_stdout=False,
            json_mode=False,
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
        safe_session = validate_session_name(session_name)
        inst_id = await self._resolve_instance_id(account_id, safe_session)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        src = map_remote_path(session_dir, remote_path)
        if max_bytes is not None:
            sz_res = await self._run_cli(
                account_id,
                ["instance", "ssh", inst_id, "--", "sh", "-c", remote_file_size_check_cmd(src)],
                job_id=job_id,
                timeout_seconds=30,
                capture_raw_stdout=True,
                json_mode=False,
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
        local_path.parent.mkdir(parents=True, exist_ok=True)
        res = await self._run_cli(
            account_id,
            ["instance", "cp", inst_id, f":{src}", str(local_path)],
            job_id=job_id,
            timeout_seconds=180,
            capture_raw_stdout=False,
            json_mode=False,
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

    async def stop_runtime(
        self,
        account_id: str,
        session_or_endpoint: str,
        *,
        job_id: str | None = None,
    ) -> ExecResult:
        inst_id = self._session_instance_ids.get(
            (account_id, session_or_endpoint), session_or_endpoint
        )
        # Step 1: Stop instance first (ignore only if already stopped; fail if delete fails)
        stop_res = await self._run_cli(
            account_id,
            ["instance", "stop", inst_id, "--yes", "--wait", "--timeout", "120"],
            job_id=job_id,
            timeout_seconds=150,
            capture_raw_stdout=True,
            require_exec_params=False,
        )
        # Step 2: Delete instance completely to halt storage & compute billing
        del_res = await self._run_cli(
            account_id,
            ["instance", "delete", inst_id, "--yes", "--wait", "--timeout", "120"],
            job_id=job_id,
            timeout_seconds=150,
            capture_raw_stdout=True,
            require_exec_params=False,
        )
        if del_res.returncode != 0:
            # Verify via authoritative list_sessions whether instance was already deleted (P1-4)
            try:
                sessions = await self.list_sessions(account_id)
            except Exception:
                sessions = None
            if sessions is not None and not any(
                s.endpoint_id == inst_id or s.local_name == session_or_endpoint
                for s in sessions
            ):
                for key in [
                    k
                    for k, v in self._session_instance_ids.items()
                    if k[0] == account_id and v == inst_id
                ]:
                    self._session_instance_ids.pop(key, None)
                return ExecResult(returncode=0, stdout=f"already_deleted:{inst_id}", stderr="")
            err = del_res.stderr or stop_res.stderr or f"delete rc={del_res.returncode}"
            return ExecResult(returncode=del_res.returncode, stdout="", stderr=err)

        for key in [
            k for k, v in self._session_instance_ids.items() if k[0] == account_id and v == inst_id
        ]:
            self._session_instance_ids.pop(key, None)
        return ExecResult(returncode=0, stdout=f"deleted:{inst_id}", stderr="")

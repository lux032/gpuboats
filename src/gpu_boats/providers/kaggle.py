"""Kaggle Kernels Batch ComputeProvider via official `kaggle` CLI (batch_kernel only)."""

from __future__ import annotations

import asyncio
import base64
import csv
import gzip
import io
import json
import logging
import os
import re
import shutil
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gpu_boats.providers._exec import build_isolated_env, run_sanitized_subprocess
from gpu_boats.providers._ssh_transport import validate_session_name
from gpu_boats.providers.base import (
    ExecResult,
    PreCreateValidationError,
    ProviderCapabilities,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
)
from gpu_boats.security import CredentialVault, LogSanitizer, safe_resolve_under

MAX_KAGGLE_INPUT_BYTES = 8 * 1024 * 1024  # 8 MB hard cap for bundled script inputs
MAX_KAGGLE_INPUT_FILES = 64
MAX_KAGGLE_OUTPUT_FILES = 128
MAX_KAGGLE_OUTPUT_BYTES = 512 * 1024 * 1024  # 512 MB output safety cap
logger = logging.getLogger(__name__)

_SAFE_USER_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
_SAFE_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SLUG_STRIP_RE = re.compile(r"[^a-z0-9-]+")

KAGGLE_ACCELERATOR_MAP: dict[str, tuple[str | None, bool, bool]] = {
    # canonical -> (kaggle --accelerator flag, enable_gpu, enable_tpu)
    "CPU": (None, False, False),
    "T4": ("NvidiaTeslaT4", True, False),
    "L4": ("NvidiaL4", True, False),
    "RTXPRO6000": ("NvidiaRtxPro6000", True, False),
    "TPU_V5E8": ("TpuV5E8", False, True),
    "TPU_V6E8": ("TpuV6E8", False, True),
}


@dataclass(frozen=True, slots=True)
class KaggleConfig:
    username: str
    api_key: str
    enable_internet: bool = True


def validate_kaggle_credentials(raw: dict[str, Any]) -> KaggleConfig:
    """Validate Kaggle username + API key (stored encrypted; unsealed to tmpfs kaggle.json)."""
    username = str(raw.get("username", "")).strip()
    api_key = str(raw.get("api_key") or raw.get("key") or "").strip()
    if not _SAFE_USER_RE.match(username):
        raise ValueError(f"Invalid Kaggle username: {username!r}")
    if len(api_key) < 8:
        raise ValueError("Kaggle api_key is required (min 8 characters)")
    enable_internet = bool(raw.get("enable_internet", True))
    return KaggleConfig(
        username=username,
        api_key=api_key,
        enable_internet=enable_internet,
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


def _normalize_rel_input(remote_path: str) -> str:
    rel = remote_path.strip()
    if rel.startswith("/content/"):
        rel = rel[len("/content/") :]
    elif rel.startswith("/kaggle/working/"):
        rel = rel[len("/kaggle/working/") :]
    rel = rel.lstrip("/")
    if not rel or ".." in rel or "\\" in rel or "\x00" in rel:
        raise ValueError(f"Invalid Kaggle remote path: {remote_path!r}")
    parts = [p for p in rel.split("/") if p]
    if not parts or any(p in {".", ".."} for p in parts):
        raise ValueError(f"Invalid Kaggle relative path: {remote_path!r}")
    if parts[0] in {".gb_exec", ".pgids"}:
        raise ValueError(f"Reserved internal directory in Kaggle path: {remote_path!r}")
    return "/".join(parts)


def _build_runner_script(
    user_script: str,
    input_bundle_b64: str,
    env_vars: dict[str, str],
) -> str:
    """Build a self-contained Kaggle batch runner with safe bounded archive extraction."""
    safe_env: dict[str, str] = {}
    for k, v in env_vars.items():
        if not _SAFE_ENV_KEY_RE.match(k):
            raise ValueError(f"Unsafe environment variable key for Kaggle: {k!r}")
        if k in _BLOCKED_EXEC_ENV_KEYS:
            continue
        safe_env[k] = v

    lines = [
        '"""GPU.Boats Kaggle Kernels controlled batch runner."""',
        "import base64, io, json, os, pathlib, shutil, subprocess, sys, tarfile",
        "",
        "WORKDIR = pathlib.Path('/kaggle/working')",
        "WORKDIR.mkdir(parents=True, exist_ok=True)",
        "CONTENT_DIR = pathlib.Path('/content')",
        "try:",
        "    CONTENT_DIR.mkdir(parents=True, exist_ok=True)",
        "except OSError:",
        "    # Fallback directly to WORKDIR (never a child dir of WORKDIR to prevent recursion)",
        "    CONTENT_DIR = WORKDIR",
        "",
        f"BUNDLE_B64 = {json.dumps(input_bundle_b64)}",
        "MAX_FILES = 64",
        "MAX_TOTAL_BYTES = 32 * 1024 * 1024",
        "",
        "def _safe_extract(b64_data: str, dest: pathlib.Path) -> None:",
        "    if not b64_data:",
        "        return",
        "    raw = base64.b64decode(b64_data)",
        "    dest_resolved = dest.resolve()",
        "    file_count = 0",
        "    total_bytes = 0",
        "    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as tf:",
        "        for member in tf.getmembers():",
        "            if member.issym() or member.islnk() or member.isdev():",
        "                raise RuntimeError(f'Blocked unsafe archive member: {member.name}')",
        "            if not member.isfile():",
        "                continue",
        "            file_count += 1",
        "            if file_count > MAX_FILES:",
        "                raise RuntimeError('Input bundle exceeds max file count')",
        "            total_bytes += int(member.size)",
        "            if total_bytes > MAX_TOTAL_BYTES:",
        "                raise RuntimeError('Input bundle exceeds max unpacked byte cap')",
        "            target = (dest_resolved / member.name).resolve()",
        "            if not str(target).startswith(str(dest_resolved) + os.sep):",
        "                raise RuntimeError(f'Blocked path traversal in bundle: {member.name}')",
        "            target.parent.mkdir(parents=True, exist_ok=True)",
        "            src = tf.extractfile(member)",
        "            if src is not None:",
        "                target.write_bytes(src.read())",
        "",
        "_safe_extract(BUNDLE_B64, WORKDIR)",
        "if CONTENT_DIR != WORKDIR:",
        "    for item in WORKDIR.rglob('*'):",
        "        if item.is_file() and not item.is_symlink():",
        "            rel = item.relative_to(WORKDIR)",
        "            dst = CONTENT_DIR / rel",
        "            if not dst.exists():",
        "                dst.parent.mkdir(parents=True, exist_ok=True)",
        "                shutil.copy2(item, dst)",
        f"USER_SCRIPT = {json.dumps(user_script)}",
        "EXEC_DIR = WORKDIR / '.gb_exec'",
        "EXEC_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)",
        "script_file = EXEC_DIR / '_gpuboats_user_script.py'",
        "script_file.write_text(USER_SCRIPT, encoding='utf-8')",
        "run_env = os.environ.copy()",
        f"run_env.update({json.dumps(safe_env)})",
        "run_env['GPUBOATS_WORKDIR'] = str(WORKDIR)",
        "run_env['PYTHONSAFEPATH'] = '1'",
        "proc = subprocess.run(",
        "    [sys.executable, '-u', str(script_file)], env=run_env, cwd=str(WORKDIR)",
        ")",
        "shutil.rmtree(EXEC_DIR, ignore_errors=True)",
        "if CONTENT_DIR != WORKDIR:",
        "    for item in CONTENT_DIR.rglob('*'):",
        "        if item.is_file() and not item.is_symlink():",
        "            rel = item.relative_to(CONTENT_DIR)",
        "            dst = WORKDIR / rel",
        "            if not dst.exists():",
        "                dst.parent.mkdir(parents=True, exist_ok=True)",
        "                shutil.copy2(item, dst)",
        "raise SystemExit(proc.returncode)",
    ]
    return "\n".join(lines) + "\n"


_KAGGLE_EXACT_STATUSES = frozenset(
    {
        "complete",
        "error",
        "cancelacknowledged",
        "cancelrequested",
        "running",
        "queued",
    }
)


def _parse_kaggle_status(output: str) -> str:
    """Strictly parse official Kaggle CLI kernel status lines; fail-closed to 'unknown' (P1-08).

    Every non-empty line MUST strictly match an official status format via fullmatch; any
    unrecognized line, trailing error text, or conflicting status fails closed to 'unknown'.
    """
    found: set[str] = set()
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_quoted = re.fullmatch(
            r'[^\r\n]+\s+has status\s+"(?:KernelStatus\.)?([a-zA-Z]+)"',
            line,
            flags=re.IGNORECASE,
        )
        if m_quoted is not None:
            cand = m_quoted.group(1).strip().lower()
            if cand in _KAGGLE_EXACT_STATUSES:
                found.add(cand)
                continue
            return "unknown"
        m_enum = re.fullmatch(
            r"(?:status\s*[:=]\s*)?(?:KernelStatus\.)?([a-zA-Z]+)",
            line,
            flags=re.IGNORECASE,
        )
        if m_enum is not None:
            cand = m_enum.group(1).strip().lower()
            if cand in _KAGGLE_EXACT_STATUSES:
                found.add(cand)
                continue
            return "unknown"
        # Any non-empty unrecognized line in stdout fails closed (P1-08)
        return "unknown"
    if len(found) == 1:
        return next(iter(found))
    return "unknown"


class KaggleProvider:
    """ComputeProvider executing private batch scripts on Kaggle Kernels (free GPU/TPU quota)."""

    def __init__(
        self,
        vault: CredentialVault,
        log_dir: Path,
        staging_dir: Path,
        *,
        kaggle_bin: str = "kaggle",
        installation_id: str = "default",
        poll_interval_seconds: float = 5.0,
    ) -> None:
        self.vault = vault
        self.log_dir = log_dir
        # Persist staging OUTSIDE vault.run_root (/dev/shm) so startup PID cleanup never deletes it
        self.staging_root = staging_dir / "kaggle"
        self.kaggle_bin = kaggle_bin
        self.installation_id = (
            _SLUG_STRIP_RE.sub("-", installation_id.lower()).strip("-")[:10] or "default"
        )
        self.poll_interval_seconds = poll_interval_seconds
        self._session_meta: dict[tuple[str, str], dict[str, Any]] = {}
        self._ref_to_session: dict[tuple[str, str], str] = {}
        self._failed_cleanup_dirs: set[Path] = set()

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="kaggle",
            supports_usage_query=False,
            supports_session_list=True,
            supports_named_sessions=True,
            supports_gpu_selection=True,
            supports_file_transfer=True,
            supports_endpoints=False,
            supports_persistent_background_process=False,
            billing_unit="FREE_QUOTA",
            execution_model="batch_kernel",
            accelerators=tuple(KAGGLE_ACCELERATOR_MAP.keys()),
        )

    def _slug_prefix(self) -> str:
        return f"gb-{self.installation_id}-"

    def _make_slug(self, session_name: str) -> str:
        clean = _SLUG_STRIP_RE.sub("-", validate_session_name(session_name).lower()).strip("-")
        prefix = self._slug_prefix()
        max_body = max(6, 50 - len(prefix))
        return f"{prefix}{clean[:max_body]}".rstrip("-")

    def _extract_owned_session(self, slug: str) -> str | None:
        prefix = self._slug_prefix()
        if slug.startswith(prefix):
            return slug[len(prefix) :] or None
        return None

    def _load_config(self, account_id: str) -> KaggleConfig:
        raw = self.vault.load_account_secret_json(account_id, "kaggle")
        return validate_kaggle_credentials(raw)

    def _session_stage_dir(self, account_id: str, session_name: str) -> Path:
        safe_acc = re.sub(r"[^a-zA-Z0-9_-]", "_", account_id)
        safe_sess = validate_session_name(session_name)
        return safe_resolve_under(self.staging_root, f"{safe_acc}/{safe_sess}")

    async def _run_cli(
        self,
        account_id: str,
        args: list[str],
        *,
        job_id: str | None = None,
        timeout_seconds: int = 120,
        cancel_event: asyncio.Event | None = None,
        capture_raw_stdout: bool = True,
        extra_secrets: list[str] | None = None,
    ) -> ExecResult:
        cfg = self._load_config(account_id)
        kaggle_json = json.dumps({"username": cfg.username, "key": cfg.api_key}).encode("utf-8")
        all_secrets = [cfg.api_key, *(extra_secrets or [])]
        sanitizer = LogSanitizer(all_secrets)
        async with self.vault.unseal_secret_files(
            account_id, {"kaggle.json": kaggle_json}
        ) as paths:
            cfg_dir = paths["kaggle.json"].parent
            env = build_isolated_env(
                {"KAGGLE_CONFIG_DIR": str(cfg_dir)},
                home=cfg_dir,
                xdg_config=cfg_dir,
                xdg_cache=cfg_dir,
            )
            return await run_sanitized_subprocess(
                [self.kaggle_bin, *args],
                sanitizer=sanitizer,
                log_dir=self.log_dir,
                job_id=job_id,
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
                env=env,
                extra_secrets=all_secrets,
                capture_raw_stdout=capture_raw_stdout,
            )

    async def whoami(self, account_id: str) -> WhoamiInfo:
        cfg = self._load_config(account_id)
        res = await self._run_cli(
            account_id,
            ["kernels", "list", "--mine", "--page", "1", "--page-size", "1", "--csv"],
            timeout_seconds=30,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Kaggle credential check failed (rc={res.returncode}): {res.stderr[:300]}"
            )
        return WhoamiInfo(
            provider="kaggle",
            email=cfg.username,
            expires_in=None,
            raw=f"kaggle_user={cfg.username}",
        )

    async def get_usage(self, account_id: str) -> UsageInfo:
        sessions = await self.list_sessions(account_id)
        return UsageInfo(
            cu_balance=0.0,
            usage_rate_per_hr=0.0,
            active_assignments=len(sessions),
            raw=f"kaggle_free_quota active_kernels={len(sessions)}",
            billing_unit="FREE_QUOTA",
        )

    async def list_sessions(self, account_id: str) -> list[RemoteSession]:
        """Paginate `kaggle kernels list --mine --csv` and inspect active kernels."""
        page_size = 50
        max_pages = 20
        rows: list[dict[str, str]] = []
        completed = False
        for page in range(1, max_pages + 1):
            res = await self._run_cli(
                account_id,
                [
                    "kernels",
                    "list",
                    "--mine",
                    "--page",
                    str(page),
                    "--page-size",
                    str(page_size),
                    "--csv",
                ],
                timeout_seconds=45,
            )
            if res.returncode != 0:
                raise RuntimeError(
                    f"Kaggle kernels list failed (rc={res.returncode}): {res.stderr[:300]}"
                )
            raw_csv = res.stdout.strip()
            if raw_csv.lower() == "no kernels found":
                completed = True
                break
            if not raw_csv:
                raise RuntimeError(
                    f"Kaggle kernels list page {page} returned empty output without CSV header"
                )
            csv_reader = csv.DictReader(io.StringIO(raw_csv))
            fieldnames = [f.strip() for f in (csv_reader.fieldnames or []) if f]
            if "ref" not in fieldnames:
                raise RuntimeError(
                    f"Kaggle kernels list CSV missing 'ref' column (headers={fieldnames!r})"
                )
            page_rows = list(csv_reader)
            if not page_rows:
                completed = True
                break
            rows.extend(page_rows)
            if len(page_rows) < page_size:
                completed = True
                break
        if not completed:
            raise RuntimeError(
                f"Kaggle kernels list pagination truncated after {max_pages} pages "
                f"({len(rows)} rows fetched)"
            )

        sessions: list[RemoteSession] = []
        seen_refs: set[str] = set()
        for row in rows:
            ref = str(row.get("ref") or "").strip()
            if not ref:
                raise RuntimeError(f"Kaggle kernels list CSV row missing 'ref': {row!r}")
            if ref in seen_refs:
                continue
            slug = ref.split("/", 1)[-1].lower()
            owned = self._extract_owned_session(slug)
            if owned is None:
                continue
            # Check status only for kernels owned by this installation_id
            st_res = await self._run_cli(
                account_id, ["kernels", "status", ref], timeout_seconds=20
            )
            if st_res.returncode != 0:
                raise RuntimeError(
                    f"Kaggle kernel status check failed for '{ref}': {st_res.stderr[:200]}"
                )
            st = _parse_kaggle_status(st_res.stdout)
            # Fail closed (P1-09): only confirmed terminal states are excluded; any unknown
            # or non-terminal state MUST remain reported as active.
            if st not in {"complete", "error", "cancelacknowledged", "cancelled", "canceled"}:
                seen_refs.add(ref)
                local_name = self._ref_to_session.get((account_id, ref), owned)
                sessions.append(
                    RemoteSession(
                        local_name=local_name,
                        endpoint_id=ref,
                        hardware="KAGGLE",
                        shape=st,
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
            raise PreCreateValidationError("Cancelled before Kaggle kernel staging")
        acc_upper = accelerator.upper()
        if acc_upper not in KAGGLE_ACCELERATOR_MAP:
            raise PreCreateValidationError(f"Unsupported Kaggle accelerator: {accelerator}")

        try:
            cfg = self._load_config(account_id)
            safe_session = validate_session_name(session_name)
        except Exception as exc:
            raise PreCreateValidationError(str(exc)) from exc
        slug = self._make_slug(safe_session)
        kernel_ref = f"{cfg.username}/{slug}"

        stage_dir = self._session_stage_dir(account_id, safe_session)
        inputs_dir = stage_dir / "inputs"
        outputs_dir = stage_dir / "outputs"
        for d in (stage_dir, inputs_dir, outputs_dir):
            d.mkdir(parents=True, exist_ok=True, mode=0o700)

        self._session_meta[(account_id, safe_session)] = {
            "kernel_ref": kernel_ref,
            "slug": slug,
            "accelerator": acc_upper,
            "stage_dir": stage_dir,
            "pushed": False,
            "input_bytes": 0,
            "input_files": 0,
        }
        self._ref_to_session[(account_id, kernel_ref)] = safe_session
        return kernel_ref

    async def upload(
        self,
        account_id: str,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        job_id: str,
    ) -> ExecResult:
        safe_session = validate_session_name(session_name)
        meta = self._session_meta.get((account_id, safe_session))
        if meta is None:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=f"Kaggle session '{safe_session}' not initialized",
            )
        def _inspect_source(path: Path) -> tuple[bool, int]:
            if not path.exists() or path.is_symlink():
                return False, 0
            return True, path.stat().st_size

        valid_src, file_size = await asyncio.to_thread(_inspect_source, local_path)
        if not valid_src:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr="Upload source missing or symlink not permitted",
            )
        new_total = int(meta["input_bytes"]) + file_size
        new_count = int(meta["input_files"]) + 1
        if new_total > MAX_KAGGLE_INPUT_BYTES:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=(
                    f"KAGGLE_INPUT_LIMIT_EXCEEDED: staged inputs ({new_total} bytes) "
                    f"exceed {MAX_KAGGLE_INPUT_BYTES} byte cap (8 MB)"
                ),
            )
        if new_count > MAX_KAGGLE_INPUT_FILES:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=f"KAGGLE_INPUT_LIMIT_EXCEEDED: exceeds {MAX_KAGGLE_INPUT_FILES} files",
            )

        rel = _normalize_rel_input(remote_path)
        inputs_dir = Path(meta["stage_dir"]) / "inputs"
        dest = safe_resolve_under(inputs_dir, rel)
        dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        await asyncio.to_thread(shutil.copy2, local_path, dest)
        meta["input_bytes"] = new_total
        meta["input_files"] = new_count
        return ExecResult(returncode=0, stdout=f"staged:{rel}", stderr="")

    @staticmethod
    def _pack_inputs_b64(inputs_dir: Path) -> str:
        files = [p for p in sorted(inputs_dir.rglob("*")) if p.is_file() and not p.is_symlink()]
        if not files:
            return ""
        buf = io.BytesIO()
        total = 0
        with (
            gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz,
            tarfile.open(fileobj=gz, mode="w") as tf,
        ):
            for p in files:
                total += p.stat().st_size
                if total > MAX_KAGGLE_INPUT_BYTES:
                    raise ValueError("Kaggle input bundle exceeds 8 MB limit")
                rel = p.relative_to(inputs_dir).as_posix()
                tf.add(p, arcname=rel, recursive=False)
        return base64.b64encode(buf.getvalue()).decode("ascii")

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
        meta = self._session_meta.get((account_id, safe_session))
        if meta is None:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=f"Kaggle session '{safe_session}' not initialized",
            )
        stage_dir = Path(meta["stage_dir"])
        kernel_ref = str(meta["kernel_ref"])
        slug = str(meta["slug"])
        acc_upper = str(meta["accelerator"])
        accel_flag, enable_gpu, enable_tpu = KAGGLE_ACCELERATOR_MAP[acc_upper]

        user_script = await asyncio.to_thread(local_script.read_text, "utf-8")
        inputs_b64 = await asyncio.to_thread(self._pack_inputs_b64, stage_dir / "inputs")
        runner_code = _build_runner_script(user_script, inputs_b64, dict(env_vars or {}))

        main_py = stage_dir / "main.py"
        await asyncio.to_thread(main_py.write_text, runner_code, "utf-8")

        # HARDCODED is_private=True: never publish user scripts or data publicly on Kaggle
        metadata = {
            "id": kernel_ref,
            "title": slug,
            "code_file": "main.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": enable_gpu,
            "enable_tpu": enable_tpu,
            "enable_internet": cfg.enable_internet,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        meta_path = stage_dir / "kernel-metadata.json"
        await asyncio.to_thread(
            meta_path.write_text, json.dumps(metadata, indent=2), "utf-8"
        )

        push_args = ["kernels", "push", "-p", str(stage_dir), "-t", str(max(60, timeout_seconds))]
        if accel_flag is not None:
            push_args.extend(["--accelerator", accel_flag])

        # Mark push attempted BEFORE invoking CLI so timeout/cancel mid-push still requires
        # remote status verification on stop_runtime instead of assuming not submitted (R-11).
        meta["pushed"] = True
        env_secrets = [v for v in (env_vars or {}).values() if len(v) >= 6]
        push_res = await self._run_cli(
            account_id,
            push_args,
            job_id=job_id,
            timeout_seconds=120,
            cancel_event=cancel_event,
            capture_raw_stdout=False,
            extra_secrets=env_secrets,
        )
        if push_res.cancelled:
            return ExecResult(
                returncode=137,
                stdout="",
                stderr="CANCEL_REQUESTED_BEFORE_PUSH_COMPLETE",
                cancelled=True,
            )
        if push_res.returncode != 0:
            return ExecResult(
                returncode=push_res.returncode,
                stdout=push_res.stdout,
                stderr=f"KAGGLE_PUSH_FAILED: {push_res.stderr[:400]}",
            )

        # Poll remote batch execution until terminal state or timeout/cancel
        deadline = time.monotonic() + max(60, timeout_seconds) + 60
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return ExecResult(
                    returncode=137,
                    stdout="",
                    stderr=(
                        f"KAGGLE_CANCEL_REQUESTED: remote kernel '{kernel_ref}' cannot be "
                        f"synchronously aborted via CLI; bounded by -t {max(60, timeout_seconds)}s"
                    ),
                    cancelled=True,
                )
            st_res = await self._run_cli(
                account_id,
                ["kernels", "status", kernel_ref],
                job_id=job_id,
                timeout_seconds=30,
                capture_raw_stdout=True,
            )
            if st_res.returncode != 0:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=f"KAGGLE_STATUS_ERROR: {st_res.stderr[:300]}",
                )
            status = _parse_kaggle_status(st_res.stdout)
            if status == "complete":
                break
            if status in {"error", "cancelacknowledged"}:
                # Best-effort fetch output logs for diagnostics
                await self._fetch_outputs(account_id, kernel_ref, stage_dir / "outputs", job_id)
                return ExecResult(
                    returncode=1,
                    stdout=st_res.stdout,
                    stderr=f"KAGGLE_KERNEL_TERMINAL_{status.upper()}: {st_res.stdout[:300]}",
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return ExecResult(
                    returncode=124,
                    stdout="",
                    stderr=f"KAGGLE_POLL_TIMEOUT: kernel '{kernel_ref}' still '{status}'",
                    timed_out=True,
                )
            sleep_for = min(self.poll_interval_seconds, remaining)
            if cancel_event is not None:
                try:
                    await asyncio.wait_for(cancel_event.wait(), timeout=sleep_for)
                    return ExecResult(
                        returncode=137,
                        stdout="",
                        stderr=(
                            f"KAGGLE_CANCEL_REQUESTED: remote kernel '{kernel_ref}' "
                            f"bounded by -t {max(60, timeout_seconds)}s"
                        ),
                        cancelled=True,
                    )
                except TimeoutError:
                    pass
            else:
                await asyncio.sleep(sleep_for)

        out_res = await self._fetch_outputs(account_id, kernel_ref, stage_dir / "outputs", job_id)
        if out_res.returncode != 0:
            return out_res
        return ExecResult(returncode=0, stdout=f"kaggle_complete:{kernel_ref}\n", stderr="")

    @staticmethod
    def _validate_outputs_dir(outputs_dir: Path) -> str | None:
        resolved_root = outputs_dir.resolve()
        file_count = 0
        total_bytes = 0
        for item in outputs_dir.rglob("*"):
            if item.is_symlink():
                item.unlink(missing_ok=True)
                return f"KAGGLE_UNSAFE_OUTPUT: symlink rejected ({item.name})"
            if item.is_file():
                resolved_item = item.resolve()
                if not str(resolved_item).startswith(str(resolved_root) + os.sep):
                    return "KAGGLE_UNSAFE_OUTPUT: output path escaped staging root"
                file_count += 1
                total_bytes += item.stat().st_size
                if file_count > MAX_KAGGLE_OUTPUT_FILES or total_bytes > MAX_KAGGLE_OUTPUT_BYTES:
                    return "KAGGLE_OUTPUT_LIMIT_EXCEEDED: downloaded output exceeds bounds"
        return None

    async def _fetch_outputs(
        self, account_id: str, kernel_ref: str, outputs_dir: Path, job_id: str
    ) -> ExecResult:
        await asyncio.to_thread(outputs_dir.mkdir, 0o700, True, True)
        res = await self._run_cli(
            account_id,
            ["kernels", "output", kernel_ref, "-p", str(outputs_dir), "-o", "-q"],
            job_id=job_id,
            timeout_seconds=180,
            capture_raw_stdout=False,
        )
        if res.returncode != 0:
            return res
        err = await asyncio.to_thread(self._validate_outputs_dir, outputs_dir)
        if err is not None:
            return ExecResult(returncode=1, stdout="", stderr=err)
        return ExecResult(returncode=0, stdout="outputs_fetched", stderr="")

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
        safe_session = validate_session_name(session_name)
        meta = self._session_meta.get((account_id, safe_session))
        if meta is None:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=f"Kaggle session '{safe_session}' not found for download",
            )
        outputs_dir = Path(meta["stage_dir"]) / "outputs"
        rel = _normalize_rel_input(remote_path)
        candidate = safe_resolve_under(outputs_dir, rel)
        if not candidate.exists():
            # Also match by basename when script saved directly in /kaggle/working
            base_cand = safe_resolve_under(outputs_dir, Path(rel).name)
            if base_cand.exists():
                candidate = base_cand
        if not candidate.exists() or not candidate.is_file() or candidate.is_symlink():
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=f"Kaggle output file not found: {remote_path}",
            )
        effective_max = (
            min(MAX_KAGGLE_OUTPUT_BYTES, max_bytes)
            if max_bytes is not None
            else MAX_KAGGLE_OUTPUT_BYTES
        )
        cand_size = candidate.stat().st_size
        if cand_size > effective_max:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=(
                    f"ARTIFACT_TOO_LARGE: Kaggle output ({cand_size} bytes) "
                    f"exceeds max_bytes={effective_max}"
                ),
            )
        local_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        await asyncio.to_thread(shutil.copy2, candidate, local_path)
        return ExecResult(returncode=0, stdout=f"downloaded:{rel}", stderr="")

    async def stop_runtime(
        self,
        account_id: str,
        session_or_endpoint: str,
        *,
        job_id: str | None = None,
    ) -> ExecResult:
        """Fail-closed cleanup: verify remote kernel is terminal before removing staging dir."""
        session_name = self._ref_to_session.get(
            (account_id, session_or_endpoint), session_or_endpoint
        )
        meta = self._session_meta.get((account_id, session_name))
        kernel_ref = (
            str(meta["kernel_ref"])
            if meta is not None
            else (session_or_endpoint if "/" in session_or_endpoint else "")
        )
        pushed = bool(meta["pushed"]) if meta is not None else bool(kernel_ref)

        if meta is None and not kernel_ref:
            # Post-restart/unknown metadata with bare session_name: verify absence remotely
            # before claiming clean release (Pi P2-3).
            try:
                sessions = await self.list_sessions(account_id)
            except Exception as exc:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=f"KAGGLE_STATUS_VERIFY_FAILED: {exc}",
                )
            slug_guess = ""
            try:
                slug_guess = self._make_slug(session_name)
            except ValueError:
                slug_guess = ""
            owned_guess = self._extract_owned_session(slug_guess) if slug_guess else None
            if any(
                s.local_name == session_name
                or (owned_guess is not None and s.local_name == owned_guess)
                or (slug_guess and s.endpoint_id.lower().endswith(f"/{slug_guess}"))
                for s in sessions
            ):
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=(
                        f"KAGGLE_KERNEL_STILL_ACTIVE: remote kernel for '{session_name}' "
                        "is still running"
                    ),
                )

        if pushed and kernel_ref:
            st_res = await self._run_cli(
                account_id,
                ["kernels", "status", kernel_ref],
                job_id=job_id,
                timeout_seconds=30,
                capture_raw_stdout=True,
            )
            if st_res.returncode != 0:
                # Reconcile non-existent/never-materialized remote kernel (e.g. push failure
                # or out-of-band deletion) via full list_sessions before failing closed (P1-3).
                try:
                    sessions = await self.list_sessions(account_id)
                except Exception:
                    sessions = None
                if sessions is not None:
                    ref_lower = kernel_ref.lower()
                    owned_slug = self._extract_owned_session(ref_lower.split("/", 1)[-1])
                    still_present = any(
                        s.endpoint_id.lower() == ref_lower
                        or s.local_name == session_name
                        or (owned_slug is not None and s.local_name == owned_slug)
                        for s in sessions
                    )
                    if not still_present:
                        await self.cleanup_local_staging(account_id, session_or_endpoint)
                        return ExecResult(
                            returncode=0,
                            stdout=f"absent:{kernel_ref}",
                            stderr="",
                        )
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=f"KAGGLE_STATUS_VERIFY_FAILED: {st_res.stderr[:300]}",
                )
            st = _parse_kaggle_status(st_res.stdout)
            if st not in {"complete", "error", "cancelacknowledged", "cancelled", "canceled"}:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=(
                        f"KAGGLE_KERNEL_STILL_ACTIVE: remote kernel '{kernel_ref}' is '{st}'; "
                        "awaiting -t timeout convergence before claiming release"
                    ),
                )

        await self.cleanup_local_staging(account_id, session_or_endpoint)
        return ExecResult(returncode=0, stdout=f"cleaned:{kernel_ref or session_name}", stderr="")

    async def cleanup_local_staging(
        self, account_id: str, session_or_endpoint: str
    ) -> None:
        """Remove local plaintext staging dir; retain tracking & warn if deletion fails (R-11)."""
        session_name = self._ref_to_session.get(
            (account_id, session_or_endpoint), session_or_endpoint
        )
        meta = self._session_meta.get((account_id, session_name))
        kernel_ref = (
            str(meta["kernel_ref"])
            if meta is not None
            else (session_or_endpoint if "/" in session_or_endpoint else "")
        )
        target_dir: Path | None = None
        if meta is not None:
            target_dir = Path(meta["stage_dir"])
        else:
            try:
                safe_sess = validate_session_name(session_name)
                cand_dir = self._session_stage_dir(account_id, safe_sess)
                if await asyncio.to_thread(cand_dir.exists):
                    target_dir = cand_dir
            except ValueError:
                target_dir = None

        deleted_ok = True
        if target_dir is not None and await asyncio.to_thread(target_dir.exists):
            try:
                await asyncio.to_thread(shutil.rmtree, target_dir)
                self._failed_cleanup_dirs.discard(target_dir)
            except OSError as exc:
                deleted_ok = False
                self._failed_cleanup_dirs.add(target_dir)
                logger.warning(
                    "Failed to delete Kaggle local staging dir for session '%s' (%s); "
                    "queued for periodic cleanup retry",
                    session_name,
                    type(exc).__name__,
                )
        if deleted_ok:
            self._session_meta.pop((account_id, session_name), None)
            if kernel_ref:
                self._ref_to_session.pop((account_id, kernel_ref), None)

    async def sweep_stale_staging(self) -> int:
        """Continuously retry failed plaintext staging deletions from reconciler loop (P1-07 C)."""
        cleaned = 0
        for target_dir in list(self._failed_cleanup_dirs):
            if not await asyncio.to_thread(target_dir.exists):
                self._failed_cleanup_dirs.discard(target_dir)
                continue
            try:
                await asyncio.to_thread(shutil.rmtree, target_dir)
                self._failed_cleanup_dirs.discard(target_dir)
                cleaned += 1
            except OSError as exc:
                logger.warning(
                    "Retry delete of Kaggle staging dir '%s' failed (%s)",
                    target_dir.name,
                    type(exc).__name__,
                )
        return cleaned

    def cleanup_stale_staging_dirs(self) -> int:
        """Sweep leftover plaintext Kaggle staging directories on startup (R-11)."""
        if not self.staging_root.exists():
            return 0
        removed = 0
        for child in list(self.staging_root.iterdir()):
            try:
                shutil.rmtree(child)
                removed += 1
            except OSError as exc:
                logger.warning(
                    "Failed to sweep stale Kaggle staging dir '%s' (%s)",
                    child.name,
                    type(exc).__name__,
                )
        return removed

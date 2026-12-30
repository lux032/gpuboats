"""Scale-to-Zero On-Demand Model Endpoint Manager (loopback worker + idle reaper)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import inspect
import json
import logging
import math
import os
import re
import secrets
import shutil
import tempfile
import time
import uuid
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ValidationError

from gpu_boats.config import Settings
from gpu_boats.estimator import (
    _USABLE_VRAM_GB,
    ACCELERATOR_SPECS,
    get_cu_rate_per_hour,
    plan_models_for_hardware,
    preflight_endpoint_model,
)
from gpu_boats.image_presets import (
    MAX_LORAS_PER_REQUEST,
    MAX_OUTPUT_IMAGE_DIM,
    MAX_OUTPUT_IMAGE_PIXELS,
    MAX_REFERENCE_IMAGES,
    MAX_UPLOAD_IMAGE_BYTES,
    MINIMAX_H3_PROMPT_EXPANDER_ASSET,
    ImageMode,
    ImagePresetSpec,
    build_custom_model_preset,
    evaluate_preset_accelerator_fit,
    get_image_preset,
    list_image_presets,
    serialize_image_preset,
    synthesize_deterministic_png,
    validate_and_inspect_image_bytes,
)
from gpu_boats.models import (
    AcceleratorTierSpec,
    AccountStatus,
    CustomMediaLoraRecord,
    EndpointChatChoice,
    EndpointChatRequest,
    EndpointChatResponse,
    EndpointChatResponseMessage,
    EndpointEmbeddingItem,
    EndpointEmbeddingsRequest,
    EndpointEmbeddingsResponse,
    EndpointHardwarePlanRequest,
    EndpointHardwarePlanResponse,
    EndpointImageDataItem,
    EndpointImageGenerationRequest,
    EndpointImageGenerationResponse,
    EndpointPauseReason,
    EndpointPreflightRequest,
    EndpointQuantization,
    EndpointRerankRequest,
    EndpointRerankResponse,
    EndpointRerankResult,
    ImageGenerationAssetRecord,
    ImageGenerationRecord,
    MediaGenerationTaskRecord,
    MediaLoraAttachment,
    MediaStudioRuntimeLogsResponse,
    ModelEndpointRecord,
    PrewarmProgressSnapshot,
    RemoteSessionHardwareProbeResponse,
    RemoteSessionInfo,
    StudioScheduleConfig,
    UpdateEndpointRequest,
    clamp_legacy_hunting_config,
    validate_public_https_lora_url,
)
from gpu_boats.object_store import ArtifactObjectStore
from gpu_boats.providers.base import (
    ComputeProvider,
    PreCreateValidationError,
    ProviderAbuseGuardError,
    ProviderCapacityError,
    ProviderRateLimitError,
)
from gpu_boats.providers.colab import is_colab_high_mem_shape, normalize_colab_hardware
from gpu_boats.providers.registry import ProviderRegistry
from gpu_boats.security import (
    CredentialVault,
    LogSanitizer,
    VaultLockTimeoutError,
    safe_resolve_under,
)
from gpu_boats.storage import Storage, now_ms

logger = logging.getLogger(__name__)


def _sanitize_error_text(msg: str, *, max_len: int = 500) -> str:
    return LogSanitizer().sanitize_line(msg).strip()[:max_len]

MAX_RESPONSE_BYTES = 16 * 1024 * 1024  # 16 MB hard cap on downloaded inference JSON
_MAX_HEALTH_FAILURES = 3  # Consecutive remote worker failures before circuit-breaker drain (Pi P2)
_DEFAULT_FAILURE_DEDUP_SECONDS = 25.0  # Coalesce rapid client retry bursts into one strike (live)
_DEFAULT_CIRCUIT_BREAKER_GRACE_SECONDS = 15.0  # Grace window before final /healthz probe (live)
_DEFAULT_CIRCUIT_BREAKER_REWAKE_COOLDOWN_SECONDS = 60.0  # Block rapid retry auto-wake after CB drop
_REMOTE_CONTENT_DIR = "/content"  # Maps to /content on Colab or $GPUBOATS_WORKDIR elsewhere
ENDPOINT_TOKEN_VAULT_NAMESPACE = "endpoint_token"
_SELF_HEAL_BACKOFF_SECONDS: tuple[int, ...] = (60, 180, 600)
_MAX_SELF_HEAL_ATTEMPTS = len(_SELF_HEAL_BACKOFF_SECONDS)
MAX_PENDING_MEDIA_TASKS_PER_ENDPOINT = 16
_ADOPTABLE_GPU_ACCELERATORS = frozenset({"T4", "L4", "G4", "A100", "H100"})


class _MediaTaskCancelled(Exception):
    """Internal control-flow signal when an async media task is cancelled mid-flight."""


_TZ_SHORT_LABELS: dict[str, str] = {
    "Asia/Singapore": "SGT",
    "Asia/Tokyo": "JST",
}


def compute_next_schedule_run(
    cfg: StudioScheduleConfig | None,
    *,
    now_utc: datetime | None = None,
) -> tuple[int | None, str | None]:
    """Compute next scheduled wake timestamp (epoch ms) and human label in SGT/JST."""
    if cfg is None or not cfg.enabled:
        return None, None
    tz = ZoneInfo(cfg.timezone)
    tz_code = _TZ_SHORT_LABELS.get(cfg.timezone, cfg.timezone)
    ref_utc = now_utc if now_utc is not None else datetime.now(UTC)
    if ref_utc.tzinfo is None:
        ref_utc = ref_utc.replace(tzinfo=UTC)
    local_now = ref_utc.astimezone(tz)
    hh_str, mm_str = cfg.time_hhmm.split(":", 1)
    hh, mm = int(hh_str), int(mm_str)

    if cfg.repeat == "once":
        if not cfg.once_date:
            return None, None
        try:
            year_s, mon_s, day_s = cfg.once_date.split("-", 2)
            target = datetime(int(year_s), int(mon_s), int(day_s), hh, mm, 0, tzinfo=tz)
        except ValueError:
            return None, None
        if target <= local_now:
            return None, None
        ts_ms = int(target.astimezone(UTC).timestamp() * 1000)
        return ts_ms, f"{target.strftime('%Y-%m-%d %H:%M')} {tz_code}"

    target = local_now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if target <= local_now:
        target = target + timedelta(days=1)
    if cfg.repeat == "weekdays":
        while target.weekday() >= 5:
            target = target + timedelta(days=1)
    ts_ms = int(target.astimezone(UTC).timestamp() * 1000)
    return ts_ms, f"{target.strftime('%Y-%m-%d %H:%M')} {tz_code}"


def _is_active_always_on(ep: ModelEndpointRecord) -> bool:
    return ep.lifecycle_mode == "always_on" and ep.keep_warm_active


def _is_detach_preserved_error(ep: ModelEndpointRecord) -> bool:
    err = (ep.last_error or "").strip()
    return err.startswith(
        ("DETACH_FAILED", "DETACH_ALIAS_FAILED", "adopt_rollback_incomplete")
    )


def _effective_accelerator(ep: ModelEndpointRecord) -> str:
    return (ep.active_accelerator or ep.accelerator).upper()


def _effective_fallback_ladder(ep: ModelEndpointRecord) -> list[AcceleratorTierSpec]:
    if ep.accelerator_fallback:
        return list(ep.accelerator_fallback)
    return [AcceleratorTierSpec(accelerator=ep.accelerator.upper(), high_mem=False)]


def _engine_display_name(ep: ModelEndpointRecord) -> str:
    resolved = _resolve_endpoint_engine(ep)
    if ep.capability == "image" or resolved == "comfyui":
        return "ComfyUI"
    if ep.capability in ("embedding", "rerank"):
        return "SentenceTransformers"
    if resolved == "llamacpp":
        return "llama.cpp"
    if resolved == "vllm":
        return "vLLM"
    if resolved == "strata":
        return "Strata"
    if resolved == "magnitude":
        return "Magnitude"
    return resolved


def _effective_max_model_len(ep: ModelEndpointRecord) -> tuple[int | None, bool]:
    """Resolve effective max_model_len for active_accelerator using server-owned tier caps."""
    desired = ep.max_model_len
    if ep.capability != "llm":
        return desired, False
    eff_acc = _effective_accelerator(ep)
    tier_caps = (ep.engine_config or {}).get("tier_max_model_lens")
    if isinstance(tier_caps, dict):
        raw_cap = tier_caps.get(eff_acc)
        if isinstance(raw_cap, int) and not isinstance(raw_cap, bool) and 512 <= raw_cap <= 131_072:
            if desired is None:
                return raw_cap, False
            if desired > raw_cap:
                return raw_cap, True
    return desired, False


def resolve_effective_max_model_len(ep: ModelEndpointRecord) -> int | None:
    """Return the effective runtime max_model_len for an endpoint's active/configured GPU."""
    eff, _ = _effective_max_model_len(ep)
    return eff


_HTTP_AUTH_STATUS_RE = re.compile(
    r"(?:http(?:/[0-9.]+)?\s+|status(?:\s+code)?[\s:=]+|\berror\s+)(?:401|403)\b"
    r"|(?<![0-9a-fA-F_-])(?:401|403)(?![0-9a-fA-F_-])",
    re.IGNORECASE,
)


def _is_non_transient_hunt_error(exc: BaseException) -> tuple[bool, EndpointPauseReason | None]:
    if isinstance(exc, ProviderAbuseGuardError):
        return True, "anti_abuse_guard"
    if isinstance(exc, PreCreateValidationError):
        if "cancel" in str(exc).lower():
            return False, None
        return True, None
    raw = str(exc)
    low = raw.lower()
    if bool(_HTTP_AUTH_STATUS_RE.search(raw)) or any(
        tok in low
        for tok in (
            "unauthorized",
            "forbidden",
            "invalid_grant",
            "auth_expired",
            "oauth",
            "account_not_active",
            "frozen",
        )
    ):
        return True, "account_inactive"
    if any(
        tok in low
        for tok in (
            "insufficient compute units",
            "out of compute units",
            "quota exhausted",
            "0.00 compute units",
            "daily_budget",
            "monthly_budget",
        )
    ):
        return True, "daily_budget"
    return False, None


def _is_transient_capacity_miss(exc: BaseException) -> bool:
    if isinstance(exc, ProviderCapacityError):
        return exc.confirmed_no_runtime and not exc.entitlement_rejected
    if isinstance(exc, PreCreateValidationError):
        return False
    raw = str(exc)
    low = raw.lower()
    is_auth_or_quota = bool(_HTTP_AUTH_STATUS_RE.search(raw)) or any(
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
    if is_auth_or_quota:
        return False
    return any(
        tok in low
        for tok in (
            "cannot assign",
            "could not assign",
            "cannot connect to gpu backend",
            "no gpu",
            "gpu unavailable",
            "tpu unavailable",
            "backend currently available",
            "at capacity",
            "out of capacity",
            "capacity unavailable",
            "temporarily unavailable",
            "too many requests",
            "rate limit",
            "resource exhausted",
        )
    )


async def _call_create_runtime(
    provider: ComputeProvider,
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
    """Invoke provider.create_runtime, forwarding optional high_mem/fast_fail/assign_permit."""
    kwargs: dict[str, Any] = {"job_id": job_id, "cancel_event": cancel_event}
    params = inspect.signature(provider.create_runtime).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw or "high_mem" in params:
        kwargs["high_mem"] = high_mem
    if accepts_var_kw or "fast_fail" in params:
        kwargs["fast_fail"] = fast_fail
    if assign_permit is not None and "assign_permit" in params:
        kwargs["assign_permit"] = assign_permit
    return await provider.create_runtime(account_id, session_name, accelerator, **kwargs)


def _rate_for_accelerator(accelerator: str) -> float:
    try:
        return get_cu_rate_per_hour(accelerator)
    except ValueError as exc:
        raise EndpointError("UNSUPPORTED_ACCELERATOR", str(exc), status_code=422) from exc


class EndpointError(Exception):
    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        status_code: int = 400,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.status_code = status_code
        self.retry_after = retry_after


_LLAMA_CPP_PINNED_TAG = "b13409"
_COMFYUI_PINNED_REF = "v0.49.0"
_COMFYUI_REPO_URL = "https://github.com/Comfy-Org/ComfyUI.git"


def _comfyui_vram_flags(accelerator: str) -> list[str]:
    acc = accelerator.strip().upper()
    if acc == "T4":
        return ["--lowvram", "--fp16-vae", "--disable-smart-memory"]
    if acc in ("H100", "H200", "G4", "PRO6000", "RTXPRO6000"):
        return ["--highvram"]
    # L4 (24GB) & A100 (40GB): use ComfyUI v0.49.0 Dynamic VRAM so 33B+32B H3 models
    # offload cleanly without OOM (no --normalvram CLI flag in v0.49.0)
    return []


def _build_comfyui_worker_script(
    ep: ModelEndpointRecord,
    *,
    prewarm_preset: dict[str, Any] | None = None,
    prewarm_load_vram: bool = False,
) -> str:
    """Generate a loopback-only (127.0.0.1) headless ComfyUI worker script."""
    acc = _effective_accelerator(ep)
    presets_payload = [serialize_image_preset(p, accelerator=acc) for p in list_image_presets()]
    worker_cfg = {
        "endpoint_id": ep.id,
        "lease_epoch": ep.lease_epoch,
        "capability": "image",
        "engine": "comfyui",
        "port": ep.worker_port,
        "comfy_port": 8188,
        "accelerator": acc,
        "vram_flags": _comfyui_vram_flags(acc),
        "comfy_ref": _COMFYUI_PINNED_REF,
        "comfy_repo": _COMFYUI_REPO_URL,
        "presets": presets_payload,
        "min_free_disk_gib": 15.0,
        "prewarm_preset": prewarm_preset,
        "prewarm_load_vram": bool(prewarm_load_vram and prewarm_preset is not None),
        "prompt_expander_asset": {
            "repo_id": MINIMAX_H3_PROMPT_EXPANDER_ASSET.repo_id,
            "repo_file": MINIMAX_H3_PROMPT_EXPANDER_ASSET.repo_file,
            "subdir": MINIMAX_H3_PROMPT_EXPANDER_ASSET.subdir,
            "filename": MINIMAX_H3_PROMPT_EXPANDER_ASSET.filename,
            "size_gib": MINIMAX_H3_PROMPT_EXPANDER_ASSET.size_gib,
            "shared": MINIMAX_H3_PROMPT_EXPANDER_ASSET.shared,
            **(
                {"sha256": MINIMAX_H3_PROMPT_EXPANDER_ASSET.sha256}
                if MINIMAX_H3_PROMPT_EXPANDER_ASSET.sha256
                else {}
            ),
        },
    }
    cfg_literal = repr(json.dumps(worker_cfg, ensure_ascii=True))
    return "\n".join(
        [
            '"""GPU.Boats loopback-only headless ComfyUI media worker (127.0.0.1 only)."""',
            "import atexit, errno, hashlib, hmac, importlib.util, json, os, re, shutil, signal, "
            "subprocess, sys, threading, time, urllib.error, urllib.request, uuid",
            "from collections import deque",
            "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer",
            "from pathlib import Path",
            "",
            f"BASE_DIR = Path(os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r})",
            "TOKEN_FILE = BASE_DIR / '.gpuboats_ep_token'",
            "if not TOKEN_FILE.exists():",
            "    raise RuntimeError('Missing worker token file')",
            "os.chmod(TOKEN_FILE, 0o600)",
            "WORKER_TOKEN = TOKEN_FILE.read_text(encoding='utf-8').strip()",
            "",
            f"_CFG = json.loads({cfg_literal})",
            "PORT = int(_CFG['port'])",
            "COMFY_PORT = int(_CFG['comfy_port'])",
            "ACCELERATOR = str(_CFG['accelerator'])",
            "VRAM_FLAGS = list(_CFG['vram_flags'])",
            "COMFY_REF = str(_CFG['comfy_ref'])",
            "COMFY_REPO = str(_CFG['comfy_repo'])",
            "MIN_FREE_DISK_GIB = float(_CFG['min_free_disk_gib'])",
            "PRESETS = {p['id']: p for p in _CFG['presets']}",
            "PREWARM_PRESET = _CFG.get('prewarm_preset')",
            "PREWARM_LOAD_VRAM = bool(_CFG.get('prewarm_load_vram', False))",
            "PROMPT_EXPANDER_ASSET = _CFG.get('prompt_expander_asset')",
            "_PE_SYSTEM_T2I = (",
            "    'You are a visual prompt writer for MiniMax-H3-Image. Rewrite the user request '",
            "    'into ONE vivid, fluent English image caption paragraph (140-240 words) '",
            "    'describing a single continuous frame (never invent multi-panel grids, '",
            "    'collages, or character sheets unless explicitly requested). Preserve every '",
            "    'subject, count, exact legible text on signs or labels, setting, and style; '",
            "    'for photographs or real-world scenes, specify realistic camera lens, depth of '",
            "    'field, lighting, materials, weather, and atmosphere. Output ONLY the final '",
            "    'expanded English caption paragraph directly: no JSON, no markdown fences, '",
            "    'no headings, no commentary, no thinking tags.'",
            ")",
            "_PE_SYSTEM_EDIT = (",
            "    'You are a visual prompt writer for MiniMax-H3-Image editing. Carefully inspect '",
            "    'the provided input image(s) (<Picture 1>, <Picture 2>, ...) and the user edit '",
            "    'instruction, then write ONE continuous plain-text English paragraph (140-240 '",
            "    'words) describing the target image in MiniMax-H3 format: first concisely '",
            "    'define each retained or transformed element using <Picture N> and <Subject N> '",
            "    '(e.g. \"The character and exact outfit in <Picture 1> is <Subject 1>.\"), '",
            "    'explicitly noting every visible key detail from <Picture N> including eyewear '",
            "    'or sunglasses and their exact placement, exact facial expression and gaze, '",
            "    'pose and hand gestures, hairstyle, headwear, jewelry, and outfit construction; '",
            "    'then state what is preserved vs transformed in the target image, and describe '",
            "    'the target medium, natural lighting, realistic materials, and camera; '",
            "    'for live-action photo or cosplay requests, use candid natural-light '",
            "    'photography cues with real human skin, never airbrushed or CGI doll looks. '",
            "    'Output ONLY the final paragraph directly: no JSON, no markdown fences, '",
            "    'no headings, no commentary, no thinking tags.'",
            ")",
            "COMFY_DIR = BASE_DIR / '.gpuboats_comfyui'",
            "COMFY_MARKER = COMFY_DIR / '.gpuboats_managed_ref'",
            "COMFY_DEPS_MARKER = COMFY_DIR / '.gpuboats_deps_ref'",
            "HF_CACHE_DIR = BASE_DIR / '.gpuboats_hf_cache'",
            "IN_DIR = BASE_DIR / 'gpuboats_in'",
            "OUT_DIR = BASE_DIR / 'gpuboats_out'",
            "HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)",
            "IN_DIR.mkdir(parents=True, exist_ok=True)",
            "OUT_DIR.mkdir(parents=True, exist_ok=True)",
            "",
            "_ALLOWED_SUBDIRS = {'checkpoints', 'diffusion_models', 'text_encoders', 'vae', "
            "'loras'}",
            "_SAFE_REPO_RE = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}/"
            r"[a-zA-Z0-9._-]{1,128}$')",
            "_SAFE_FNAME_RE = re.compile(",
            "    r'^[A-Za-z0-9._-]{1,160}\\.safetensors$', re.IGNORECASE",
            ")",
            "",
            "_comfy_proc = None",
            "_active_subproc = None",
            "_srv = None",
            "_gen_lock = threading.Lock()",
            "_jobs_lock = threading.Lock()",
            "_prewarm_lock = threading.Lock()",
            "_log_lock = threading.Lock()",
            "_worker_logs = deque(maxlen=250)",
            "_prewarm_cancel = threading.Event()",
            "_prewarm_state = {",
            "    'status': 'idle', 'model_id': None, 'detail': '',",
            "    'current_file': None, 'file_index': 0, 'file_total': 0,",
            "    'downloaded_bytes': 0, 'total_bytes': 0,",
            "    'percent': None, 'speed_mb_s': None, 'eta_seconds': None,",
            "    'updated_at': 0,",
            "}",
            "_jobs = {}",
            "_job_order = []",
            "_phase = 'installing_comfyui'",
            "_lru_primary = []",
            "_lru_shared = []",
            "",
            "def _wlog(msg):",
            "    ts = time.strftime('%H:%M:%S', time.gmtime())",
            "    line = f'[{ts}] {str(msg)[:400]}'",
            "    with _log_lock:",
            "        _worker_logs.append(line)",
            "    try:",
            "        print(line, flush=True)",
            "    except Exception:",
            "        pass",
            "",
            "class _JobCancelled(Exception):",
            "    pass",
            "",
            "def _terminate_proc_group(proc, wait_s=5.0):",
            "    if proc is None or proc.poll() is not None:",
            "        return",
            "    try:",
            "        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)",
            "    except Exception:",
            "        try:",
            "            proc.terminate()",
            "        except Exception:",
            "            pass",
            "    try:",
            "        proc.wait(timeout=wait_s)",
            "    except subprocess.TimeoutExpired:",
            "        try:",
            "            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)",
            "        except Exception:",
            "            try:",
            "                proc.kill()",
            "            except Exception:",
            "                pass",
            "        try:",
            "            proc.wait(timeout=3.0)",
            "        except Exception:",
            "            pass",
            "",
            "def _stop_comfy():",
            "    global _comfy_proc, _active_subproc",
            "    _terminate_proc_group(_active_subproc, wait_s=2.0)",
            "    _active_subproc = None",
            "    _terminate_proc_group(_comfy_proc, wait_s=4.0)",
            "    _comfy_proc = None",
            "    _clear_engine_meta()",
            "atexit.register(_stop_comfy)",
            "",
            "ENGINE_META_FILE = BASE_DIR / '.gpuboats_ep_engine.meta.json'",
            "",
            "def _read_proc_start_ticks(p):",
            "    try:",
            "        st = Path(f'/proc/{p}/stat').read_text(encoding='utf-8')",
            "        rp = st.rfind(')')",
            "        if rp >= 0:",
            "            fields = st[rp + 2:].split()",
            "            if len(fields) > 19:",
            "                return fields[19]",
            "    except OSError:",
            "        pass",
            "    return None",
            "",
            "def _write_engine_meta(proc):",
            "    if proc is None:",
            "        return",
            "    try:",
            "        obj = {",
            "            'pid': proc.pid,",
            "            'pgid': os.getpgid(proc.pid),",
            "            'start_ticks': _read_proc_start_ticks(proc.pid),",
            "            'endpoint_id': _CFG.get('endpoint_id'),",
            "            'lease_epoch': _CFG.get('lease_epoch'),",
            "        }",
            "        tmp_path = BASE_DIR / '.gpuboats_ep_engine.meta.json.tmp'",
            "        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)",
            "        with os.fdopen(fd, 'w', encoding='utf-8') as fp:",
            "            json.dump(obj, fp)",
            "        os.replace(tmp_path, ENGINE_META_FILE)",
            "    except Exception:",
            "        pass",
            "",
            "def _clear_engine_meta():",
            "    try:",
            "        ENGINE_META_FILE.unlink(missing_ok=True)",
            "    except Exception:",
            "        pass",
            "",
            "def _handle_shutdown_signal(signum, _frame):",
            "    _stop_comfy()",
            "    if _srv is not None:",
            "        threading.Thread(target=_srv.shutdown, daemon=True).start()",
            "    raise SystemExit(128 + signum)",
            "signal.signal(signal.SIGTERM, _handle_shutdown_signal)",
            "signal.signal(signal.SIGINT, _handle_shutdown_signal)",
            "",
            "def _run_cmd(argv, cwd=None, timeout=300, capture=False, env=None):",
            "    global _active_subproc",
            "    proc = subprocess.Popen(",
            "        argv,",
            "        cwd=cwd,",
            "        env=env,",
            "        start_new_session=True,",
            "        stdout=subprocess.PIPE if capture else None,",
            "        stderr=subprocess.PIPE if capture else None,",
            "        text=capture,",
            "    )",
            "    _active_subproc = proc",
            "    try:",
            "        out, err = proc.communicate(timeout=timeout)",
            "    except subprocess.TimeoutExpired:",
            "        _terminate_proc_group(proc, wait_s=5.0)",
            "        raise TimeoutError(f'Command timed out after {timeout}s: {argv[0]}')",
            "    except BaseException:",
            "        _terminate_proc_group(proc, wait_s=3.0)",
            "        raise",
            "    finally:",
            "        if _active_subproc is proc:",
            "            _active_subproc = None",
            "    if proc.returncode != 0:",
            "        raise RuntimeError(f'Command failed (rc={proc.returncode}): {argv[0]}')",
            "    return out or ''",
            "",
            "def _verify_managed_comfy_checkout():",
            "    if not COMFY_MARKER.exists():",
            "        raise RuntimeError('UNMANAGED_COMFYUI_DIR: missing managed marker')",
            "    if COMFY_MARKER.read_text(encoding='utf-8').strip() != COMFY_REF:",
            "        raise RuntimeError('UNMANAGED_COMFYUI_DIR: ref mismatch')",
            "    head_sha = _run_cmd(",
            "        ['git', 'rev-parse', '--verify', 'HEAD'],",
            "        cwd=str(COMFY_DIR), timeout=30, capture=True,",
            "    ).strip()",
            "    ref_sha = _run_cmd(",
            "        ['git', 'rev-parse', '--verify', f'{COMFY_REF}^{{commit}}'],",
            "        cwd=str(COMFY_DIR), timeout=30, capture=True,",
            "    ).strip()",
            "    if not head_sha or head_sha != ref_sha:",
            "        raise RuntimeError('UNMANAGED_COMFYUI_DIR: unexpected HEAD commit')",
            "    dirty = _run_cmd(",
            "        ['git', 'status', '--porcelain', '--untracked-files=no'],",
            "        cwd=str(COMFY_DIR), timeout=30, capture=True,",
            "    ).strip()",
            "    if dirty:",
            "        raise RuntimeError('UNMANAGED_COMFYUI_DIR: tracked files modified')",
            "",
            "def _validate_comfyui_nodes():",
            "    required_nodes = {",
            "        'CheckpointLoaderSimple', 'UNETLoader', 'CLIPLoader', 'VAELoader',",
            "        'LoraLoader', 'LoraLoaderModelOnly',",
            "        'CLIPTextEncode', 'TextEncodeQwenImageEdit', 'EmptyLatentImage',",
            "        'EmptySD3LatentImage', 'EmptyFlux2LatentImage',",
            "        'LoadImage', 'ImageScale', 'VAEEncode',",
            "        'RepeatLatentBatch', 'KSampler', 'VAEDecode', 'VAEDecodeTiled', 'SaveImage',",
            "        'MiniMaxH3ImageConditioning', 'ConditioningZeroOut',",
            "        'TextGenerateV2', 'PreviewAny', 'PrimitiveStringMultiline',",
            "    }",
            "    with urllib.request.urlopen(",
            "        f'http://127.0.0.1:{COMFY_PORT}/object_info', timeout=15",
            "    ) as r:",
            "        obj_info = json.loads(r.read().decode('utf-8'))",
            "    missing = sorted(n for n in required_nodes if n not in obj_info)",
            "    if missing:",
            "        raise RuntimeError(f'ComfyUI missing required nodes: {missing}')",
            "    clip_types = (",
            "        obj_info.get('CLIPLoader', {})",
            "        .get('input', {})",
            "        .get('required', {})",
            "        .get('type', [[]])[0]",
            "    )",
            "    for needed_type in ('cosmos', 'qwen_image', 'minimax', 'moss_image'):",
            "        if needed_type not in clip_types:",
            "            raise RuntimeError(f'CLIPLoader missing type: {needed_type}')",
            "",
            "_HEADLESS_SKIP_PKGS = {",
            "    'comfyui-workflow-templates',",
            "    'comfyui-embedded-docs',",
            "    'pyopengl',",
            "    'comfy-angle',",
            "}",
            "_PREINSTALLED_CUDA_PKGS = {'torch', 'torchvision', 'torchaudio'}",
            "_REQ_NAME_RE = re.compile(r'^\\s*([A-Za-z0-9][A-Za-z0-9._-]*)')",
            "",
            "def _is_pkg_installed(mod_name):",
            "    try:",
            "        return importlib.util.find_spec(mod_name) is not None",
            "    except Exception:",
            "        return False",
            "",
            "def _build_filtered_requirements(req_file):",
            "    kept = []",
            "    skipped = []",
            "    for raw in req_file.read_text(encoding='utf-8').splitlines():",
            "        line = raw.strip()",
            "        if not line or line.startswith('#'):",
            "            continue",
            "        m = _REQ_NAME_RE.match(line)",
            "        if m:",
            "            norm = re.sub(r'[-_.]+', '-', m.group(1)).lower()",
            "            if norm in _HEADLESS_SKIP_PKGS:",
            "                skipped.append(norm)",
            "                continue",
            "            if norm in _PREINSTALLED_CUDA_PKGS and _is_pkg_installed(norm):",
            "                skipped.append(f'{norm}(preinstalled)')",
            "                continue",
            "        kept.append(line)",
            "    out_path = req_file.parent / '.gpuboats_requirements.txt'",
            "    out_path.write_text('\\n'.join(kept) + '\\n', encoding='utf-8')",
            "    if skipped:",
            "        _wlog(f'Filtered ComfyUI requirements (skipped: {\", \".join(skipped)})')",
            "    return out_path",
            "",
            "def _resolve_uv_cmd():",
            "    found = shutil.which('uv')",
            "    if found:",
            "        return [found]",
            "    sibling = Path(sys.executable).parent / 'uv'",
            "    if sibling.exists() and os.access(sibling, os.X_OK):",
            "        return [str(sibling)]",
            "    if _is_pkg_installed('uv'):",
            "        return [sys.executable, '-m', 'uv']",
            "    try:",
            "        _wlog('Bootstrapping uv for fast parallel dependency install...')",
            "        _run_cmd(",
            "            [sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '-q', 'uv'],",
            "            timeout=90,",
            "        )",
            "    except Exception as exc:",
            "        _wlog(f'uv bootstrap skipped ({exc}); will use pip directly')",
            "        return None",
            "    found = shutil.which('uv')",
            "    if found:",
            "        return [found]",
            "    if sibling.exists() and os.access(sibling, os.X_OK):",
            "        return [str(sibling)]",
            "    if _is_pkg_installed('uv'):",
            "        return [sys.executable, '-m', 'uv']",
            "    return None",
            "",
            "def _install_comfyui_deps(req_file):",
            "    if (",
            "        COMFY_DEPS_MARKER.exists()",
            "        and COMFY_DEPS_MARKER.read_text(encoding='utf-8').strip() == COMFY_REF",
            "        and _is_pkg_installed('huggingface_hub')",
            "    ):",
            "        _wlog('ComfyUI dependencies already installed; skipping.')",
            "        return",
            "    t0 = time.monotonic()",
            "    pkg_args = ['huggingface_hub', 'hf_transfer', 'hf-xet']",
            "    if req_file.exists():",
            "        filtered_req = _build_filtered_requirements(req_file)",
            "        pkg_args.extend(['-r', str(filtered_req)])",
            "    uv_cmd = _resolve_uv_cmd()",
            "    used_uv = False",
            "    if uv_cmd:",
            "        _wlog('Installing ComfyUI & HF dependencies via uv...')",
            "        uv_env = dict(os.environ)",
            "        uv_env['UV_LINK_MODE'] = 'copy'",
            "        try:",
            "            _run_cmd(",
            "                [*uv_cmd, 'pip', 'install', '--system', '--break-system-packages',",
            "                 '--no-cache', '--color', 'never', '--python', sys.executable,",
            "                 *pkg_args],",
            "                timeout=300,",
            "                env=uv_env,",
            "            )",
            "            used_uv = True",
            "        except Exception as exc:",
            "            _wlog(f'uv pip install failed ({exc}); falling back to pip...')",
            "    if not used_uv:",
            "        _wlog('Installing ComfyUI & HF dependencies via pip...')",
            "        _run_cmd(",
            "            [sys.executable, '-m', 'pip', 'install', '--no-cache-dir',",
            "             '--prefer-binary', '--upgrade-strategy', 'only-if-needed',",
            "             '--progress-bar', 'off', *pkg_args],",
            "            timeout=600,",
            "        )",
            "    COMFY_DEPS_MARKER.parent.mkdir(parents=True, exist_ok=True)",
            "    COMFY_DEPS_MARKER.write_text(COMFY_REF, encoding='utf-8')",
            "    _wlog(f'ComfyUI dependencies ready in {time.monotonic() - t0:.1f}s')",
            "",
            "def _ensure_comfyui():",
            "    global _comfy_proc, _phase",
            "    _phase = 'installing_comfyui'",
            "    if COMFY_DIR.exists():",
            "        _wlog(f'Verifying managed ComfyUI checkout ({COMFY_REF})...')",
            "        _verify_managed_comfy_checkout()",
            "    else:",
            "        _wlog(f'Cloning ComfyUI {COMFY_REF}...')",
            "        _run_cmd(",
            "            ['git', '-c', 'advice.detachedHead=false', 'clone', '--depth', '1',",
            "             '--branch', COMFY_REF, COMFY_REPO, str(COMFY_DIR)],",
            "            timeout=240,",
            "        )",
            "        COMFY_MARKER.write_text(COMFY_REF, encoding='utf-8')",
            "    _install_comfyui_deps(COMFY_DIR / 'requirements.txt')",
            "    _phase = 'starting_comfyui'",
            "    _wlog(",
            "        f'Starting headless ComfyUI on 127.0.0.1:{COMFY_PORT} '",
            "        f'({ACCELERATOR}, flags={VRAM_FLAGS})...'",
            "    )",
            "    cmd = [sys.executable, '-u', str(COMFY_DIR / 'main.py'),",
            "           '--listen', '127.0.0.1', '--port', str(COMFY_PORT),",
            "           '--disable-auto-launch', '--disable-all-custom-nodes', *VRAM_FLAGS]",
            "    comfy_env = dict(os.environ)",
            "    comfy_env['PYTHONPATH'] = str(COMFY_DIR)",
            "    _comfy_proc = subprocess.Popen(",
            "        cmd, cwd=str(COMFY_DIR), env=comfy_env, start_new_session=True",
            "    )",
            "    _write_engine_meta(_comfy_proc)",
            "    deadline = time.monotonic() + 240",
            "    while time.monotonic() < deadline:",
            "        if _comfy_proc.poll() is not None:",
            "            raise RuntimeError(f'ComfyUI exited early (rc={_comfy_proc.returncode})')",
            "        try:",
            "            with urllib.request.urlopen(",
            "                f'http://127.0.0.1:{COMFY_PORT}/system_stats', timeout=2",
            "            ) as r:",
            "                if r.status == 200:",
            "                    _wlog('ComfyUI HTTP up; validating required nodes...')",
            "                    _validate_comfyui_nodes()",
            "                    _phase = 'ready'",
            "                    _wlog(",
            "                        f'ComfyUI ready on {ACCELERATOR} '",
            "                        f'(free disk: {_free_disk_gib()} GiB)'",
            "                    )",
            "                    return",
            "        except RuntimeError:",
            "            raise",
            "        except Exception:",
            "            time.sleep(1.0)",
            "    raise RuntimeError('Timed out waiting for headless ComfyUI on 127.0.0.1')",
            "",
            "def _free_disk_gib():",
            "    return round(shutil.disk_usage(BASE_DIR).free / (1024 ** 3), 2)",
            "",
            "def _local_asset_filename(repo_id, repo_file, filename, content_sha256=None):",
            "    if content_sha256:",
            "        tag = content_sha256[:12]",
            "    else:",
            "        digest = hashlib.sha256(f'{repo_id}:{repo_file}'.encode('utf-8'))",
            "        tag = digest.hexdigest()[:12]",
            "    return f'{tag}_{filename.lower()}'",
            "",
            "def _validate_asset(asset):",
            "    if not isinstance(asset, dict):",
            "        raise ValueError('INVALID_ASSET_ENTRY')",
            "    subdir = str(asset.get('subdir') or '').strip()",
            "    filename = str(asset.get('filename') or '').strip()",
            "    repo_id = str(asset.get('repo_id') or '').strip()",
            "    repo_file = str(asset.get('repo_file') or '').strip()",
            "    raw_sha256 = asset.get('sha256')",
            "    content_sha256 = None",
            "    if raw_sha256 is not None and str(raw_sha256).strip():",
            "        cand_sha = str(raw_sha256).strip().lower()",
            "        if not re.fullmatch(r'[0-9a-f]{64}', cand_sha):",
            "            raise ValueError(f'INVALID_ASSET_SHA256: {raw_sha256}')",
            "        content_sha256 = cand_sha",
            "    if subdir not in _ALLOWED_SUBDIRS:",
            "        raise ValueError(f'INVALID_ASSET_SUBDIR: {subdir}')",
            "    if not _SAFE_FNAME_RE.match(filename) or '..' in filename:",
            "        raise ValueError(f'INVALID_ASSET_FILENAME: {filename}')",
            "    if not _SAFE_REPO_RE.match(repo_id) or '..' in repo_id:",
            "        raise ValueError(f'INVALID_ASSET_REPO: {repo_id}')",
            "    if (",
            "        not repo_file or repo_file.startswith('/') or '..' in repo_file",
            "        or '\\\\' in repo_file or not repo_file.lower().endswith('.safetensors')",
            "    ):",
            "        raise ValueError(f'INVALID_ASSET_REPO_FILE: {repo_file}')",
            "    local_name = _local_asset_filename(",
            "        repo_id, repo_file, filename, content_sha256=content_sha256",
            "    )",
            "    return {",
            "        'subdir': subdir, 'filename': filename, 'local_filename': local_name,",
            "        'repo_id': repo_id, 'repo_file': repo_file,",
            "        'size_gib': float(asset.get('size_gib') or 1.0),",
            "        'shared': bool(asset.get('shared', False)),",
            "        'sha256': content_sha256,",
            "    }",
            "",
            "def _unlink_cached_asset(subdir, filename):",
            "    models_root = (COMFY_DIR / 'models').resolve()",
            "    cache_root = HF_CACHE_DIR.resolve()",
            "    fp = COMFY_DIR / 'models' / subdir / filename",
            "    if not (fp.is_symlink() or fp.exists()):",
            "        return",
            "    if not fp.parent.resolve().is_relative_to(models_root):",
            "        return",
            "    real_fp = fp.resolve()",
            "    try:",
            "        fp.unlink()",
            "    except OSError:",
            "        pass",
            "    if real_fp.exists() and real_fp.is_relative_to(cache_root):",
            "        still_ref = False",
            "        for other in models_root.rglob('*'):",
            "            if other.is_symlink():",
            "                try:",
            "                    if other.resolve() == real_fp:",
            "                        still_ref = True",
            "                        break",
            "                except OSError:",
            "                    pass",
            "        if not still_ref:",
            "            try:",
            "                real_fp.unlink()",
            "            except OSError:",
            "                pass",
            "",
            "def _evict_lru_for_disk(active_keys, needed_gib):",
            "    target_gib = max(MIN_FREE_DISK_GIB, float(needed_gib))",
            "    if _free_disk_gib() >= target_gib:",
            "        return",
            "    # Stage 1: evict non-shared primary weights & idle LoRAs first",
            "    for key in list(_lru_primary):",
            "        if key in active_keys:",
            "            continue",
            "        _unlink_cached_asset(key[0], key[1])",
            "        if key in _lru_primary:",
            "            _lru_primary.remove(key)",
            "        if _free_disk_gib() >= target_gib:",
            "            return",
            "    # Stage 2: only if still short, evict unused shared encoders/VAEs",
            "    for key in list(_lru_shared):",
            "        if key in active_keys:",
            "            continue",
            "        _unlink_cached_asset(key[0], key[1])",
            "        if key in _lru_shared:",
            "            _lru_shared.remove(key)",
            "        if _free_disk_gib() >= target_gib:",
            "            return",
            "",
            "def _touch_lru(key, is_shared):",
            "    bucket = _lru_shared if is_shared else _lru_primary",
            "    if key in bucket:",
            "        bucket.remove(key)",
            "    bucket.append(key)",
            "",
            "def _resolve_remote_size_gib(api, repo_id, repo_file, fallback_gib):",
            "    try:",
            "        infos = api.get_paths_info(repo_id=repo_id, paths=[repo_file])",
            "        for item in infos or []:",
            "            sz = getattr(item, 'size', None)",
            "            if isinstance(sz, (int, float)) and sz > 0:",
            "                return max(float(fallback_gib), float(sz) / (1024 ** 3))",
            "    except Exception:",
            "        pass",
            "    return float(fallback_gib)",
            "",
            "def _dir_total_bytes(root_path):",
            "    total = 0",
            "    stack = [str(root_path)]",
            "    while stack:",
            "        cur = stack.pop()",
            "        try:",
            "            with os.scandir(cur) as it:",
            "                for entry in it:",
            "                    try:",
            "                        if entry.is_symlink():",
            "                            continue",
            "                        if entry.is_dir(follow_symlinks=False):",
            "                            stack.append(entry.path)",
            "                        elif entry.is_file(follow_symlinks=False):",
            "                            total += entry.stat(follow_symlinks=False).st_size",
            "                    except OSError:",
            "                        pass",
            "        except OSError:",
            "            pass",
            "    return total",
            "",
            "def _ensure_assets(",
            "    assets, job=None, status_cb=None, progress_cb=None, cancel_check=None",
            "):",
            "    global _phase",
            "    validated = [_validate_asset(a) for a in assets]",
            "    active_keys = {(a['subdir'], a['local_filename']) for a in validated}",
            "    os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'",
            "    from huggingface_hub import HfApi, hf_hub_download",
            "    hf_api = HfApi()",
            "    t0 = time.monotonic()",
            "    total = len(validated)",
            "    resolved_names = {}",
            "    for idx, asset in enumerate(validated, start=1):",
            "        if job is not None and job.get('cancel_requested'):",
            "            raise _JobCancelled('Cancelled before download')",
            "        if cancel_check is not None and cancel_check():",
            "            raise _JobCancelled('Prewarm yielded to generation job')",
            "        dest_dir = COMFY_DIR / 'models' / asset['subdir']",
            "        dest_dir.mkdir(parents=True, exist_ok=True)",
            "        local_name = asset['local_filename']",
            "        final_path = dest_dir / local_name",
            "        key = (asset['subdir'], local_name)",
            "        resolved_names[(asset['subdir'], asset['repo_id'], asset['repo_file'])] = (",
            "            local_name",
            "        )",
            "        min_cached_bytes = 16 if asset['subdir'] == 'loras' else 1_000_000",
            "        if final_path.exists() and final_path.stat().st_size >= min_cached_bytes:",
            "            _touch_lru(key, asset['shared'])",
            "            _wlog(f'Cached ({idx}/{total}): {asset[\"filename\"]}')",
            "            continue",
            "        real_gib = _resolve_remote_size_gib(",
            "            hf_api, asset['repo_id'], asset['repo_file'], asset['size_gib']",
            "        )",
            "        need_gib = max(MIN_FREE_DISK_GIB, real_gib + 2.0)",
            "        _evict_lru_for_disk(active_keys, need_gib)",
            "        if _free_disk_gib() < need_gib:",
            "            raise OSError('INSUFFICIENT_REMOTE_DISK')",
            "        _phase = 'downloading_model'",
            "        total_bytes = max(1, int(real_gib * (1024 ** 3)))",
            "        dl_msg = (",
            "            f\"Downloading {asset['filename']} ({idx}/{total}) \"",
            "            f\"· 0.00 / {real_gib:.2f} GiB (0%)\"",
            "        )",
            "        _wlog(",
            "            f\"Downloading ({idx}/{total}) {asset['filename']} \"",
            "            f\"(~{real_gib:.2f} GiB) from {asset['repo_id']}...\"",
            "        )",
            "        if status_cb is not None:",
            "            status_cb(dl_msg)",
            "        if progress_cb is not None:",
            "            progress_cb({",
            "                'current_file': asset['filename'], 'file_index': idx,",
            "                'file_total': total, 'downloaded_bytes': 0,",
            "                'total_bytes': total_bytes, 'percent': 0,",
            "                'speed_mb_s': None, 'eta_seconds': None, 'detail': dl_msg,",
            "            })",
            "        if job is not None:",
            "            with _jobs_lock:",
            "                job['status'] = 'downloading'",
            "                job['phase'] = 'downloading'",
            "                job['progress_detail'] = dl_msg",
            "        base_bytes = _dir_total_bytes(HF_CACHE_DIR)",
            "        dl_t0 = time.monotonic()",
            "        mon_stop = threading.Event()",
            "        def _monitor_dl(",
            "            _base=base_bytes, _t0=dl_t0, _tot=total_bytes,",
            "            _rgib=real_gib, _fn=asset['filename'], _i=idx, _n=total,",
            "        ):",
            "            last_log_pct = -20",
            "            while not mon_stop.wait(1.5):",
            "                cur_b = _dir_total_bytes(HF_CACHE_DIR)",
            "                got = max(0, cur_b - _base)",
            "                if got > _tot:",
            "                    got = _tot",
            "                elapsed = max(0.2, time.monotonic() - _t0)",
            "                mb_s = round((got / (1024 ** 2)) / elapsed, 1)",
            "                pct = min(99, int((got * 100) / _tot)) if _tot > 0 else 0",
            "                rate_bps = got / elapsed",
            "                eta = int((_tot - got) / rate_bps) if got > 2_000_000 else None",
            "                got_gib = got / (1024 ** 3)",
            "                eta_str = (",
            "                    f' · ~{eta}s' if eta is not None and eta < 7200 else ''",
            "                )",
            "                msg = (",
            "                    f'Downloading {_fn} ({_i}/{_n}) · '",
            "                    f'{got_gib:.2f} / {_rgib:.2f} GiB '",
            "                    f'({pct}% · {mb_s:.0f} MB/s{eta_str})'",
            "                )",
            "                if status_cb is not None:",
            "                    status_cb(msg)",
            "                if progress_cb is not None:",
            "                    progress_cb({",
            "                        'current_file': _fn, 'file_index': _i, 'file_total': _n,",
            "                        'downloaded_bytes': got, 'total_bytes': _tot,",
            "                        'percent': pct, 'speed_mb_s': mb_s, 'eta_seconds': eta,",
            "                        'detail': msg,",
            "                    })",
            "                if job is not None:",
            "                    with _jobs_lock:",
            "                        job['progress_detail'] = msg",
            "                if pct >= last_log_pct + 20:",
            "                    last_log_pct = pct",
            "                    _wlog(msg)",
            "        mon_thread = threading.Thread(target=_monitor_dl, daemon=True)",
            "        mon_thread.start()",
            "        try:",
            "            cached = hf_hub_download(",
            "                repo_id=asset['repo_id'],",
            "                filename=asset['repo_file'],",
            "                cache_dir=str(HF_CACHE_DIR),",
            "            )",
            "        except OSError as dl_exc:",
            "            if getattr(dl_exc, 'errno', None) == errno.ENOSPC:",
            "                raise OSError('INSUFFICIENT_REMOTE_DISK') from dl_exc",
            "            raise",
            "        finally:",
            "            mon_stop.set()",
            "            mon_thread.join(timeout=2.0)",
            "        dl_elapsed = max(0.1, time.monotonic() - dl_t0)",
            "        cp = Path(cached)",
            "        actual_bytes = cp.stat().st_size if cp.exists() else total_bytes",
            "        avg_mb_s = round((actual_bytes / (1024 ** 2)) / dl_elapsed, 1)",
            "        done_gib = actual_bytes / (1024 ** 3)",
            "        done_msg = (",
            "            f\"Downloaded {asset['filename']} ({idx}/{total}) · \"",
            "            f\"{done_gib:.2f} GiB in {dl_elapsed:.1f}s ({avg_mb_s:.0f} MB/s)\"",
            "        )",
            "        _wlog(done_msg)",
            "        if progress_cb is not None:",
            "            progress_cb({",
            "                'current_file': asset['filename'], 'file_index': idx,",
            "                'file_total': total, 'downloaded_bytes': actual_bytes,",
            "                'total_bytes': actual_bytes, 'percent': 100,",
            "                'speed_mb_s': avg_mb_s, 'eta_seconds': 0, 'detail': done_msg,",
            "            })",
            "        if final_path.is_symlink() or final_path.exists():",
            "            final_path.unlink()",
            "        os.symlink(cached, final_path)",
            "        _touch_lru(key, asset['shared'])",
            "    return int((time.monotonic() - t0) * 1000), resolved_names",
            "",
            "def _align_multiple(val, multiple):",
            "    return max(multiple, ((int(val) + multiple // 2) // multiple) * multiple)",
            "",
            "def _build_graph(",
            "    preset, req, input_names, prefix,",
            "    loras=None, seed_override=None, pe_filename=None,",
            "):",
            "    mode = req['mode']",
            "    prompt = req['prompt']",
            "    neg = req.get('negative_prompt')",
            "    if neg is None:",
            "        neg = preset.get('default_negative_prompt', '')",
            "    w = int(req.get('width') or preset['default_width'])",
            "    h = int(req.get('height') or preset['default_height'])",
            "    if ACCELERATOR == 'T4':",
            "        w = min(w, 1280)",
            "        h = min(h, 1280)",
            "    steps = int(req.get('steps') or preset['default_steps'])",
            "    raw_cfg = req.get('cfg')",
            "    cfg = float(raw_cfg if raw_cfg is not None else preset['default_cfg'])",
            "    raw_seed = seed_override if seed_override is not None else req.get('seed')",
            "    seed = int(raw_seed if raw_seed is not None else 42)",
            "    batch = 1",
            "    raw_dn = float(req.get('denoise') or 0.7)",
            "    denoise = 1.0 if mode in ('txt2img', 'edit') else max(0.1, min(1.0, raw_dn))",
            "    assets = preset['assets']",
            "    lora_list = list(loras or [])",
            "    ref_list = [n for n in (input_names or []) if n]",
            "    primary = next((a for a in assets if not a.get('shared')), assets[-1])",
            "    family = preset['family']",
            "    if family == 'sdxl':",
            "        g = {",
            "            '1': {",
            "                'class_type': 'CheckpointLoaderSimple',",
            "                'inputs': {'ckpt_name': primary['filename']},",
            "            },",
            "        }",
            "        m_ref = ['1', 0]",
            "        c_ref = ['1', 1]",
            "        for li, lr in enumerate(lora_list):",
            "            lid = f'L{li}'",
            "            st = float(lr.get('strength', 1.0))",
            "            g[lid] = {",
            "                'class_type': 'LoraLoader',",
            "                'inputs': {",
            "                    'model': m_ref, 'clip': c_ref,",
            "                    'lora_name': lr['filename'],",
            "                    'strength_model': st, 'strength_clip': st,",
            "                },",
            "            }",
            "            m_ref = [lid, 0]",
            "            c_ref = [lid, 1]",
            "        g['2'] = {",
            "            'class_type': 'CLIPTextEncode',",
            "            'inputs': {'text': prompt, 'clip': c_ref},",
            "        }",
            "        g['3'] = {",
            "            'class_type': 'CLIPTextEncode',",
            "            'inputs': {'text': neg, 'clip': c_ref},",
            "        }",
            "        if mode == 'txt2img':",
            "            g['4'] = {",
            "                'class_type': 'EmptyLatentImage',",
            "                'inputs': {'width': w, 'height': h, 'batch_size': batch},",
            "            }",
            "            lat = ['4', 0]",
            "        else:",
            "            g['10'] = {'class_type': 'LoadImage', 'inputs': {'image': ref_list[0]}}",
            "            g['12'] = {",
            "                'class_type': 'ImageScale',",
            "                'inputs': {",
            "                    'image': ['10', 0], 'upscale_method': 'lanczos',",
            "                    'width': w, 'height': h, 'crop': 'center',",
            "                },",
            "            }",
            "            g['11'] = {",
            "                'class_type': 'VAEEncode',",
            "                'inputs': {'pixels': ['12', 0], 'vae': ['1', 2]},",
            "            }",
            "            g['4'] = {",
            "                'class_type': 'RepeatLatentBatch',",
            "                'inputs': {'samples': ['11', 0], 'amount': batch},",
            "            }",
            "            lat = ['4', 0]",
            "        g['5'] = {'class_type': 'KSampler', 'inputs': {",
            "            'model': m_ref, 'positive': ['2', 0],",
            "            'negative': ['3', 0], 'latent_image': lat,",
            "            'seed': seed, 'steps': steps, 'cfg': cfg,",
            "            'sampler_name': preset['default_sampler'],",
            "            'scheduler': preset['default_scheduler'], 'denoise': denoise,",
            "        }}",
            "        g['6'] = {",
            "            'class_type': 'VAEDecode',",
            "            'inputs': {'samples': ['5', 0], 'vae': ['1', 2]},",
            "        }",
            "        g['7'] = {",
            "            'class_type': 'SaveImage',",
            "            'inputs': {'images': ['6', 0], 'filename_prefix': prefix},",
            "        }",
            "        return g",
            "    clip_a = next(a for a in assets if a['subdir'] == 'text_encoders')",
            "    vae_a = next(a for a in assets if a['subdir'] == 'vae')",
            "    if family == 'minimax_h3_image':",
            "        clip_type = 'minimax'",
            "    elif family == 'qwen_image':",
            "        clip_type = 'qwen_image'",
            "    elif family == 'moss_image':",
            "        clip_type = 'moss_image'",
            "    else:",
            "        clip_type = 'cosmos'",
            "    g = {",
            "        '1': {",
            "            'class_type': 'UNETLoader',",
            "            'inputs': {'unet_name': primary['filename'], 'weight_dtype': 'default'},",
            "        },",
            "        '2': {",
            "            'class_type': 'CLIPLoader',",
            "            'inputs': {",
            "                'clip_name': clip_a['filename'],",
            "                'type': clip_type, 'device': 'default',",
            "            },",
            "        },",
            "        '3': {",
            "            'class_type': 'VAELoader',",
            "            'inputs': {'vae_name': vae_a['filename']},",
            "        },",
            "    }",
            "    m_ref = ['1', 0]",
            "    for li, lr in enumerate(lora_list):",
            "        lid = f'L{li}'",
            "        g[lid] = {",
            "            'class_type': 'LoraLoaderModelOnly',",
            "            'inputs': {",
            "                'model': m_ref, 'lora_name': lr['filename'],",
            "                'strength_model': float(lr.get('strength', 1.0)),",
            "            },",
            "        }",
            "        m_ref = [lid, 0]",
            "    if family == 'minimax_h3_image':",
            "        aw = _align_multiple(w, 32)",
            "        ah = _align_multiple(h, 32)",
            "        use_tiled_vae = (aw * ah) > 4_200_000",
            "        ref_node_ids = []",
            "        if mode == 'edit':",
            "            for ri, rname in enumerate(ref_list, start=1):",
            "                rid = f'R{ri}'",
            "                g[rid] = {'class_type': 'LoadImage', 'inputs': {'image': rname}}",
            "                ref_node_ids.append((ri, rid))",
            "        prompt_val = prompt",
            "        c_in = {",
            "            'clip': ['2', 0], 'vae': ['3', 0], 'prompt': prompt_val,",
            "            'width': aw, 'height': ah,",
            "        }",
            "        for ri, rid in ref_node_ids:",
            "            c_in[f'images.image_{ri}'] = [rid, 0]",
            "        g['4'] = {'class_type': 'MiniMaxH3ImageConditioning', 'inputs': c_in}",
            "        g['5'] = {",
            "            'class_type': 'ConditioningZeroOut',",
            "            'inputs': {'conditioning': ['4', 0]},",
            "        }",
            "        lat = ['4', 1]",
            "    elif mode == 'edit' and family == 'qwen_image':",
            "        use_tiled_vae = (w * h) > 4_200_000",
            "        g['10'] = {'class_type': 'LoadImage', 'inputs': {'image': ref_list[0]}}",
            "        g['12'] = {",
            "            'class_type': 'ImageScale',",
            "            'inputs': {",
            "                'image': ['10', 0], 'upscale_method': 'lanczos',",
            "                'width': w, 'height': h, 'crop': 'center',",
            "            },",
            "        }",
            "        g['4'] = {",
            "            'class_type': 'TextEncodeQwenImageEdit',",
            "            'inputs': {",
            "                'prompt': prompt, 'clip': ['2', 0],",
            "                'vae': ['3', 0], 'image': ['12', 0],",
            "            },",
            "        }",
            "        g['5'] = {",
            "            'class_type': 'CLIPTextEncode',",
            "            'inputs': {'text': neg, 'clip': ['2', 0]},",
            "        }",
            "        g['6'] = {",
            "            'class_type': 'EmptySD3LatentImage',",
            "            'inputs': {'width': w, 'height': h, 'batch_size': batch},",
            "        }",
            "        lat = ['6', 0]",
            "    else:",
            "        lat_w = _align_multiple(w, 16) if family == 'moss_image' else w",
            "        lat_h = _align_multiple(h, 16) if family == 'moss_image' else h",
            "        use_tiled_vae = (lat_w * lat_h) > 4_200_000",
            "        g['4'] = {",
            "            'class_type': 'CLIPTextEncode',",
            "            'inputs': {'text': prompt, 'clip': ['2', 0]},",
            "        }",
            "        g['5'] = {",
            "            'class_type': 'CLIPTextEncode',",
            "            'inputs': {'text': neg, 'clip': ['2', 0]},",
            "        }",
            "        if mode == 'txt2img':",
            "            empty_node = (",
            "                'EmptyFlux2LatentImage'",
            "                if family == 'moss_image'",
            "                else 'EmptySD3LatentImage'",
            "            )",
            "            g['6'] = {",
            "                'class_type': empty_node,",
            "                'inputs': {'width': lat_w, 'height': lat_h, 'batch_size': batch},",
            "            }",
            "        else:",
            "            g['10'] = {'class_type': 'LoadImage', 'inputs': {'image': ref_list[0]}}",
            "            g['12'] = {",
            "                'class_type': 'ImageScale',",
            "                'inputs': {",
            "                    'image': ['10', 0], 'upscale_method': 'lanczos',",
            "                    'width': lat_w, 'height': lat_h, 'crop': 'center',",
            "                },",
            "            }",
            "            g['11'] = {",
            "                'class_type': 'VAEEncode',",
            "                'inputs': {'pixels': ['12', 0], 'vae': ['3', 0]},",
            "            }",
            "            g['6'] = {",
            "                'class_type': 'RepeatLatentBatch',",
            "                'inputs': {'samples': ['11', 0], 'amount': batch},",
            "            }",
            "        lat = ['6', 0]",
            "    g['7'] = {'class_type': 'KSampler', 'inputs': {",
            "        'model': m_ref, 'positive': ['4', 0],",
            "        'negative': ['5', 0], 'latent_image': lat,",
            "        'seed': seed, 'steps': steps, 'cfg': cfg,",
            "        'sampler_name': preset['default_sampler'],",
            "        'scheduler': preset['default_scheduler'], 'denoise': denoise,",
            "    }}",
            "    if use_tiled_vae:",
            "        g['8'] = {",
            "            'class_type': 'VAEDecodeTiled',",
            "            'inputs': {",
            "                'samples': ['7', 0], 'vae': ['3', 0],",
            "                'tile_size': 1024, 'overlap': 64,",
            "                'temporal_size': 64, 'temporal_overlap': 8,",
            "            },",
            "        }",
            "    else:",
            "        g['8'] = {",
            "            'class_type': 'VAEDecode',",
            "            'inputs': {'samples': ['7', 0], 'vae': ['3', 0]},",
            "        }",
            "    g['9'] = {",
            "        'class_type': 'SaveImage',",
            "        'inputs': {'images': ['8', 0], 'filename_prefix': prefix},",
            "    }",
            "    return g",
            "",
            "def _interrupt_comfy():",
            "    try:",
            "        req = urllib.request.Request(",
            "            f'http://127.0.0.1:{COMFY_PORT}/interrupt',",
            "            data=b'{}',",
            "            headers={'Content-Type': 'application/json'},",
            "            method='POST',",
            "        )",
            "        with urllib.request.urlopen(req, timeout=5):",
            "            pass",
            "    except Exception:",
            "        pass",
            "",
            "def _comfy_queue_state():",
            "    try:",
            "        with urllib.request.urlopen(",
            "            f'http://127.0.0.1:{COMFY_PORT}/queue', timeout=5",
            "        ) as r:",
            "            q = json.loads(r.read().decode('utf-8'))",
            "        q_run = q.get('queue_running') or []",
            "        q_pend = q.get('queue_pending') or []",
            "        running = [item[1] for item in q_run if len(item) > 1]",
            "        pending = [item[1] for item in q_pend if len(item) > 1]",
            "        return running, pending",
            "    except Exception:",
            "        return [], []",
            "",
            "def _cancel_comfy_prompt(prompt_id, wait_seconds=30.0):",
            "    if not prompt_id:",
            "        return",
            "    try:",
            "        del_req = urllib.request.Request(",
            "            f'http://127.0.0.1:{COMFY_PORT}/queue',",
            "            data=json.dumps({'delete': [prompt_id]}).encode('utf-8'),",
            "            headers={'Content-Type': 'application/json'},",
            "            method='POST',",
            "        )",
            "        with urllib.request.urlopen(del_req, timeout=5):",
            "            pass",
            "    except Exception:",
            "        pass",
            "    deadline = time.monotonic() + max(1.0, float(wait_seconds))",
            "    while time.monotonic() < deadline:",
            "        running, pending = _comfy_queue_state()",
            "        if prompt_id in running:",
            "            _interrupt_comfy()",
            "        elif prompt_id not in pending:",
            "            return",
            "        time.sleep(0.5)",
            "",
            "def _clean_expanded_prompt(raw_text, fallback_prompt):",
            "    txt = str(raw_text or '').strip()",
            "    if not txt or txt == 'None':",
            "        return fallback_prompt, True",
            "    txt = re.sub(r'<think>[\\s\\S]*?</think>', '', txt, flags=re.IGNORECASE).strip()",
            "    if '<think>' in txt.lower():",
            "        txt = txt.split('</think>')[-1].strip() if '</think>' in txt else ''",
            "    if txt.startswith('```'):",
            "        lines = txt.splitlines()",
            "        if lines and lines[0].startswith('```'):",
            "            lines = lines[1:]",
            "        if lines and lines[-1].strip() == '```':",
            "            lines = lines[:-1]",
            "        txt = '\\n'.join(lines).strip()",
            "    if txt.startswith('{') and 'expanded_caption' in txt:",
            "        parsed_cap = None",
            "        try:",
            "            obj = json.loads(txt)",
            "            if isinstance(obj, dict):",
            "                raw_cap = obj.get('expanded_caption')",
            "                if isinstance(raw_cap, str):",
            "                    parsed_cap = raw_cap.strip()",
            "        except Exception:",
            "            pat = (",
            "                r'\"expanded_caption\"\\s*:\\s*\"([\\s\\S]+)\"\\s*'",
            "                r'(?:,\\s*\"aspect_ratio\"|\\})'",
            "            )",
            "            m = re.search(pat, txt)",
            "            if m:",
            "                parsed_cap = m.group(1).replace('\\\\\"', '\"').strip()",
            "        if parsed_cap:",
            "            txt = parsed_cap",
            "    txt = re.sub(",
            "        r'^(?:expanded[_\\s]?caption|caption|prompt)\\s*:\\s*', '', txt, flags=re.I",
            "    )",
            "    txt = txt.strip()",
            "    if len(txt) < 12 or txt in ('{}', '[]', 'None', 'null'):",
            "        return fallback_prompt, True",
            "    return txt[:4000], False",
            "",
            "def _expand_prompt_with_comfy(prompt, pe_filename, ref_names, seed, job=None):",
            "    if job is not None:",
            "        with _jobs_lock:",
            "            job['progress_detail'] = 'Expanding prompt with Qwen3.5-9B...'",
            "    pe_g = {",
            "        'PE_CLIP': {",
            "            'class_type': 'CLIPLoader',",
            "            'inputs': {",
            "                'clip_name': pe_filename, 'type': 'minimax', 'device': 'default',",
            "            },",
            "        },",
            "        'PE_SYS': {",
            "            'class_type': 'PrimitiveStringMultiline',",
            "            'inputs': {'value': _PE_SYSTEM_EDIT if ref_names else _PE_SYSTEM_T2I},",
            "        },",
            "    }",
            "    pe_inputs = {",
            "        'clip': ['PE_CLIP', 0],",
            "        'system_prompt': ['PE_SYS', 0],",
            "        'prompt': prompt,",
            "        'max_length': 2048,",
            "        'sampling_mode': 'on',",
            "        'sampling_mode.temperature': 0.7,",
            "        'sampling_mode.top_k': 20,",
            "        'sampling_mode.top_p': 0.95,",
            "        'sampling_mode.min_p': 0.0,",
            "        'sampling_mode.repetition_penalty': 1.05,",
            "        'sampling_mode.presence_penalty': 0.0,",
            "        'sampling_mode.seed': int(seed),",
            "        'thinking': False,",
            "        'use_default_template': True,",
            "        'mtp': 'auto',",
            "    }",
            "    for ri, rname in enumerate(ref_names or [], start=1):",
            "        rid = f'PER{ri}'",
            "        pe_g[rid] = {'class_type': 'LoadImage', 'inputs': {'image': rname}}",
            "        pe_inputs[f'images.image{ri}'] = [rid, 0]",
            "    pe_g['PE_GEN'] = {'class_type': 'TextGenerateV2', 'inputs': pe_inputs}",
            "    pe_g['PE_OUT'] = {",
            "        'class_type': 'PreviewAny', 'inputs': {'source': ['PE_GEN', 0]},",
            "    }",
            "    t0 = time.monotonic()",
            "    try:",
            "        payload_obj = {'prompt': pe_g, 'client_id': uuid.uuid4().hex}",
            "        req = urllib.request.Request(",
            "            f'http://127.0.0.1:{COMFY_PORT}/prompt',",
            "            data=json.dumps(payload_obj).encode('utf-8'),",
            "            headers={'Content-Type': 'application/json'},",
            "            method='POST',",
            "        )",
            "        with urllib.request.urlopen(req, timeout=30) as resp:",
            "            pid = json.loads(resp.read().decode('utf-8'))['prompt_id']",
            "    except Exception as exc:",
            "        _wlog(",
            "            f'Prompt expander submit failed ({type(exc).__name__}); using raw prompt'",
            "        )",
            "        return prompt",
            "    if job is not None:",
            "        with _jobs_lock:",
            "            job['active_prompt_id'] = pid",
            "    deadline = time.monotonic() + 180",
            "    raw_out = ''",
            "    try:",
            "        while time.monotonic() < deadline:",
            "            if job is not None and job.get('cancel_requested'):",
            "                _cancel_comfy_prompt(pid, wait_seconds=20.0)",
            "                raise _JobCancelled('Cancelled during prompt expansion')",
            "            with urllib.request.urlopen(",
            "                f'http://127.0.0.1:{COMFY_PORT}/history/{pid}', timeout=15",
            "            ) as hresp:",
            "                hist = json.loads(hresp.read().decode('utf-8'))",
            "            if pid in hist:",
            "                entry = hist[pid]",
            "                status_obj = entry.get('status') or {}",
            "                if status_obj.get('status_str') == 'error':",
            "                    err_s = str(status_obj)[:180]",
            "                    _wlog(f'Prompt expander error: {err_s}; using raw prompt')",
            "                    return prompt",
            "                pe_node_out = (entry.get('outputs') or {}).get('PE_OUT') or {}",
            "                texts = pe_node_out.get('text') or []",
            "                if texts:",
            "                    raw_out = str(texts[0] or '')",
            "                break",
            "            time.sleep(0.4)",
            "        else:",
            "            _cancel_comfy_prompt(pid, wait_seconds=15.0)",
            "            _wlog('Prompt expander timed out; using raw prompt')",
            "            return prompt",
            "    finally:",
            "        if job is not None:",
            "            with _jobs_lock:",
            "                if job.get('active_prompt_id') == pid:",
            "                    job['active_prompt_id'] = None",
            "    cleaned, fell_back = _clean_expanded_prompt(raw_out, prompt)",
            "    elapsed_s = time.monotonic() - t0",
            "    if fell_back:",
            "        _wlog(",
            "            f'Prompt expander unusable in {elapsed_s:.1f}s; fallback to raw prompt'",
            "        )",
            "    else:",
            "        preview = cleaned.replace('\\n', ' ')[:200]",
            "        _wlog(",
            "            f'Prompt expanded ({len(cleaned)} chars in {elapsed_s:.1f}s): {preview}'",
            "        )",
            "    return cleaned",
            "",
            "def _run_comfy_prompt(",
            "    graph, job=None, step_offset=0, item_steps=1, total_steps=1, img_idx=1, batch=1",
            "):",
            "    global _phase",
            "    _phase = 'sampling'",
            "    payload_obj = {'prompt': graph, 'client_id': uuid.uuid4().hex}",
            "    body = json.dumps(payload_obj).encode('utf-8')",
            "    req = urllib.request.Request(",
            "        f'http://127.0.0.1:{COMFY_PORT}/prompt',",
            "        data=body,",
            "        headers={'Content-Type': 'application/json'},",
            "        method='POST',",
            "    )",
            "    with urllib.request.urlopen(req, timeout=30) as resp:",
            "        prompt_id = json.loads(resp.read().decode('utf-8'))['prompt_id']",
            "    if job is not None:",
            "        with _jobs_lock:",
            "            job['active_prompt_id'] = prompt_id",
            "            job['progress_detail'] = f'Sampling image {img_idx}/{batch}'",
            "    deadline = time.monotonic() + 900",
            "    try:",
            "        while time.monotonic() < deadline:",
            "            if job is not None and job.get('cancel_requested'):",
            "                _cancel_comfy_prompt(prompt_id, wait_seconds=30.0)",
            "                raise _JobCancelled('Cancelled during sampling')",
            "            with urllib.request.urlopen(",
            "                f'http://127.0.0.1:{COMFY_PORT}/history/{prompt_id}', timeout=15",
            "            ) as hresp:",
            "                hist = json.loads(hresp.read().decode('utf-8'))",
            "            if prompt_id in hist:",
            "                entry = hist[prompt_id]",
            "                status_obj = entry.get('status') or {}",
            "                if status_obj.get('status_str') == 'error':",
            "                    raise RuntimeError(f'ComfyUI execution error: {status_obj}')",
            "                outputs = entry.get('outputs') or {}",
            "                files = []",
            "                for node_out in outputs.values():",
            "                    for img in node_out.get('images') or []:",
            "                        sub = img.get('subfolder') or ''",
            "                        fn = img.get('filename')",
            "                        if fn:",
            "                            files.append(COMFY_DIR / 'output' / sub / fn)",
            "                if files:",
            "                    if job is not None:",
            "                        with _jobs_lock:",
            "                            done_steps = min(total_steps, step_offset + item_steps)",
            "                            job['progress_step'] = done_steps",
            "                            job['progress_total'] = total_steps",
            "                            job['progress_detail'] = (",
            "                                f'Finished image {img_idx}/{batch}'",
            "                            )",
            "                    return files",
            "            time.sleep(0.5)",
            "        _cancel_comfy_prompt(prompt_id, wait_seconds=15.0)",
            "        raise TimeoutError('ComfyUI generation timed out')",
            "    finally:",
            "        if job is not None:",
            "            with _jobs_lock:",
            "                if job.get('active_prompt_id') == prompt_id:",
            "                    job['active_prompt_id'] = None",
            "",
            "def _safe_unlink(path_obj):",
            "    if path_obj is None:",
            "        return",
            "    try:",
            "        if path_obj.exists() or path_obj.is_symlink():",
            "            path_obj.unlink()",
            "    except OSError:",
            "        pass",
            "",
            "def _resolve_request_preset(body):",
            "    dyn = body.get('preset_spec')",
            "    if isinstance(dyn, dict) and dyn.get('id') and dyn.get('assets'):",
            "        if dyn.get('family'):",
            "            return dyn",
            "    preset_id = str(body.get('preset_id') or '').strip().lower()",
            "    return PRESETS.get(preset_id)",
            "",
            "def _export_output_image(src_path, gen_id, idx):",
            "    dst_webp = OUT_DIR / f'{gen_id}_{idx}.webp'",
            "    try:",
            "        from PIL import Image",
            "        with Image.open(src_path) as im:",
            "            if im.mode not in ('RGB', 'RGBA'):",
            "                im = im.convert('RGB')",
            "            im.save(dst_webp, format='WEBP', quality=95, method=4)",
            "        if dst_webp.exists() and dst_webp.stat().st_size > 0:",
            "            return dst_webp",
            "    except Exception as exc:",
            "        _wlog(f'WebP export fallback to PNG ({exc})')",
            "    dst_png = OUT_DIR / f'{gen_id}_{idx}.png'",
            "    shutil.copy2(src_path, dst_png)",
            "    return dst_png",
            "",
            "def _execute_generation(body, job=None):",
            "    global _phase",
            "    preset = _resolve_request_preset(body)",
            "    if preset is None:",
            "        raise ValueError('UNKNOWN_PRESET')",
            "    mode = str(body.get('mode') or 'txt2img')",
            "    if mode not in preset.get('supported_modes', []):",
            "        raise ValueError('UNSUPPORTED_IMAGE_MODE')",
            "    gen_id = str(body.get('generation_id') or uuid.uuid4().hex[:12])",
            "    batch = max(1, min(4, int(body.get('batch_size') or 1)))",
            "    base_seed = int(body.get('seed') if body.get('seed') is not None else 42)",
            "    raw_loras = list(body.get('loras') or [])",
            "    all_assets = list(preset.get('assets') or [])",
            "    want_pe = (",
            "        preset.get('family') == 'minimax_h3_image'",
            "        and bool(body.get('expand_prompt'))",
            "        and isinstance(PROMPT_EXPANDER_ASSET, dict)",
            "    )",
            "    if want_pe:",
            "        all_assets.append(dict(PROMPT_EXPANDER_ASSET))",
            "    for lr in raw_loras:",
            "        all_assets.append({",
            "            'repo_id': lr['repo_id'], 'repo_file': lr['repo_file'],",
            "            'subdir': 'loras', 'filename': lr['filename'],",
            "            'size_gib': float(lr.get('size_gib') or 0.25), 'shared': False,",
            "        })",
            "    item_steps = int(body.get('steps') or preset.get('default_steps') or 20)",
            "    total_steps = max(1, item_steps * batch)",
            "    t_total = time.monotonic()",
            "    _prewarm_cancel.set()",
            "    with _gen_lock:",
            "        comfy_in_copies = []",
            "        uploaded_refs = []",
            "        comfy_out_files = []",
            "        try:",
            "            dl_ms, resolved_names = _ensure_assets(all_assets, job=job)",
            "            if job is not None and job.get('cancel_requested'):",
            "                raise _JobCancelled('Cancelled after download')",
            "            resolved_preset = dict(preset)",
            "            resolved_preset['assets'] = [",
            "                {",
            "                    **a,",
            "                    'filename': resolved_names.get(",
            "                        (a['subdir'], a['repo_id'], a['repo_file']), a['filename']",
            "                    ),",
            "                }",
            "                for a in preset.get('assets', [])",
            "            ]",
            "            resolved_loras = [",
            "                {",
            "                    **lr,",
            "                    'filename': resolved_names.get(",
            "                        ('loras', lr['repo_id'], lr['repo_file']), lr['filename']",
            "                    ),",
            "                }",
            "                for lr in raw_loras",
            "            ]",
            "            resolved_pe_name = None",
            "            if want_pe and isinstance(PROMPT_EXPANDER_ASSET, dict):",
            "                resolved_pe_name = resolved_names.get((",
            "                    PROMPT_EXPANDER_ASSET['subdir'],",
            "                    PROMPT_EXPANDER_ASSET['repo_id'],",
            "                    PROMPT_EXPANDER_ASSET['repo_file'],",
            "                ))",
            "            raw_in_paths = body.get('input_image_paths')",
            "            if not raw_in_paths and body.get('input_image_path'):",
            "                raw_in_paths = [body.get('input_image_path')]",
            "            input_names = []",
            "            in_dir = COMFY_DIR / 'input'",
            "            in_dir.mkdir(parents=True, exist_ok=True)",
            "            for ridx, rraw in enumerate(raw_in_paths or []):",
            "                src = Path(str(rraw)).resolve()",
            "                if not src.is_relative_to(IN_DIR.resolve()) or not src.exists():",
            "                    raise ValueError('MISSING_INPUT_IMAGE')",
            "                uploaded_refs.append(src)",
            "                cname = f'gb_in_{gen_id}_{ridx}{src.suffix or \".png\"}'",
            "                cpath = in_dir / cname",
            "                shutil.copy2(src, cpath)",
            "                comfy_in_copies.append(cpath)",
            "                input_names.append(cname)",
            "            if job is not None:",
            "                with _jobs_lock:",
            "                    job['status'] = 'running'",
            "                    job['phase'] = 'sampling'",
            "                    job['progress_total'] = total_steps",
            "                    job['progress_detail'] = f'Sampling image 1/{batch}'",
            "            t_samp = time.monotonic()",
            "            effective_body = dict(body)",
            "            if want_pe and resolved_pe_name:",
            "                ref_for_pe = input_names if mode == 'edit' else []",
            "                expanded_txt = _expand_prompt_with_comfy(",
            "                    str(body.get('prompt') or ''),",
            "                    resolved_pe_name,",
            "                    ref_for_pe,",
            "                    base_seed,",
            "                    job=job,",
            "                )",
            "                effective_body['prompt'] = expanded_txt",
            "            final_paths = []",
            "            seeds = []",
            "            for idx in range(batch):",
            "                cur_seed = base_seed + idx",
            "                graph = _build_graph(",
            "                    resolved_preset, effective_body, input_names,",
            "                    f'gb_{gen_id}_{idx}',",
            "                    loras=resolved_loras, seed_override=cur_seed,",
            "                    pe_filename=None,",
            "                )",
            "                out_files = _run_comfy_prompt(",
            "                    graph, job=job, step_offset=idx * item_steps,",
            "                    item_steps=item_steps, total_steps=total_steps,",
            "                    img_idx=idx + 1, batch=batch,",
            "                )",
            "                comfy_out_files.extend(out_files)",
            "                dst = _export_output_image(out_files[0], gen_id, idx)",
            "                final_paths.append(str(dst))",
            "                seeds.append(cur_seed)",
            "            samp_ms = int((time.monotonic() - t_samp) * 1000)",
            "            return {",
            "                'generation_id': gen_id,",
            "                'output_paths': final_paths,",
            "                'resolved_seeds': seeds,",
            "                'timings_ms': {",
            "                    'download_ms': dl_ms,",
            "                    'sample_ms': samp_ms,",
            "                    'total_ms': int((time.monotonic() - t_total) * 1000),",
            "                },",
            "            }",
            "        finally:",
            "            for p in comfy_in_copies:",
            "                _safe_unlink(p)",
            "            for p in uploaded_refs:",
            "                _safe_unlink(p)",
            "            for f in comfy_out_files:",
            "                _safe_unlink(f)",
            "            alive = _comfy_proc is not None and _comfy_proc.poll() is None",
            "            _phase = 'ready' if alive else 'error'",
            "",
            "def _run_async_job(job_id, body):",
            "    job = _jobs[job_id]",
            "    try:",
            "        res = _execute_generation(body, job=job)",
            "        with _jobs_lock:",
            "            job['status'] = 'succeeded'",
            "            job['phase'] = 'succeeded'",
            "            job['result'] = res",
            "            job['progress_detail'] = 'Completed'",
            "    except _JobCancelled:",
            "        with _jobs_lock:",
            "            job['status'] = 'cancelled'",
            "            job['phase'] = 'cancelled'",
            "            job['error'] = 'JOB_CANCELLED'",
            "    except OSError as exc:",
            "        with _jobs_lock:",
            "            job['status'] = 'failed'",
            "            job['phase'] = 'failed'",
            "            job['error'] = str(exc)[:300]",
            "    except Exception as exc:",
            "        with _jobs_lock:",
            "            job['status'] = 'failed'",
            "            job['phase'] = 'failed'",
            "            job['error'] = f'WORKER_ERROR: {type(exc).__name__}: {str(exc)[:200]}'",
            "",
            "class Handler(BaseHTTPRequestHandler):",
            "    def log_message(self, fmt, *args):",
            "        return",
            "    def _auth_ok(self):",
            "        tok = self.headers.get('X-Worker-Token') or ''",
            "        return hmac.compare_digest(tok, WORKER_TOKEN)",
            "    def _send_json(self, code, obj):",
            "        raw = json.dumps(obj, ensure_ascii=False).encode('utf-8')",
            "        self.send_response(code)",
            "        self.send_header('Content-Type', 'application/json')",
            "        self.send_header('Content-Length', str(len(raw)))",
            "        self.end_headers()",
            "        self.wfile.write(raw)",
            "    def _job_snapshot(self, jid):",
            "        with _jobs_lock:",
            "            j = _jobs.get(jid)",
            "            if j is None:",
            "                return None",
            "            res = j.get('result') or {}",
            "            return {",
            "                'worker_job_id': jid, 'status': j['status'], 'phase': j['phase'],",
            "                'progress_step': j['progress_step'],",
            "                'progress_total': j['progress_total'],",
            "                'progress_detail': j['progress_detail'],",
            "                'output_paths': res.get('output_paths', []),",
            "                'resolved_seeds': res.get('resolved_seeds', []),",
            "                'timings_ms': res.get('timings_ms', {}),",
            "                'error': j.get('error'),",
            "            }",
            "    def do_GET(self):",
            "        if not self._auth_ok():",
            "            self._send_json(401, {'error': 'unauthorized'})",
            "            return",
            "        if self.path == '/healthz':",
            "            alive = _comfy_proc is not None and _comfy_proc.poll() is None",
            "            if not alive:",
            "                self._send_json(503, {'status': 'dead', 'phase': _phase})",
            "                return",
            "            try:",
            "                with urllib.request.urlopen(",
            "                    f'http://127.0.0.1:{COMFY_PORT}/system_stats', timeout=3",
            "                ) as r:",
            "                    ok = r.status == 200",
            "            except Exception:",
            "                ok = False",
            "            if not ok:",
            "                self._send_json(503, {'status': 'unhealthy', 'phase': _phase})",
            "                return",
            "            dl_list = [f'{s}/{f}' for s, f in _lru_primary + _lru_shared]",
            "            with _prewarm_lock:",
            "                pw_snap = dict(_prewarm_state)",
            "            with _log_lock:",
            "                log_tail = list(_worker_logs)[-80:]",
            "            self._send_json(200, {",
            "                'status': 'ok', 'engine': 'comfyui', 'accelerator': ACCELERATOR,",
            "                'phase': _phase, 'free_disk_gb': _free_disk_gib(),",
            "                'downloaded_assets': dl_list,",
            "                'prewarm': pw_snap,",
            "                'recent_logs': log_tail,",
            "            })",
            "            return",
            "        if self.path.startswith('/jobs/'):",
            "            jid = self.path[len('/jobs/'):].strip()",
            "            snap = self._job_snapshot(jid)",
            "            if snap is None:",
            "                self._send_json(404, {'error': 'JOB_NOT_FOUND'})",
            "                return",
            "            self._send_json(200, snap)",
            "            return",
            "        self._send_json(404, {'error': 'not_found'})",
            "    def do_POST(self):",
            "        if not self._auth_ok():",
            "            self._send_json(401, {'error': 'unauthorized'})",
            "            return",
            "        nbytes = int(self.headers.get('Content-Length') or 0)",
            "        try:",
            "            raw_txt = self.rfile.read(nbytes).decode('utf-8') if nbytes else '{}'",
            "            body = json.loads(raw_txt)",
            "        except Exception:",
            "            self._send_json(400, {'error': 'INVALID_JSON'})",
            "            return",
            "        if self.path == '/v1/image/cleanup':",
            "            gid = str(body.get('generation_id') or '').strip()",
            "            if gid and all(c.isalnum() or c in '-_' for c in gid):",
            "                for p in OUT_DIR.glob(f'{gid}_*.webp'):",
            "                    _safe_unlink(p)",
            "                for p in OUT_DIR.glob(f'{gid}_*.png'):",
            "                    _safe_unlink(p)",
            "                for p in IN_DIR.glob(f'{gid}*'):",
            "                    _safe_unlink(p)",
            "            self._send_json(200, {'cleaned': True})",
            "            return",
            "        if self.path in ('/jobs', '/v1/image/jobs'):",
            "            if _resolve_request_preset(body) is None:",
            "                self._send_json(422, {'error': 'UNKNOWN_PRESET'})",
            "                return",
            "            jid = str(body.get('worker_job_id') or uuid.uuid4().hex[:12])",
            "            with _jobs_lock:",
            "                existing_job = _jobs.get(jid)",
            "                if existing_job is not None:",
            "                    self._send_json(",
            "                        202,",
            "                        {",
            "                            'worker_job_id': jid,",
            "                            'status': existing_job.get('status', 'queued'),",
            "                        },",
            "                    )",
            "                    return",
            "                _jobs[jid] = {",
            "                    'status': 'queued', 'phase': 'queued',",
            "                    'progress_step': 0, 'progress_total': 0,",
            "                    'progress_detail': 'Queued', 'cancel_requested': False,",
            "                    'result': None, 'error': None,",
            "                }",
            "                _job_order.append(jid)",
            "                while len(_job_order) > 100:",
            "                    old = _job_order.pop(0)",
            "                    _jobs.pop(old, None)",
            "            t = threading.Thread(",
            "                target=_run_async_job, args=(jid, body), daemon=True",
            "            )",
            "            t.start()",
            "            self._send_json(202, {'worker_job_id': jid, 'status': 'queued'})",
            "            return",
            "        if self.path == '/v1/image/jobs/status':",
            "            jid = str(body.get('worker_job_id') or '').strip()",
            "            snap = self._job_snapshot(jid)",
            "            if snap is None:",
            "                self._send_json(404, {'error': 'JOB_NOT_FOUND'})",
            "                return",
            "            self._send_json(200, snap)",
            "            return",
            "        if self.path == '/v1/image/jobs/cancel' or (",
            "            self.path.startswith('/jobs/') and self.path.endswith('/cancel')",
            "        ):",
            "            jid = (",
            "                str(body.get('worker_job_id') or '').strip()",
            "                if self.path == '/v1/image/jobs/cancel'",
            "                else self.path[len('/jobs/'):-len('/cancel')].strip()",
            "            )",
            "            with _jobs_lock:",
            "                j = _jobs.get(jid)",
            "                if j is None:",
            "                    self._send_json(404, {'error': 'JOB_NOT_FOUND'})",
            "                    return",
            "                j['cancel_requested'] = True",
            "                active_pid = j.get('active_prompt_id')",
            "            if active_pid:",
            "                threading.Thread(",
            "                    target=_cancel_comfy_prompt, args=(active_pid, 15.0), daemon=True",
            "                ).start()",
            "            self._send_json(200, {'worker_job_id': jid, 'cancel_requested': True})",
            "            return",
            "        if self.path != '/v1/image/generate':",
            "            self._send_json(404, {'error': 'not_found'})",
            "            return",
            "        try:",
            "            res = _execute_generation(body, job=None)",
            "            self._send_json(200, res)",
            "        except ValueError as exc:",
            "            code = 400 if 'MISSING_INPUT_IMAGE' in str(exc) else 422",
            "            self._send_json(code, {'error': str(exc)[:200]})",
            "        except OSError as exc:",
            "            code = 507 if 'INSUFFICIENT_REMOTE_DISK' in str(exc) else 500",
            "            self._send_json(code, {'error': str(exc)[:300]})",
            "        except TimeoutError as exc:",
            "            self._send_json(504, {'error': str(exc)[:300]})",
            "        except Exception as exc:",
            "            self._send_json(500, {'error': f'WORKER_ERROR: {type(exc).__name__}'})",
            "",
            "def _run_prewarm():",
            "    global _phase",
            "    spec = PREWARM_PRESET",
            "    if not isinstance(spec, dict) or not spec.get('id') or not spec.get('assets'):",
            "        return",
            "    pid = str(spec['id'])",
            "    _wlog(",
            "        f'Starting background auto-prewarm for {pid} '",
            "        f'(load_vram={PREWARM_LOAD_VRAM})...'",
            "    )",
            "    with _prewarm_lock:",
            "        _prewarm_state.update({",
            "            'status': 'downloading',",
            "            'model_id': pid,",
            "            'detail': f'Preparing {pid} weights...',",
            "            'updated_at': int(time.time() * 1000),",
            "        })",
            "    def _on_status(msg):",
            "        with _prewarm_lock:",
            "            _prewarm_state['detail'] = msg",
            "            _prewarm_state['updated_at'] = int(time.time() * 1000)",
            "    def _on_progress(info):",
            "        with _prewarm_lock:",
            "            _prewarm_state.update(info)",
            "            _prewarm_state['updated_at'] = int(time.time() * 1000)",
            "    with _gen_lock:",
            "        if _prewarm_cancel.is_set():",
            "            _wlog(f'Prewarm for {pid} yielded to active user generation')",
            "            with _prewarm_lock:",
            "                _prewarm_state.update({",
            "                    'status': 'yielded', 'detail': 'Yielded to active generation',",
            "                    'updated_at': int(time.time() * 1000),",
            "                })",
            "            return",
            "        warm_outs = []",
            "        try:",
            "            pw_assets = list(spec.get('assets') or [])",
            "            if (",
            "                spec.get('family') == 'minimax_h3_image'",
            "                and isinstance(PROMPT_EXPANDER_ASSET, dict)",
            "            ):",
            "                pw_assets.append(dict(PROMPT_EXPANDER_ASSET))",
            "            _dl_ms, resolved_names = _ensure_assets(",
            "                pw_assets,",
            "                status_cb=_on_status,",
            "                progress_cb=_on_progress,",
            "                cancel_check=_prewarm_cancel.is_set,",
            "            )",
            "            if PREWARM_LOAD_VRAM and not _prewarm_cancel.is_set():",
            "                vram_t0 = time.monotonic()",
            "                _wlog(f'Preloading {pid} weights into ComfyUI VRAM/RAM cache...')",
            "                with _prewarm_lock:",
            "                    _prewarm_state.update({",
            "                        'status': 'loading',",
            "                        'detail': f'Preloading {pid} into ComfyUI memory...',",
            "                        'percent': None, 'speed_mb_s': None, 'eta_seconds': None,",
            "                        'updated_at': int(time.time() * 1000),",
            "                    })",
            "                resolved_preset = dict(spec)",
            "                resolved_preset['assets'] = [",
            "                    {",
            "                        **a,",
            "                        'filename': resolved_names.get(",
            "                            (a['subdir'], a['repo_id'], a['repo_file']),",
            "                            a['filename'],",
            "                        ),",
            "                    }",
            "                    for a in spec.get('assets', [])",
            "                ]",
            "                warm_w = min(512, int(resolved_preset.get('default_width') or 512))",
            "                warm_h = min(512, int(resolved_preset.get('default_height') or 512))",
            "                warm_req = {",
            "                    'mode': 'txt2img', 'prompt': 'warmup', 'negative_prompt': '',",
            "                    'width': warm_w, 'height': warm_h, 'steps': 1, 'cfg': 1.0,",
            "                    'seed': 1, 'denoise': 1.0,",
            "                }",
            "                graph = _build_graph(",
            "                    resolved_preset, warm_req, [], f'gb_prewarm_{pid}',",
            "                    loras=[], seed_override=1,",
            "                )",
            "                warm_outs = _run_comfy_prompt(",
            "                    graph, job=None, step_offset=0, item_steps=1,",
            "                    total_steps=1, img_idx=1, batch=1,",
            "                )",
            "                vram_s = time.monotonic() - vram_t0",
            "                _wlog(f'VRAM preload finished for {pid} in {vram_s:.1f}s')",
            "            _wlog(f'Prewarm complete: {pid} ready!')",
            "            with _prewarm_lock:",
            "                _prewarm_state.update({",
            "                    'status': 'ready', 'detail': f'{pid} ready',",
            "                    'percent': 100, 'speed_mb_s': None, 'eta_seconds': 0,",
            "                    'updated_at': int(time.time() * 1000),",
            "                })",
            "        except _JobCancelled:",
            "            _wlog(f'Prewarm for {pid} yielded to user request')",
            "            with _prewarm_lock:",
            "                _prewarm_state.update({",
            "                    'status': 'yielded', 'detail': 'Yielded to active generation',",
            "                    'updated_at': int(time.time() * 1000),",
            "                })",
            "        except Exception as exc:",
            "            err_s = str(exc)[:180]",
            "            _wlog(f'Prewarm skipped for {pid}: {type(exc).__name__}: {err_s}')",
            "            with _prewarm_lock:",
            "                _prewarm_state.update({",
            "                    'status': 'error',",
            "                    'detail': f'Prewarm skipped: {type(exc).__name__}',",
            "                    'updated_at': int(time.time() * 1000),",
            "                })",
            "        finally:",
            "            for f in warm_outs:",
            "                _safe_unlink(f)",
            "            alive = _comfy_proc is not None and _comfy_proc.poll() is None",
            "            _phase = 'ready' if alive else 'error'",
            "",
            "try:",
            "    _ensure_comfyui()",
            "    if isinstance(PREWARM_PRESET, dict) and PREWARM_PRESET.get('id'):",
            "        threading.Thread(target=_run_prewarm, daemon=True).start()",
            "    _srv = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)",
            "    _srv.daemon_threads = True",
            "    _srv.serve_forever()",
            "finally:",
            "    _stop_comfy()",
        ]
    )


def _resolve_endpoint_engine(ep: ModelEndpointRecord) -> str:
    if ep.capability == "audio":
        return "audio"
    if ep.engine != "auto":
        return ep.engine
    if ep.capability == "image":
        return "comfyui"
    if ep.model_file and ep.model_file.lower().endswith(".gguf"):
        return "llamacpp"
    low = ep.model_name.lower()
    if "gguf" in low:
        return "llamacpp"
    if "strata" in low or "qwen4-35b-a3b" in low:
        return "strata"
    if "magnitude" in low:
        return "magnitude"
    return "vllm"


class ChatStreamHandle:
    """Independently closable handle owning an eagerly acquired stream lease & slot."""

    def __init__(
        self,
        stream_factory: Callable[[], AsyncGenerator[str]],
        release_fn: Callable[[], Awaitable[None]],
    ) -> None:
        self._stream_factory = stream_factory
        self._release_fn = release_fn
        self._gen: AsyncGenerator[str] | None = None
        self._released = False

    def __aiter__(self) -> AsyncGenerator[str]:
        async def _iter() -> AsyncGenerator[str]:
            self._gen = self._stream_factory()
            try:
                async for item in self._gen:
                    yield item
            finally:
                await self.aclose()

        return _iter()

    async def aclose(self) -> None:
        gen = self._gen
        self._gen = None
        if gen is not None:
            with contextlib.suppress(Exception):
                await gen.aclose()
        if not self._released:
            self._released = True
            await self._release_fn()


def _build_remote_worker_script(
    ep: ModelEndpointRecord,
    *,
    prewarm_preset: dict[str, Any] | None = None,
    prewarm_load_vram: bool = False,
) -> str:
    """Generate a loopback-only (127.0.0.1) model worker script for Managed Runtime."""
    resolved_engine = _resolve_endpoint_engine(ep)
    if resolved_engine == "audio":
        source = Path(__file__).with_name("audio_worker.py.txt").read_text(encoding="utf8")
        return f"PORT = {ep.worker_port}\n" + source
    if ep.capability == "image" or resolved_engine == "comfyui":
        return _build_comfyui_worker_script(
            ep,
            prewarm_preset=prewarm_preset,
            prewarm_load_vram=prewarm_load_vram,
        )
    eff_max_model_len, _ = _effective_max_model_len(ep)
    worker_cfg = {
        "endpoint_id": ep.id,
        "lease_epoch": ep.lease_epoch,
        "capability": ep.capability,
        "engine": resolved_engine,
        "model_name": ep.model_name,
        "model_revision": ep.model_revision,
        "model_file": ep.model_file,
        "quantization": ep.quantization,
        "port": ep.worker_port,
        "max_model_len": eff_max_model_len,
        "accelerator": _effective_accelerator(ep),
        "engine_config": ep.engine_config or {},
        "llama_cpp_tag": _LLAMA_CPP_PINNED_TAG,
    }
    cfg_json_literal = repr(json.dumps(worker_cfg, ensure_ascii=True))
    lines = [
        '"""GPU.Boats ephemeral loopback-only model worker (never binds 0.0.0.0)."""',
        "import atexit, collections, hashlib, http.client, inspect, json, os, re, shutil, "
        "signal, subprocess, sys, tarfile, tempfile, threading, time, urllib.error, "
        "urllib.parse, urllib.request",
        "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer",
        "from pathlib import Path",
        "",
        f"BASE_DIR = Path(os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r})",
        "TOKEN_FILE = BASE_DIR / '.gpuboats_ep_token'",
        "if not TOKEN_FILE.exists():",
        "    raise RuntimeError('Missing worker token file')",
        "os.chmod(TOKEN_FILE, 0o600)",
        "WORKER_TOKEN = TOKEN_FILE.read_text(encoding='utf-8').strip()",
        "",
        f"_WORKER_CFG = json.loads({cfg_json_literal})",
        "CAPABILITY = _WORKER_CFG['capability']",
        "ENGINE = _WORKER_CFG['engine']",
        "MODEL_NAME = _WORKER_CFG['model_name']",
        "MODEL_REV = _WORKER_CFG['model_revision']",
        "MODEL_FILE = _WORKER_CFG.get('model_file')",
        "QUANT = _WORKER_CFG['quantization']",
        "PORT = int(_WORKER_CFG['port'])",
        "MAX_MODEL_LEN = _WORKER_CFG.get('max_model_len')",
        "ACCELERATOR = str(_WORKER_CFG.get('accelerator') or 'T4').upper()",
        "ENGINE_CFG = _WORKER_CFG.get('engine_config') or {}",
        "LLAMA_CPP_TAG = str(_WORKER_CFG.get('llama_cpp_tag') or 'b13409')",
        "_model = None",
        "_model_lock = threading.Lock()",
        "_engine_proc = None",
        "_engine_base_url = None",
        "_engine_diag_ring = collections.deque(maxlen=200)",
        "_engine_diag_lock = threading.Lock()",
        "_active_upstream_conns = {}",
        "_active_conns_lock = threading.Lock()",
        "",
        "def _sanitize_diag_line(text):",
        "    s = re.sub(r'(?i)(bearer|token|authorization|apikey|api_key)[=:\\s]+\\S+',",
        "               '\\1=[REDACTED]', text)",
        "    s = re.sub(r'https?://[^\\s]+', '[URL_REDACTED]', s)",
        "    return s[:400]",
        "",
        "def _drain_engine_pipe(stream):",
        "    try:",
        "        for raw in stream:",
        "            line = raw.decode('utf-8', errors='replace').rstrip()",
        "            if line:",
        "                with _engine_diag_lock:",
        "                    _engine_diag_ring.append(_sanitize_diag_line(line))",
        "    except Exception:",
        "        pass",
        "",
        "def _detect_cuda_gpu():",
        "    info = {'name': '', 'sm': 75, 'cuda_major': 12, 'cuda_minor': 8, 'vram_mb': 0}",
        "    try:",
        "        out = subprocess.check_output(",
        "            ['nvidia-smi', '--query-gpu=name,compute_cap,memory.total',",
        "             '--format=csv,noheader,nounits'],",
        "            text=True, timeout=10,",
        "        ).strip().splitlines()[0]",
        "        parts = [p.strip() for p in out.split(',')]",
        "        if len(parts) >= 3:",
        "            info['name'] = parts[0]",
        "            cap_parts = parts[1].split('.')",
        "            if len(cap_parts) == 2:",
        "                info['sm'] = int(cap_parts[0]) * 10 + int(cap_parts[1])",
        "            info['vram_mb'] = int(float(parts[2]))",
        "    except Exception:",
        "        try:",
        "            import torch",
        "            if torch.cuda.is_available():",
        "                maj, mn = torch.cuda.get_device_capability(0)",
        "                info['sm'] = maj * 10 + mn",
        "                info['name'] = torch.cuda.get_device_name(0)",
        "        except Exception:",
        "            pass",
        "    try:",
        "        smi_txt = subprocess.check_output(['nvidia-smi'], text=True, timeout=10)",
        "        m = re.search(r'CUDA Version:\\s*(\\d+)\\.(\\d+)', smi_txt)",
        "        if m:",
        "            info['cuda_major'] = int(m.group(1))",
        "            info['cuda_minor'] = int(m.group(2))",
        "    except Exception:",
        "        pass",
        "    return info",
        "",
        "def _safe_extract_tar(tar_path, dest_dir):",
        "    dest_resolved = Path(dest_dir).resolve()",
        "    with tarfile.open(tar_path, 'r:*') as tf:",
        "        for member in tf.getmembers():",
        "            if member.isdev() or member.islnk():",
        "                continue",
        "            if member.issym():",
        "                lt = member.linkname",
        "                if lt.startswith('/') or '..' in Path(lt).parts:",
        "                    continue",
        "            target = (dest_resolved / member.name).resolve()",
        "            if not str(target).startswith(str(dest_resolved)):",
        "                continue",
        "            tf.extract(member, dest_resolved)",
        "",
        "def _find_llama_server_bin(root_dir):",
        "    for cand in Path(root_dir).rglob('llama-server'):",
        "        if cand.is_file():",
        "            os.chmod(cand, 0o755)",
        "            return cand",
        "    return None",
        "",
        "def _llama_env(lib_dirs):",
        "    env = dict(os.environ)",
        "    cur_ld = env.get('LD_LIBRARY_PATH', '')",
        "    extra = [str(d) for d in lib_dirs if Path(d).exists()]",
        "    for std in ('/usr/local/cuda/lib64', '/usr/lib/x86_64-linux-gnu'):",
        "        if Path(std).exists() and std not in extra:",
        "            extra.append(std)",
        "    env['LD_LIBRARY_PATH'] = ':'.join(extra + ([cur_ld] if cur_ld else []))",
        "    return env",
        "",
        "def _probe_llama_cuda(bin_path, lib_dirs):",
        "    env = _llama_env(lib_dirs)",
        "    try:",
        "        p = subprocess.run(",
        "            [str(bin_path), '--list-devices'],",
        "            capture_output=True, text=True, timeout=20, env=env,",
        "        )",
        "        combined = (p.stdout or '') + '\\n' + (p.stderr or '')",
        "        low = combined.lower()",
        "        if p.returncode != 0 or '(none)' in low:",
        "            return False, combined",
        "        if 'no cuda devices' in low or 'initialization failed' in low:",
        "            return False, combined",
        "        if re.search(r'(?m)^\\s*CUDA\\d+\\s*:', combined):",
        "            return True, combined",
        "        return False, combined",
        "    except Exception as exc:",
        "        return False, str(exc)",
        "",
        "def _download_url_to(url, dest_path):",
        "    req = urllib.request.Request(url, headers={'User-Agent': 'gpu-boats/llamacpp'})",
        "    with urllib.request.urlopen(req, timeout=180) as resp:",
        "        with open(dest_path, 'wb') as out_f:",
        "            while True:",
        "                chunk = resp.read(1024 * 1024)",
        "                if not chunk:",
        "                    break",
        "                out_f.write(chunk)",
        "",
        "def _collect_so_dirs(root_dir):",
        "    dirs = {Path(root_dir)}",
        "    for p in Path(root_dir).rglob('*.so*'):",
        "        if p.is_file() or p.is_symlink():",
        "            dirs.add(p.parent)",
        "    return sorted(dirs, key=lambda x: str(x))",
        "",
        "def _query_gpu_vram_mb():",
        "    try:",
        "        out = subprocess.check_output(",
        "            ['nvidia-smi', '--query-gpu=name,memory.used,memory.total',",
        "             '--format=csv,noheader,nounits'],",
        "            text=True, timeout=10,",
        "        ).strip().splitlines()[0]",
        "        parts = [p.strip() for p in out.split(',')]",
        "        return {'gpu': parts[0], 'used_mb': int(float(parts[1])),",
        "                'total_mb': int(float(parts[2]))}",
        "    except Exception:",
        "        return None",
        "",
        "_startup_timings = {}",
        "",
        "def _ensure_llama_server(gpu_info):",
        "    cache_root = BASE_DIR / '.cache' / 'gpuboats' / 'llama-cpp' / LLAMA_CPP_TAG",
        "    cache_root.mkdir(parents=True, exist_ok=True)",
        "    existing = _find_llama_server_bin(cache_root)",
        "    if existing is not None:",
        "        lib_dirs = _collect_so_dirs(cache_root)",
        "        ok, _ = _probe_llama_cuda(existing, lib_dirs)",
        "        if ok:",
        "            return str(existing), lib_dirs",
        "    cver = (gpu_info['cuda_major'], gpu_info['cuda_minor'])",
        "    cuda_flavor = '13.5' if cver >= (13, 5) else '12.8'",
        "    base_dl = f'https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}'",
        "    bin_tar = cache_root / f'llama-{LLAMA_CPP_TAG}-cuda-{cuda_flavor}.tar.gz'",
        "    bin_url = f'{base_dl}/llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-{cuda_flavor}-x64.tar.gz'",
        "    try:",
        "        print(f'LLAMACPP_DOWNLOAD_PREBUILT:{LLAMA_CPP_TAG}:cuda-{cuda_flavor}',",
        "              flush=True)",
        "        _download_url_to(bin_url, bin_tar)",
        "        _safe_extract_tar(bin_tar, cache_root)",
        "        bin_tar.unlink(missing_ok=True)",
        "        srv_bin = _find_llama_server_bin(cache_root)",
        "        if srv_bin is not None:",
        "            lib_dirs = _collect_so_dirs(cache_root)",
        "            ok, out_txt = _probe_llama_cuda(srv_bin, lib_dirs)",
        "            if ok:",
        "                return str(srv_bin), lib_dirs",
        "            rt_tar = cache_root / f'cudart-{LLAMA_CPP_TAG}.tar.gz'",
        "            rt_url = (f'{base_dl}/cudart-llama-{LLAMA_CPP_TAG}-'",
        "                      f'bin-ubuntu-cuda-{cuda_flavor}-x64.tar.gz')",
        "            print(f'LLAMACPP_DOWNLOAD_CUDART:{cuda_flavor}', flush=True)",
        "            _download_url_to(rt_url, rt_tar)",
        "            _safe_extract_tar(rt_tar, srv_bin.parent)",
        "            rt_tar.unlink(missing_ok=True)",
        "            lib_dirs = _collect_so_dirs(cache_root)",
        "            ok2, out_txt2 = _probe_llama_cuda(srv_bin, lib_dirs)",
        "            if ok2:",
        "                return str(srv_bin), lib_dirs",
        "            print(f'LLAMACPP_PREBUILT_PROBE_FAILED:{out_txt2[:300]}',",
        "                  file=sys.stderr, flush=True)",
        "    except Exception as pre_exc:",
        "        print(f'LLAMACPP_PREBUILT_FALLBACK:{pre_exc}', file=sys.stderr, flush=True)",
        "    src_dir = cache_root / 'src'",
        "    if not src_dir.exists():",
        "        print(f'LLAMACPP_CLONE_SOURCE:{LLAMA_CPP_TAG}', flush=True)",
        "        subprocess.check_call([",
        "            'git', 'clone', '--depth', '1', '--branch', LLAMA_CPP_TAG,",
        "            'https://github.com/ggml-org/llama.cpp.git', str(src_dir),",
        "        ])",
        "    build_dir = src_dir / 'build'",
        "    sm_arch = str(gpu_info.get('sm') or 75)",
        "    print(f'LLAMACPP_BUILD_CUDA:SM{sm_arch}', flush=True)",
        "    subprocess.check_call([",
        "        'cmake', '-S', str(src_dir), '-B', str(build_dir),",
        "        '-DGGML_CUDA=ON', f'-DCMAKE_CUDA_ARCHITECTURES={sm_arch}',",
        "        '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF',",
        "    ])",
        "    jobs = str(max(2, os.cpu_count() or 2))",
        "    subprocess.check_call([",
        "        'cmake', '--build', str(build_dir), '--target', 'llama-server', '-j', jobs,",
        "    ])",
        "    built = _find_llama_server_bin(build_dir)",
        "    if built is None:",
        "        raise RuntimeError('llama-server binary missing after CUDA source build')",
        "    lib_dirs = list({built.parent, build_dir / 'bin'})",
        "    ok3, diag3 = _probe_llama_cuda(built, lib_dirs)",
        "    if not ok3:",
        "        raise RuntimeError(f'Built llama-server failed CUDA check: {diag3[:400]}')",
        "    return str(built), lib_dirs",
        "",
        "def _verify_gguf_file(local_path, expected_sha256=None):",
        "    p = Path(local_path)",
        "    if not p.is_file() or p.stat().st_size < 24:",
        "        raise RuntimeError(f'Downloaded GGUF missing or truncated: {p.name}')",
        "    with p.open('rb') as fp:",
        "        if fp.read(4) != b'GGUF':",
        "            raise RuntimeError(f'Downloaded file is not valid GGUF: {p.name}')",
        "    if expected_sha256:",
        "        h = hashlib.sha256()",
        "        with p.open('rb') as fp:",
        "            while True:",
        "                b = fp.read(4 * 1024 * 1024)",
        "                if not b:",
        "                    break",
        "                h.update(b)",
        "        if h.hexdigest().lower() != str(expected_sha256).lower():",
        "            raise RuntimeError(f'GGUF SHA256 checksum mismatch for {p.name}')",
        "",
        "def _download_and_verify_gguf():",
        "    try:",
        "        from huggingface_hub import hf_hub_download",
        "    except ImportError:",
        "        _pip_install('huggingface_hub>=0.25.0')",
        "        from huggingface_hub import hf_hub_download",
        "    if not MODEL_FILE:",
        "        raise RuntimeError('Missing model_file for llama.cpp GGUF deployment')",
        "    hf_cache = str(BASE_DIR / '.cache' / 'huggingface')",
        "    Path(hf_cache).mkdir(parents=True, exist_ok=True)",
        "    shards = ENGINE_CFG.get('shard_files') or [MODEL_FILE]",
        "    if MODEL_FILE not in shards:",
        "        shards = [MODEL_FILE] + list(shards)",
        "    entry_local = None",
        "    total_bytes = 0",
        "    shard_sizes_map = ENGINE_CFG.get('shard_sizes') or {}",
        "    shard_shas_map = ENGINE_CFG.get('shard_sha256s') or {}",
        "    for idx, fname in enumerate(shards):",
        "        print(f'GGUF_DOWNLOAD:{idx+1}/{len(shards)}:{fname}', flush=True)",
        "        local_p = hf_hub_download(",
        "            repo_id=MODEL_NAME, filename=fname, revision=MODEL_REV, cache_dir=hf_cache",
        "        )",
        "        exp_sha = shard_shas_map.get(fname)",
        "        if not exp_sha and fname == MODEL_FILE:",
        "            exp_sha = ENGINE_CFG.get('expected_sha256')",
        "        _verify_gguf_file(local_p, expected_sha256=exp_sha)",
        "        actual_sz = Path(local_p).stat().st_size",
        "        exp_shard_sz = shard_sizes_map.get(fname)",
        "        if (isinstance(exp_shard_sz, int) and exp_shard_sz > 0",
        "                and actual_sz != exp_shard_sz):",
        "            raise RuntimeError(",
        "                f'GGUF shard size mismatch for {fname}: got {actual_sz}, '",
        "                f'expected {exp_shard_sz}')",
        "        total_bytes += actual_sz",
        "        if fname == MODEL_FILE:",
        "            entry_local = local_p",
        "    exp_sz = ENGINE_CFG.get('expected_size_bytes')",
        "    if isinstance(exp_sz, int) and exp_sz > 0 and total_bytes != exp_sz:",
        "        raise RuntimeError(",
        "            f'GGUF total size mismatch: got {total_bytes}, expected {exp_sz}')",
        "    return entry_local",
        "",
        "def _classify_llama_startup_error(prefix_msg):",
        "    with _engine_diag_lock:",
        "        tail = '\\n'.join(_engine_diag_ring)[-1500:]",
        "    low = tail.lower()",
        "    if ('out of memory' in low or 'failed to allocate' in low",
        "            or 'cuda_error_out_of_memory' in low):",
        "        hint = ('CUDA OOM loading GGUF; lower max_model_len, reduce parallel_slots, '",
        "                'switch kv_cache_type to q8_0/q4_0, or choose a smaller quant.')",
        "        return f'LLAMACPP_OOM: {hint} | {tail[-600:]}'",
        "    if 'unknown model architecture' in low or 'unsupported architecture' in low:",
        "        return (f'LLAMACPP_UNSUPPORTED_ARCH: Architecture unsupported by llama.cpp. '",
        "                f'| {tail[-600:]}')",
        "    if 'unsupported' in low and 'quant' in low:",
        "        return f'LLAMACPP_UNSUPPORTED_QUANT: Quant unsupported. | {tail[-600:]}'",
        "    return f'{prefix_msg} | {tail[-800:]}' if tail else prefix_msg",
        "",
        "def _pip_install(pkg):",
        "    uv_bin = shutil.which('uv')",
        "    if uv_bin:",
        "        try:",
        "            subprocess.check_call([uv_bin, 'pip', 'install', '--python', "
        "sys.executable, '-q', pkg])",
        "            return",
        "        except subprocess.CalledProcessError:",
        "            pass",
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])",
        "",
        "def _ensure_tiered_binary(name):",
        "    existing = shutil.which(name)",
        "    if existing:",
        "        return existing",
        "    installer_url = (",
        "        'https://github.com/Niko1221/Strata/releases/latest/download/install.sh'",
        "        if name == 'strata' else 'https://magnitude.dev/install.sh'",
        "    )",
        "    with tempfile.NamedTemporaryFile(suffix='.sh', delete=False) as tf:",
        "        ipath = tf.name",
        "    try:",
        "        req = urllib.request.Request(installer_url, headers={'User-Agent': 'gpu-boats'})",
        "        with urllib.request.urlopen(req, timeout=60) as resp:",
        "            Path(ipath).write_bytes(resp.read())",
        "        subprocess.run(['sh', ipath], check=True)",
        "    finally:",
        "        Path(ipath).unlink(missing_ok=True)",
        "    for cand in (shutil.which(name), str(Path.home() / '.local/bin' / name),",
        "                 str(Path.home() / '.cargo/bin' / name), f'/usr/local/bin/{name}'):",
        "        if cand and Path(cand).exists():",
        "            return cand",
        "    raise RuntimeError(f'Missing {name} binary after install')",
        "",
        "ENGINE_META_FILE = BASE_DIR / '.gpuboats_ep_engine.meta.json'",
        "",
        "def _read_proc_start_ticks(p):",
        "    try:",
        "        st = Path(f'/proc/{p}/stat').read_text(encoding='utf-8')",
        "        rp = st.rfind(')')",
        "        if rp >= 0:",
        "            fields = st[rp + 2:].split()",
        "            if len(fields) > 19:",
        "                return fields[19]",
        "    except OSError:",
        "        pass",
        "    return None",
        "",
        "def _write_engine_meta(proc):",
        "    if proc is None:",
        "        return",
        "    try:",
        "        obj = {",
        "            'pid': proc.pid,",
        "            'pgid': os.getpgid(proc.pid),",
        "            'start_ticks': _read_proc_start_ticks(proc.pid),",
        "            'endpoint_id': _WORKER_CFG.get('endpoint_id'),",
        "            'lease_epoch': _WORKER_CFG.get('lease_epoch'),",
        "        }",
        "        tmp_path = BASE_DIR / '.gpuboats_ep_engine.meta.json.tmp'",
        "        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)",
        "        with os.fdopen(fd, 'w', encoding='utf-8') as fp:",
        "            json.dump(obj, fp)",
        "        os.replace(tmp_path, ENGINE_META_FILE)",
        "    except Exception:",
        "        pass",
        "",
        "def _clear_engine_meta():",
        "    try:",
        "        ENGINE_META_FILE.unlink(missing_ok=True)",
        "    except Exception:",
        "        pass",
        "",
        "def _cleanup_engine():",
        "    global _engine_proc",
        "    proc = _engine_proc",
        "    if proc is None:",
        "        _clear_engine_meta()",
        "        return",
        "    _engine_proc = None",
        "    if proc.poll() is None:",
        "        try:",
        "            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)",
        "        except Exception:",
        "            try:",
        "                proc.terminate()",
        "            except Exception:",
        "                pass",
        "        try:",
        "            proc.wait(timeout=4)",
        "        except Exception:",
        "            try:",
        "                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)",
        "            except Exception:",
        "                try:",
        "                    proc.kill()",
        "                except Exception:",
        "                    pass",
        "            try:",
        "                proc.wait(timeout=2)",
        "            except Exception:",
        "                pass",
        "    _clear_engine_meta()",
        "",
        "atexit.register(_cleanup_engine)",
        "",
        "def _handle_term_signal(_signum, _frame):",
        "    _cleanup_engine()",
        "    raise SystemExit(143)",
        "",
        "signal.signal(signal.SIGTERM, _handle_term_signal)",
        "signal.signal(signal.SIGINT, _handle_term_signal)",
        "",
        "def _wait_loopback_health(health_url, proc, timeout_s=540):",
        "    deadline = time.time() + timeout_s",
        "    while time.time() < deadline:",
        "        rc = proc.poll()",
        "        if rc is not None:",
        "            raise RuntimeError(f'Engine process exited early with rc={rc}')",
        "        try:",
        "            with urllib.request.urlopen(health_url, timeout=3) as r:",
        "                if r.status == 200:",
        "                    return",
        "        except Exception:",
        "            time.sleep(1.5)",
        "    raise TimeoutError(f'Engine loopback server did not become ready in {timeout_s}s')",
        "",
        "def _load_model():",
        "    global _model, _engine_proc, _engine_base_url",
        "    if _model is not None or _engine_base_url is not None:",
        "        return _model",
        "    if CAPABILITY in ('embedding', 'rerank'):",
        "        try:",
        "            import sentence_transformers",
        "        except ImportError:",
        "            _pip_install('sentence-transformers>=3.4.1,<6')",
        "        import torch",
        "        dev = 'cuda' if torch.cuda.is_available() else 'cpu'",
        "        if CAPABILITY == 'embedding':",
        "            from sentence_transformers import SentenceTransformer",
        "            st_params = inspect.signature(SentenceTransformer.__init__).parameters",
        "            st_kwargs = {",
        "                'revision': MODEL_REV, 'device': dev, 'trust_remote_code': False,",
        "            }",
        "            if dev == 'cuda':",
        "                if 'model_kwargs' in st_params:",
        "                    st_kwargs['model_kwargs'] = {'torch_dtype': torch.float16}",
        "                elif 'automodel_args' in st_params:",
        "                    st_kwargs['automodel_args'] = {'torch_dtype': torch.float16}",
        "            _model = SentenceTransformer(MODEL_NAME, **st_kwargs)",
        "            if dev == 'cuda' and hasattr(_model, 'half'):",
        "                _model = _model.half()",
        "        else:",
        "            from sentence_transformers import CrossEncoder",
        "            ce_params = inspect.signature(CrossEncoder.__init__).parameters",
        "            ce_kwargs = {",
        "                'revision': MODEL_REV, 'device': dev, 'trust_remote_code': False,",
        "            }",
        "            if dev == 'cuda':",
        "                if 'model_kwargs' in ce_params:",
        "                    ce_kwargs['model_kwargs'] = {'torch_dtype': torch.float16}",
        "                elif 'automodel_args' in ce_params:",
        "                    ce_kwargs['automodel_args'] = {'torch_dtype': torch.float16}",
        "            _model = CrossEncoder(MODEL_NAME, **ce_kwargs)",
        "            if dev == 'cuda' and hasattr(getattr(_model, 'model', None), 'half'):",
        "                _model.model.half()",
        "    elif ENGINE == 'llamacpp':",
        "        gpu_info = _detect_cuda_gpu()",
        "        _t_bin = time.monotonic()",
        "        llama_bin, lib_dirs = _ensure_llama_server(gpu_info)",
        "        _startup_timings['binary_s'] = round(time.monotonic() - _t_bin, 2)",
        "        _t_dl = time.monotonic()",
        "        gguf_path = _download_and_verify_gguf()",
        "        _startup_timings['download_s'] = round(time.monotonic() - _t_dl, 2)",
        "        _t_ld = time.monotonic()",
        "        llama_port = PORT + 1",
        "        ngl_raw = int(ENGINE_CFG.get('n_gpu_layers', -1))",
        "        ngl = 999 if ngl_raw < 0 else ngl_raw",
        "        slots = max(1, int(ENGINE_CFG.get('parallel_slots', 2)))",
        "        ctx_per_slot = int(MAX_MODEL_LEN or 4096)",
        "        total_ctx = ctx_per_slot * slots",
        "        batch_sz = max(64, int(ENGINE_CFG.get('batch_size', 512)))",
        "        ubatch_sz = min(batch_sz, max(32, int(ENGINE_CFG.get('ubatch_size', 256))))",
        "        kv_type = str(ENGINE_CFG.get('kv_cache_type') or 'f16').lower()",
        "        flash_attn = bool(ENGINE_CFG.get('flash_attn', True)) or kv_type != 'f16'",
        "        _help_txt = ''",
        "        try:",
        "            _hres = subprocess.run(",
        "                [llama_bin, '--help'],",
        "                capture_output=True, text=True, timeout=10, env=_llama_env(lib_dirs),",
        "            )",
        "            _help_txt = (_hres.stdout or '') + '\\n' + (_hres.stderr or '')",
        "        except Exception:",
        "            _help_txt = ''",
        "        cmd = [",
        "            llama_bin,",
        "            '--host', '127.0.0.1',",
        "            '--port', str(llama_port),",
        "            '--model', str(gguf_path),",
        "            '--alias', MODEL_NAME,",
        "            '--n-gpu-layers', str(ngl),",
        "            '--ctx-size', str(total_ctx),",
        "            '--parallel', str(slots),",
        "            '--batch-size', str(batch_sz),",
        "            '--ubatch-size', str(ubatch_sz),",
        "            '--cache-type-k', kv_type,",
        "            '--cache-type-v', kv_type,",
        "            '--jinja',",
        "            '--no-webui',",
        "            '--metrics',",
        "        ]",
        "        if flash_attn:",
        "            cmd.extend(['--flash-attn', 'on'])",
        "        # Anti-loop sampling & reasoning-budget defaults (checked against --help)",
        "        _top_k = ENGINE_CFG.get('top_k')",
        "        if _top_k is None:",
        "            _top_k = 20",
        "        if '--top-k' in _help_txt:",
        "            cmd.extend(['--top-k', str(int(_top_k))])",
        "        _min_p = ENGINE_CFG.get('min_p')",
        "        if _min_p is None:",
        "            _min_p = 0.01",
        "        if '--min-p' in _help_txt:",
        "            cmd.extend(['--min-p', str(float(_min_p))])",
        "        _rep_pen = ENGINE_CFG.get('repeat_penalty')",
        "        if _rep_pen is not None and '--repeat-penalty' in _help_txt:",
        "            cmd.extend(['--repeat-penalty', str(float(_rep_pen))])",
        "        _dry_mult = ENGINE_CFG.get('dry_multiplier')",
        "        if _dry_mult is None:",
        "            _dry_mult = 0.6",
        "        if float(_dry_mult) > 0.0 and '--dry-multiplier' in _help_txt:",
        "            _db_raw = ENGINE_CFG.get('dry_base')",
        "            _da_raw = ENGINE_CFG.get('dry_allowed_length')",
        "            _dl_raw = ENGINE_CFG.get('dry_penalty_last_n')",
        "            _dry_base = float(1.75 if _db_raw is None else _db_raw)",
        "            _dry_allow = int(3 if _da_raw is None else _da_raw)",
        "            _dry_last = int(2048 if _dl_raw is None else _dl_raw)",
        "            cmd.extend(['--dry-multiplier', str(float(_dry_mult))])",
        "            if '--dry-base' in _help_txt:",
        "                cmd.extend(['--dry-base', str(_dry_base)])",
        "            if '--dry-allowed-length' in _help_txt:",
        "                cmd.extend(['--dry-allowed-length', str(_dry_allow)])",
        "            if '--dry-penalty-last-n' in _help_txt:",
        "                cmd.extend(['--dry-penalty-last-n', str(_dry_last)])",
        "        _r_budget = ENGINE_CFG.get('reasoning_budget')",
        "        if _r_budget is None:",
        "            _r_budget = 6144",
        "        if '--reasoning-budget' in _help_txt:",
        "            cmd.extend(['--reasoning-budget', str(int(_r_budget))])",
        "            _r_msg = ENGINE_CFG.get('reasoning_budget_message')",
        "            if _r_msg is None:",
        "                _r_msg = (",
        "                    'Thinking budget reached. Stop repeating and output the final '",
        "                    'answer or tool call now.'",
        "                )",
        "            if (",
        "                int(_r_budget) > 0",
        "                and _r_msg",
        "                and '--reasoning-budget-message' in _help_txt",
        "            ):",
        "                cmd.extend(['--reasoning-budget-message', str(_r_msg)])",
        "        _r_preserve = ENGINE_CFG.get('reasoning_preserve')",
        "        if _r_preserve is None:",
        "            _r_preserve = False",
        "        if not bool(_r_preserve) and '--no-reasoning-preserve' in _help_txt:",
        "            cmd.append('--no-reasoning-preserve')",
        "        _engine_proc = subprocess.Popen(",
        "            cmd,",
        "            stdout=subprocess.PIPE,",
        "            stderr=subprocess.STDOUT,",
        "            start_new_session=True,",
        "            env=_llama_env(lib_dirs),",
        "        )",
        "        _write_engine_meta(_engine_proc)",
        "        if _engine_proc.stdout is not None:",
        "            threading.Thread(",
        "                target=_drain_engine_pipe, args=(_engine_proc.stdout,), daemon=True",
        "            ).start()",
        "        _engine_base_url = f'http://127.0.0.1:{llama_port}/v1'",
        "        try:",
        "            _wait_loopback_health(",
        "                f'http://127.0.0.1:{llama_port}/health', _engine_proc, timeout_s=360",
        "            )",
        "            try:",
        "                _warm_body = json.dumps({",
        "                    'model': MODEL_NAME,",
        "                    'messages': [{'role': 'user', 'content': 'hi'}],",
        "                    'max_tokens': 1, 'temperature': 0.0,",
        "                }).encode('utf-8')",
        "                _warm_req = urllib.request.Request(",
        "                    f'{_engine_base_url}/chat/completions',",
        "                    data=_warm_body,",
        "                    headers={'Content-Type': 'application/json'},",
        "                    method='POST',",
        "                )",
        "                with urllib.request.urlopen(_warm_req, timeout=120) as _wr:",
        "                    _wr.read(4096)",
        "            except Exception:",
        "                pass",
        "            _startup_timings['load_s'] = round(time.monotonic() - _t_ld, 2)",
        "        except BaseException as exc:",
        "            _cleanup_engine()",
        "            raise RuntimeError(_classify_llama_startup_error(str(exc))) from exc",
        "    elif ENGINE in ('strata', 'magnitude'):",
        "        binary = _ensure_tiered_binary(ENGINE)",
        "        if ENGINE == 'strata':",
        "            pack = 'compact' if QUANT == 'awq' else 'balanced'",
        "            cmd = [binary, 'serve', '--host', '127.0.0.1', '--port', '8080',",
        "                   '--model', MODEL_NAME, '--pack', pack]",
        "            health_url = 'http://127.0.0.1:8080/health'",
        "            _engine_base_url = 'http://127.0.0.1:8080/v1'",
        "        else:",
        "            cmd = [binary, 'serve', '--model', MODEL_NAME]",
        "            health_url = 'http://127.0.0.1:10100/inference/v1/models'",
        "            _engine_base_url = 'http://127.0.0.1:10100/inference/v1'",
        "        _engine_proc = subprocess.Popen(cmd, start_new_session=True)",
        "        _write_engine_meta(_engine_proc)",
        "        try:",
        "            _wait_loopback_health(health_url, _engine_proc, timeout_s=420)",
        "        except BaseException:",
        "            _cleanup_engine()",
        "            raise",
        "    else:",
        "        try:",
        "            import vllm",
        "        except ImportError:",
        "            _pip_install('vllm')",
        "        import torch",
        "        vllm_port = PORT + 1",
        "        cmd = [",
        "            sys.executable, '-m', 'vllm.entrypoints.openai.api_server',",
        "            '--host', '127.0.0.1',",
        "            '--port', str(vllm_port),",
        "            '--model', MODEL_NAME,",
        "            '--gpu-memory-utilization', '0.88',",
        "            '--max-num-seqs', '4',",
        "        ]",
        "        if MODEL_REV:",
        "            cmd.extend(['--revision', str(MODEL_REV)])",
        "        is_turing = False",
        "        if torch.cuda.is_available():",
        "            major, _ = torch.cuda.get_device_capability(0)",
        "            is_turing = major < 8",
        "        default_ctx = 4096 if (is_turing or ACCELERATOR == 'T4') else None",
        "        effective_max_len = MAX_MODEL_LEN or default_ctx",
        "        if effective_max_len:",
        "            cmd.extend(['--max-model-len', str(int(effective_max_len))])",
        "        if QUANT in ('awq', 'gptq', 'fp8'):",
        "            cmd.extend(['--quantization', QUANT])",
        "        if QUANT == 'fp16' or is_turing:",
        "            cmd.extend(['--dtype', 'half', '--enforce-eager'])",
        "        elif QUANT == 'bf16':",
        "            cmd.extend(['--dtype', 'bfloat16'])",
        "        _engine_proc = subprocess.Popen(cmd, start_new_session=True)",
        "        _write_engine_meta(_engine_proc)",
        "        _engine_base_url = f'http://127.0.0.1:{vllm_port}/v1'",
        "        try:",
        "            _wait_loopback_health(",
        "                f'http://127.0.0.1:{vllm_port}/health', _engine_proc, timeout_s=540",
        "            )",
        "        except BaseException:",
        "            _cleanup_engine()",
        "            raise",
        "    return _model",
        "",
        "class Handler(BaseHTTPRequestHandler):",
        "    def log_message(self, fmt, *args):",
        "        return",
        "    def _send(self, code, obj):",
        "        raw = json.dumps(obj, ensure_ascii=False).encode('utf-8')",
        "        self.send_response(code)",
        "        self.send_header('Content-Type', 'application/json')",
        "        self.send_header('Content-Length', str(len(raw)))",
        "        self.end_headers()",
        "        self.wfile.write(raw)",
        "    def do_GET(self):",
        "        if self.headers.get('X-Worker-Token') != WORKER_TOKEN:",
        "            self._send(403, {'error': 'forbidden'})",
        "            return",
        "        if self.path == '/healthz':",
        "            if _engine_proc is not None and _engine_proc.poll() is not None:",
        "                self._send(503, {",
        "                    'status': 'engine_exited', 'rc': _engine_proc.returncode,",
        "                })",
        "                return",
        "            _recent = []",
        "            try:",
        "                with _engine_diag_lock:",
        "                    _recent = [str(x)[:320] for x in list(_engine_diag_ring)[-60:]]",
        "            except Exception:",
        "                _recent = []",
        "            if not _recent:",
        "                try:",
        "                    _lp = BASE_DIR / 'gpuboats_ep_worker.log'",
        "                    if _lp.exists():",
        "                        _tail = _lp.read_text(encoding='utf-8', errors='replace')",
        "                        _recent = [",
        "                            ln[:320] for ln in _tail.splitlines()[-60:] if ln.strip()",
        "                        ]",
        "                except Exception:",
        "                    _recent = []",
        "            _free_gb = None",
        "            try:",
        "                _free_gb = round(shutil.disk_usage(str(BASE_DIR)).free / (1024 ** 3), 2)",
        "            except Exception:",
        "                _free_gb = None",
        "            self._send(200, {",
        "                'status': 'ok', 'model': MODEL_NAME,",
        "                'engine': ENGINE, 'model_file': MODEL_FILE,",
        "                'timings': _startup_timings, 'gpu_vram': _query_gpu_vram_mb(),",
        "                'free_disk_gb': _free_gb, 'recent_logs': _recent,",
        "            })",
        "            return",
        "        self._send(404, {'error': 'not_found'})",
        "    def do_POST(self):",
        "        if self.headers.get('X-Worker-Token') != WORKER_TOKEN:",
        "            self._send(403, {'error': 'forbidden'})",
        "            return",
        "        try:",
        "            length = int(self.headers.get('Content-Length', '0'))",
        "            body = json.loads(self.rfile.read(length).decode('utf-8'))",
        "        except Exception as exc:",
        "            self._send(400, {'error': 'invalid_json', 'message': str(exc)})",
        "            return",
        "        try:",
        "            m = _load_model()",
        "            if self.path == '/embeddings':",
        "                texts = body['input']",
        "                if isinstance(texts, str):",
        "                    texts = [texts]",
        "                norm = bool(body.get('normalize', True))",
        "                with _model_lock:",
        "                    vecs = m.encode(",
        "                        texts, normalize_embeddings=norm, show_progress_bar=False",
        "                    )",
        "                data = [{'object': 'embedding', 'index': i, 'embedding': v.tolist()}",
        "                        for i, v in enumerate(vecs)]",
        "                usage = {'prompt_tokens': len(texts), 'total_tokens': len(texts)}",
        "                self._send(200, {'object': 'list', 'model': MODEL_NAME,",
        "                                 'data': data, 'usage': usage})",
        "                return",
        "            if self.path == '/rerank':",
        "                query = body['query']",
        "                docs = body['documents']",
        "                with _model_lock:",
        "                    scores = m.predict([(query, d) for d in docs])",
        "                ranked = sorted(",
        "                    enumerate(scores), key=lambda x: float(x[1]), reverse=True",
        "                )",
        "                top_n = body.get('top_n') or len(ranked)",
        "                results = []",
        "                for idx, sc in ranked[:top_n]:",
        "                    item = {'index': idx, 'relevance_score': float(sc)}",
        "                    if body.get('return_documents'):",
        "                        item['document'] = {'text': docs[idx]}",
        "                    results.append(item)",
        "                self._send(200, {'model': MODEL_NAME, 'results': results})",
        "                return",
        "            if self.path == '/cancel':",
        "                req_key = str(body.get('request_id') or '').strip()",
        "                cancelled = False",
        "                if req_key:",
        "                    with _active_conns_lock:",
        "                        conn_obj = _active_upstream_conns.pop(req_key, None)",
        "                    if conn_obj is not None:",
        "                        try:",
        "                            conn_obj.close()",
        "                            cancelled = True",
        "                        except Exception:",
        "                            pass",
        "                self._send(200, {'cancelled': cancelled})",
        "                return",
        "            if self.path == '/chat/completions':",
        "                msgs = body['messages']",
        "                if any(",
        "                    not isinstance(x, dict)",
        "                    or (x.get('content') is not None",
        "                        and not isinstance(x.get('content'), str))",
        "                    for x in msgs",
        "                ):",
        "                    self._send(400, {",
        "                        'error': 'multimodal_content_unsupported',",
        "                        'message': 'Only text string message content is supported',",
        "                    })",
        "                    return",
        "                want_stream = bool(body.get('stream', False))",
        "                chat_payload = {",
        "                    'model': MODEL_NAME,",
        "                    'messages': msgs,",
        "                    'max_tokens': int(body.get('max_tokens', 512)),",
        "                    'temperature': float(body.get('temperature', 0.7)),",
        "                    'stream': want_stream,",
        "                }",
        "                if want_stream:",
        "                    chat_payload['stream_options'] = {'include_usage': True}",
        "                for opt_k in (",
        "                    'top_p', 'stop', 'frequency_penalty', 'presence_penalty',",
        "                    'tools', 'tool_choice', 'parallel_tool_calls',",
        "                ):",
        "                    if body.get(opt_k) is not None:",
        "                        chat_payload[opt_k] = body[opt_k]",
        "                if ENGINE == 'llamacpp':",
        "                    for llama_k in (",
        "                        'top_k', 'min_p', 'repeat_penalty',",
        "                        'dry_multiplier', 'dry_base',",
        "                        'dry_allowed_length', 'dry_penalty_last_n',",
        "                        'reasoning_budget_tokens', 'reasoning_budget_message',",
        "                    ):",
        "                        if body.get(llama_k) is not None:",
        "                            chat_payload[llama_k] = body[llama_k]",
        "                ct_kwargs = {}",
        "                if body.get('enable_thinking') is not None:",
        "                    et_val = bool(body['enable_thinking'])",
        "                    ct_kwargs['enable_thinking'] = et_val",
        "                    if not et_val:",
        "                        ct_kwargs['effort'] = 'off'",
        "                if body.get('reasoning_effort') is not None:",
        "                    re_val = str(body['reasoning_effort']).strip().lower()",
        "                    if re_val == 'none':",
        "                        ct_kwargs['enable_thinking'] = False",
        "                        ct_kwargs['effort'] = 'off'",
        "                    elif re_val in ('minimal', 'low', 'medium', 'high', 'xhigh'):",
        "                        ct_kwargs['effort'] = re_val",
        "                if ct_kwargs:",
        "                    chat_payload['chat_template_kwargs'] = ct_kwargs",
        "                req_key = (self.headers.get('X-Request-Id') or '').strip()",
        "                up_parsed = urllib.parse.urlparse(f'{_engine_base_url}/chat/completions')",
        "                up_conn = http.client.HTTPConnection(",
        "                    up_parsed.hostname or '127.0.0.1',",
        "                    up_parsed.port or 80,",
        "                    timeout=300,",
        "                )",
        "                if req_key:",
        "                    with _active_conns_lock:",
        "                        _active_upstream_conns[req_key] = up_conn",
        "                try:",
        "                    payload_b = json.dumps(chat_payload, ensure_ascii=False)",
        "                    up_conn.request(",
        "                        'POST',",
        "                        up_parsed.path or '/v1/chat/completions',",
        "                        body=payload_b.encode('utf-8'),",
        "                        headers={'Content-Type': 'application/json'},",
        "                    )",
        "                    resp = up_conn.getresponse()",
        "                    if resp.status >= 400:",
        "                        err_raw = resp.read(2048).decode(",
        "                            'utf-8', errors='replace')[:1000]",
        "                        code = resp.status if 400 <= resp.status < 500 else 502",
        "                        self._send(",
        "                            code, {'error': 'engine_http_error', 'message': err_raw})",
        "                    elif not want_stream:",
        "                        self._send(200, json.loads(resp.read().decode('utf-8')))",
        "                    else:",
        "                        self.send_response(200)",
        "                        self.send_header('Content-Type', 'text/event-stream')",
        "                        self.send_header('Cache-Control', 'no-cache')",
        "                        self.end_headers()",
        "                        while True:",
        "                            raw_line = resp.readline()",
        "                            if not raw_line:",
        "                                break",
        "                            try:",
        "                                self.wfile.write(raw_line)",
        "                                self.wfile.flush()",
        "                            except (BrokenPipeError, ConnectionResetError):",
        "                                break",
        "                except OSError:",
        "                    pass",
        "                finally:",
        "                    if req_key:",
        "                        with _active_conns_lock:",
        "                            _active_upstream_conns.pop(req_key, None)",
        "                    try:",
        "                        up_conn.close()",
        "                    except Exception:",
        "                        pass",
        "                return",
        "            self._send(404, {'error': 'not_found'})",
        "        except (KeyError, ValueError, TypeError) as exc:",
        "            self._send(400, {'error': 'invalid_request', 'message': str(exc)})",
        "        except Exception as exc:",
        "            self._send(500, {",
        "                'error': 'worker_internal_error', 'message': str(exc)[:500],",
        "            })",
        "",
        "_load_model()",
        "srv = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)",
        "srv.daemon_threads = True",
        "try:",
        "    srv.serve_forever()",
        "finally:",
        "    _cleanup_engine()",
    ]
    return "\n".join(lines) + "\n"


def _deterministic_mock_embedding(text: str, dim: int = 384) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [((digest[i % len(digest)] + i * 17) % 256 - 128) / 128.0 for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [round(x / norm, 6) for x in raw]


class EndpointManager:
    """Manages Scale-to-Zero & Always-On endpoint wake, keep-alive, self-heal, and reaping."""

    def __init__(
        self,
        settings: Settings,
        storage: Storage,
        providers: ProviderRegistry,
        *,
        vault: CredentialVault | None = None,
        artifact_store: ArtifactObjectStore | None = None,
        absence_verify_attempts: int = 3,
        absence_verify_delay: float = 0.25,
        max_drain_seconds: float = 160.0,
        hunting_sleep_scale: float = 1.0,
        failure_dedup_window_seconds: float | None = None,
        circuit_breaker_grace_seconds: float | None = None,
        circuit_breaker_confirm_probe: bool | None = None,
        circuit_breaker_rewake_cooldown_seconds: float | None = None,
        on_state_change: Callable[[ModelEndpointRecord], None] | None = None,
        on_prewarm_ready: Callable[[ModelEndpointRecord, PrewarmProgressSnapshot], None]
        | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.providers = providers
        self.vault = vault
        self.artifact_store = artifact_store
        self._absence_verify_attempts = max(1, absence_verify_attempts)
        self._absence_verify_delay = max(0.0, absence_verify_delay)
        self._max_drain_seconds = max(0.05, max_drain_seconds)
        self._hunting_sleep_scale = max(0.0, hunting_sleep_scale)
        is_live_mode = self._current_provider_mode() == "live"
        self._failure_dedup_window_seconds = max(
            0.0,
            float(
                failure_dedup_window_seconds
                if failure_dedup_window_seconds is not None
                else (_DEFAULT_FAILURE_DEDUP_SECONDS if is_live_mode else 0.0)
            ),
        )
        self._circuit_breaker_grace_seconds = max(
            0.0,
            float(
                circuit_breaker_grace_seconds
                if circuit_breaker_grace_seconds is not None
                else (_DEFAULT_CIRCUIT_BREAKER_GRACE_SECONDS if is_live_mode else 0.0)
            ),
        )
        self._circuit_breaker_confirm_probe = (
            bool(circuit_breaker_confirm_probe)
            if circuit_breaker_confirm_probe is not None
            else is_live_mode
        )
        self._circuit_breaker_rewake_cooldown_seconds = max(
            0.0,
            float(
                circuit_breaker_rewake_cooldown_seconds
                if circuit_breaker_rewake_cooldown_seconds is not None
                else (_DEFAULT_CIRCUIT_BREAKER_REWAKE_COOLDOWN_SECONDS if is_live_mode else 0.0)
            ),
        )
        self._last_failure_counted_mono: dict[str, tuple[int, float]] = {}
        self._cb_confirming: set[str] = set()
        self._circuit_breaker_cooldown_until: dict[str, float] = {}
        self._adopted_manual_rearm: set[str] = set()
        self._shutdown_event = asyncio.Event()
        self._on_state_change = on_state_change
        self._on_prewarm_ready = on_prewarm_ready
        self._locks: dict[str, asyncio.Lock] = {}
        self._worker_tokens: dict[str, str] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._drain_tasks: dict[str, asyncio.Task[Any]] = {}
        self._self_heal_tasks: dict[str, asyncio.Task[Any]] = {}
        self._hunting_tasks: dict[str, asyncio.Task[Any]] = {}
        self._hunting_cancel: dict[str, asyncio.Event] = {}
        self._async_wake_tasks: dict[str, asyncio.Task[Any]] = {}
        self._wake_cancel: dict[str, asyncio.Event] = {}
        self._cancel_mode: dict[str, Literal["release", "detach"]] = {}
        self._account_abuse_halted_at: dict[str, int] = {}
        self._pre_alloc_leases: dict[str, int] = {}
        self._prewarm_watchers: dict[str, asyncio.Task[Any]] = {}
        self._runtime_events: dict[str, deque[str]] = {}
        self._deploy_stage: dict[str, tuple[str, str]] = {}
        self._worker_telemetry: dict[str, dict[str, Any]] = {}
        self._last_remote_refresh_mono: dict[str, float] = {}
        self._unverified_startup_endpoints: set[str] = set()
        self._startup_verify_failures: dict[str, int] = {}
        self._remote_hw_cache: dict[tuple[str, str], RemoteSessionHardwareProbeResponse] = {}
        self._remote_hw_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._inflight: dict[str, int] = {}
        self._inflight_zero: dict[str, asyncio.Event] = {}
        self._inflight_tasks: dict[str, set[asyncio.Task[Any]]] = {}
        self._cleanup_tasks: set[asyncio.Task[Any]] = set()
        self._concurrency_counts: dict[str, int] = {}
        self._concurrency_events: dict[str, asyncio.Event] = {}
        self._media_queues: dict[str, asyncio.Queue[str]] = {}
        self._media_consumers: dict[str, asyncio.Task[Any]] = {}
        self._media_pending_payloads: dict[str, dict[str, Any]] = {}
        self._media_active_worker_jobs: dict[str, tuple[str, str]] = {}
        self._media_cancel_events: dict[str, asyncio.Event] = {}
        self._verified_remote_loras: dict[str, tuple[str, dict[str, str]]] = {}

    async def _save_worker_token(
        self,
        endpoint_id: str,
        token: str,
        *,
        lease_epoch: int,
        provider_runtime_id: str,
    ) -> None:
        self._worker_tokens[endpoint_id] = token
        if self.vault is not None:
            payload = {
                "token": token,
                "lease_epoch": lease_epoch,
                "provider_runtime_id": provider_runtime_id,
            }
            await asyncio.to_thread(
                self.vault.save_account_secret_json,
                endpoint_id,
                ENDPOINT_TOKEN_VAULT_NAMESPACE,
                payload,
            )

    async def _load_worker_token(
        self, ep: ModelEndpointRecord, *, cache: bool = True
    ) -> str | None:
        cached = self._worker_tokens.get(ep.id)
        if cached:
            return cached
        if self.vault is None or not ep.provider_runtime_id:
            return None
        try:
            payload = await asyncio.to_thread(
                self.vault.load_account_secret_json,
                ep.id,
                ENDPOINT_TOKEN_VAULT_NAMESPACE,
            )
        except Exception:
            return None
        if (
            isinstance(payload, dict)
            and isinstance(payload.get("token"), str)
            and payload["token"]
            and payload.get("lease_epoch") == ep.lease_epoch
            and payload.get("provider_runtime_id") == ep.provider_runtime_id
        ):
            tok = str(payload["token"])
            if cache:
                self._worker_tokens[ep.id] = tok
            return tok
        return None

    async def _delete_worker_token(self, endpoint_id: str) -> None:
        self._worker_tokens.pop(endpoint_id, None)
        self._verified_remote_loras.pop(endpoint_id, None)
        if self.vault is not None:
            try:
                await asyncio.to_thread(
                    self.vault.delete_account_secret_json,
                    endpoint_id,
                    ENDPOINT_TOKEN_VAULT_NAMESPACE,
                )
            except Exception:
                logger.debug("Ignoring vault token cleanup error for endpoint %s", endpoint_id)

    def _record_deploy_event(
        self,
        endpoint_id: str,
        message: str,
        *,
        stage: str | None = None,
        detail: str | None = None,
    ) -> None:
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        clean = LogSanitizer().sanitize_line(message).strip()[:400]
        dq = self._runtime_events.setdefault(endpoint_id, deque(maxlen=200))
        if clean:
            dq.append(f"[{ts}] {clean}")
        if stage is not None:
            self._deploy_stage[endpoint_id] = (stage, (detail or clean)[:300])

    def _ingest_worker_healthz(
        self, ep: ModelEndpointRecord, payload: dict[str, Any]
    ) -> None:
        """Cache structured remote ComfyUI /healthz telemetry and fire prewarm-ready hook."""
        if not isinstance(payload, dict):
            return
        raw_pw = payload.get("prewarm")
        pw_snap: PrewarmProgressSnapshot | None = None
        if isinstance(raw_pw, dict):
            raw_status = str(raw_pw.get("status") or "idle")
            if raw_status not in ("idle", "downloading", "loading", "ready", "yielded", "error"):
                raw_status = "idle"
            try:
                pw_snap = PrewarmProgressSnapshot(
                    status=raw_status,  # type: ignore[arg-type]
                    model_id=(
                        str(raw_pw["model_id"]) if raw_pw.get("model_id") else None
                    ),
                    detail=LogSanitizer().sanitize_line(str(raw_pw.get("detail") or ""))[:300],
                    current_file=(
                        str(raw_pw["current_file"])[:200]
                        if raw_pw.get("current_file")
                        else None
                    ),
                    file_index=max(0, int(raw_pw.get("file_index") or 0)),
                    file_total=max(0, int(raw_pw.get("file_total") or 0)),
                    downloaded_bytes=max(0, int(raw_pw.get("downloaded_bytes") or 0)),
                    total_bytes=max(0, int(raw_pw.get("total_bytes") or 0)),
                    percent=(
                        max(0, min(100, int(raw_pw["percent"])))
                        if isinstance(raw_pw.get("percent"), (int, float))
                        else None
                    ),
                    speed_mb_s=(
                        round(float(raw_pw["speed_mb_s"]), 1)
                        if isinstance(raw_pw.get("speed_mb_s"), (int, float))
                        else None
                    ),
                    eta_seconds=(
                        max(0, int(raw_pw["eta_seconds"]))
                        if isinstance(raw_pw.get("eta_seconds"), (int, float))
                        else None
                    ),
                    updated_at=(
                        int(raw_pw["updated_at"])
                        if isinstance(raw_pw.get("updated_at"), (int, float))
                        else now_ms()
                    ),
                )
            except Exception:
                pw_snap = None

        sanitizer = LogSanitizer()
        raw_logs = payload.get("recent_logs")
        clean_logs: list[str] = []
        if isinstance(raw_logs, list):
            for entry in raw_logs[-100:]:
                line = sanitizer.sanitize_line(str(entry)).strip()
                if line:
                    clean_logs.append(line[:400])

        raw_assets = payload.get("downloaded_assets")
        clean_assets = (
            [str(a)[:200] for a in raw_assets[:50]]
            if isinstance(raw_assets, list)
            else []
        )
        free_disk = payload.get("free_disk_gb")
        free_disk_val = float(free_disk) if isinstance(free_disk, (int, float)) else None

        prev_pw: PrewarmProgressSnapshot | None = (
            self._worker_telemetry.get(ep.id, {}).get("prewarm_status")
        )
        self._worker_telemetry[ep.id] = {
            "lease_epoch": ep.lease_epoch,
            "prewarm_status": pw_snap,
            "free_disk_gb": free_disk_val,
            "downloaded_assets": clean_assets,
            "remote_worker_logs": clean_logs,
            "updated_at": now_ms(),
        }

        if pw_snap is not None:
            if pw_snap.status == "downloading":
                self._deploy_stage[ep.id] = (
                    "prewarming_download",
                    pw_snap.detail or f"正在下载模型 {pw_snap.model_id or ''}",
                )
            elif pw_snap.status == "loading":
                self._deploy_stage[ep.id] = (
                    "prewarming_vram",
                    pw_snap.detail or f"正在将 {pw_snap.model_id or ''} 载入显存",
                )
            elif pw_snap.status == "ready":
                self._deploy_stage[ep.id] = ("ready", pw_snap.detail or "模型预热就绪")
                if (
                    (prev_pw is None or prev_pw.status != "ready")
                    and self._on_prewarm_ready is not None
                ):
                    try:
                        self._on_prewarm_ready(ep, pw_snap)
                    except Exception:
                        logger.warning(
                            "on_prewarm_ready callback failed for endpoint %s", ep.id
                        )
            elif pw_snap.status in ("idle", "yielded"):
                self._deploy_stage[ep.id] = ("ready", "算力引擎已就绪")

    def _cancel_prewarm_watcher(self, endpoint_id: str) -> None:
        task = self._prewarm_watchers.pop(endpoint_id, None)
        if task is not None and not task.done():
            task.cancel()

    def _ensure_prewarm_watcher(self, ep: ModelEndpointRecord) -> None:
        if _resolve_endpoint_engine(ep) != "comfyui":
            return
        eng_cfg = ep.engine_config or {}
        if not eng_cfg.get("prewarm_model_id"):
            return
        existing = self._prewarm_watchers.get(ep.id)
        if existing is not None and not existing.done():
            return

        async def _watch(target_ep_id: str, target_epoch: int) -> None:
            try:
                while True:
                    await asyncio.sleep(12.0)
                    cur_ep = await self.storage.get_endpoint(target_ep_id)
                    if (
                        cur_ep is None
                        or cur_ep.state != "warm"
                        or cur_ep.lease_epoch != target_epoch
                    ):
                        return
                    telem = self._worker_telemetry.get(target_ep_id)
                    pw = telem.get("prewarm_status") if telem else None
                    if (
                        isinstance(pw, PrewarmProgressSnapshot)
                        and pw.status in ("ready", "yielded", "error")
                    ):
                        return
                    # Skip probing while a user generation is actively running on this endpoint
                    if self._media_active_worker_jobs.get(target_ep_id) is not None:
                        continue
                    prov = await self._provider_for_endpoint(cur_ep)
                    if prov.capabilities().name == "mock":
                        return
                    tok = await self._load_worker_token(cur_ep)
                    if not tok:
                        return
                    await self._probe_remote_healthz(prov, cur_ep, tok)
            except asyncio.CancelledError:
                return
            except Exception:
                logger.debug("Prewarm watcher ended for endpoint %s", target_ep_id)
            finally:
                cur_task = asyncio.current_task()
                if self._prewarm_watchers.get(target_ep_id) is cur_task:
                    self._prewarm_watchers.pop(target_ep_id, None)

        task = asyncio.create_task(_watch(ep.id, ep.lease_epoch))
        self._prewarm_watchers[ep.id] = task
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def get_endpoint_live_status(
        self, ep: ModelEndpointRecord | None
    ) -> tuple[str, str, PrewarmProgressSnapshot | None]:
        """Return (deploy_stage, deploy_stage_detail, prewarm_status) for an endpoint."""
        if ep is None:
            return ("sleeping", "", None)
        telem = self._worker_telemetry.get(ep.id)
        pw_snap: PrewarmProgressSnapshot | None = None
        if (
            telem is not None
            and telem.get("lease_epoch") == ep.lease_epoch
            and ep.state == "warm"
        ):
            raw_pw = telem.get("prewarm_status")
            if isinstance(raw_pw, PrewarmProgressSnapshot):
                pw_snap = raw_pw

        if ep.state == "sleeping":
            return ("sleeping", ep.pause_reason or "", None)
        if ep.state == "error":
            return ("error", ep.last_error or "算力异常", None)
        if ep.state == "stopping":
            return ("stopping", "正在释放 GPU 并结算 CU", None)
        if ep.state == "hunting":
            saved = self._deploy_stage.get(ep.id)
            if saved and saved[0] == "allocating":
                return (saved[0], saved[1], None)
            return ("hunting", ep.hunting_status_detail or "后台蹲卡中 (0 CU)", None)
        if ep.state == "warming":
            saved = self._deploy_stage.get(ep.id)
            if saved and saved[0] in ("allocating", "bootstrapping"):
                return (saved[0], saved[1], None)
            eng_label = _engine_display_name(ep)
            return ("bootstrapping", f"正在抢卡并部署远端 {eng_label}...", None)
        # state == 'warm'
        if pw_snap is not None:
            if pw_snap.status == "downloading":
                return ("prewarming_download", pw_snap.detail or "正在预下载模型权重...", pw_snap)
            if pw_snap.status == "loading":
                return ("prewarming_vram", pw_snap.detail or "正在预载入模型至显存...", pw_snap)
            if pw_snap.status == "ready":
                return ("ready", pw_snap.detail or "模型预热完成, 可直接出图", pw_snap)
        return ("ready", "算力引擎已就绪", pw_snap)

    async def get_endpoint_runtime_logs(
        self,
        ep: ModelEndpointRecord | None,
        *,
        tail: int = 120,
        refresh_remote: bool = False,
    ) -> MediaStudioRuntimeLogsResponse:
        """Return combined sanitized control-plane boot/hunting logs + remote worker logs."""
        if ep is None:
            return MediaStudioRuntimeLogsResponse(configured=False)
        clamped_tail = max(10, min(300, int(tail)))

        if refresh_remote and ep.state == "warm":
            now_mono = time.monotonic()
            last_mono = self._last_remote_refresh_mono.get(ep.id, 0.0)
            if (
                now_mono - last_mono >= 8.0
                and self._media_active_worker_jobs.get(ep.id) is None
            ):
                self._last_remote_refresh_mono[ep.id] = now_mono
                try:
                    prov = await self._provider_for_endpoint(ep)
                    if prov.capabilities().name != "mock":
                        tok = await self._load_worker_token(ep)
                        if tok:
                            await self._probe_remote_healthz(prov, ep, tok)
                except Exception:
                    logger.debug("On-demand healthz refresh skipped for %s", ep.id)

        stage, stage_detail, pw_snap = self.get_endpoint_live_status(ep)

        # Merge sanitized latest boot log file + in-memory structured events
        control_lines: list[str] = []
        ep_hash = hashlib.sha256(ep.id.encode("utf-8")).hexdigest()[:12]
        log_dir = self.settings.log_dir
        if log_dir.is_dir():
            candidates = sorted(
                log_dir.glob(f"ep-{ep_hash}-boot-*.log"),
                key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            )
            if candidates:
                latest_boot = candidates[-1]
                sanitizer = LogSanitizer()
                try:
                    raw_lines = latest_boot.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines()
                    for ln in raw_lines[-clamped_tail:]:
                        clean_ln = sanitizer.sanitize_line(ln).strip()
                        if clean_ln:
                            control_lines.append(clean_ln[:500])
                except OSError:
                    pass

        event_lines = list(self._runtime_events.get(ep.id, ()))
        if event_lines:
            if control_lines:
                control_lines.append("─── 实时调度事件 ───")
            control_lines.extend(event_lines[-clamped_tail:])
        control_lines = control_lines[-clamped_tail:]

        telem = self._worker_telemetry.get(ep.id)
        remote_lines: list[str] = []
        free_disk_gb: float | None = None
        downloaded_assets: list[str] = []
        updated_at: int | None = ep.updated_at
        if telem is not None and (
            telem.get("lease_epoch") == ep.lease_epoch or ep.state == "warm"
        ):
            remote_lines = list(telem.get("remote_worker_logs") or [])[-clamped_tail:]
            free_disk_gb = telem.get("free_disk_gb")
            downloaded_assets = list(telem.get("downloaded_assets") or [])
            if isinstance(telem.get("updated_at"), int):
                updated_at = telem["updated_at"]

        active_ctx: int | None = None
        if (
            ep.capability == "llm"
            and ep.active_accelerator
            and ep.state in ("warming", "warm", "draining")
        ):
            active_ctx, _ = _effective_max_model_len(ep)
        return MediaStudioRuntimeLogsResponse(
            configured=True,
            runtime_id=ep.id,
            state=ep.state,
            engine=_resolve_endpoint_engine(ep),
            active_accelerator=ep.active_accelerator,
            active_high_mem=ep.active_high_mem,
            active_max_model_len=active_ctx,
            deploy_stage=stage,
            deploy_stage_detail=stage_detail,
            prewarm_status=pw_snap,
            free_disk_gb=free_disk_gb,
            downloaded_assets=downloaded_assets,
            control_plane_logs=control_lines,
            remote_worker_logs=remote_lines,
            updated_at=updated_at,
        )

    async def _probe_remote_healthz(
        self,
        provider: ComputeProvider,
        ep: ModelEndpointRecord,
        worker_token: str | None,
    ) -> str:
        """Probe remote worker /healthz. Returns 'ok', 'lock_busy', or 'failed'."""
        caps = provider.capabilities()
        if caps.name == "mock":
            try:
                sessions = await provider.list_sessions(ep.account_id)
            except VaultLockTimeoutError:
                return "lock_busy"
            except Exception:
                return "failed"
            present = any(
                (ep.provider_runtime_id and s.endpoint_id == ep.provider_runtime_id)
                or (ep.session_name and s.local_name == ep.session_name)
                for s in sessions
            )
            return "ok" if present else "failed"

        if not worker_token or not ep.session_name:
            return "failed"

        with tempfile.TemporaryDirectory(prefix="boats-ep-ping-") as tmp:
            ping_script = Path(tmp) / "ping.py"
            ping_script.write_text(
                "import os, sys, urllib.request\n"
                "tok = os.environ.get('GPUBOATS_EP_TOKEN', '').strip()\n"
                f"req = urllib.request.Request('http://127.0.0.1:{ep.worker_port}/healthz', "
                "headers={'X-Worker-Token': tok})\n"
                "with urllib.request.urlopen(req, timeout=8) as r:\n"
                "    if r.status != 200:\n"
                "        sys.exit(1)\n"
                "    body = r.read().decode('utf-8', errors='replace')[:16384]\n"
                "print('HEALTHZ_JSON:' + body)\n",
                encoding="utf-8",
            )
            try:
                res = await provider.execute_script(
                    ep.account_id,
                    ep.session_name,
                    ping_script,
                    job_id=f"ep-{ep.id[:12]}-ping",
                    env_vars={"GPUBOATS_EP_TOKEN": worker_token},
                    timeout_seconds=20,
                )
            except VaultLockTimeoutError:
                return "lock_busy"
            except Exception as exc:
                msg = str(exc).lower()
                if "vault lock" in msg and "timed out" in msg:
                    return "lock_busy"
                return "failed"
            if res.returncode == 0:
                for line in (res.stdout or "").splitlines():
                    if line.startswith("HEALTHZ_JSON:"):
                        raw_json = line[len("HEALTHZ_JSON:") :].strip()
                        try:
                            parsed = json.loads(raw_json)
                            if isinstance(parsed, dict):
                                self._ingest_worker_healthz(ep, parsed)
                        except json.JSONDecodeError:
                            pass
                        break
                return "ok"
            return "failed"

    async def shutdown(self, *, timeout_seconds: float = 30.0) -> None:
        """Cancel and drain ALL background, in-flight, and cleanup tasks within a bounded cap."""
        self._shutdown_event.set()
        for ev in list(self._wake_cancel.values()):
            ev.set()
        for ev in list(self._hunting_cancel.values()):
            ev.set()
        deadline = time.monotonic() + max(1.0, timeout_seconds)
        await self.shutdown_media_consumers(timeout_seconds=max(0.5, deadline - time.monotonic()))
        for _ in range(10):
            bg_tasks = [t for t in list(self._bg_tasks) if not t.done()]
            inflight_tasks = [
                t
                for task_set in list(self._inflight_tasks.values())
                for t in list(task_set)
                if not t.done() and t is not asyncio.current_task()
            ]
            hunting_tasks = [
                t
                for t in list(self._hunting_tasks.values())
                if not t.done() and t is not asyncio.current_task()
            ]
            cleanup_tasks = [t for t in list(self._cleanup_tasks) if not t.done()]
            if not bg_tasks and not inflight_tasks and not hunting_tasks and not cleanup_tasks:
                break
            for task in [*bg_tasks, *inflight_tasks]:
                task.cancel()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                for task in [*hunting_tasks, *cleanup_tasks]:
                    task.cancel()
                logger.warning(
                    "EndpointManager shutdown timed out after %.1fs with %d pending task(s)",
                    timeout_seconds,
                    len(bg_tasks) + len(inflight_tasks) + len(hunting_tasks) + len(cleanup_tasks),
                )
                break
            try:
                await asyncio.wait_for(
                    asyncio.gather(
                        *bg_tasks,
                        *inflight_tasks,
                        *hunting_tasks,
                        *cleanup_tasks,
                        return_exceptions=True,
                    ),
                    timeout=remaining,
                )
            except TimeoutError:
                for task in [*bg_tasks, *inflight_tasks, *hunting_tasks, *cleanup_tasks]:
                    if not task.done():
                        task.cancel()
                logger.warning(
                    "EndpointManager shutdown exceeded %.1fs deadline; cancelled remaining tasks",
                    timeout_seconds,
                )
                break
        # Guarantee zero-CU epoch-fenced settlement for any pre-allocation async wake reservation
        # whose runner was cancelled before its first instruction or before provider allocation.
        for pre_ep_id, pre_epoch in list(self._pre_alloc_leases.items()):
            self._pre_alloc_leases.pop(pre_ep_id, None)
            with suppress(Exception):
                await self.storage.atomic_settle_endpoint_lifecycle(
                    pre_ep_id,
                    lease_epoch=pre_epoch,
                    rate_per_hr=0.0,
                    min_cu=0.0,
                    target_state="sleeping",
                    clear_runtime=True,
                    last_error="GPU wake cancelled on shutdown",
                )
        self._bg_tasks.clear()
        self._async_wake_tasks.clear()
        self._wake_cancel.clear()
        self._pre_alloc_leases.clear()
        self._hunting_tasks.clear()
        self._hunting_cancel.clear()
        self._drain_tasks.clear()
        self._inflight_tasks.clear()
        self._cleanup_tasks.clear()

    def _emit_state_change(self, ep: ModelEndpointRecord | None) -> None:
        if ep is not None and self._on_state_change is not None:
            try:
                self._on_state_change(ep)
            except Exception:
                logger.warning("on_state_change callback failed for endpoint %s", ep.id)

    def _current_provider_mode(self) -> str:
        return "mock" if self.settings.provider_mode == "mock" else "live"

    def _billing_rate_for_endpoint(
        self, ep: ModelEndpointRecord, accelerator: str | None = None
    ) -> float:
        """Keep mock image endpoints strictly at 0.0 CU across their full lifecycle."""
        if ep.capability == "image" and self._current_provider_mode() == "mock":
            return 0.0
        return _rate_for_accelerator(accelerator or _effective_accelerator(ep))

    def _image_signing_key(self) -> bytes:
        cached = getattr(self, "_cached_image_signing_key", None)
        if isinstance(cached, bytes):
            return cached
        if self.vault is not None:
            master = self.vault.ensure_master_key()
            key = hmac.new(master, b"gpu-boats:image-asset-url:v1", hashlib.sha256).digest()
        else:
            key = secrets.token_bytes(32)
        self._cached_image_signing_key = key
        return key

    def sign_image_asset_url(
        self,
        generation_id: str,
        index: int,
        *,
        ttl_seconds: int = 3600,
        external_path: bool = False,
        base_origin: str | None = None,
    ) -> str:
        """Create a short-lived HMAC-signed absolute URL for a single generated image."""
        exp = int(time.time()) + max(60, int(ttl_seconds))
        msg = f"{generation_id}:{index}:{exp}".encode()
        sig = hmac.new(self._image_signing_key(), msg, hashlib.sha256).hexdigest()
        if external_path:
            rel = f"/v1/images/assets/{generation_id}/{index}?exp={exp}&sig={sig}"
        else:
            rel = (
                f"/api/v1/image-studio/generations/{generation_id}/images/{index}"
                f"?exp={exp}&sig={sig}"
            )
        origin = (base_origin or self.settings.public_origin or "").strip().rstrip("/")
        if not origin:
            origin = f"http://{self.settings.host}:{self.settings.port}"
        return f"{origin}{rel}"

    def verify_image_asset_signature(
        self, generation_id: str, index: int, *, exp: int, sig: str
    ) -> bool:
        """Verify a per-image short-lived HMAC URL signature in constant time."""
        if exp < int(time.time()):
            return False
        msg = f"{generation_id}:{index}:{exp}".encode()
        expected = hmac.new(self._image_signing_key(), msg, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, sig)

    async def _verify_absent_or_stop_unknown_session(
        self,
        provider: ComputeProvider,
        ep: ModelEndpointRecord,
        session_name: str,
        *,
        job_id: str,
    ) -> tuple[bool, str | None, str | None]:
        """Bounded multi-round verification when create_runtime outcome is unknown (P1-08).

        Returns (confirmed_absent, matched_runtime_id, error_detail).
        Never marks absent on a single empty query if eventual consistency could materialize
        the runtime, and never marks absent when an unnamed session (local_name=None) exists.
        """
        caps = provider.capabilities()
        if not caps.supports_session_list or not caps.supports_named_sessions:
            return (
                False,
                None,
                "provider cannot deterministically confirm absence of unnamed session",
            )
        for attempt in range(self._absence_verify_attempts):
            try:
                sessions = await provider.list_sessions(ep.account_id)
            except Exception as list_exc:
                return False, None, f"list_sessions verification failed: {list_exc}"
            matched = next((s for s in sessions if s.local_name == session_name), None)
            if matched is not None:
                ok, stop_err = await self._stop_and_verify_runtime(
                    provider,
                    ep,
                    matched.endpoint_id,
                    session_name,
                    job_id=job_id,
                )
                return ok, matched.endpoint_id, stop_err
            untracked = [s for s in sessions if s.local_name is None]
            if untracked:
                return (
                    False,
                    None,
                    "untracked unnamed remote session present; refusing to assume absence",
                )
            if attempt + 1 < self._absence_verify_attempts and self._absence_verify_delay > 0:
                await asyncio.sleep(self._absence_verify_delay)
        # Fail closed (R-03): never confirm absence on empty lists when create_runtime outcome
        # was unknown — keep session_name persisted and freeze account for operator/reconcile.
        return (
            False,
            None,
            f"creation outcome unknown; session '{session_name}' not observed in "
            f"{self._absence_verify_attempts} verification round(s); preserving tracking ID",
        )

    def _lock_for(self, endpoint_id: str) -> asyncio.Lock:
        lock = self._locks.get(endpoint_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[endpoint_id] = lock
        return lock

    def _inflight_event(self, endpoint_id: str) -> asyncio.Event:
        ev = self._inflight_zero.get(endpoint_id)
        if ev is None:
            ev = asyncio.Event()
            ev.set()
            self._inflight_zero[endpoint_id] = ev
        return ev

    async def _wait_inflight_drain(
        self, endpoint_id: str, *, max_wait_seconds: float = 160.0
    ) -> None:
        """Drain active inference calls before stopping runtime (caller holds _lock_for)."""
        if self._inflight.get(endpoint_id, 0) <= 0:
            return
        ev = self._inflight_event(endpoint_id)
        try:
            async with asyncio.timeout(max_wait_seconds):
                await ev.wait()
        except TimeoutError as exc:
            raise EndpointError(
                "ENDPOINT_BUSY",
                f"Endpoint '{endpoint_id}' still has active inference requests",
                status_code=409,
            ) from exc

    async def _provider_for_endpoint(self, ep: ModelEndpointRecord) -> ComputeProvider:
        acc = await self.storage.get_account(ep.account_id)
        if acc is None:
            raise EndpointError(
                "NOT_FOUND", f"Account '{ep.account_id}' not found", status_code=404
            )
        if not self.providers.has(acc.provider):
            raise EndpointError(
                "PROVIDER_NOT_AVAILABLE",
                f"Provider '{acc.provider}' is not registered",
                status_code=501,
            )
        return self.providers.get(acc.provider)

    async def _stop_and_verify_runtime(
        self,
        provider: ComputeProvider,
        ep: ModelEndpointRecord,
        target: str,
        session_name: str | None,
        *,
        job_id: str,
        allow_reclaimed_absence: bool = False,
    ) -> tuple[bool, str | None]:
        """Stop remote runtime and verify absence before claiming release."""
        try:
            res = await provider.stop_runtime(ep.account_id, target, job_id=job_id)
        except Exception as exc:
            return False, f"stop_runtime raised: {exc}"
        caps = provider.capabilities()
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or f"rc={res.returncode}").strip()
            # When Colab reclaims a long-running VM (~12h), stop_runtime may exit non-zero
            # ("session not found"). Confirm absence via bounded list_sessions checks ONLY
            # when zero unnamed sessions exist so we don't falsely freeze the account.
            if (
                allow_reclaimed_absence
                and caps.supports_session_list
                and caps.supports_named_sessions
            ):
                for attempt in range(self._absence_verify_attempts):
                    try:
                        sessions = await provider.list_sessions(ep.account_id)
                    except Exception as list_exc:
                        return False, f"stop_runtime failed ({res.returncode}); {list_exc}"
                    still_present = any(
                        s.endpoint_id == target
                        or (session_name is not None and s.local_name == session_name)
                        for s in sessions
                    )
                    if still_present:
                        return (
                            False,
                            f"stop_runtime failed ({res.returncode}) and runtime '{target}' "
                            f"is still present: {detail}",
                        )
                    # Only treat unrelated unnamed browser sessions as ambiguous when we lack
                    # a confirmed provider_runtime_id for the endpoint being cleaned up.
                    if ep.provider_runtime_id is None:
                        untracked = [s for s in sessions if s.local_name is None]
                        if untracked:
                            return (
                                False,
                                "stop_runtime failed and untracked unnamed remote session present",
                            )
                    if (
                        attempt + 1 < self._absence_verify_attempts
                        and self._absence_verify_delay > 0
                    ):
                        await asyncio.sleep(self._absence_verify_delay)
                return True, None
            return False, f"stop_runtime failed ({res.returncode}): {detail}"
        if caps.supports_session_list:
            try:
                sessions = await provider.list_sessions(ep.account_id)
            except Exception as exc:
                return False, f"list_sessions verification failed: {exc}"
            still_present = any(
                s.endpoint_id == target
                or (session_name is not None and s.local_name == session_name)
                for s in sessions
            )
            if still_present:
                return False, f"runtime '{target}' still present after stop_runtime"
        return True, None

    async def _cancel_hunting_task(self, endpoint_id: str) -> None:
        ev = self._hunting_cancel.pop(endpoint_id, None)
        if ev is not None:
            ev.set()
        task = self._hunting_tasks.pop(endpoint_id, None)
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def wait_hunting_tasks(self, *, timeout_seconds: float = 10.0) -> None:
        pending = [t for t in self._hunting_tasks.values() if not t.done()]
        if pending:
            await asyncio.wait_for(
                asyncio.gather(*pending, return_exceptions=True),
                timeout=timeout_seconds,
            )

    def _schedule_hunting_loop(self, endpoint_id: str) -> None:
        existing = self._hunting_tasks.get(endpoint_id)
        if existing is not None and not existing.done():
            return
        cancel_ev = self._hunting_cancel.get(endpoint_id)
        if cancel_ev is None or cancel_ev.is_set():
            cancel_ev = asyncio.Event()
            self._hunting_cancel[endpoint_id] = cancel_ev

        async def _hunt_loop() -> None:
            try:
                while not cancel_ev.is_set():
                    ep_snap = await self.storage.get_endpoint(endpoint_id)
                    if ep_snap is None or ep_snap.state != "hunting":
                        return
                    hunt_cfg = ep_snap.hunting_config
                    if self.settings.gpu_kill_switch and any(
                        t.accelerator.upper() != "CPU" for t in _effective_fallback_ladder(ep_snap)
                    ):
                        async with self._lock_for(endpoint_id):
                            cur_ep = await self.storage.get_endpoint(endpoint_id)
                            if cur_ep is not None and cur_ep.state == "hunting":
                                if cur_ep.lifecycle_mode == "always_on":
                                    await self.storage.update_endpoint_always_on_state(
                                        cur_ep.id,
                                        keep_warm_active=False,
                                        pause_reason="kill_switch",
                                        rewake_attempts=0,
                                        clear_next_rewake_at=True,
                                    )
                                else:
                                    await self.storage.update_endpoint_config(
                                        cur_ep.id, pause_reason="kill_switch"
                                    )
                                stopped_ep = await self.storage.update_endpoint_state(
                                    cur_ep.id,
                                    state="sleeping",
                                    clear_runtime=True,
                                    clear_hunting=True,
                                )
                                self._emit_state_change(stopped_ep)
                        return

                    started_ms = ep_snap.hunting_started_at or now_ms()
                    max_ms = int(hunt_cfg.max_duration_seconds * 1000 * self._hunting_sleep_scale)
                    deadline_ms = started_ms + max_ms
                    now_cur = now_ms()
                    if now_cur >= deadline_ms:
                        async with self._lock_for(endpoint_id):
                            cur_ep = await self.storage.get_endpoint(endpoint_id)
                            if cur_ep is not None and cur_ep.state == "hunting":
                                if cur_ep.lifecycle_mode == "always_on":
                                    await self.storage.update_endpoint_always_on_state(
                                        cur_ep.id,
                                        keep_warm_active=False,
                                        pause_reason="hunt_timeout",
                                        rewake_attempts=0,
                                        clear_next_rewake_at=True,
                                    )
                                else:
                                    await self.storage.update_endpoint_config(
                                        cur_ep.id, pause_reason="hunt_timeout"
                                    )
                                timed_ep = await self.storage.update_endpoint_state(
                                    cur_ep.id,
                                    state="sleeping",
                                    clear_runtime=True,
                                    clear_hunting=True,
                                    last_error="GPU hunting timed out before a slot became free",
                                )
                                self._emit_state_change(timed_ep)
                        return

                    backoff_idx = min(
                        max(0, ep_snap.hunting_attempts - 1),
                        len(hunt_cfg.round_backoff_seconds) - 1,
                    )
                    default_wait_s = (
                        hunt_cfg.round_backoff_seconds[backoff_idx] * self._hunting_sleep_scale
                    )
                    if ep_snap.next_hunt_at is not None:
                        persisted_wait_s = max(0.0, (ep_snap.next_hunt_at - now_cur) / 1000.0)
                        wait_s = min(default_wait_s * 1.25, persisted_wait_s)
                    else:
                        wait_s = default_wait_s
                    remaining_s = max(0.0, (deadline_ms - now_cur) / 1000.0)
                    bounded_wait_s = min(wait_s, remaining_s)
                    if bounded_wait_s > 0:
                        try:
                            await asyncio.wait_for(cancel_ev.wait(), timeout=bounded_wait_s)
                            return
                        except TimeoutError:
                            pass
                    if cancel_ev.is_set():
                        return

                    async with self._lock_for(endpoint_id):
                        ep_cur = await self.storage.get_endpoint(endpoint_id)
                        if ep_cur is None or ep_cur.state != "hunting" or cancel_ev.is_set():
                            return
                        if now_ms() >= deadline_ms:
                            if ep_cur.lifecycle_mode == "always_on":
                                await self.storage.update_endpoint_always_on_state(
                                    ep_cur.id,
                                    keep_warm_active=False,
                                    pause_reason="hunt_timeout",
                                    rewake_attempts=0,
                                    clear_next_rewake_at=True,
                                )
                            else:
                                await self.storage.update_endpoint_config(
                                    ep_cur.id, pause_reason="hunt_timeout"
                                )
                            timed_ep = await self.storage.update_endpoint_state(
                                ep_cur.id,
                                state="sleeping",
                                clear_runtime=True,
                                clear_hunting=True,
                                last_error="GPU hunting timed out before a slot became free",
                            )
                            self._emit_state_change(timed_ep)
                            return
                        try:
                            res = await self._wake_unlocked(
                                ep_cur,
                                from_hunting=True,
                                hunting_started_ms=started_ms,
                                hunting_deadline_ms=deadline_ms,
                                round_num=ep_cur.hunting_attempts + 1,
                                cancel_event=cancel_ev,
                            )
                        except EndpointError as exc:
                            if exc.error_code in (
                                "BUDGET_EXCEEDED",
                                "MONTHLY_BUDGET_EXCEEDED",
                                "GPU_KILL_SWITCH_ACTIVE",
                                "ACCOUNT_NOT_ACTIVE",
                                "HUNT_RATE_LIMITED",
                                "ANTI_ABUSE_GUARD",
                            ):
                                reason_map: dict[str, EndpointPauseReason] = {
                                    "BUDGET_EXCEEDED": "daily_budget",
                                    "MONTHLY_BUDGET_EXCEEDED": "monthly_budget",
                                    "GPU_KILL_SWITCH_ACTIVE": "kill_switch",
                                    "ACCOUNT_NOT_ACTIVE": "account_inactive",
                                    "HUNT_RATE_LIMITED": "hunt_rate_limited",
                                    "ANTI_ABUSE_GUARD": "anti_abuse_guard",
                                }
                                p_reason = reason_map[exc.error_code]
                                if ep_cur.lifecycle_mode == "always_on":
                                    await self.storage.update_endpoint_always_on_state(
                                        endpoint_id,
                                        keep_warm_active=False,
                                        pause_reason=p_reason,
                                        rewake_attempts=0,
                                        clear_next_rewake_at=True,
                                    )
                                else:
                                    await self.storage.update_endpoint_config(
                                        endpoint_id, pause_reason=p_reason
                                    )
                                stopped = await self.storage.update_endpoint_state(
                                    endpoint_id,
                                    state="sleeping",
                                    clear_runtime=True,
                                    clear_hunting=True,
                                    last_error=_sanitize_error_text(exc.message),
                                )
                                self._emit_state_change(stopped)
                                return
                            return
                        if res.state == "warm":
                            if res.lifecycle_mode == "always_on":
                                resumed = await self.storage.update_endpoint_always_on_state(
                                    res.id,
                                    keep_warm_active=True,
                                    clear_pause_reason=True,
                                    rewake_attempts=0,
                                    clear_next_rewake_at=True,
                                )
                                if resumed is not None:
                                    self._emit_state_change(resumed)
                            return
                        if res.state != "hunting":
                            return
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning(
                    "Background hunting loop error for %s: %s",
                    endpoint_id,
                    _sanitize_error_text(repr(exc)),
                )
            finally:
                if self._hunting_tasks.get(endpoint_id) is asyncio.current_task():
                    self._hunting_tasks.pop(endpoint_id, None)

        task = asyncio.create_task(_hunt_loop())
        self._hunting_tasks[endpoint_id] = task

    async def _reserve_wake_unlocked(
        self,
        ep: ModelEndpointRecord,
        *,
        from_hunting: bool = False,
    ) -> tuple[
        ModelEndpointRecord,
        bool,
        str,
        str,
        list[AcceleratorTierSpec],
        ComputeProvider,
        Any,
        float,
    ]:
        """Run fast synchronous pre-checks & atomic warming reservation (caller holds lock).

        Returns (ep_record, already_settled, session_name, req_job_id, ladder, provider, caps,
        min_startup_cu). When already_settled is True, caller should return ep_record directly.
        """
        ladder = _effective_fallback_ladder(ep)
        if self.settings.gpu_kill_switch and any(t.accelerator.upper() != "CPU" for t in ladder):
            raise EndpointError(
                "GPU_KILL_SWITCH_ACTIVE",
                "Global GPU kill switch is active; refusing to wake GPU endpoint",
                status_code=503,
            )
        provider = await self._provider_for_endpoint(ep)
        caps = provider.capabilities()
        if ep.state == "warm" and ep.provider_runtime_id:
            if ep.provider_mode != self._current_provider_mode():
                raise EndpointError(
                    "CROSS_MODE_ENDPOINT_MISMATCH",
                    f"Endpoint '{ep.id}' is warm in '{ep.provider_mode}' mode; "
                    f"cannot reuse in '{self._current_provider_mode()}' mode",
                    status_code=409,
                )
            loaded_tok = await self._load_worker_token(ep)
            if caps.name == "mock" or loaded_tok is not None:
                return (ep, True, "", "", ladder, provider, caps, 0.0)
            ep = await self._sleep_unlocked(ep)
        if not (caps.supports_endpoints and caps.supports_persistent_background_process):
            raise EndpointError(
                "PROVIDER_ENDPOINTS_UNSUPPORTED",
                f"Provider '{caps.name}' does not support persistent Scale-to-Zero endpoints",
                status_code=400,
            )

        ep_hash = hashlib.sha256(ep.id.encode("utf-8")).hexdigest()[:12]
        session_name = f"ep-{ep_hash}-{secrets.token_hex(4)}"
        req_job_id = f"ep-{ep_hash}-boot-{uuid.uuid4().hex[:8]}"
        tier_rates = [self._billing_rate_for_endpoint(ep, t.accelerator) for t in ladder]
        cheapest_rate = min(tier_rates)
        min_startup_cu = round(cheapest_rate * (2.0 / 60.0), 4)
        status, reserved_ep = await self.storage.atomic_try_start_endpoint_wake(
            ep.id,
            session_name=session_name,
            max_per_account=self.settings.max_warm_endpoints_per_account,
            max_total=self.settings.max_total_warm_endpoints,
            min_startup_cu=min_startup_cu,
            provider_mode=self._current_provider_mode(),
            allow_from_hunting=from_hunting,
        )
        if status == "warm" and reserved_ep is not None:
            return (reserved_ep, True, session_name, req_job_id, ladder, provider, caps, 0.0)
        if status == "hunting" and reserved_ep is not None:
            return (reserved_ep, True, session_name, req_job_id, ladder, provider, caps, 0.0)
        if status == "not_found" or reserved_ep is None:
            raise EndpointError("NOT_FOUND", f"Endpoint '{ep.id}' not found", status_code=404)
        if status == "cleanup_pending":
            raise EndpointError(
                "ENDPOINT_CLEANUP_PENDING",
                f"Endpoint '{ep.id}' still has an unconfirmed remote runtime "
                f"('{reserved_ep.provider_runtime_id}'); sleep/cleanup it before waking again",
                status_code=409,
            )
        if status == "account_not_active":
            raise EndpointError(
                "ACCOUNT_NOT_ACTIVE",
                f"Account '{ep.account_id}' is not active",
                status_code=409,
            )
        if status == "daily_budget":
            raise EndpointError(
                "BUDGET_EXCEEDED",
                f"Endpoint '{ep.id}' reached daily CU cap ({ep.max_daily_cu:.2f})",
                status_code=422,
            )
        if status == "monthly_budget":
            raise EndpointError(
                "MONTHLY_BUDGET_EXCEEDED",
                f"Account '{ep.account_id}' reached monthly CU cap; cannot wake endpoint '{ep.id}'",
                status_code=422,
            )
        if status == "account_capacity":
            raise EndpointError(
                "ENDPOINT_CAPACITY_EXCEEDED",
                f"Account '{ep.account_id}' reached max warm endpoints "
                f"({self.settings.max_warm_endpoints_per_account}). "
                "Sleep another endpoint first.",
                status_code=503,
                retry_after=30,
            )
        if status == "global_capacity":
            raise EndpointError(
                "GLOBAL_ENDPOINT_CAPACITY_EXCEEDED",
                f"Control Plane reached max total warm endpoints "
                f"({self.settings.max_total_warm_endpoints}).",
                status_code=503,
                retry_after=30,
            )
        return (
            reserved_ep,
            False,
            session_name,
            req_job_id,
            ladder,
            provider,
            caps,
            min_startup_cu,
        )

    async def _wake_unlocked(
        self,
        ep: ModelEndpointRecord,
        *,
        from_hunting: bool = False,
        allow_hunt: bool = True,
        hunting_started_ms: int | None = None,
        hunting_deadline_ms: int | None = None,
        round_num: int = 1,
        cancel_event: asyncio.Event | None = None,
        pre_reserved: tuple[
            ModelEndpointRecord,
            str,
            str,
            list[AcceleratorTierSpec],
            ComputeProvider,
            Any,
            float,
        ]
        | None = None,
    ) -> ModelEndpointRecord:
        """Internal wake helper — caller MUST hold self._lock_for(ep.id)."""
        ep_hash = hashlib.sha256(ep.id.encode("utf-8")).hexdigest()[:12]
        if pre_reserved is not None:
            (
                reserved_ep,
                session_name,
                req_job_id,
                ladder,
                provider,
                caps,
                min_startup_cu,
            ) = pre_reserved
        else:
            (
                reserved_ep,
                already_settled,
                session_name,
                req_job_id,
                ladder,
                provider,
                caps,
                min_startup_cu,
            ) = await self._reserve_wake_unlocked(ep, from_hunting=from_hunting)
            if already_settled:
                return reserved_ep
            self._emit_state_change(reserved_ep)

        if not from_hunting:
            # Explicit operator wake/retry clears any prior in-memory account abuse barrier.
            self._account_abuse_halted_at.pop(ep.account_id, None)
        else:
            halted_at = self._account_abuse_halted_at.get(ep.account_id)
            if halted_at is not None and halted_at >= (ep.hunting_started_at or 0):
                abuse_msg = (
                    "Account anti-abuse circuit breaker is active; halting automated hunt"
                )
                if ep.lifecycle_mode == "always_on":
                    await self.storage.update_endpoint_always_on_state(
                        ep.id,
                        keep_warm_active=False,
                        pause_reason="anti_abuse_guard",
                        rewake_attempts=0,
                        clear_next_rewake_at=True,
                    )
                else:
                    await self.storage.update_endpoint_config(
                        ep.id, pause_reason="anti_abuse_guard"
                    )
                halted_ep = await self.storage.atomic_settle_endpoint_lifecycle(
                    ep.id,
                    lease_epoch=reserved_ep.lease_epoch,
                    rate_per_hr=0.0,
                    min_cu=0.0,
                    target_state="sleeping",
                    clear_runtime=True,
                    last_error=abuse_msg,
                )
                self._emit_state_change(halted_ep)
                assert halted_ep is not None
                return halted_ep

        provider_rt_id: str | None = None
        acquired_tier: AcceleratorTierSpec | None = None
        rate = self._billing_rate_for_endpoint(ep, ladder[0].accelerator)
        tier_alloc_started_ms: int | None = None
        hunt_cfg = clamp_legacy_hunting_config(ep.hunting_config)
        acc_rec = await self.storage.get_account(ep.account_id)
        is_colab_account = (
            acc_rec is not None and acc_rec.provider == "colab"
        ) or caps.name == "colab"
        use_fast_fail = len(ladder) > 1 or bool(ep.accelerator_fallback) or hunt_cfg.enabled
        last_tier_exc: Exception | None = None
        non_transient_hit = False
        non_transient_reason: EndpointPauseReason | None = None
        all_tiers_confirmed_capacity_miss = True
        saw_retryable_capacity_miss = False
        rejected_entitlement_tiers: list[str] = []
        tried_any_tier = False
        saw_monthly_budget_skip = False
        saw_daily_budget_skip = False
        tier_session_name = session_name
        attempted_session_names: list[str] = []
        active_tier_min_cu = min_startup_cu

        try:
            for idx, tier in enumerate(ladder):
                if cancel_event is not None and cancel_event.is_set():
                    raise PreCreateValidationError("GPU hunting cancelled")
                if hunting_deadline_ms is not None and now_ms() >= hunting_deadline_ms:
                    await self.storage.atomic_settle_endpoint_lifecycle(
                        ep.id,
                        lease_epoch=reserved_ep.lease_epoch,
                        rate_per_hr=0.0,
                        min_cu=0.0,
                        target_state="sleeping",
                        clear_runtime=True,
                        last_error="GPU hunting timed out before a slot became free",
                    )
                    if ep.lifecycle_mode == "always_on":
                        await self.storage.update_endpoint_always_on_state(
                            ep.id,
                            keep_warm_active=False,
                            pause_reason="hunt_timeout",
                            rewake_attempts=0,
                            clear_next_rewake_at=True,
                        )
                    else:
                        await self.storage.update_endpoint_config(
                            ep.id, pause_reason="hunt_timeout"
                        )
                    timed_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state="sleeping",
                        clear_runtime=True,
                        clear_hunting=True,
                        last_error="GPU hunting timed out before a slot became free",
                    )
                    self._emit_state_change(timed_ep)
                    assert timed_ep is not None
                    return timed_ep
                if self.settings.gpu_kill_switch and tier.accelerator.upper() != "CPU":
                    raise EndpointError(
                        "GPU_KILL_SWITCH_ACTIVE",
                        "Global GPU kill switch is active; aborting GPU hunt",
                        status_code=503,
                    )
                tier_rate = self._billing_rate_for_endpoint(ep, tier.accelerator)
                tier_min_cu = round(tier_rate * (2.0 / 60.0), 4)
                candidate_session = (
                    session_name if idx == 0 else f"ep-{ep_hash}-{secrets.token_hex(4)}"
                )
                # Atomically validate daily & monthly budget for THIS candidate tier AND
                # persist candidate_session before invoking provider.create_runtime.
                tier_status, _ = await self.storage.atomic_update_warming_tier_attempt(
                    ep.id,
                    lease_epoch=reserved_ep.lease_epoch,
                    session_name=candidate_session,
                    tier_min_cu=tier_min_cu,
                )
                if tier_status == "daily_budget":
                    saw_daily_budget_skip = True
                    continue
                if tier_status == "monthly_budget":
                    saw_monthly_budget_skip = True
                    continue
                if tier_status == "account_not_active":
                    raise EndpointError(
                        "ACCOUNT_NOT_ACTIVE",
                        f"Account '{ep.account_id}' is not active",
                        status_code=409,
                    )
                if tier_status != "ok":
                    raise RuntimeError(
                        f"Endpoint lease changed while preparing tier '{tier.accelerator}'"
                    )

                if tried_any_tier:
                    cooldown_s = hunt_cfg.inter_tier_cooldown_seconds * self._hunting_sleep_scale
                    if hunting_deadline_ms is not None:
                        rem_s = max(0.0, (hunting_deadline_ms - now_ms()) / 1000.0)
                        cooldown_s = min(cooldown_s, rem_s)
                    if cooldown_s > 0:
                        if cancel_event is not None:
                            try:
                                await asyncio.wait_for(cancel_event.wait(), timeout=cooldown_s)
                                raise PreCreateValidationError("GPU hunting cancelled")
                            except TimeoutError:
                                pass
                        else:
                            await asyncio.sleep(cooldown_s)
                    # Recheck cancellation, kill-switch, and hunting deadline AFTER cooldown
                    if cancel_event is not None and cancel_event.is_set():
                        raise PreCreateValidationError("GPU hunting cancelled")
                    if hunting_deadline_ms is not None and now_ms() >= hunting_deadline_ms:
                        break
                    if self.settings.gpu_kill_switch and tier.accelerator.upper() != "CPU":
                        raise EndpointError(
                            "GPU_KILL_SWITCH_ACTIVE",
                            "Global GPU kill switch is active; aborting GPU hunt",
                            status_code=503,
                        )

                self._pre_alloc_leases.pop(ep.id, None)

                async def _acquire_colab_assign_permit(tier_acc: str) -> None:
                    eff_spacing_s = (
                        0
                        if caps.name == "mock"
                        else (
                            self.settings.colab_assign_min_spacing_seconds
                            if self._hunting_sleep_scale >= 1.0
                            else round(
                                self.settings.colab_assign_min_spacing_seconds
                                * self._hunting_sleep_scale
                            )
                        )
                    )
                    rl_status, c1h, c24h, next_avail_ms = (
                        await self.storage.atomic_try_record_assign_attempt(
                            ep.account_id,
                            endpoint_id=ep.id,
                            accelerator=tier_acc,
                            limit_1h=self.settings.colab_assign_limit_1h,
                            limit_24h=self.settings.colab_assign_limit_24h,
                            min_spacing_seconds=eff_spacing_s,
                        )
                    )
                    if rl_status == "min_spacing" and next_avail_ms is not None:
                        wait_sp = max(0.0, (next_avail_ms - now_ms()) / 1000.0)
                        if hunting_deadline_ms is not None and (
                            now_ms() + int(wait_sp * 1000) >= hunting_deadline_ms
                        ):
                            raise ProviderRateLimitError(
                                "Colab assign spacing exceeds remaining hunting deadline",
                                account_id=ep.account_id,
                                reason="min_spacing",
                                count_1h=c1h,
                                limit_1h=self.settings.colab_assign_limit_1h,
                                count_24h=c24h,
                                limit_24h=self.settings.colab_assign_limit_24h,
                                next_available_at_ms=next_avail_ms,
                                retry_after_seconds=max(1, math.ceil(wait_sp)),
                            )
                        if wait_sp > 0:
                            if cancel_event is not None:
                                try:
                                    await asyncio.wait_for(cancel_event.wait(), timeout=wait_sp)
                                    raise PreCreateValidationError("GPU hunting cancelled")
                                except TimeoutError:
                                    pass
                            else:
                                await asyncio.sleep(wait_sp)
                        if cancel_event is not None and cancel_event.is_set():
                            raise PreCreateValidationError("GPU hunting cancelled")
                        rl_status, c1h, c24h, next_avail_ms = (
                            await self.storage.atomic_try_record_assign_attempt(
                                ep.account_id,
                                endpoint_id=ep.id,
                                accelerator=tier_acc,
                                limit_1h=self.settings.colab_assign_limit_1h,
                                limit_24h=self.settings.colab_assign_limit_24h,
                                min_spacing_seconds=eff_spacing_s,
                            )
                        )
                    if rl_status != "allowed":
                        retry_s = (
                            max(1, math.ceil((next_avail_ms - now_ms()) / 1000.0))
                            if next_avail_ms is not None
                            else 60
                        )
                        next_iso = (
                            datetime.fromtimestamp(next_avail_ms / 1000.0, tz=UTC).strftime(
                                "%H:%M:%S UTC"
                            )
                            if next_avail_ms is not None
                            else "soon"
                        )
                        raise ProviderRateLimitError(
                            f"Colab anti-abuse assign rate limit reached for account "
                            f"'{ep.account_id}' ({c1h}/{self.settings.colab_assign_limit_1h} "
                            f"in 1h, {c24h}/{self.settings.colab_assign_limit_24h} in 24h; "
                            f"next available at {next_iso})",
                            account_id=ep.account_id,
                            reason=rl_status,
                            count_1h=c1h,
                            limit_1h=self.settings.colab_assign_limit_1h,
                            count_24h=c24h,
                            limit_24h=self.settings.colab_assign_limit_24h,
                            next_available_at_ms=next_avail_ms,
                            retry_after_seconds=retry_s,
                        )

                create_params = inspect.signature(provider.create_runtime).parameters
                provider_handles_permit = "assign_permit" in create_params
                tried_any_tier = True
                tier_session_name = candidate_session
                session_name = candidate_session
                active_tier_min_cu = tier_min_cu
                rate = tier_rate
                attempted_session_names.append(tier_session_name)
                tier_alloc_started_ms = now_ms()
                tier_hm_tag = " (High-RAM)" if (tier.high_mem and caps.supports_high_mem) else ""
                probe_label = (
                    f"Round {round_num} · 正在探测 {tier.accelerator}{tier_hm_tag} "
                    f"({idx + 1}/{len(ladder)})..."
                )
                self._record_deploy_event(
                    ep.id,
                    probe_label,
                    stage="allocating",
                    detail=probe_label,
                )
                try:
                    if is_colab_account and not provider_handles_permit:
                        await _acquire_colab_assign_permit(tier.accelerator)
                    provider_rt_id = await _call_create_runtime(
                        provider,
                        ep.account_id,
                        tier_session_name,
                        tier.accelerator,
                        job_id=req_job_id,
                        cancel_event=cancel_event,
                        high_mem=bool(tier.high_mem and caps.supports_high_mem),
                        fast_fail=use_fast_fail,
                        assign_permit=(
                            _acquire_colab_assign_permit
                            if (is_colab_account and provider_handles_permit)
                            else None
                        ),
                    )
                    acquired_tier = tier
                    eng_label = _engine_display_name(ep)
                    self._record_deploy_event(
                        ep.id,
                        f"已抢到 {tier.accelerator}{tier_hm_tag}! "
                        f"正在上传并启动远端 {eng_label} Worker...",
                        stage="bootstrapping",
                        detail=(
                            f"已抢到 {tier.accelerator}{tier_hm_tag}, "
                            f"正在部署 {eng_label} 与模型..."
                        ),
                    )
                    break
                except Exception as tier_exc:
                    last_tier_exc = tier_exc
                    if isinstance(tier_exc, ProviderRateLimitError):
                        rl_msg = _sanitize_error_text(str(tier_exc))
                        self._record_deploy_event(
                            ep.id,
                            f"防封限频触发 ({tier_exc.count_1h}/{tier_exc.limit_1h} 1h, "
                            f"{tier_exc.count_24h}/{tier_exc.limit_24h} 24h), 暂停蹲卡",
                            stage="sleeping",
                            detail=rl_msg,
                        )
                        if ep.lifecycle_mode == "always_on":
                            await self.storage.update_endpoint_always_on_state(
                                ep.id,
                                keep_warm_active=False,
                                pause_reason="hunt_rate_limited",
                                rewake_attempts=0,
                                clear_next_rewake_at=True,
                            )
                        else:
                            await self.storage.update_endpoint_config(
                                ep.id, pause_reason="hunt_rate_limited"
                            )
                        paused_rl = await self.storage.atomic_settle_endpoint_lifecycle(
                            ep.id,
                            lease_epoch=reserved_ep.lease_epoch,
                            rate_per_hr=0.0,
                            min_cu=0.0,
                            target_state="sleeping",
                            clear_runtime=True,
                            last_error=rl_msg,
                        )
                        self._emit_state_change(paused_rl)
                        assert paused_rl is not None
                        if not from_hunting and not hunt_cfg.enabled:
                            raise EndpointError(
                                "HUNT_RATE_LIMITED",
                                rl_msg,
                                status_code=429,
                                retry_after=tier_exc.retry_after_seconds,
                            ) from tier_exc
                        return paused_rl
                    if isinstance(tier_exc, ProviderAbuseGuardError):
                        abuse_msg = _sanitize_error_text(str(tier_exc))
                        self._record_deploy_event(
                            ep.id,
                            f"反滥用防封熔断 ({tier_exc.reason}), 已立即停止该账号全部蹲卡",
                            stage="error",
                            detail=abuse_msg,
                        )
                        if ep.lifecycle_mode == "always_on":
                            await self.storage.update_endpoint_always_on_state(
                                ep.id,
                                keep_warm_active=False,
                                pause_reason="anti_abuse_guard",
                                rewake_attempts=0,
                                clear_next_rewake_at=True,
                            )
                        else:
                            await self.storage.update_endpoint_config(
                                ep.id, pause_reason="anti_abuse_guard"
                            )
                        halted_ep = await self.storage.atomic_settle_endpoint_lifecycle(
                            ep.id,
                            lease_epoch=reserved_ep.lease_epoch,
                            rate_per_hr=0.0,
                            min_cu=0.0,
                            target_state="sleeping",
                            clear_runtime=True,
                            last_error=abuse_msg,
                        )
                        self._emit_state_change(halted_ep)
                        await self._halt_account_hunting_on_abuse(
                            ep.account_id,
                            origin_endpoint_id=ep.id,
                            reason_msg=abuse_msg,
                        )
                        assert halted_ep is not None
                        return halted_ep
                    is_nt, nt_reason = _is_non_transient_hunt_error(tier_exc)
                    if is_nt:
                        self._record_deploy_event(
                            ep.id,
                            f"{tier.accelerator}{tier_hm_tag} 非瞬时错误 ({nt_reason}), 中止抢卡",
                            stage="error",
                        )
                        all_tiers_confirmed_capacity_miss = False
                        non_transient_hit = True
                        non_transient_reason = nt_reason
                        break
                    if cancel_event is not None and cancel_event.is_set():
                        all_tiers_confirmed_capacity_miss = False
                        break
                    if (
                        isinstance(tier_exc, ProviderCapacityError)
                        and tier_exc.confirmed_no_runtime
                    ):
                        if tier_exc.entitlement_rejected:
                            rejected_entitlement_tiers.append(tier.accelerator)
                            self._record_deploy_event(
                                ep.id,
                                f"{tier.accelerator}{tier_hm_tag} 账号无权限, 跳过该档位",
                            )
                        else:
                            saw_retryable_capacity_miss = True
                            next_note = (
                                f", {hunt_cfg.inter_tier_cooldown_seconds}s 后探测下一档"
                                if idx + 1 < len(ladder)
                                else ""
                            )
                            self._record_deploy_event(
                                ep.id,
                                f"{tier.accelerator}{tier_hm_tag} 暂无库存 (503){next_note}",
                            )
                        continue
                    if isinstance(tier_exc, PreCreateValidationError):
                        all_tiers_confirmed_capacity_miss = False
                        break
                    # Ambiguous creation failure (timeout, lookup miss, unknown CLI error):
                    # NEVER advance to another GPU before reconciling the previous tier!
                    all_tiers_confirmed_capacity_miss = False
                    raise tier_exc

            if provider_rt_id is None or acquired_tier is None:
                if not tried_any_tier:
                    if saw_monthly_budget_skip and not saw_daily_budget_skip:
                        raise EndpointError(
                            "MONTHLY_BUDGET_EXCEEDED",
                            f"Account '{ep.account_id}' remaining monthly CU is insufficient "
                            "for any configured accelerator tier",
                            status_code=422,
                        )
                    raise EndpointError(
                        "BUDGET_EXCEEDED",
                        f"Endpoint '{ep.id}' remaining daily CU is insufficient "
                        "for any configured accelerator tier",
                        status_code=422,
                    )
                if hunting_deadline_ms is not None and now_ms() >= hunting_deadline_ms:
                    await self.storage.atomic_settle_endpoint_lifecycle(
                        ep.id,
                        lease_epoch=reserved_ep.lease_epoch,
                        rate_per_hr=0.0,
                        min_cu=0.0,
                        target_state="sleeping",
                        clear_runtime=True,
                        last_error="GPU hunting timed out before a slot became free",
                    )
                    if ep.lifecycle_mode == "always_on":
                        await self.storage.update_endpoint_always_on_state(
                            ep.id,
                            keep_warm_active=False,
                            pause_reason="hunt_timeout",
                            rewake_attempts=0,
                            clear_next_rewake_at=True,
                        )
                    else:
                        await self.storage.update_endpoint_config(
                            ep.id, pause_reason="hunt_timeout"
                        )
                    timed_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state="sleeping",
                        clear_runtime=True,
                        clear_hunting=True,
                        last_error="GPU hunting timed out before a slot became free",
                    )
                    self._emit_state_change(timed_ep)
                    assert timed_ep is not None
                    return timed_ep
                if (
                    allow_hunt
                    and hunt_cfg.enabled
                    and all_tiers_confirmed_capacity_miss
                    and saw_retryable_capacity_miss
                    and not non_transient_hit
                    and not (cancel_event is not None and cancel_event.is_set())
                    and last_tier_exc is not None
                ):
                    if caps.supports_session_list:
                        sessions = await provider.list_sessions(ep.account_id)
                        attempted_set = set(attempted_session_names)
                        for sess in sessions:
                            if sess.local_name in attempted_set:
                                ok, stop_err = await self._stop_and_verify_runtime(
                                    provider,
                                    ep,
                                    sess.endpoint_id,
                                    sess.local_name or tier_session_name,
                                    job_id=f"ep-{ep_hash}-huntcheck",
                                )
                                if not ok:
                                    raise RuntimeError(
                                        f"Failed to clean leaked session during hunt: {stop_err}"
                                    )
                    now_h = now_ms()
                    started_h = (
                        hunting_started_ms
                        or reserved_ep.hunting_started_at
                        or ep.hunting_started_at
                        or now_h
                        if from_hunting
                        else now_h
                    )
                    b_idx = min(max(0, round_num - 1), len(hunt_cfg.round_backoff_seconds) - 1)
                    base_backoff_s = hunt_cfg.round_backoff_seconds[b_idx]
                    jitter_factor = 0.8 + (secrets.randbelow(401) / 1000.0)
                    # Always preserve the >=60s anti-abuse floor even after -20% jitter.
                    next_backoff_s = max(60, round(base_backoff_s * jitter_factor))
                    next_hunt_ts = now_h + int(next_backoff_s * 1000 * self._hunting_sleep_scale)
                    ladder_desc = " -> ".join(
                        f"{t.accelerator}{'(HM)' if t.high_mem else ''}" for t in ladder
                    )
                    rejected_note = (
                        f" (account lacks {', '.join(dict.fromkeys(rejected_entitlement_tiers))})"
                        if rejected_entitlement_tiers
                        else ""
                    )
                    detail = (
                        f"Round {round_num} missed ({ladder_desc}){rejected_note}; "
                        f"retrying in {next_backoff_s}s"
                    )
                    # Atomic single-tx transition: releases 0-CU wake reserve AND persists
                    # state='hunting' with all hunting metadata under lease_epoch guard.
                    hunted_ep = await self.storage.atomic_settle_endpoint_lifecycle(
                        ep.id,
                        lease_epoch=reserved_ep.lease_epoch,
                        rate_per_hr=0.0,
                        min_cu=0.0,
                        target_state="hunting",
                        clear_runtime=True,
                        hunting_started_at=started_h,
                        hunting_attempts=round_num,
                        next_hunt_at=next_hunt_ts,
                        hunting_status_detail=detail,
                        last_error=_sanitize_error_text(str(last_tier_exc or "GPU unavailable")),
                        now_ts=now_h,
                    )
                    if hunted_ep is None:
                        raise RuntimeError("Endpoint lease changed while entering hunting state")
                    self._record_deploy_event(
                        ep.id,
                        detail,
                        stage="hunting",
                        detail=detail,
                    )
                    self._emit_state_change(hunted_ep)
                    if not from_hunting:
                        self._schedule_hunting_loop(ep.id)
                    return hunted_ep
                if non_transient_hit and non_transient_reason is not None:
                    await self.storage.update_endpoint_always_on_state(
                        ep.id,
                        keep_warm_active=False,
                        pause_reason=non_transient_reason,
                        rewake_attempts=0,
                        clear_next_rewake_at=True,
                    )
                raise last_tier_exc or RuntimeError("All configured GPU tiers failed")

            confirmed_high_mem = bool(acquired_tier.high_mem and caps.supports_high_mem)
            warming_ep = await self.storage.update_endpoint_state(
                ep.id,
                state="warming",
                provider_runtime_id=provider_rt_id,
                session_name=session_name,
                active_accelerator=acquired_tier.accelerator,
                active_high_mem=confirmed_high_mem,
                clear_hunting=True,
            )
            if warming_ep is not None:
                ep = warming_ep
            eff_ctx_val, was_ctx_clamped = _effective_max_model_len(ep)
            if was_ctx_clamped and eff_ctx_val is not None:
                self._record_deploy_event(
                    ep.id,
                    f"已按实得卡型 {acquired_tier.accelerator} 显存自适应封顶上下文: "
                    f"{ep.max_model_len} -> {eff_ctx_val}",
                )

            # Recheck cancellation & kill-switch AFTER persisting acquired runtime; never
            # bootstrap a worker when cancellation or kill-switch won the race.
            if cancel_event is not None and cancel_event.is_set():
                raise EndpointError(
                    "HUNT_CANCELLED",
                    "GPU hunting cancelled during runtime allocation; releasing runtime",
                    status_code=409,
                )
            if self.settings.gpu_kill_switch and acquired_tier.accelerator.upper() != "CPU":
                raise EndpointError(
                    "GPU_KILL_SWITCH_ACTIVE",
                    "Global GPU kill switch activated during allocation; releasing runtime",
                    status_code=503,
                )

            worker_token = secrets.token_urlsafe(32)
            await self._save_worker_token(
                ep.id,
                worker_token,
                lease_epoch=reserved_ep.lease_epoch,
                provider_runtime_id=provider_rt_id,
            )

            if caps.name != "mock":
                await self._bootstrap_remote_worker(
                    provider,
                    ep,
                    session_name,
                    worker_token,
                    req_job_id,
                    cancel_event=cancel_event,
                )

            if cancel_event is not None and cancel_event.is_set():
                raise EndpointError(
                    "HUNT_CANCELLED",
                    "GPU wake cancelled during worker bootstrap; releasing runtime",
                    status_code=409,
                )

            now = now_ms()
            alloc_start = tier_alloc_started_ms if tier_alloc_started_ms is not None else now
            actual_min_startup_cu = round(rate * (2.0 / 60.0), 4)
            elapsed_startup_cu = max(0.0, (now - alloc_start) / 3_600_000.0) * rate
            monthly_startup_cu = round(max(actual_min_startup_cu, elapsed_startup_cu), 6)
            day_start_ms = (now // 86_400_000) * 86_400_000
            if alloc_start < day_start_ms:
                startup_cu = round(max(0.0, (now - day_start_ms) / 3_600_000.0) * rate, 6)
            else:
                startup_cu = monthly_startup_cu
            updated = await self.storage.atomic_finalize_endpoint_wake(
                ep.id,
                provider_runtime_id=provider_rt_id,
                session_name=session_name,
                startup_cu=startup_cu,
                monthly_startup_cu=monthly_startup_cu,
                lease_epoch=reserved_ep.lease_epoch,
                now_ts=now,
                check_monthly_cap=True,
            )
            if updated is None:
                raise RuntimeError("Endpoint lease changed or disappeared during wake")
            if updated.state != "stopping":
                telem = self._worker_telemetry.get(ep.id)
                if telem is not None:
                    telem["lease_epoch"] = updated.lease_epoch
                pw_cur = telem.get("prewarm_status") if telem else None
                if (
                    isinstance(pw_cur, PrewarmProgressSnapshot)
                    and pw_cur.status in ("downloading", "loading")
                ):
                    acc_tag = updated.active_accelerator or updated.accelerator
                    self._record_deploy_event(
                        ep.id,
                        f"算力引擎就绪 ({acc_tag}), 后台预热进行中",
                    )
                else:
                    self._record_deploy_event(
                        ep.id,
                        f"算力引擎就绪 ({updated.active_accelerator or updated.accelerator})",
                        stage="ready",
                        detail="算力引擎已就绪",
                    )
                self._emit_state_change(updated)
                self._ensure_prewarm_watcher(updated)
            new_used = updated.daily_estimated_cu
        except BaseException as exc:
            await self._delete_worker_token(ep.id)
            if provider_rt_id is not None:
                stopped, stop_err = await self._stop_and_verify_runtime(
                    provider,
                    ep,
                    provider_rt_id,
                    session_name,
                    job_id=f"ep-{ep.id}-rollback",
                )
                is_clean_abort = isinstance(exc, EndpointError) and exc.error_code in (
                    "HUNT_CANCELLED",
                    "GPU_KILL_SWITCH_ACTIVE",
                )
                # Unified single-tx settlement prevents double-billing min_startup + elapsed (N-03)
                if stopped:
                    err_ep = await self.storage.atomic_settle_endpoint_lifecycle(
                        ep.id,
                        lease_epoch=reserved_ep.lease_epoch,
                        rate_per_hr=rate,
                        min_cu=0.0,
                        target_state="sleeping" if is_clean_abort else "error",
                        clear_runtime=True,
                        last_error=_sanitize_error_text(
                            exc.message
                            if is_clean_abort
                            else f"bootstrap_failed_rolled_back: {exc!r}"
                        ),
                    )
                    self._emit_state_change(err_ep)
                else:
                    # Fail closed: settle max(min_startup, elapsed) once, preserve runtime & freeze
                    err_ep = await self.storage.atomic_settle_endpoint_lifecycle(
                        ep.id,
                        lease_epoch=reserved_ep.lease_epoch,
                        rate_per_hr=rate,
                        min_cu=active_tier_min_cu,
                        target_state="error",
                        clear_runtime=False,
                        provider_runtime_id=provider_rt_id,
                        session_name=session_name,
                        last_error=_sanitize_error_text(
                            f"CLEANUP_UNKNOWN: wake failed ({exc!r}); "
                            f"rollback failed ({stop_err})"
                        ),
                    )
                    self._emit_state_change(err_ep)
                    await self.storage.update_account_status(
                        ep.account_id,
                        status=AccountStatus.FROZEN,
                        frozen_provider_mode=self._current_provider_mode(),
                    )
            else:
                # create_runtime itself failed/cancelled; perform bounded verification and
                # fail closed (never assume absence on empty lists — R-03).
                if isinstance(exc, PreCreateValidationError) or (
                    isinstance(exc, ProviderCapacityError) and exc.confirmed_no_runtime
                ) or (
                    isinstance(exc, EndpointError)
                    and exc.error_code
                    in (
                        "BUDGET_EXCEEDED",
                        "MONTHLY_BUDGET_EXCEEDED",
                        "GPU_KILL_SWITCH_ACTIVE",
                        "ACCOUNT_NOT_ACTIVE",
                    )
                    and not tried_any_tier
                ):
                    confirmed_absent = True
                    matched_rt_id = None
                    stop_err = None
                elif isinstance(exc, asyncio.CancelledError):
                    confirmed_absent = False
                    matched_rt_id = None
                    stop_err = "create_runtime cancelled before completion; outcome unconfirmed"
                else:
                    confirmed_absent, matched_rt_id, stop_err = (
                        await self._verify_absent_or_stop_unknown_session(
                            provider,
                            ep,
                            session_name,
                            job_id=f"ep-{ep_hash}-rollback",
                        )
                    )

                if confirmed_absent:
                    is_cancelled_pre = bool(cancel_event is not None and cancel_event.is_set())
                    settle_as_sleeping = is_cancelled_pre or (
                        isinstance(exc, ProviderCapacityError)
                        and exc.confirmed_no_runtime
                        and exc.entitlement_rejected
                    )
                    err_ep = await self.storage.atomic_settle_endpoint_lifecycle(
                        ep.id,
                        lease_epoch=reserved_ep.lease_epoch,
                        rate_per_hr=0.0,
                        min_cu=0.0,
                        target_state="sleeping" if settle_as_sleeping else "error",
                        clear_runtime=True,
                        last_error=_sanitize_error_text(
                            "GPU wake cancelled" if is_cancelled_pre else repr(exc)
                        ),
                    )
                    self._emit_state_change(err_ep)
                else:
                    err_ep = await self.storage.atomic_settle_endpoint_lifecycle(
                        ep.id,
                        lease_epoch=reserved_ep.lease_epoch,
                        rate_per_hr=rate,
                        min_cu=active_tier_min_cu,
                        target_state="error",
                        clear_runtime=False,
                        provider_runtime_id=matched_rt_id,
                        session_name=session_name,
                        last_error=_sanitize_error_text(
                            f"CLEANUP_UNKNOWN: create failed ({exc!r}); "
                            f"verification/rollback failed ({stop_err})"
                        ),
                    )
                    self._emit_state_change(err_ep)
                    await self.storage.update_account_status(
                        ep.account_id,
                        status=AccountStatus.FROZEN,
                        frozen_provider_mode=self._current_provider_mode(),
                    )
            if not isinstance(exc, Exception):
                raise
            if isinstance(exc, EndpointError):
                raise
            raise EndpointError(
                "ENDPOINT_WAKE_FAILED",
                f"Failed to warm endpoint '{ep.id}': {exc}",
                status_code=502,
            ) from exc

        if updated.state == "stopping":
            # Monthly CU cap was exceeded atomically INSIDE finalize before publishing 'warm'
            # (P2-01): sleep runtime immediately and return 422 MONTHLY_BUDGET_EXCEEDED.
            await self._sleep_unlocked(updated, now_ts=now, pause_reason="monthly_budget")
            _, m_used, m_cap = await self.storage.is_account_monthly_budget_exhausted(
                ep.account_id, now_ts=now
            )
            raise EndpointError(
                "MONTHLY_BUDGET_EXCEEDED",
                f"Account '{ep.account_id}' cold-start exceeded monthly CU cap "
                f"({m_used:.4f}/{m_cap or 0.0:.2f}); runtime has been put to sleep",
                status_code=422,
            )
        if new_used > updated.max_daily_cu:
            await self._sleep_unlocked(updated, now_ts=now, pause_reason="daily_budget")
            raise EndpointError(
                "BUDGET_EXCEEDED",
                f"Endpoint '{ep.id}' startup exceeded daily CU cap "
                f"({new_used:.4f}/{updated.max_daily_cu:.2f}); runtime has been put to sleep",
                status_code=422,
            )
        # Re-verify account-level monthly cap after actual cold-start CU is settled (R-01 P1-C)
        monthly_over, m_used, m_cap = await self.storage.is_account_monthly_budget_exhausted(
            ep.account_id, now_ts=now
        )
        if monthly_over and m_cap is not None:
            await self._sleep_unlocked(updated, now_ts=now, pause_reason="monthly_budget")
            raise EndpointError(
                "MONTHLY_BUDGET_EXCEEDED",
                f"Endpoint '{ep.id}' startup exceeded account monthly CU cap "
                f"({m_used:.4f}/{m_cap:.2f}); runtime has been put to sleep",
                status_code=422,
            )
        return updated

    async def _activate_always_on_after_wake(
        self, woken: ModelEndpointRecord
    ) -> ModelEndpointRecord:
        if woken.lifecycle_mode == "always_on" and woken.state == "warm":
            resumed = await self.storage.update_endpoint_always_on_state(
                woken.id,
                keep_warm_active=True,
                clear_pause_reason=True,
                rewake_attempts=0,
                clear_next_rewake_at=True,
            )
            if resumed is not None:
                self._emit_state_change(resumed)
                return resumed
        return woken

    async def wake(
        self, endpoint_id: str, *, allow_hunt: bool = True, wait: bool = True
    ) -> ModelEndpointRecord:
        """Ensure endpoint runtime is warm (wait=True) or reserve and launch async (wait=False)."""
        self._circuit_breaker_cooldown_until.pop(endpoint_id, None)
        self._adopted_manual_rearm.discard(endpoint_id)
        if not wait:
            existing_task = self._async_wake_tasks.get(endpoint_id)
            if existing_task is not None and not existing_task.done():
                cur = await self.storage.get_endpoint(endpoint_id)
                if cur is not None:
                    return cur
            if self._lock_for(endpoint_id).locked():
                cur = await self.storage.get_endpoint(endpoint_id)
                if cur is not None and cur.state in ("warm", "hunting", "warming"):
                    return cur
            async with self._bounded_lock_for(endpoint_id, timeout_seconds=5.0):
                ep = await self.storage.get_endpoint(endpoint_id)
                if ep is None:
                    raise EndpointError(
                        "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                    )
                if ep.state == "hunting":
                    return ep
                if ep.state == "warming":
                    live_task = self._async_wake_tasks.get(endpoint_id)
                    if live_task is not None and not live_task.done():
                        return ep
                (
                    reserved_ep,
                    already_settled,
                    session_name,
                    req_job_id,
                    ladder,
                    provider,
                    caps,
                    min_startup_cu,
                ) = await self._reserve_wake_unlocked(ep)
                if already_settled:
                    return await self._activate_always_on_after_wake(reserved_ep)
                self._pre_alloc_leases[endpoint_id] = reserved_ep.lease_epoch
                self._emit_state_change(reserved_ep)
                eng_label = _engine_display_name(reserved_ep)
                self._record_deploy_event(
                    endpoint_id,
                    f"已发起后台抢卡与冷启动 ({eng_label})...",
                    stage="allocating",
                    detail=f"正在按阶梯探测可用 GPU ({eng_label})...",
                )
                cancel_ev = asyncio.Event()
                self._wake_cancel[endpoint_id] = cancel_ev
                pre_reserved = (
                    reserved_ep,
                    session_name,
                    req_job_id,
                    ladder,
                    provider,
                    caps,
                    min_startup_cu,
                )

                async def _bg_wake_runner() -> None:
                    try:
                        async with self._lock_for(endpoint_id):
                            fresh = await self.storage.get_endpoint(endpoint_id)
                            if (
                                fresh is None
                                or fresh.lease_epoch != reserved_ep.lease_epoch
                                or fresh.state != "warming"
                            ):
                                pre_ep = self._pre_alloc_leases.get(endpoint_id)
                                if pre_ep == reserved_ep.lease_epoch:
                                    self._pre_alloc_leases.pop(endpoint_id, None)
                                return
                            if cancel_ev.is_set():
                                self._pre_alloc_leases.pop(endpoint_id, None)
                                cancelled_ep = await self.storage.atomic_settle_endpoint_lifecycle(
                                    endpoint_id,
                                    lease_epoch=reserved_ep.lease_epoch,
                                    rate_per_hr=0.0,
                                    min_cu=0.0,
                                    target_state="sleeping",
                                    clear_runtime=True,
                                    last_error="GPU wake cancelled",
                                )
                                self._emit_state_change(cancelled_ep)
                                return
                            woken = await self._wake_unlocked(
                                fresh,
                                allow_hunt=allow_hunt,
                                cancel_event=cancel_ev,
                                pre_reserved=pre_reserved,
                            )
                            await self._activate_always_on_after_wake(woken)
                    except EndpointError as exc:
                        logger.info(
                            "Async wake for endpoint %s finished with %s: %s",
                            endpoint_id,
                            exc.error_code,
                            exc.message,
                        )
                    except asyncio.CancelledError:
                        if self._pre_alloc_leases.get(endpoint_id) == reserved_ep.lease_epoch:
                            self._pre_alloc_leases.pop(endpoint_id, None)
                            with suppress(Exception):
                                await asyncio.shield(
                                    self.storage.atomic_settle_endpoint_lifecycle(
                                        endpoint_id,
                                        lease_epoch=reserved_ep.lease_epoch,
                                        rate_per_hr=0.0,
                                        min_cu=0.0,
                                        target_state="sleeping",
                                        clear_runtime=True,
                                        last_error="GPU wake cancelled",
                                    )
                                )
                        return
                    except Exception as exc:
                        logger.warning("Async wake for endpoint %s failed: %s", endpoint_id, exc)
                    finally:
                        if self._pre_alloc_leases.get(endpoint_id) == reserved_ep.lease_epoch:
                            self._pre_alloc_leases.pop(endpoint_id, None)
                        cur_task = asyncio.current_task()
                        if self._async_wake_tasks.get(endpoint_id) is cur_task:
                            self._async_wake_tasks.pop(endpoint_id, None)
                        if self._wake_cancel.get(endpoint_id) is cancel_ev:
                            self._wake_cancel.pop(endpoint_id, None)

                task = asyncio.create_task(_bg_wake_runner())
                self._async_wake_tasks[endpoint_id] = task
                self._bg_tasks.add(task)
                task.add_done_callback(self._bg_tasks.discard)
                return reserved_ep

        async with self._lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            woken = await self._wake_unlocked(ep, allow_hunt=allow_hunt)
            return await self._activate_always_on_after_wake(woken)

    async def _await_with_cancel(
        self,
        coro: Awaitable[Any],
        cancel_event: asyncio.Event | None,
    ) -> Any:
        if cancel_event is None:
            return await coro
        if cancel_event.is_set():
            close = getattr(coro, "close", None)
            if callable(close):
                close()
            raise EndpointError(
                "HUNT_CANCELLED",
                "GPU wake cancelled during worker bootstrap; releasing runtime",
                status_code=409,
            )
        op_task: asyncio.Task[Any] = asyncio.ensure_future(coro)
        cancel_task = asyncio.create_task(cancel_event.wait())
        try:
            done, _ = await asyncio.wait(
                {op_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if cancel_task in done and not op_task.done():
                op_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await op_task
                raise EndpointError(
                    "HUNT_CANCELLED",
                    "GPU wake cancelled during worker bootstrap; releasing runtime",
                    status_code=409,
                )
            return op_task.result()
        finally:
            if not cancel_task.done():
                cancel_task.cancel()
                with suppress(asyncio.CancelledError):
                    await cancel_task

    async def _bootstrap_remote_worker(
        self,
        provider: ComputeProvider,
        ep: ModelEndpointRecord,
        session_name: str,
        worker_token: str,
        job_id: str,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        eng_label = _engine_display_name(ep)
        with tempfile.TemporaryDirectory(prefix="boats-ep-") as tmp:
            tmp_dir = Path(tmp)
            tok_file = tmp_dir / "token"
            tok_file.write_text(worker_token, encoding="utf-8")
            os.chmod(tok_file, 0o600)
            up_tok = await self._await_with_cancel(
                provider.upload(
                    ep.account_id,
                    session_name,
                    tok_file,
                    f"{_REMOTE_CONTENT_DIR}/.gpuboats_ep_token",
                    job_id=job_id,
                ),
                cancel_event,
            )
            if up_tok.returncode != 0:
                raise RuntimeError(f"Failed to upload worker token (rc={up_tok.returncode})")
            worker_file = tmp_dir / "worker.py"
            pw_preset: dict[str, Any] | None = None
            pw_load_vram = False
            resolved_eng = _resolve_endpoint_engine(ep)
            if ep.capability == "image" or resolved_eng == "comfyui":
                eng_cfg = ep.engine_config or {}
                raw_pw_id = eng_cfg.get("prewarm_model_id")
                pw_id = str(raw_pw_id).strip().lower() if isinstance(raw_pw_id, str) else ""
                if pw_id:
                    pw_spec = await self.resolve_media_preset(pw_id)
                    if pw_spec is not None:
                        eff_acc = _effective_accelerator(ep)
                        fit, _reason = evaluate_preset_accelerator_fit(pw_spec, eff_acc)
                        if fit != "incompatible":
                            pw_preset = serialize_image_preset(pw_spec, accelerator=eff_acc)
                            pw_load_vram = bool(eng_cfg.get("prewarm_load_vram", False))
            worker_file.write_text(
                _build_remote_worker_script(
                    ep,
                    prewarm_preset=pw_preset,
                    prewarm_load_vram=pw_load_vram,
                ),
                encoding="utf-8",
            )
            up_worker = await self._await_with_cancel(
                provider.upload(
                    ep.account_id,
                    session_name,
                    worker_file,
                    f"{_REMOTE_CONTENT_DIR}/gpuboats_ep_worker.py",
                    job_id=job_id,
                ),
                cancel_event,
            )
            if up_worker.returncode != 0:
                raise RuntimeError(f"Failed to upload worker script (rc={up_worker.returncode})")
            is_llama = resolved_eng == "llamacpp"
            is_comfy = resolved_eng == "comfyui"
            boot_deadline_s = 1080 if is_llama else (900 if is_comfy else 660)
            exec_timeout_s = 1140 if is_llama else (960 if is_comfy else 720)
            launcher = tmp_dir / "start.py"
            launcher.write_text(
                "import json, os, pathlib, signal, subprocess, sys, time, urllib.request\n"
                "base = pathlib.Path(\n"
                f"    os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r}\n"
                ")\n"
                "tok_file = base / '.gpuboats_ep_token'\n"
                "os.chmod(tok_file, 0o600)\n"
                "worker_tok = tok_file.read_text(encoding='utf-8').strip()\n"
                "log_path = base / 'gpuboats_ep_worker.log'\n"
                "pid_path = base / '.gpuboats_ep_worker.pid'\n"
                "meta_path = base / '.gpuboats_ep_worker.meta.json'\n"
                "eng_meta_path = base / '.gpuboats_ep_engine.meta.json'\n"
                "worker_py = str(base / 'gpuboats_ep_worker.py')\n"
                "def _pid_alive(p):\n"
                "    try:\n"
                "        wpid, _ = os.waitpid(p, os.WNOHANG)\n"
                "        if wpid == p:\n"
                "            return False\n"
                "    except OSError:\n"
                "        pass\n"
                "    try:\n"
                "        st = pathlib.Path(f'/proc/{p}/stat').read_text(encoding='utf-8')\n"
                "        rp = st.rfind(')')\n"
                "        if rp >= 0:\n"
                "            fields = st[rp + 2:].split()\n"
                "            if fields and fields[0] in ('Z', 'X', 'x'):\n"
                "                return False\n"
                "    except FileNotFoundError:\n"
                "        if pathlib.Path('/proc').is_dir():\n"
                "            return False\n"
                "    except OSError:\n"
                "        pass\n"
                "    try:\n"
                "        os.kill(p, 0)\n"
                "        return True\n"
                "    except ProcessLookupError:\n"
                "        return False\n"
                "    except PermissionError:\n"
                "        return True\n"
                "def _proc_matches_worker(p):\n"
                "    try:\n"
                "        cmd = pathlib.Path(f'/proc/{p}/cmdline').read_bytes()\n"
                "        parts = [\n"
                "            s.decode('utf-8', errors='ignore')\n"
                "            for s in cmd.split(b'\\x00') if s\n"
                "        ]\n"
                "        return any(\n"
                "            os.path.basename(a) == 'gpuboats_ep_worker.py' for a in parts\n"
                "        )\n"
                "    except OSError:\n"
                "        return False\n"
                "def _proc_start_ticks(p):\n"
                "    try:\n"
                "        st = pathlib.Path(f'/proc/{p}/stat').read_text(encoding='utf-8')\n"
                "        rp = st.rfind(')')\n"
                "        if rp >= 0:\n"
                "            fields = st[rp + 2:].split()\n"
                "            if len(fields) > 19:\n"
                "                return fields[19]\n"
                "    except OSError:\n"
                "        pass\n"
                "    return None\n"
                "existing_pid = None\n"
                "if pid_path.exists():\n"
                "    try:\n"
                "        cand = int(pid_path.read_text(encoding='utf-8').strip())\n"
                "        if cand > 1 and _pid_alive(cand) and _proc_matches_worker(cand):\n"
                "            existing_pid = cand\n"
                "    except Exception:\n"
                "        existing_pid = None\n"
                "spawned_pid = None\n"
                "spawned_ticks = None\n"
                "if existing_pid is None:\n"
                "    eng_meta_path.unlink(missing_ok=True)\n"
                "    env = dict(os.environ)\n"
                "    env['PYTHONSAFEPATH'] = '1'\n"
                "    _spawn_code = (\n"
                "        'import json, os, pathlib, subprocess, sys\\n'\n"
                "        'logf = open(sys.argv[2], \"ab\")\\n'\n"
                "        'p = subprocess.Popen([sys.executable, \"-u\", sys.argv[1]], '\n"
                "        'stdin=subprocess.DEVNULL, stdout=logf, '\n"
                "        'stderr=subprocess.STDOUT, start_new_session=True, cwd=sys.argv[3])\\n'\n"
                "        'ticks = None\\n'\n"
                "        'try:\\n'\n"
                "        '    st = pathlib.Path(f\"/proc/{p.pid}/stat\").read_text(\"utf-8\")\\n'\n"
                "        '    rp = st.rfind(\")\")\\n'\n"
                "        '    if rp >= 0:\\n'\n"
                "        '        fs = st[rp + 2:].split()\\n'\n"
                "        '        if len(fs) > 19: ticks = fs[19]\\n'\n"
                "        'except OSError:\\n'\n"
                "        '    pass\\n'\n"
                "        'try:\\n'\n"
                "        '    pg = os.getpgid(p.pid)\\n'\n"
                "        'except OSError:\\n'\n"
                "        '    pg = p.pid\\n'\n"
                "        'print(json.dumps({\"pid\": p.pid, \"pgid\": pg, '\n"
                "        '\"start_ticks\": ticks}), flush=True)\\n'\n"
                "    )\n"
                "    _hres = subprocess.run(\n"
                "        [\n"
                "            sys.executable, '-c', _spawn_code,\n"
                "            worker_py, str(log_path), str(base),\n"
                "        ],\n"
                "        capture_output=True,\n"
                "        text=True,\n"
                "        check=True,\n"
                "        env=env,\n"
                "    )\n"
                "    _info = json.loads(_hres.stdout.strip().splitlines()[-1])\n"
                "    spawned_pid = int(_info['pid'])\n"
                "    spawned_ticks = _info.get('start_ticks')\n"
                "    pid_path.write_text(str(spawned_pid), encoding='utf-8')\n"
                "    meta_obj = {\n"
                "        'pid': spawned_pid,\n"
                "        'pgid': int(_info.get('pgid') or spawned_pid),\n"
                f"        'endpoint_id': {ep.id!r},\n"
                f"        'lease_epoch': {ep.lease_epoch!r},\n"
                f"        'worker_port': {ep.worker_port!r},\n"
                "        'worker_py': worker_py,\n"
                "        'start_ticks': spawned_ticks,\n"
                "    }\n"
                "    meta_tmp = base / '.gpuboats_ep_worker.meta.json.tmp'\n"
                "    mfd = os.open(meta_tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)\n"
                "    with os.fdopen(mfd, 'w', encoding='utf-8') as mfp:\n"
                "        json.dump(meta_obj, mfp)\n"
                "    os.replace(meta_tmp, meta_path)\n"
                "def _dump_log():\n"
                "    try:\n"
                "        if log_path.exists():\n"
                "            txt = log_path.read_text(\n"
                "                encoding='utf-8', errors='replace')[-2000:]\n"
                "            if txt.strip():\n"
                "                print(txt, file=sys.stderr)\n"
                "    except Exception:\n"
                "        pass\n"
                "t0 = time.monotonic()\n"
                "last_beat = t0\n"
                f"deadline = t0 + {boot_deadline_s}\n"
                "while time.monotonic() < deadline:\n"
                "    if spawned_pid is not None:\n"
                "        _alive_now = _pid_alive(spawned_pid)\n"
                "        _ticks_now = _proc_start_ticks(spawned_pid) if _alive_now else None\n"
                "        if (not _alive_now) or (\n"
                "            spawned_ticks is not None and _ticks_now != spawned_ticks\n"
                "        ):\n"
                "            print('WORKER_EXITED:1', file=sys.stderr)\n"
                "            _dump_log()\n"
                "            raise SystemExit(1)\n"
                "    elif existing_pid is not None and not _pid_alive(existing_pid):\n"
                "        print('WORKER_EXITED:1', file=sys.stderr)\n"
                "        _dump_log()\n"
                "        raise SystemExit(1)\n"
                "    now_m = time.monotonic()\n"
                "    if now_m - last_beat >= 15:\n"
                "        print(f'WAITING:{int(now_m - t0)}s', flush=True)\n"
                "        last_beat = now_m\n"
                "    try:\n"
                f"        req = urllib.request.Request('http://127.0.0.1:{ep.worker_port}/healthz',"
                " headers={'X-Worker-Token': worker_tok})\n"
                "        with urllib.request.urlopen(req, timeout=2) as r:\n"
                "            if r.status == 200:\n"
                "                body_txt = r.read().decode('utf-8', errors='replace')[:16384]\n"
                "                print('WORKER_READY:' + body_txt, flush=True)\n"
                "                raise SystemExit(0)\n"
                "    except Exception:\n"
                "        time.sleep(1)\n"
                "if spawned_pid is not None and _pid_alive(spawned_pid) and (\n"
                "    spawned_ticks is None or _proc_start_ticks(spawned_pid) == spawned_ticks\n"
                ") and _proc_matches_worker(spawned_pid):\n"
                "    try:\n"
                "        os.killpg(os.getpgid(spawned_pid), signal.SIGTERM)\n"
                "    except Exception:\n"
                "        try:\n"
                "            os.kill(spawned_pid, signal.SIGTERM)\n"
                "        except Exception:\n"
                "            pass\n"
                f"print('WORKER_TIMEOUT:{boot_deadline_s}s', file=sys.stderr)\n"
                "_dump_log()\n"
                "raise SystemExit(1)\n",
                encoding="utf-8",
            )
            max_boot_attempts = 3
            res = None
            for attempt in range(1, max_boot_attempts + 1):
                if attempt > 1:
                    self._record_deploy_event(
                        ep.id,
                        f"远端 {eng_label} 启动第 {attempt}/{max_boot_attempts} 次重连...",
                        stage="bootstrapping",
                    )
                res = await self._await_with_cancel(
                    provider.execute_script(
                        ep.account_id,
                        session_name,
                        launcher,
                        job_id=job_id,
                        timeout_seconds=exec_timeout_s,
                    ),
                    cancel_event,
                )
                if res.returncode == 0:
                    break
                err_txt = res.stderr or ""
                out_txt = res.stdout or ""
                is_transient_ws_drop = (
                    not res.cancelled
                    and (
                        "Connection was lost." in err_txt
                        or "Kernel restarting before the code finished." in err_txt
                    )
                    and "WORKER_READY:" not in out_txt
                    and "WORKER_EXITED:" not in err_txt
                )
                if is_transient_ws_drop and attempt < max_boot_attempts:
                    logger.warning(
                        "Transient Colab WebSocket drop during bootstrap attempt %d/%d "
                        "for endpoint %s; retrying in 3s",
                        attempt,
                        max_boot_attempts,
                        ep.id,
                    )
                    if cancel_event is not None:
                        try:
                            await asyncio.wait_for(cancel_event.wait(), timeout=3.0)
                            raise EndpointError(
                                "HUNT_CANCELLED",
                                "GPU wake cancelled during worker bootstrap; releasing runtime",
                                status_code=409,
                            )
                        except TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(3.0)
                    continue
                break
            assert res is not None
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or "").strip()[-2000:]
                suffix = f": {detail}" if detail else ""
                self._record_deploy_event(
                    ep.id,
                    f"远端 {eng_label} Worker 启动失败 (exit={res.returncode})",
                    stage="error",
                )
                raise RuntimeError(f"Remote worker bootstrap exited {res.returncode}{suffix}")
            for out_line in (res.stdout or "").splitlines():
                if out_line.startswith("WORKER_READY:"):
                    raw_ready = out_line[len("WORKER_READY:") :].strip()
                    try:
                        parsed_ready = json.loads(raw_ready)
                        if isinstance(parsed_ready, dict):
                            self._ingest_worker_healthz(ep, parsed_ready)
                    except json.JSONDecodeError:
                        pass
                    break
            self._record_deploy_event(
                ep.id,
                f"远端 {eng_label} Worker /healthz 校验通过",
            )

    @staticmethod
    def _is_peer_eligible_for_abuse_halt(ep: ModelEndpointRecord) -> bool:
        """True only for hunting, non-adopted pre-alloc warming, or queued self-healing peers."""
        if ep.state == "hunting":
            return True
        if ep.state == "warming" and not ep.adopted_external and not ep.provider_runtime_id:
            return True
        return bool(
            ep.state in ("sleeping", "error")
            and (ep.keep_warm_active or ep.next_rewake_at is not None)
        )

    async def _settle_peer_for_abuse_halt(
        self, peer_id: str, *, reason_msg: str, bounded_timeout: float | None
    ) -> bool:
        """Revalidate eligibility under peer lock and durably halt hunting/self-healing."""
        lock_ctx = (
            self._bounded_lock_for(peer_id, timeout_seconds=bounded_timeout)
            if bounded_timeout is not None
            else self._lock_for(peer_id)
        )
        try:
            async with lock_ctx:
                fresh = await self.storage.get_endpoint(peer_id)
                if fresh is None or not self._is_peer_eligible_for_abuse_halt(fresh):
                    return True
                await self._cancel_hunting_task(fresh.id)
                if fresh.lifecycle_mode == "always_on":
                    await self.storage.update_endpoint_always_on_state(
                        fresh.id,
                        keep_warm_active=False,
                        pause_reason="anti_abuse_guard",
                        rewake_attempts=0,
                        clear_next_rewake_at=True,
                    )
                else:
                    await self.storage.update_endpoint_config(
                        fresh.id, pause_reason="anti_abuse_guard"
                    )
                if fresh.state == "hunting" or (
                    fresh.state in ("warming", "error")
                    and not fresh.adopted_external
                    and not fresh.provider_runtime_id
                    and not fresh.session_name
                ):
                    stopped = await self.storage.update_endpoint_state(
                        fresh.id,
                        state="sleeping",
                        clear_runtime=True,
                        clear_hunting=True,
                        last_error=reason_msg,
                    )
                    self._emit_state_change(stopped)
                else:
                    refreshed = await self.storage.get_endpoint(fresh.id)
                    self._emit_state_change(refreshed)
                return True
        except EndpointError:
            return False

    async def _halt_account_hunting_on_abuse(
        self, account_id: str, *, origin_endpoint_id: str, reason_msg: str
    ) -> None:
        """Immediately halt all other hunting/self-healing endpoints on the same account."""
        self._account_abuse_halted_at[account_id] = now_ms()
        # Durably pause idle/error self-healing peers immediately in a single SQLite tx so
        # no queued self-heal can slip through even under lock contention.
        idle_paused = await self.storage.atomic_pause_idle_peers_for_abuse(
            account_id, exclude_endpoint_id=origin_endpoint_id, reason_msg=reason_msg
        )
        for p_rec in idle_paused:
            self._emit_state_change(p_rec)

        peers = await self.storage.list_account_endpoints_for_halt(account_id)
        for peer in peers:
            if peer.id == origin_endpoint_id or not self._is_peer_eligible_for_abuse_halt(peer):
                continue
            if peer.state == "hunting" or (
                peer.state == "warming"
                and not peer.adopted_external
                and not peer.provider_runtime_id
            ):
                w_ev = self._wake_cancel.get(peer.id)
                if w_ev is not None:
                    w_ev.set()
                h_ev = self._hunting_cancel.get(peer.id)
                if h_ev is not None:
                    h_ev.set()

        for peer in peers:
            if peer.id == origin_endpoint_id or not self._is_peer_eligible_for_abuse_halt(peer):
                continue
            settled = await self._settle_peer_for_abuse_halt(
                peer.id, reason_msg=reason_msg, bounded_timeout=2.0
            )
            if not settled:
                # Peer lock was held >2s (e.g. mid-probe): schedule guaranteed deferred settlement
                # instead of silently dropping the halt.
                async def _deferred_halt(pid: str = peer.id) -> None:
                    with suppress(Exception):
                        await self._settle_peer_for_abuse_halt(
                            pid, reason_msg=reason_msg, bounded_timeout=None
                        )

                task = asyncio.create_task(_deferred_halt())
                self._bg_tasks.add(task)
                task.add_done_callback(self._bg_tasks.discard)

    async def _evaluate_adopted_hardware_fit(
        self,
        ep: ModelEndpointRecord,
        accelerator: str,
        high_mem: bool,
        *,
        allow_hf_fetch: bool = True,
        usable_vram_gb: float | None = None,
        host_ram_gb: float | None = None,
    ) -> tuple[bool, int | None, str | None]:
        """Check whether an adopted remote GPU can run ep and return safe max_model_len."""
        acc = accelerator.strip().upper()
        if ep.capability == "image":
            if acc not in _ADOPTABLE_GPU_ACCELERATORS:
                return (
                    False,
                    None,
                    f"Image Studio (ComfyUI) requires a supported CUDA GPU "
                    f"(T4/L4/G4/A100/H100), not '{acc}'",
                )
            return (True, None, None)

        if acc not in (_ADOPTABLE_GPU_ACCELERATORS | {"CPU"}):
            return (
                False,
                None,
                f"Accelerator '{acc}' is not supported for '{ep.capability}' endpoint adoption",
            )

        eng_cfg = ep.engine_config or {}
        tier_caps = eng_cfg.get("tier_max_model_lens")
        if usable_vram_gb is None and isinstance(tier_caps, dict) and acc in tier_caps:
            try:
                cap_val = int(tier_caps[acc])
            except (TypeError, ValueError):
                cap_val = 0
            if cap_val > 0:
                eff = min(ep.max_model_len, cap_val) if ep.max_model_len else cap_val
                return (True, eff, None)

        fetch_hf = allow_hf_fetch and self._current_provider_mode() != "mock"
        try:
            # Evaluate at the endpoint's target max_model_len first so capable GPUs with
            # lean KV settings (e.g. L4 + parallel_slots=1 + kv_cache_type=q8_0) unlock
            # full 128K context instead of falling back to the 32K default; only retry
            # with a clamped context (Strategy 2A) when target max_model_len triggers a blocker.
            def _make_pf_req(ctx_target: int | None) -> EndpointPreflightRequest:
                return EndpointPreflightRequest(
                    model_name=ep.model_name,
                    model_revision=ep.model_revision,
                    model_file=ep.model_file,
                    capability=ep.capability,
                    accelerator=acc,
                    high_mem=high_mem,
                    quantization=cast(EndpointQuantization, ep.quantization),
                    engine=ep.engine,
                    max_model_len=ctx_target,
                    usable_vram_gb=usable_vram_gb,
                    host_ram_gb=host_ram_gb,
                    engine_config=eng_cfg or None,
                    fetch_hf=fetch_hf,
                )

            pf = await preflight_endpoint_model(_make_pf_req(ep.max_model_len))
            if ep.max_model_len is not None and (pf.status == "incompatible" or pf.blockers):
                fallback_ctx = (
                    pf.recommended_max_model_len
                    if pf.recommended_max_model_len is not None
                    and 0 < pf.recommended_max_model_len < ep.max_model_len
                    else None
                )
                pf = await preflight_endpoint_model(_make_pf_req(fallback_ctx))
        except Exception as exc:
            logger.warning("Preflight during adopt fit check failed for %s: %s", ep.id, exc)
            pf = None

        exp_bytes = eng_cfg.get("expected_size_bytes")
        usable_gb = (
            float(usable_vram_gb)
            if usable_vram_gb is not None
            else _USABLE_VRAM_GB.get(acc, 15.0 if acc == "T4" else 16.0)
        )
        has_exp_bytes = isinstance(exp_bytes, (int, float)) and exp_bytes > 0
        if has_exp_bytes:
            size_gb = float(exp_bytes) / (1024.0**3)
            # Account for host-RAM PLE tables on qwen4 models (~0.62x GPU footprint)
            is_qwen4 = "qwen4" in ep.model_name.lower() or "qwen4" in (ep.model_file or "").lower()
            eff_weight_gb = size_gb * (0.62 if is_qwen4 else 1.0)
            if eff_weight_gb + 1.5 > usable_gb:
                return (
                    False,
                    None,
                    f"Model weights (~{eff_weight_gb:.1f} GiB) exceed {acc} usable VRAM "
                    f"({usable_gb:.1f} GiB)",
                )

        rec_len: int | None = None
        if pf is not None:
            if pf.status == "incompatible" or pf.blockers:
                msg = (
                    pf.blockers[0].message
                    if pf.blockers
                    else f"{acc} GPU VRAM is insufficient for '{ep.model_name}'"
                )
                return (False, None, msg)
            rec_len = pf.recommended_max_model_len
            if rec_len is not None and ep.max_model_len is not None:
                rec_len = min(rec_len, ep.max_model_len)
            has_pf_fit = pf.estimated_total_vram_gb is not None
            if has_pf_fit and (not fetch_hf or pf.hf_reachable):
                return (True, rec_len or ep.max_model_len, None)

        if has_exp_bytes:
            return (True, rec_len or ep.max_model_len, None)

        # Fail closed when neither preflight nor persisted model size can verify VRAM fit.
        return (
            False,
            None,
            f"Unable to verify VRAM fit for '{ep.model_name}' on {acc}: "
            "model metadata preflight unavailable and expected_size_bytes is unknown",
        )

    async def list_remote_sessions(
        self, account_id: str, *, endpoint_id: str | None = None
    ) -> list[RemoteSessionInfo]:
        """Read-only listing of active remote sessions with binding & VRAM compatibility info."""
        acc = await self.storage.get_account(account_id)
        if acc is None:
            raise EndpointError(
                "ACCOUNT_NOT_FOUND", f"Account '{account_id}' not found", status_code=404
            )
        provider = self.providers.get(acc.provider)
        caps = provider.capabilities()
        if not (caps.supports_endpoints and caps.supports_session_list):
            raise EndpointError(
                "PROVIDER_ADOPTION_UNSUPPORTED",
                f"Provider '{acc.provider}' does not support remote session adoption",
                status_code=400,
            )
        ep: ModelEndpointRecord | None = None
        if endpoint_id:
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            if ep.account_id != account_id:
                raise EndpointError(
                    "ACCOUNT_MISMATCH",
                    f"Endpoint '{endpoint_id}' belongs to account '{ep.account_id}', "
                    f"not '{account_id}'",
                    status_code=400,
                )
        try:
            remote_sessions = await provider.list_sessions(account_id)
        except Exception as exc:
            raise EndpointError(
                "PROVIDER_CHECK_FAILED",
                f"Failed to query remote sessions: {_sanitize_error_text(str(exc))}",
                status_code=502,
            ) from exc

        (
            ep_rt_binds,
            job_rt_binds,
            ep_sess_binds,
            job_tok_binds,
            has_unresolved_pending,
        ) = await self.storage.list_account_ownership_snapshot(
            account_id, exclude_endpoint_id=endpoint_id
        )
        fit_cache: dict[tuple[str, bool, float | None], tuple[bool, int | None, str | None]] = {}
        spec_by_acc = {s.name.upper(): s for s in ACCELERATOR_SPECS}
        now_ts = now_ms()
        results: list[RemoteSessionInfo] = []
        for sess in remote_sessions:
            norm_acc = normalize_colab_hardware(sess.hardware)
            hm = is_colab_high_mem_shape(sess.shape)
            bound_ep = ep_rt_binds.get(sess.endpoint_id) or (
                ep_sess_binds.get(sess.local_name) if sess.local_name else None
            )
            bound_job = job_rt_binds.get(sess.endpoint_id) or (
                job_tok_binds.get(sess.local_name) if sess.local_name else None
            )
            ambiguous = sess.local_name is None and has_unresolved_pending
            is_bound = bound_ep is not None or bound_job is not None

            cached_hw = self._remote_hw_cache.get((account_id, sess.endpoint_id))
            if cached_hw is not None and (now_ts - cached_hw.probed_at) > 300_000:
                cached_hw = None
            live_gpu_name = cached_hw.gpu_name if cached_hw else None
            live_vram_total_mb = cached_hw.vram_total_mb if cached_hw else None
            live_vram_used_mb = cached_hw.vram_used_mb if cached_hw else None
            live_vram_free_mb = cached_hw.vram_free_mb if cached_hw else None
            live_ram_total_mb = cached_hw.system_ram_total_mb if cached_hw else None
            live_ram_avail_mb = cached_hw.system_ram_available_mb if cached_hw else None
            live_free_disk_gb = cached_hw.free_disk_gb if cached_hw else None

            if bound_ep is not None:
                telem = self._worker_telemetry.get(bound_ep[0])
                if isinstance(telem, dict):
                    gv = telem.get("gpu_vram")
                    if isinstance(gv, dict):
                        if isinstance(gv.get("gpu"), str) and gv["gpu"].strip():
                            live_gpu_name = gv["gpu"].strip()
                        if isinstance(gv.get("total_mb"), int) and gv["total_mb"] > 0:
                            live_vram_total_mb = gv["total_mb"]
                        if isinstance(gv.get("used_mb"), int) and gv["used_mb"] >= 0:
                            live_vram_used_mb = gv["used_mb"]
                        if (
                            live_vram_total_mb is not None
                            and live_vram_used_mb is not None
                            and live_vram_free_mb is None
                        ):
                            live_vram_free_mb = max(0, live_vram_total_mb - live_vram_used_mb)
                    if isinstance(telem.get("free_disk_gb"), (int, float)):
                        live_free_disk_gb = round(float(telem["free_disk_gb"]), 2)

            spec = spec_by_acc.get(norm_acc)
            est_vram_gb = (
                round(live_vram_total_mb / 1024.0, 1)
                if live_vram_total_mb is not None and live_vram_total_mb > 0
                else (spec.vram_gb if spec is not None else None)
            )
            usable_vram_gb = (
                cached_hw.usable_vram_gb
                if cached_hw is not None
                else (
                    round(max(1.0, (live_vram_total_mb / 1024.0) - 1.0), 1)
                    if live_vram_total_mb is not None and live_vram_total_mb > 0
                    else _USABLE_VRAM_GB.get(norm_acc)
                )
            )
            try:
                est_cu_hr: float | None = get_cu_rate_per_hour(norm_acc)
            except ValueError:
                est_cu_hr = None

            compatible: bool | None = None
            rec_len: int | None = None
            incompat_reason: str | None = None
            if ambiguous and not is_bound:
                incompat_reason = (
                    "Another runtime creation or cleanup is currently unresolved on this account; "
                    "wait for it to settle before adopting an unnamed session"
                )
            elif ep is not None and not is_bound:
                probed_vram_override = (
                    cached_hw.usable_vram_gb
                    if cached_hw is not None and cached_hw.probed_live
                    else None
                )
                probed_ram_override = (
                    cached_hw.host_ram_gb
                    if cached_hw is not None and cached_hw.probed_live
                    else None
                )
                cache_key = (norm_acc, hm, probed_vram_override)
                cached_fit = fit_cache.get(cache_key)
                if cached_fit is None:
                    cached_fit = await self._evaluate_adopted_hardware_fit(
                        ep,
                        norm_acc,
                        hm,
                        usable_vram_gb=probed_vram_override,
                        host_ram_gb=probed_ram_override,
                    )
                    fit_cache[cache_key] = cached_fit
                compatible, rec_len, incompat_reason = cached_fit
            adoptable = (not is_bound) and (not ambiguous) and (compatible is not False)
            results.append(
                RemoteSessionInfo(
                    endpoint_id=sess.endpoint_id,
                    local_name=sess.local_name,
                    hardware=sess.hardware,
                    accelerator=norm_acc,
                    shape=sess.shape,
                    high_mem=hm,
                    external=sess.local_name is None,
                    bound_endpoint_id=bound_ep[0] if bound_ep is not None else None,
                    bound_endpoint_name=bound_ep[1] if bound_ep is not None else None,
                    bound_job_id=bound_job,
                    adoptable=adoptable,
                    compatible=compatible,
                    recommended_max_model_len=rec_len,
                    incompatibility_reason=incompat_reason,
                    estimated_vram_gb=est_vram_gb,
                    usable_vram_gb=usable_vram_gb,
                    estimated_cu_per_hour=est_cu_hr,
                    live_gpu_name=live_gpu_name,
                    live_vram_total_mb=live_vram_total_mb,
                    live_vram_used_mb=live_vram_used_mb,
                    live_vram_free_mb=live_vram_free_mb,
                    live_system_ram_total_mb=live_ram_total_mb,
                    live_system_ram_available_mb=live_ram_avail_mb,
                    live_free_disk_gb=live_free_disk_gb,
                )
            )
        return results

    async def probe_remote_session_hardware(
        self,
        account_id: str,
        remote_endpoint_id: str,
    ) -> RemoteSessionHardwareProbeResponse:
        """Probe exact GPU model, VRAM, host RAM, and free disk on a live remote session.

        Uses zero POST /tun/m/assign calls. For unbound browser sessions, creates an ephemeral
        local alias, runs a read-only 1s hardware query, and deterministically detaches the alias
        (shutting down the temporary probe kernel) in `finally`.
        """
        cleaned_remote_id = remote_endpoint_id.strip()
        if not re.match(r"^[a-zA-Z0-9][a-zA-Z0-9_-]*-[a-zA-Z0-9-]+$", cleaned_remote_id):
            raise EndpointError(
                "INVALID_REQUEST",
                f"Invalid remote_endpoint_id '{remote_endpoint_id}'",
                status_code=400,
            )
        acc = await self.storage.get_account(account_id)
        if acc is None:
            raise EndpointError(
                "ACCOUNT_NOT_FOUND", f"Account '{account_id}' not found", status_code=404
            )
        provider = self.providers.get(acc.provider)
        caps = provider.capabilities()
        if not (caps.supports_endpoints and caps.supports_session_list):
            raise EndpointError(
                "PROVIDER_ADOPTION_UNSUPPORTED",
                f"Provider '{acc.provider}' does not support remote session probing",
                status_code=400,
            )

        lock_key = (account_id, cleaned_remote_id)
        probe_lock = self._remote_hw_locks.setdefault(lock_key, asyncio.Lock())
        async with probe_lock:
            try:
                remote_sessions = await provider.list_sessions(account_id)
            except Exception as exc:
                raise EndpointError(
                    "PROVIDER_CHECK_FAILED",
                    f"Failed to query remote sessions: {_sanitize_error_text(str(exc))}",
                    status_code=502,
                ) from exc

            matched = next(
                (s for s in remote_sessions if s.endpoint_id == cleaned_remote_id), None
            )
            if matched is None:
                raise EndpointError(
                    "REMOTE_SESSION_NOT_FOUND",
                    f"Remote session '{cleaned_remote_id}' was not found on account "
                    f"'{account_id}'",
                    status_code=404,
                )

            norm_acc = normalize_colab_hardware(matched.hardware)
            hm = is_colab_high_mem_shape(matched.shape)
            (
                ep_rt_binds,
                job_rt_binds,
                ep_sess_binds,
                job_tok_binds,
                has_unresolved_pending,
            ) = await self.storage.list_account_ownership_snapshot(account_id)
            bound_ep = ep_rt_binds.get(matched.endpoint_id) or (
                ep_sess_binds.get(matched.local_name) if matched.local_name else None
            )
            bound_job = job_rt_binds.get(matched.endpoint_id) or (
                job_tok_binds.get(matched.local_name) if matched.local_name else None
            )
            is_bound = bound_ep is not None or bound_job is not None
            ambiguous = matched.local_name is None and has_unresolved_pending
            adoptable = (not is_bound) and (not ambiguous)

            raw_probe: dict[str, Any] | None = None
            probed_live = False
            notes: list[str] = []

            if caps.name == "mock":
                mock_probe_fn = getattr(provider, "probe_runtime_hardware", None)
                if callable(mock_probe_fn):
                    res_mock = await mock_probe_fn(account_id, cleaned_remote_id)
                    if isinstance(res_mock, dict):
                        raw_probe = res_mock
                        probed_live = True
                if raw_probe is None:
                    spec_m = next((s for s in ACCELERATOR_SPECS if s.name == norm_acc), None)
                    tot_mb = int((spec_m.vram_gb if spec_m else 16.0) * 1024)
                    raw_probe = {
                        "gpu_name": f"Mock {norm_acc}",
                        "gpu_count": 1,
                        "vram_total_mb": tot_mb,
                        "vram_used_mb": 0,
                        "vram_free_mb": tot_mb,
                        "system_ram_total_mb": 167_000 if hm else 52_000,
                        "system_ram_available_mb": 160_000 if hm else 48_000,
                        "free_disk_gb": 210.0,
                        "compute_capability": (
                            "8.0" if norm_acc == "A100" else ("8.9" if norm_acc == "L4" else "7.5")
                        ),
                    }
                    probed_live = True
            else:
                probe_session_name: str | None = None
                created_ephemeral_alias = False
                if bound_ep is not None:
                    bound_rec = await self.storage.get_endpoint(bound_ep[0])
                    if bound_rec is not None and bound_rec.session_name:
                        probe_session_name = bound_rec.session_name
                if probe_session_name is None and matched.local_name:
                    probe_session_name = matched.local_name
                if probe_session_name is None:
                    adopt_fn = getattr(provider, "adopt_runtime", None)
                    detach_fn = getattr(provider, "detach_session_alias", None)
                    if callable(adopt_fn) and callable(detach_fn):
                        probe_session_name = f"probe-{secrets.token_hex(4)}"
                        try:
                            await adopt_fn(account_id, probe_session_name, cleaned_remote_id)
                            created_ephemeral_alias = True
                        except Exception as exc:
                            notes.append(
                                f"Ephemeral probe bind failed: {_sanitize_error_text(str(exc))}"
                            )
                            probe_session_name = None

                if probe_session_name is not None:
                    probe_src = (
                        "def _gpuboats_hw_probe():\n"
                        "    import json, shutil, subprocess\n"
                        "    out = {}\n"
                        "    try:\n"
                        "        r = subprocess.run(\n"
                        "            ['nvidia-smi', '--query-gpu=name,memory.total,memory.used,"
                        "memory.free,compute_cap', '--format=csv,noheader,nounits'],\n"
                        "            capture_output=True, text=True, timeout=8,\n"
                        "        )\n"
                        "        if r.returncode == 0:\n"
                        "            lines = [ln.strip() for ln in r.stdout.splitlines() "
                        "if ln.strip()]\n"
                        "            if lines:\n"
                        "                parts = [p.strip() for p in lines[0].split(',')]\n"
                        "                out['gpu_count'] = len(lines)\n"
                        "                if len(parts) >= 1 and parts[0]:\n"
                        "                    out['gpu_name'] = parts[0]\n"
                        "                if len(parts) >= 4:\n"
                        "                    out['vram_total_mb'] = int(float(parts[1]))\n"
                        "                    out['vram_used_mb'] = int(float(parts[2]))\n"
                        "                    out['vram_free_mb'] = int(float(parts[3]))\n"
                        "                if len(parts) >= 5 and parts[4]:\n"
                        "                    out['compute_capability'] = parts[4]\n"
                        "    except Exception:\n"
                        "        pass\n"
                        "    try:\n"
                        "        with open('/proc/meminfo', 'r', encoding='utf-8') as f:\n"
                        "            for line in f:\n"
                        "                if line.startswith('MemTotal:'):\n"
                        "                    out['system_ram_total_mb'] = "
                        "int(line.split()[1]) // 1024\n"
                        "                elif line.startswith('MemAvailable:'):\n"
                        "                    out['system_ram_available_mb'] = "
                        "int(line.split()[1]) // 1024\n"
                        "    except Exception:\n"
                        "        pass\n"
                        "    try:\n"
                        "        du = shutil.disk_usage('/content')\n"
                        "        out['free_disk_gb'] = round(du.free / (1024**3), 2)\n"
                        "    except Exception:\n"
                        "        try:\n"
                        "            du = shutil.disk_usage('/')\n"
                        "            out['free_disk_gb'] = round(du.free / (1024**3), 2)\n"
                        "        except Exception:\n"
                        "            pass\n"
                        "    print('HW_PROBE_JSON:' + json.dumps(out))\n"
                        "_gpuboats_hw_probe()\n"
                        "del _gpuboats_hw_probe\n"
                        "try:\n"
                        "    _ih_ref = globals().get('_ih')\n"
                        "    if isinstance(_ih_ref, list) and _ih_ref:\n"
                        "        _ih_ref[-1] = ''\n"
                        "except Exception:\n"
                        "    pass\n"
                    )
                    try:
                        with tempfile.TemporaryDirectory(prefix="boats-hw-probe-") as tmp:
                            script_p = Path(tmp) / "hw_probe.py"
                            script_p.write_text(probe_src, encoding="utf-8")
                            res = await provider.execute_script(
                                account_id,
                                probe_session_name,
                                script_p,
                                job_id=f"hw-probe-{uuid.uuid4().hex[:8]}",
                                timeout_seconds=25,
                            )
                        if res.returncode == 0:
                            for line in (res.stdout or "").splitlines():
                                if line.startswith("HW_PROBE_JSON:"):
                                    parsed = json.loads(line[len("HW_PROBE_JSON:") :].strip())
                                    if isinstance(parsed, dict):
                                        raw_probe = parsed
                                        probed_live = True
                                    break
                        else:
                            notes.append(
                                "Live hardware probe command exited non-zero; "
                                "using estimated accelerator profile."
                            )
                    except Exception as exc:
                        notes.append(
                            f"Live hardware probe failed ({_sanitize_error_text(str(exc))}); "
                            "using estimated accelerator profile."
                        )
                    finally:
                        if created_ephemeral_alias:
                            detach_fn = getattr(provider, "detach_session_alias", None)
                            if callable(detach_fn):
                                with suppress(Exception):
                                    await detach_fn(
                                        account_id,
                                        probe_session_name,
                                        remote_endpoint_id=cleaned_remote_id,
                                    )

            spec_map = {s.name.upper(): s for s in ACCELERATOR_SPECS}
            spec = spec_map.get(norm_acc)
            vram_total_mb = (
                int(raw_probe["vram_total_mb"])
                if raw_probe and isinstance(raw_probe.get("vram_total_mb"), (int, float))
                else None
            )
            vram_used_mb = (
                int(raw_probe["vram_used_mb"])
                if raw_probe and isinstance(raw_probe.get("vram_used_mb"), (int, float))
                else None
            )
            vram_free_mb = (
                int(raw_probe["vram_free_mb"])
                if raw_probe and isinstance(raw_probe.get("vram_free_mb"), (int, float))
                else None
            )
            sys_ram_total_mb = (
                int(raw_probe["system_ram_total_mb"])
                if raw_probe and isinstance(raw_probe.get("system_ram_total_mb"), (int, float))
                else None
            )
            sys_ram_avail_mb = (
                int(raw_probe["system_ram_available_mb"])
                if raw_probe and isinstance(raw_probe.get("system_ram_available_mb"), (int, float))
                else None
            )
            free_disk_gb = (
                round(float(raw_probe["free_disk_gb"]), 2)
                if raw_probe and isinstance(raw_probe.get("free_disk_gb"), (int, float))
                else None
            )
            gpu_name = (
                str(raw_probe["gpu_name"]).strip()
                if raw_probe and isinstance(raw_probe.get("gpu_name"), str)
                else None
            )
            gpu_count = (
                max(1, int(raw_probe["gpu_count"]))
                if raw_probe and isinstance(raw_probe.get("gpu_count"), (int, float))
                else 1
            )
            cc_str = (
                str(raw_probe["compute_capability"]).strip()
                if raw_probe and isinstance(raw_probe.get("compute_capability"), str)
                else None
            )
            cc_float: float | None = None
            if cc_str:
                with suppress(ValueError):
                    cc_float = float(cc_str)

            if vram_total_mb is not None and vram_total_mb > 0:
                usable_vram_gb = round(max(1.0, (vram_total_mb / 1024.0) - 1.0), 1)
            else:
                usable_vram_gb = _USABLE_VRAM_GB.get(norm_acc, 15.0 if norm_acc == "T4" else 16.0)
            host_ram_gb = (
                round(sys_ram_total_mb / 1024.0, 1)
                if sys_ram_total_mb is not None and sys_ram_total_mb > 0
                else None
            )
            supports_bf16 = (
                cc_float >= 8.0
                if cc_float is not None
                else (spec.supports_bf16 if spec is not None else norm_acc != "T4")
            )
            supports_fp8 = (
                cc_float >= 8.9
                if cc_float is not None
                else (spec.supports_fp8 if spec is not None else False)
            )
            try:
                est_cu_hr: float | None = get_cu_rate_per_hour(norm_acc)
            except ValueError:
                est_cu_hr = None

            probe_resp = RemoteSessionHardwareProbeResponse(
                account_id=account_id,
                remote_endpoint_id=cleaned_remote_id,
                hardware=matched.hardware,
                accelerator=norm_acc,
                shape=matched.shape,
                high_mem=hm,
                gpu_name=gpu_name,
                gpu_count=gpu_count,
                vram_total_mb=vram_total_mb,
                vram_used_mb=vram_used_mb,
                vram_free_mb=vram_free_mb,
                usable_vram_gb=usable_vram_gb,
                system_ram_total_mb=sys_ram_total_mb,
                system_ram_available_mb=sys_ram_avail_mb,
                host_ram_gb=host_ram_gb,
                free_disk_gb=free_disk_gb,
                compute_capability=cc_str,
                supports_bf16=supports_bf16,
                supports_fp8=supports_fp8,
                estimated_cu_per_hour=est_cu_hr,
                probed_live=probed_live,
                bound_endpoint_id=bound_ep[0] if bound_ep is not None else None,
                adoptable=adoptable,
                probed_at=now_ms(),
                notes=notes,
            )
            self._remote_hw_cache[lock_key] = probe_resp
            return probe_resp

    async def plan_endpoint_for_hardware(
        self,
        req: EndpointHardwarePlanRequest,
        *,
        transport: Any | None = None,
    ) -> EndpointHardwarePlanResponse:
        """Evaluate candidate models and existing endpoints against exact GPU hardware."""
        acc = req.accelerator
        high_mem = req.high_mem
        usable_vram_gb = req.usable_vram_gb
        host_ram_gb = req.host_ram_gb
        free_disk_gb = req.free_disk_gb
        gpu_name: str | None = None
        probed_live = False
        est_cu_hr: float | None = None
        remote_ep_id = req.remote_endpoint_id

        if remote_ep_id and req.account_id:
            cached = self._remote_hw_cache.get((req.account_id, remote_ep_id))
            if cached is not None and (now_ms() - cached.probed_at) > 300_000:
                cached = None
            if cached is None and req.probe_if_needed:
                cached = await self.probe_remote_session_hardware(req.account_id, remote_ep_id)
            if cached is not None:
                acc = acc or cached.accelerator
                high_mem = cached.high_mem
                usable_vram_gb = (
                    usable_vram_gb if usable_vram_gb is not None else cached.usable_vram_gb
                )
                host_ram_gb = host_ram_gb if host_ram_gb is not None else cached.host_ram_gb
                free_disk_gb = free_disk_gb if free_disk_gb is not None else cached.free_disk_gb
                gpu_name = cached.gpu_name
                probed_live = cached.probed_live
                est_cu_hr = cached.estimated_cu_per_hour
            else:
                sessions = await self.list_remote_sessions(req.account_id)
                matched = next((s for s in sessions if s.endpoint_id == remote_ep_id), None)
                if matched is None:
                    raise EndpointError(
                        "REMOTE_SESSION_NOT_FOUND",
                        f"Remote session '{remote_ep_id}' was not found on account "
                        f"'{req.account_id}'",
                        status_code=404,
                    )
                acc = acc or matched.accelerator
                high_mem = matched.high_mem
                usable_vram_gb = (
                    usable_vram_gb if usable_vram_gb is not None else matched.usable_vram_gb
                )
                if host_ram_gb is None and matched.live_system_ram_total_mb:
                    host_ram_gb = round(matched.live_system_ram_total_mb / 1024.0, 1)
                free_disk_gb = (
                    free_disk_gb if free_disk_gb is not None else matched.live_free_disk_gb
                )
                gpu_name = matched.live_gpu_name
                est_cu_hr = matched.estimated_cu_per_hour

        if not acc:
            raise EndpointError(
                "INVALID_REQUEST",
                "Could not determine target accelerator; provide accelerator or remote_endpoint_id",
                status_code=400,
            )
        eff_acc = acc.strip().upper()
        eff_vram = (
            float(usable_vram_gb)
            if usable_vram_gb is not None
            else _USABLE_VRAM_GB.get(eff_acc, 15.0 if eff_acc == "T4" else 16.0)
        )
        if est_cu_hr is None:
            with suppress(ValueError):
                est_cu_hr = get_cu_rate_per_hour(eff_acc)

        candidates = await plan_models_for_hardware(
            candidate_models=req.candidate_models,
            accelerator=eff_acc,
            usable_vram_gb=eff_vram,
            high_mem=high_mem,
            host_ram_gb=host_ram_gb,
            free_disk_gb=free_disk_gb,
            capability=req.capability,
            target_context_length=req.target_context_length,
            parallel_slots=req.parallel_slots,
            kv_cache_type=req.kv_cache_type,
            account_id=req.account_id,
            idle_ttl_seconds=req.idle_ttl_seconds,
            max_daily_cu=req.max_daily_cu,
            fetch_hf=req.fetch_hf,
            transport=transport,
        )

        existing_matches: list[dict[str, Any]] = []
        if req.account_id:
            all_eps = await self.storage.list_endpoints()
            for ep in all_eps:
                if ep.account_id != req.account_id or ep.capability != req.capability:
                    continue
                compat, rec_ctx, reason = await self._evaluate_adopted_hardware_fit(
                    ep,
                    eff_acc,
                    high_mem,
                    allow_hf_fetch=req.fetch_hf,
                    usable_vram_gb=eff_vram,
                    host_ram_gb=host_ram_gb,
                )
                existing_matches.append(
                    {
                        "endpoint_id": ep.id,
                        "name": ep.name,
                        "state": ep.state,
                        "model_name": ep.model_name,
                        "model_file": ep.model_file,
                        "compatible": compat,
                        "recommended_max_model_len": rec_ctx,
                        "incompatibility_reason": reason,
                    }
                )

        next_steps: list[str] = []
        if not probed_live and remote_ep_id and req.account_id:
            next_steps.append(
                f"Optional: call POST /api/v1/accounts/{req.account_id}/remote-sessions/"
                f"{remote_ep_id}/probe to measure exact live nvidia-smi VRAM & free disk."
            )
        if any(c.fit_status != "incompatible" for c in candidates):
            if remote_ep_id:
                next_steps.append(
                    "Create a sleeping endpoint with a candidate's ready_create_payload via "
                    "POST /api/v1/endpoints (or reuse a compatible sleeping endpoint above), then "
                    f"call POST /api/v1/endpoints/{{endpoint_id}}/adopt?wait=false with "
                    f"remote_endpoint_id='{remote_ep_id}'."
                )
            else:
                next_steps.append(
                    "Create a sleeping endpoint with ready_create_payload via "
                    "POST /api/v1/endpoints, then adopt a browser GPU session or wake."
                )
            next_steps.append(
                "Poll GET /api/v1/endpoints/{endpoint_id} and GET /api/v1/endpoints/"
                "{endpoint_id}/logs until state == 'warm'."
            )
        else:
            next_steps.append(
                "No candidate fits this hardware at the requested context; retry with smaller "
                "models, lower target_context_length, or kv_cache_type='q4_0'."
            )

        return EndpointHardwarePlanResponse(
            hardware_summary={
                "account_id": req.account_id,
                "remote_endpoint_id": remote_ep_id,
                "accelerator": eff_acc,
                "gpu_name": gpu_name,
                "high_mem": high_mem,
                "usable_vram_gb": eff_vram,
                "host_ram_gb": host_ram_gb,
                "free_disk_gb": free_disk_gb,
                "estimated_cu_per_hour": est_cu_hr,
                "probed_live": probed_live,
            },
            target_context_length=req.target_context_length,
            parallel_slots=req.parallel_slots,
            kv_cache_type=req.kv_cache_type,
            candidates=candidates,
            existing_matching_endpoints=existing_matches,
            next_steps=next_steps,
        )

    async def _terminate_remote_worker_only(
        self,
        provider: ComputeProvider,
        ep: ModelEndpointRecord,
        session_name: str,
        *,
        job_id: str,
    ) -> tuple[bool, str]:
        """Stop and verify only GPU.Boats remote worker processes while keeping Colab VM alive."""
        if provider.capabilities().name == "mock":
            mock_fail = getattr(provider, "fail_detach_worker", None)
            if mock_fail:
                return (False, str(mock_fail))
            return (True, "mock_detached")
        with tempfile.TemporaryDirectory(prefix="gpuboats-detach-") as tmp:
            stop_script = Path(tmp) / "detach_worker.py"
            stop_script.write_text(
                "import json, os, pathlib, signal, sys, time, urllib.request\n"
                "base = pathlib.Path(\n"
                f"    os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r}\n"
                ")\n"
                f"expected_ep = {ep.id!r}\n"
                f"expected_epoch = {ep.lease_epoch!r}\n"
                f"worker_port = {ep.worker_port!r}\n"
                "pid_path = base / '.gpuboats_ep_worker.pid'\n"
                "meta_path = base / '.gpuboats_ep_worker.meta.json'\n"
                "eng_meta_path = base / '.gpuboats_ep_engine.meta.json'\n"
                "tok_path = base / '.gpuboats_ep_token'\n"
                "def _pid_alive(p):\n"
                "    try:\n"
                "        wpid, _ = os.waitpid(p, os.WNOHANG)\n"
                "        if wpid == p:\n"
                "            return False\n"
                "    except OSError:\n"
                "        pass\n"
                "    try:\n"
                "        st = pathlib.Path(f'/proc/{p}/stat').read_text(encoding='utf-8')\n"
                "        rp = st.rfind(')')\n"
                "        if rp >= 0:\n"
                "            fields = st[rp + 2:].split()\n"
                "            if fields and fields[0] in ('Z', 'X', 'x'):\n"
                "                return False\n"
                "    except FileNotFoundError:\n"
                "        if pathlib.Path('/proc').is_dir():\n"
                "            return False\n"
                "    except OSError:\n"
                "        pass\n"
                "    try:\n"
                "        os.kill(p, 0)\n"
                "        return True\n"
                "    except ProcessLookupError:\n"
                "        return False\n"
                "    except PermissionError:\n"
                "        return True\n"
                "def _terminate_pid(p, term_wait_s=8.0, kill_wait_s=3.0):\n"
                "    my_pgid = os.getpgrp()\n"
                "    try:\n"
                "        pgid = os.getpgid(p)\n"
                "    except ProcessLookupError:\n"
                "        pgid = None\n"
                "    if pgid is not None and pgid == p and pgid != my_pgid:\n"
                "        try:\n"
                "            os.killpg(pgid, signal.SIGTERM)\n"
                "        except ProcessLookupError:\n"
                "            pass\n"
                "    else:\n"
                "        try:\n"
                "            os.kill(p, signal.SIGTERM)\n"
                "        except ProcessLookupError:\n"
                "            pass\n"
                "    deadline = time.monotonic() + term_wait_s\n"
                "    while time.monotonic() < deadline and _pid_alive(p):\n"
                "        time.sleep(0.15)\n"
                "    if _pid_alive(p):\n"
                "        if pgid is not None and pgid == p and pgid != my_pgid:\n"
                "            try:\n"
                "                os.killpg(pgid, signal.SIGKILL)\n"
                "            except ProcessLookupError:\n"
                "                pass\n"
                "        else:\n"
                "            try:\n"
                "                os.kill(p, signal.SIGKILL)\n"
                "            except ProcessLookupError:\n"
                "                pass\n"
                "        kill_deadline = time.monotonic() + kill_wait_s\n"
                "        while time.monotonic() < kill_deadline and _pid_alive(p):\n"
                "            time.sleep(0.1)\n"
                "    return not _pid_alive(p)\n"
                "def _proc_cmdline_is_worker(p):\n"
                "    try:\n"
                "        raw = pathlib.Path(f'/proc/{p}/cmdline').read_bytes()\n"
                "        parts = [\n"
                "            s.decode('utf-8', errors='ignore')\n"
                "            for s in raw.split(b'\\x00') if s\n"
                "        ]\n"
                "        return any(\n"
                "            os.path.basename(a) == 'gpuboats_ep_worker.py' for a in parts\n"
                "        )\n"
                "    except OSError:\n"
                "        return False\n"
                "def _proc_start_ticks(p):\n"
                "    try:\n"
                "        st = pathlib.Path(f'/proc/{p}/stat').read_text(encoding='utf-8')\n"
                "        rp = st.rfind(')')\n"
                "        if rp >= 0:\n"
                "            fields = st[rp + 2:].split()\n"
                "            if len(fields) > 19:\n"
                "                return fields[19]\n"
                "    except OSError:\n"
                "        pass\n"
                "    return None\n"
                "def _healthz_alive(tok):\n"
                "    if not tok:\n"
                "        return False\n"
                "    try:\n"
                "        req = urllib.request.Request(\n"
                "            f'http://127.0.0.1:{worker_port}/healthz',\n"
                "            headers={'X-Worker-Token': tok},\n"
                "        )\n"
                "        with urllib.request.urlopen(req, timeout=2) as r:\n"
                "            return r.status == 200\n"
                "    except Exception:\n"
                "        return False\n"
                "worker_tok = ''\n"
                "if tok_path.exists():\n"
                "    worker_tok = tok_path.read_text(encoding='utf-8').strip()\n"
                "target_pid = None\n"
                "expected_ticks = None\n"
                "if meta_path.exists():\n"
                "    try:\n"
                "        meta = json.loads(meta_path.read_text(encoding='utf-8'))\n"
                "    except Exception as exc:\n"
                "        print(f'DETACH_ERROR: corrupt worker metadata: {exc}', file=sys.stderr)\n"
                "        raise SystemExit(1)\n"
                "    if meta.get('endpoint_id') not in (None, expected_ep):\n"
                "        print('DETACH_ERROR: worker metadata belongs to another endpoint', "
                "file=sys.stderr)\n"
                "        raise SystemExit(1)\n"
                "    if meta.get('lease_epoch') not in (None, expected_epoch):\n"
                "        print('DETACH_ERROR: worker metadata belongs to another lease epoch', "
                "file=sys.stderr)\n"
                "        raise SystemExit(1)\n"
                "    cand = meta.get('pid')\n"
                "    if isinstance(cand, int) and cand > 1:\n"
                "        target_pid = cand\n"
                "        expected_ticks = meta.get('start_ticks')\n"
                "elif pid_path.exists():\n"
                "    try:\n"
                "        cand = int(pid_path.read_text(encoding='utf-8').strip())\n"
                "        if cand > 1:\n"
                "            target_pid = cand\n"
                "    except Exception:\n"
                "        target_pid = None\n"
                "verified_pid = None\n"
                "if target_pid is not None and _pid_alive(target_pid):\n"
                "    ticks_ok = (expected_ticks is None) or (\n"
                "        _proc_start_ticks(target_pid) == expected_ticks\n"
                "    )\n"
                "    if _proc_cmdline_is_worker(target_pid) and ticks_ok:\n"
                "        verified_pid = target_pid\n"
                "if verified_pid is not None:\n"
                "    if not _terminate_pid(verified_pid, term_wait_s=8.0, kill_wait_s=3.0):\n"
                "        print(f'DETACH_ERROR: worker pid {verified_pid} refused to exit', "
                "file=sys.stderr)\n"
                "        raise SystemExit(1)\n"
                "elif _healthz_alive(worker_tok):\n"
                "    print('DETACH_ERROR: worker /healthz still alive under unverified PID', "
                "file=sys.stderr)\n"
                "    raise SystemExit(1)\n"
                "if _healthz_alive(worker_tok):\n"
                "    print('DETACH_ERROR: worker /healthz still responding after signal', "
                "file=sys.stderr)\n"
                "    raise SystemExit(1)\n"
                "if eng_meta_path.exists():\n"
                "    try:\n"
                "        emeta = json.loads(eng_meta_path.read_text(encoding='utf-8'))\n"
                "    except Exception as exc:\n"
                "        print(\n"
                "            f'DETACH_ERROR: corrupt engine metadata: {exc}',\n"
                "            file=sys.stderr,\n"
                "        )\n"
                "        raise SystemExit(1)\n"
                "    if emeta.get('endpoint_id') not in (None, expected_ep):\n"
                "        print(\n"
                "            'DETACH_ERROR: engine metadata belongs to another endpoint',\n"
                "            file=sys.stderr,\n"
                "        )\n"
                "        raise SystemExit(1)\n"
                "    if emeta.get('lease_epoch') not in (None, expected_epoch):\n"
                "        print(\n"
                "            'DETACH_ERROR: engine metadata belongs to another lease epoch',\n"
                "            file=sys.stderr,\n"
                "        )\n"
                "        raise SystemExit(1)\n"
                "    ep_cand = emeta.get('pid')\n"
                "    ep_ticks = emeta.get('start_ticks')\n"
                "    if isinstance(ep_cand, int) and ep_cand > 1 and _pid_alive(ep_cand):\n"
                "        if ep_ticks is None or _proc_start_ticks(ep_cand) == ep_ticks:\n"
                "            if not _terminate_pid(ep_cand, term_wait_s=4.0, kill_wait_s=2.0):\n"
                "                print(\n"
                "                    f'DETACH_ERROR: engine pid {ep_cand} refused to exit',\n"
                "                    file=sys.stderr,\n"
                "                )\n"
                "                raise SystemExit(1)\n"
                "for fp in (tok_path, pid_path, meta_path, eng_meta_path):\n"
                "    try:\n"
                "        fp.unlink(missing_ok=True)\n"
                "    except OSError as exc:\n"
                "        print(\n"
                "            f'DETACH_ERROR: failed to remove {fp.name}: {exc}',\n"
                "            file=sys.stderr,\n"
                "        )\n"
                "        raise SystemExit(1)\n"
                "if tok_path.exists():\n"
                "    print('DETACH_ERROR: worker token file still present', file=sys.stderr)\n"
                "    raise SystemExit(1)\n"
                "print('DETACHED_VERIFIED', flush=True)\n",
                encoding="utf-8",
            )
            try:
                res = await provider.execute_script(
                    ep.account_id,
                    session_name,
                    stop_script,
                    job_id=job_id,
                    timeout_seconds=45,
                )
            except Exception as exc:
                return (False, f"execute_script failed: {_sanitize_error_text(str(exc))}")
            if res.cancelled:
                return (False, "worker detach script cancelled")
            if res.timed_out:
                return (False, "worker detach script timed out")
            if res.returncode != 0 or "DETACHED_VERIFIED" not in (res.stdout or ""):
                detail = _sanitize_error_text((res.stderr or res.stdout or "").strip())
                return (
                    False,
                    detail or f"worker detach verification failed (rc={res.returncode})",
                )
            return (True, "DETACHED_VERIFIED")

    async def adopt_endpoint(
        self,
        endpoint_id: str,
        remote_endpoint_id: str,
        *,
        wait: bool = False,
    ) -> ModelEndpointRecord:
        """Adopt an active external/browser Colab runtime with zero POST /tun/m/assign."""
        cleaned_remote_id = remote_endpoint_id.strip()

        async with self._bounded_lock_for(endpoint_id, timeout_seconds=10.0):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            if ep.state == "warm" and ep.provider_runtime_id:
                raise EndpointError(
                    "ENDPOINT_ALREADY_WARM",
                    f"Endpoint '{endpoint_id}' is already warm on '{ep.provider_runtime_id}'",
                    status_code=409,
                )
            if ep.state in ("warming", "draining", "stopping") or (
                ep.state == "error" and (ep.provider_runtime_id or ep.session_name)
            ):
                raise EndpointError(
                    "ENDPOINT_CLEANUP_PENDING",
                    f"Endpoint '{endpoint_id}' is in state '{ep.state}' with active/pending "
                    "runtime; sleep or acknowledge it before adopting a browser session",
                    status_code=409,
                )

            provider = await self._provider_for_endpoint(ep)
            caps = provider.capabilities()
            adopt_fn = getattr(provider, "adopt_runtime", None)
            if not (caps.supports_endpoints and caps.supports_session_list and callable(adopt_fn)):
                raise EndpointError(
                    "PROVIDER_ADOPTION_UNSUPPORTED",
                    f"Provider '{caps.name}' does not support browser session adoption",
                    status_code=400,
                )

            try:
                live_sessions = await provider.list_sessions(ep.account_id)
            except Exception as exc:
                raise EndpointError(
                    "PROVIDER_CHECK_FAILED",
                    f"Failed to verify remote Colab session: {_sanitize_error_text(str(exc))}",
                    status_code=502,
                ) from exc

            matched = next(
                (s for s in live_sessions if s.endpoint_id == cleaned_remote_id), None
            )
            if matched is None:
                raise EndpointError(
                    "REMOTE_SESSION_NOT_FOUND",
                    f"Remote Colab session '{cleaned_remote_id}' was not found on "
                    f"account '{ep.account_id}'",
                    status_code=409,
                )

            acc = normalize_colab_hardware(matched.hardware)
            high_mem = is_colab_high_mem_shape(matched.shape)
            if self.settings.gpu_kill_switch and acc != "CPU":
                raise EndpointError(
                    "GPU_KILL_SWITCH_ACTIVE",
                    "Global GPU kill switch is active; refusing to adopt GPU runtime",
                    status_code=409,
                )

            # Fast ownership pre-check (both runtime ID and local session name + pending creates)
            (
                ep_rt_binds,
                job_rt_binds,
                ep_sess_binds,
                job_tok_binds,
                has_unresolved_pending,
            ) = await self.storage.list_account_ownership_snapshot(
                ep.account_id, exclude_endpoint_id=ep.id
            )
            if (
                matched.endpoint_id in ep_rt_binds
                or matched.endpoint_id in job_rt_binds
                or (
                    matched.local_name is not None
                    and (
                        matched.local_name in ep_sess_binds
                        or matched.local_name in job_tok_binds
                    )
                )
            ):
                raise EndpointError(
                    "REMOTE_SESSION_ALREADY_BOUND",
                    f"Remote session '{cleaned_remote_id}' is already bound to another "
                    "endpoint or job",
                    status_code=409,
                )
            if matched.local_name is None and has_unresolved_pending:
                raise EndpointError(
                    "REMOTE_SESSION_OWNERSHIP_AMBIGUOUS",
                    f"Account '{ep.account_id}' has an unresolved pending runtime creation; "
                    "wait for it to settle before adopting an unnamed browser session",
                    status_code=409,
                )

            cached_hw = self._remote_hw_cache.get((ep.account_id, matched.endpoint_id))
            if cached_hw is not None and (now_ms() - cached_hw.probed_at) > 300_000:
                cached_hw = None
            compatible, rec_ctx, incompat_reason = await self._evaluate_adopted_hardware_fit(
                ep,
                acc,
                high_mem,
                usable_vram_gb=(
                    cached_hw.usable_vram_gb
                    if cached_hw is not None and cached_hw.probed_live
                    else None
                ),
                host_ram_gb=(
                    cached_hw.host_ram_gb
                    if cached_hw is not None and cached_hw.probed_live
                    else None
                ),
            )
            if not compatible:
                raise EndpointError(
                    "ADOPT_VRAM_INCOMPATIBLE",
                    incompat_reason
                    or f"Adopted {acc} GPU is incompatible with model '{ep.model_name}'",
                    status_code=422,
                )

            ep_hash = hashlib.sha256(ep.id.encode("utf-8")).hexdigest()[:12]
            session_name = f"ep-{ep_hash}-{secrets.token_hex(4)}"
            req_job_id = f"ep-{ep_hash}-adopt-{uuid.uuid4().hex[:8]}"
            rate = self._billing_rate_for_endpoint(ep, acc)
            min_startup_cu = round(rate * (2.0 / 60.0), 4)

            status, reserved_ep = await self.storage.atomic_try_start_endpoint_adopt(
                ep.id,
                remote_endpoint_id=matched.endpoint_id,
                matched_local_name=matched.local_name,
                session_name=session_name,
                accelerator=acc,
                high_mem=high_mem,
                max_per_account=self.settings.max_warm_endpoints_per_account,
                max_total=self.settings.max_total_warm_endpoints,
                min_startup_cu=min_startup_cu,
                provider_mode=self._current_provider_mode(),
            )
            if status == "already_bound":
                raise EndpointError(
                    "REMOTE_SESSION_ALREADY_BOUND",
                    f"Remote session '{cleaned_remote_id}' is already bound to another "
                    "endpoint or job",
                    status_code=409,
                )
            if status == "ambiguous_ownership":
                raise EndpointError(
                    "REMOTE_SESSION_OWNERSHIP_AMBIGUOUS",
                    f"Account '{ep.account_id}' has an unresolved pending runtime creation; "
                    "wait for it to settle before adopting an unnamed browser session",
                    status_code=409,
                )
            if status == "daily_budget":
                raise EndpointError(
                    "BUDGET_EXCEEDED",
                    f"Endpoint '{ep.id}' reached daily CU cap ({ep.max_daily_cu:.2f})",
                    status_code=422,
                )
            if status == "monthly_budget":
                raise EndpointError(
                    "MONTHLY_BUDGET_EXCEEDED",
                    f"Account '{ep.account_id}' reached monthly CU cap",
                    status_code=422,
                )
            if status == "account_not_active":
                raise EndpointError(
                    "ACCOUNT_NOT_ACTIVE",
                    f"Account '{ep.account_id}' is not active",
                    status_code=409,
                )
            if status in ("account_capacity", "global_capacity"):
                raise EndpointError(
                    "ENDPOINT_CAPACITY_EXCEEDED",
                    "Maximum warm endpoint capacity reached; sleep another endpoint first",
                    status_code=503,
                    retry_after=30,
                )
            if status != "reserved" or reserved_ep is None:
                raise EndpointError(
                    "ENDPOINT_STATE_INVALID",
                    f"Endpoint '{ep.id}' cannot adopt a runtime right now ({status})",
                    status_code=409,
                )

            # Reservation committed atomically — now safely cancel any prior hunting loop and
            # protect the entire post-reservation setup against cancellation or errors.
            alias_task: asyncio.Task[Any] | None = None
            alias_bound = False
            try:
                h_ev = self._hunting_cancel.get(endpoint_id)
                if h_ev is not None:
                    h_ev.set()
                await self._cancel_hunting_task(endpoint_id)
                self._account_abuse_halted_at.pop(ep.account_id, None)
                self._circuit_breaker_cooldown_until.pop(ep.id, None)
                self._adopted_manual_rearm.discard(ep.id)

                # Persist adaptive tier context cap whenever preflight constrains the tier
                # (including when ep.max_model_len was unset).
                if rec_ctx is not None and (
                    ep.max_model_len is None or rec_ctx < ep.max_model_len
                ):
                    eng_cfg = dict(reserved_ep.engine_config or {})
                    t_map = dict(eng_cfg.get("tier_max_model_lens") or {})
                    if t_map.get(acc) != rec_ctx:
                        t_map[acc] = rec_ctx
                        eng_cfg["tier_max_model_lens"] = t_map
                        updated_cfg = await self.storage.update_endpoint_config(
                            ep.id, engine_config=eng_cfg, set_engine_config=True
                        )
                        if updated_cfg is not None:
                            reserved_ep = updated_cfg

                alias_task = asyncio.create_task(
                    adopt_fn(ep.account_id, session_name, matched.endpoint_id)
                )
                await asyncio.shield(alias_task)
                alias_bound = True
            except BaseException as exc:
                if alias_task is not None and not alias_task.done():
                    with suppress(BaseException):
                        await asyncio.shield(alias_task)
                        alias_bound = True
                if alias_bound:
                    detach_fn = getattr(provider, "detach_session_alias", None)
                    if callable(detach_fn):
                        with suppress(Exception):
                            await detach_fn(
                                ep.account_id,
                                session_name,
                                remote_endpoint_id=matched.endpoint_id,
                            )
                await self.storage.atomic_settle_endpoint_lifecycle(
                    ep.id,
                    lease_epoch=reserved_ep.lease_epoch,
                    rate_per_hr=0.0,
                    min_cu=0.0,
                    target_state="sleeping",
                    clear_runtime=True,
                    last_error=_sanitize_error_text(f"adopt_bind_failed: {exc!r}"),
                )
                if not isinstance(exc, Exception):
                    raise
                raise EndpointError(
                    "ADOPT_BIND_FAILED",
                    f"Failed to bind local Colab session alias: {_sanitize_error_text(str(exc))}",
                    status_code=502,
                ) from exc

            eng_label = _engine_display_name(reserved_ep)
            hm_tag = " (High-RAM)" if high_mem else ""
            self._emit_state_change(reserved_ep)
            self._record_deploy_event(
                ep.id,
                f"已接管浏览器 {acc}{hm_tag} 会话 ({matched.endpoint_id}), "
                f"跳过分配直接部署 {eng_label} Worker...",
                stage="bootstrapping",
                detail=f"正在接管 {acc}{hm_tag} 并部署 {eng_label} 与模型...",
            )
            eff_ctx_val, was_ctx_clamped = _effective_max_model_len(reserved_ep)
            if was_ctx_clamped and eff_ctx_val is not None:
                self._record_deploy_event(
                    ep.id,
                    f"已按接管卡型 {acc} 显存自适应封顶上下文: "
                    f"{reserved_ep.max_model_len} -> {eff_ctx_val}",
                )

            alloc_start_ms = now_ms()
            cancel_ev = asyncio.Event()
            self._wake_cancel[endpoint_id] = cancel_ev

            async def _finish_adopt_bootstrap() -> ModelEndpointRecord:
                worker_token = secrets.token_urlsafe(32)
                try:
                    await self._save_worker_token(
                        ep.id,
                        worker_token,
                        lease_epoch=reserved_ep.lease_epoch,
                        provider_runtime_id=matched.endpoint_id,
                    )
                    if caps.name != "mock":
                        await self._bootstrap_remote_worker(
                            provider,
                            reserved_ep,
                            session_name,
                            worker_token,
                            req_job_id,
                            cancel_event=cancel_ev,
                        )
                    if cancel_ev.is_set():
                        raise EndpointError(
                            "HUNT_CANCELLED",
                            "Adoption cancelled during worker bootstrap",
                            status_code=409,
                        )
                    now = now_ms()
                    elapsed_cu = max(0.0, (now - alloc_start_ms) / 3_600_000.0) * rate
                    monthly_cu = round(max(min_startup_cu, elapsed_cu), 6)
                    day_start_ms = (now // 86_400_000) * 86_400_000
                    daily_cu = (
                        round(max(0.0, (now - day_start_ms) / 3_600_000.0) * rate, 6)
                        if alloc_start_ms < day_start_ms
                        else monthly_cu
                    )
                    finalized = await self.storage.atomic_finalize_endpoint_wake(
                        ep.id,
                        provider_runtime_id=matched.endpoint_id,
                        session_name=session_name,
                        startup_cu=daily_cu,
                        monthly_startup_cu=monthly_cu,
                        lease_epoch=reserved_ep.lease_epoch,
                        now_ts=now,
                        check_monthly_cap=True,
                    )
                    if finalized is None:
                        raise RuntimeError("Endpoint lease changed during adoption finalize")
                    if finalized.state == "stopping":
                        # Startup consumed remaining daily/monthly budget before publishing
                        # 'warm': execute managed release immediately so GPU stops accruing CU.
                        await self._sleep_unlocked(
                            finalized,
                            now_ts=now,
                            force_drain=True,
                            pause_reason="monthly_budget",
                        )
                        _, m_used, m_cap = await self.storage.is_account_monthly_budget_exhausted(
                            ep.account_id, now_ts=now
                        )
                        raise EndpointError(
                            "MONTHLY_BUDGET_EXCEEDED",
                            f"Account '{ep.account_id}' adoption exceeded monthly CU cap "
                            f"({m_used:.4f}/{m_cap or 0.0:.2f}); runtime has been released",
                            status_code=422,
                        )
                    telem = self._worker_telemetry.get(ep.id)
                    if telem is not None:
                        telem["lease_epoch"] = finalized.lease_epoch
                    self._record_deploy_event(
                        ep.id,
                        f"浏览器会话接管就绪 ({acc}{hm_tag})",
                        stage="ready",
                        detail=f"算力引擎已就绪 ({acc}{hm_tag} · 外部接管)",
                    )
                    self._emit_state_change(finalized)
                    self._ensure_prewarm_watcher(finalized)
                    return await self._activate_always_on_after_wake(finalized)
                except BaseException as exc:
                    if (
                        isinstance(exc, EndpointError)
                        and exc.error_code == "MONTHLY_BUDGET_EXCEEDED"
                    ):
                        raise
                    is_cancel = (
                        isinstance(exc, EndpointError) and exc.error_code == "HUNT_CANCELLED"
                    )
                    # When manual sleep(detach_only=False) cancelled adoption bootstrap, keep
                    # provider_runtime_id & session_name intact so the waiting sleep() executes
                    # full managed `colab stop` and stops CU billing!
                    if is_cancel and self._cancel_mode.get(ep.id) == "release":
                        await self._delete_worker_token(ep.id)
                        raise
                    # Bootstrap failure or explicit detach cancel: preserve user's browser VM,
                    # verifying remote worker termination and local alias cleanup.
                    worker_ok, worker_err = await self._terminate_remote_worker_only(
                        provider,
                        reserved_ep,
                        session_name,
                        job_id=f"ep-{ep_hash}-adopt-rb",
                    )
                    alias_ok = True
                    alias_err = ""
                    detach_fn = getattr(provider, "detach_session_alias", None)
                    if worker_ok and callable(detach_fn):
                        try:
                            await detach_fn(
                                ep.account_id,
                                session_name,
                                remote_endpoint_id=matched.endpoint_id,
                            )
                        except Exception as det_exc:
                            alias_ok = False
                            alias_err = _sanitize_error_text(str(det_exc))
                    cleanup_verified = worker_ok and alias_ok
                    if cleanup_verified:
                        await self._delete_worker_token(ep.id)
                    err_ep = await self.storage.atomic_settle_endpoint_lifecycle(
                        ep.id,
                        lease_epoch=reserved_ep.lease_epoch,
                        rate_per_hr=rate,
                        min_cu=0.0,
                        target_state=(
                            "sleeping" if (is_cancel and cleanup_verified) else "error"
                        ),
                        clear_runtime=cleanup_verified,
                        provider_runtime_id=(
                            None if cleanup_verified else matched.endpoint_id
                        ),
                        session_name=None if cleanup_verified else session_name,
                        last_error=_sanitize_error_text(
                            "Browser session adoption detached"
                            if (is_cancel and cleanup_verified)
                            else (
                                f"adopt_bootstrap_failed (browser VM preserved): {exc!r}"
                                if cleanup_verified
                                else (
                                    f"adopt_rollback_incomplete (binding retained): "
                                    f"worker={worker_err}; alias={alias_err or 'skipped'}; "
                                    f"cause={exc!r}"
                                )
                            )
                        ),
                    )
                    self._emit_state_change(err_ep)
                    raise

            if wait:
                try:
                    return await _finish_adopt_bootstrap()
                finally:
                    if self._wake_cancel.get(endpoint_id) is cancel_ev:
                        self._wake_cancel.pop(endpoint_id, None)

            async def _bg_adopt_runner() -> None:
                try:
                    async with self._lock_for(endpoint_id):
                        fresh = await self.storage.get_endpoint(endpoint_id)
                        if (
                            fresh is None
                            or fresh.lease_epoch != reserved_ep.lease_epoch
                            or fresh.state != "warming"
                        ):
                            return
                        await _finish_adopt_bootstrap()
                except Exception as exc:
                    logger.info("Async adopt for endpoint %s ended: %s", endpoint_id, exc)
                finally:
                    cur_task = asyncio.current_task()
                    if self._async_wake_tasks.get(endpoint_id) is cur_task:
                        self._async_wake_tasks.pop(endpoint_id, None)
                    if self._wake_cancel.get(endpoint_id) is cancel_ev:
                        self._wake_cancel.pop(endpoint_id, None)

            task = asyncio.create_task(_bg_adopt_runner())
            self._async_wake_tasks[endpoint_id] = task
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)
            return reserved_ep

    async def _sleep_unlocked(
        self,
        ep: ModelEndpointRecord,
        *,
        now_ts: int | None = None,
        force_drain: bool = False,
        pause_reason: EndpointPauseReason | None = None,
        allow_reclaimed_absence: bool = False,
        detach_only: bool = False,
        circuit_breaker_tripped: bool = False,
    ) -> ModelEndpointRecord:
        """Internal fail-closed stop executed while caller holds `_lock_for(ep.id)`."""
        self._cancel_prewarm_watcher(ep.id)
        if not force_drain:
            await self._wait_inflight_drain(ep.id, max_wait_seconds=self._max_drain_seconds)
        target = ep.provider_runtime_id or ep.session_name
        # Guard cross-mode BEFORE accruing CU or mutating endpoint state (P1-01, R-05 P1-B)
        if target and ep.provider_mode != self._current_provider_mode():
            raise EndpointError(
                "ENDPOINT_CLEANUP_UNKNOWN",
                f"Cannot confirm release of '{ep.provider_mode}' endpoint '{ep.id}' "
                f"while Control Plane is running in '{self._current_provider_mode()}' mode",
                status_code=502,
            )
        # Persist operator / budget / kill-switch pause intent BEFORE remote cleanup so a
        # stop failure, cancellation, or crash can never trigger unintended self-healing.
        if pause_reason is not None and ep.lifecycle_mode == "always_on":
            paused_pre = await self.storage.update_endpoint_always_on_state(
                ep.id,
                keep_warm_active=False,
                pause_reason=pause_reason,
                rewake_attempts=0,
                clear_next_rewake_at=True,
            )
            if paused_pre is not None:
                ep = paused_pre
        self._unverified_startup_endpoints.discard(ep.id)
        self._startup_verify_failures.pop(ep.id, None)
        await self._cancel_hunting_task(ep.id)
        # If an async wake reserved 'warming' but has NOT yet attempted any provider allocation,
        # settle at 0 CU directly without calling remote stop/verification (prevents false
        # billing and account freeze on immediate sleep right after wake(wait=False)).
        if (
            ep.state == "warming"
            and not ep.provider_runtime_id
            and self._pre_alloc_leases.get(ep.id) == ep.lease_epoch
        ):
            self._pre_alloc_leases.pop(ep.id, None)
            if pause_reason is not None and ep.lifecycle_mode != "always_on":
                await self.storage.update_endpoint_config(ep.id, pause_reason=pause_reason)
            cancelled_pre = await self.storage.atomic_settle_endpoint_lifecycle(
                ep.id,
                lease_epoch=ep.lease_epoch,
                rate_per_hr=0.0,
                min_cu=0.0,
                target_state="sleeping",
                clear_runtime=True,
                last_error="GPU wake cancelled",
            )
            if cancelled_pre is None:
                refreshed = await self.storage.get_endpoint(ep.id)
                if refreshed is None:
                    raise RuntimeError("Endpoint disappeared during pre-allocation cancel")
                cancelled_pre = refreshed
            self._emit_state_change(cancelled_pre)
            return cancelled_pre
        if ep.state == "hunting" and not target:
            if pause_reason is not None and ep.lifecycle_mode != "always_on":
                await self.storage.update_endpoint_config(ep.id, pause_reason=pause_reason)
            slept_hunt = await self.storage.update_endpoint_state(
                ep.id,
                state="sleeping",
                clear_runtime=True,
                clear_hunting=True,
                clear_error=True,
                bump_epoch=True,
            )
            if slept_hunt is None:
                raise RuntimeError("Endpoint disappeared during hunting cancel")
            self._emit_state_change(slept_hunt)
            return slept_hunt
        rate = self._billing_rate_for_endpoint(ep)
        has_runtime = bool(target)
        if ep.state in ("warm", "warming", "draining", "stopping") or (
            ep.state == "error" and has_runtime
        ):
            await self.storage.atomic_accrue_idle_warm_cu(
                ep.id,
                rate_per_hr=rate,
                now_ts=now_ts,
                include_lifecycle_states=True,
            )
        if target:
            stopping_ep = await self.storage.update_endpoint_state(ep.id, state="stopping")
            self._emit_state_change(stopping_ep)
            try:
                provider = await self._provider_for_endpoint(ep)
            except EndpointError as exc:
                err_ep = await self.storage.update_endpoint_state(
                    ep.id,
                    state="error",
                    last_error=_sanitize_error_text(f"CLEANUP_UNKNOWN: {exc.message}"),
                )
                self._emit_state_change(err_ep)
                raise EndpointError(
                    "ENDPOINT_CLEANUP_UNKNOWN",
                    f"Cannot confirm release of endpoint '{ep.id}': {exc.message}",
                    status_code=502,
                ) from exc

            # When provider_runtime_id is missing (failed create_runtime), run bounded
            # verification and fail closed if session cannot be verified/stopped (R-03).
            already_absent = False
            resolved_target = target
            if detach_only:
                detach_fn = getattr(provider, "detach_session_alias", None)
                if not callable(detach_fn):
                    err_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state=ep.state if ep.state != "stopping" else "error",
                        last_error="DETACH_UNSUPPORTED: provider does not support detach-only",
                    )
                    self._emit_state_change(err_ep)
                    raise EndpointError(
                        "DETACH_UNSUPPORTED",
                        f"Provider '{provider.capabilities().name}' does not support detach-only",
                        status_code=400,
                    )
                if ep.provider_runtime_id is None or ep.session_name is None:
                    err_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state="error",
                        last_error=(
                            "DETACH_UNSUPPORTED: cannot safely detach without verified "
                            "provider_runtime_id and session_name"
                        ),
                    )
                    self._emit_state_change(err_ep)
                    raise EndpointError(
                        "DETACH_UNSUPPORTED",
                        f"Endpoint '{ep.id}' has no verified runtime binding to detach; "
                        "use managed sleep or acknowledge-stopped instead",
                        status_code=409,
                    )
                worker_ok, worker_err = await self._terminate_remote_worker_only(
                    provider,
                    ep,
                    ep.session_name,
                    job_id=f"ep-{ep.id[:12]}-detach",
                )
                if not worker_ok:
                    err_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state="error",
                        last_error=_sanitize_error_text(
                            f"DETACH_FAILED (binding retained): {worker_err}"
                        ),
                    )
                    self._emit_state_change(err_ep)
                    raise EndpointError(
                        "DETACH_FAILED",
                        f"Could not verify remote worker shutdown before detach: {worker_err}",
                        status_code=502,
                    )
                try:
                    await detach_fn(
                        ep.account_id,
                        ep.session_name,
                        remote_endpoint_id=ep.provider_runtime_id,
                    )
                except Exception as det_exc:
                    det_msg = _sanitize_error_text(str(det_exc))
                    err_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state="error",
                        last_error=_sanitize_error_text(
                            f"DETACH_ALIAS_FAILED (binding retained): {det_msg}"
                        ),
                    )
                    self._emit_state_change(err_ep)
                    raise EndpointError(
                        "DETACH_FAILED",
                        f"Failed to remove local Colab session alias: {det_msg}",
                        status_code=502,
                    ) from det_exc
                post_detach_ts = None if now_ts is None else max(now_ts, now_ms())
                await self.storage.atomic_accrue_idle_warm_cu(
                    ep.id,
                    rate_per_hr=rate,
                    now_ts=post_detach_ts,
                    include_lifecycle_states=True,
                )
                already_absent = True
            elif ep.provider_runtime_id is None:
                if ep.session_name is None:
                    err_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state="error",
                        last_error="CLEANUP_UNKNOWN: missing runtime ID and session name",
                    )
                    self._emit_state_change(err_ep)
                    raise EndpointError(
                        "ENDPOINT_CLEANUP_UNKNOWN",
                        f"Cannot verify absence of endpoint '{ep.id}' without runtime/session ID",
                        status_code=502,
                    )
                confirmed, matched_rt, verify_err = (
                    await self._verify_absent_or_stop_unknown_session(
                        provider,
                        ep,
                        ep.session_name,
                        job_id=f"ep-{ep.id[:12]}-sleep",
                    )
                )
                if confirmed:
                    already_absent = True
                else:
                    err_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state="error",
                        provider_runtime_id=matched_rt,
                        session_name=ep.session_name,
                        last_error=_sanitize_error_text(f"CLEANUP_UNKNOWN: {verify_err}"),
                    )
                    self._emit_state_change(err_ep)
                    await self.storage.update_account_status(
                        ep.account_id,
                        status=AccountStatus.FROZEN,
                        frozen_provider_mode=self._current_provider_mode(),
                    )
                    raise EndpointError(
                        "ENDPOINT_CLEANUP_UNKNOWN",
                        f"Cannot verify release of session '{target}': {verify_err}",
                        status_code=502,
                    )

            if not already_absent:
                stopped, stop_err = await self._stop_and_verify_runtime(
                    provider,
                    ep,
                    resolved_target,
                    ep.session_name,
                    job_id=f"ep-{ep.id}-sleep",
                    allow_reclaimed_absence=allow_reclaimed_absence,
                )
                post_stop_ts = None if now_ts is None else max(now_ts, now_ms())
                await self.storage.atomic_accrue_idle_warm_cu(
                    ep.id,
                    rate_per_hr=rate,
                    now_ts=post_stop_ts,
                    include_lifecycle_states=True,
                )
                if not stopped:
                    err_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state="error",
                        provider_runtime_id=ep.provider_runtime_id or resolved_target,
                        session_name=ep.session_name,
                        last_error=_sanitize_error_text(f"CLEANUP_UNKNOWN: {stop_err}"),
                    )
                    self._emit_state_change(err_ep)
                    await self.storage.update_account_status(
                        ep.account_id,
                        status=AccountStatus.FROZEN,
                        frozen_provider_mode=self._current_provider_mode(),
                    )
                    raise EndpointError(
                        "ENDPOINT_CLEANUP_UNKNOWN",
                        f"Remote runtime '{resolved_target}' release unconfirmed ({stop_err}); "
                        "runtime ID preserved and account frozen for safety",
                        status_code=502,
                    )

        await self._delete_worker_token(ep.id)
        self._last_failure_counted_mono.pop(ep.id, None)
        self._cb_confirming.discard(ep.id)
        if detach_only:
            self._adopted_manual_rearm.add(ep.id)
        if circuit_breaker_tripped:
            if self._circuit_breaker_rewake_cooldown_seconds > 0:
                self._circuit_breaker_cooldown_until[ep.id] = (
                    time.monotonic() + self._circuit_breaker_rewake_cooldown_seconds
                )
            if ep.adopted_external:
                self._adopted_manual_rearm.add(ep.id)
        updated = await self.storage.update_endpoint_state(
            ep.id,
            state="sleeping",
            clear_runtime=True,
            clear_hunting=True,
            clear_error=True,
        )
        if updated is None:
            raise RuntimeError("Endpoint disappeared during sleep")
        if pause_reason is not None:
            if updated.lifecycle_mode == "always_on":
                paused = await self.storage.update_endpoint_always_on_state(
                    updated.id,
                    keep_warm_active=False,
                    pause_reason=pause_reason,
                    rewake_attempts=0,
                    clear_next_rewake_at=True,
                )
                if paused is not None:
                    updated = paused
            else:
                paused = await self.storage.update_endpoint_config(
                    updated.id, pause_reason=pause_reason
                )
                if paused is not None:
                    updated = paused
        self._emit_state_change(updated)
        return updated

    async def acknowledge_stopped(
        self, endpoint_id: str, *, note: str
    ) -> ModelEndpointRecord:
        """Admin-audited escape hatch for an endpoint stuck in error/stopping after operator
        verifies absence in the cloud provider console (Pi P1-1)."""
        async with self._lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            if (
                ep.state == "sleeping"
                and not ep.provider_runtime_id
                and not ep.session_name
            ):
                return ep
            current_mode = self._current_provider_mode()
            if ep.provider_mode not in (current_mode, "legacy_unknown"):
                raise EndpointError(
                    "CROSS_MODE_RELEASE_BLOCKED",
                    f"Refusing to acknowledge '{ep.provider_mode}' endpoint "
                    f"in '{current_mode}' mode",
                    status_code=502,
                )
            stuck_sleeping = ep.state == "sleeping" and bool(
                ep.provider_runtime_id or ep.session_name
            )
            if ep.state not in ("error", "stopping") and not stuck_sleeping:
                raise EndpointError(
                    "ENDPOINT_STATE_INVALID",
                    f"Endpoint '{endpoint_id}' is in state '{ep.state}'; sleep it normally first",
                    status_code=409,
                )
            if ep.provider_mode == current_mode:
                provider = await self._provider_for_endpoint(ep)
                if provider.capabilities().supports_session_list:
                    try:
                        sessions = await provider.list_sessions(ep.account_id)
                    except Exception as exc:
                        raise EndpointError(
                            "PROVIDER_CHECK_FAILED",
                            f"Cannot verify absence before manual acknowledgement: {exc}",
                            status_code=502,
                        ) from exc
                    if any(
                        (ep.provider_runtime_id and s.endpoint_id == ep.provider_runtime_id)
                        or (ep.session_name and s.local_name == ep.session_name)
                        for s in sessions
                    ):
                        raise EndpointError(
                            "ENDPOINT_REMOTE_STILL_ACTIVE",
                            "Remote runtime for endpoint is still reported active; "
                            "sleep/stop it before acknowledging",
                            status_code=409,
                        )
            rate = self._billing_rate_for_endpoint(ep)
            await self.storage.atomic_accrue_idle_warm_cu(
                ep.id,
                rate_per_hr=rate,
                include_lifecycle_states=True,
            )
            drain_task = self._drain_tasks.pop(endpoint_id, None)
            if drain_task is not None and not drain_task.done():
                drain_task.cancel()
            self._last_failure_counted_mono.pop(ep.id, None)
            self._cb_confirming.discard(ep.id)
            self._circuit_breaker_cooldown_until.pop(ep.id, None)
            self._adopted_manual_rearm.discard(ep.id)
            await self._delete_worker_token(ep.id)
            updated = await self.storage.update_endpoint_state(
                ep.id,
                state="sleeping",
                clear_runtime=True,
                clear_hunting=True,
                health_failures=0,
                last_error=f"ACKNOWLEDGED_STOPPED: {note}"[:500],
                bump_epoch=True,
            )
            if updated is None:
                raise RuntimeError("Endpoint disappeared during acknowledge_stopped")
            self._emit_state_change(updated)
            return updated

    @asynccontextmanager
    async def _bounded_lock_for(
        self, endpoint_id: str, *, timeout_seconds: float = 30.0
    ) -> AsyncGenerator[None]:
        lock = self._lock_for(endpoint_id)
        try:
            async with asyncio.timeout(timeout_seconds):
                await lock.acquire()
        except TimeoutError as exc:
            raise EndpointError(
                "ENDPOINT_BUSY",
                f"Endpoint '{endpoint_id}' is busy (e.g. cold-starting); retry shortly",
                status_code=409,
            ) from exc
        try:
            yield
        finally:
            lock.release()

    async def sleep(
        self, endpoint_id: str, *, detach_only: bool = False
    ) -> ModelEndpointRecord:
        """Fail-closed stop of remote runtime (or detach-only leaving browser VM alive)."""
        orig_epoch: int | None = None
        orig_rt_id: str | None = None
        # Record intended cancel mode BEFORE signaling _wake_cancel so adoption bootstrap
        # preserves the binding for managed `colab stop` when detach_only=False.
        self._cancel_mode[endpoint_id] = "detach" if detach_only else "release"
        try:
            # Signal any active hunting or async wake loop immediately so sleep doesn't wait
            w_ev = self._wake_cancel.get(endpoint_id)
            if w_ev is not None:
                w_ev.set()
            ev = self._hunting_cancel.get(endpoint_id)
            if ev is not None:
                ev.set()
            async with self._bounded_lock_for(endpoint_id):
                ep = await self.storage.get_endpoint(endpoint_id)
                if ep is None:
                    raise EndpointError(
                        "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                    )
                if self._inflight.get(endpoint_id, 0) <= 0:
                    return await self._sleep_unlocked(
                        ep, pause_reason="manual", detach_only=detach_only
                    )
                orig_epoch = ep.lease_epoch
                orig_rt_id = ep.provider_runtime_id
                if ep.lifecycle_mode == "always_on":
                    await self.storage.update_endpoint_always_on_state(
                        ep.id,
                        keep_warm_active=False,
                        pause_reason="manual",
                        rewake_attempts=0,
                        clear_next_rewake_at=True,
                    )
                else:
                    await self.storage.update_endpoint_config(ep.id, pause_reason="manual")
                if ep.state == "warm":
                    draining_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state="draining",
                        expected_state="warm",
                        expected_epoch=orig_epoch,
                    )
                    self._emit_state_change(draining_ep)
                # Always arm hard-bounded drain owner so caller timeout/disconnect NEVER strands
                # the endpoint in 'draining' forever (R-09 P1-A, G-07).
                self._schedule_drain_sleep(
                    ep.id,
                    expected_epoch=orig_epoch,
                    expected_rt_id=orig_rt_id,
                    pause_reason="manual",
                    detach_only=detach_only,
                )
            # Wait for in-flight requests OUTSIDE _lock_for so concurrent invokes fail fast (503)
            await self._wait_inflight_drain(endpoint_id, max_wait_seconds=self._max_drain_seconds)
            async with self._bounded_lock_for(endpoint_id):
                ep = await self.storage.get_endpoint(endpoint_id)
                if ep is None:
                    raise EndpointError(
                        "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                    )
                if ep.state == "sleeping" and not ep.provider_runtime_id and not ep.session_name:
                    return ep
                # Lease-epoch CAS guard (R-09): do not stop a freshly re-woken runtime
                if ep.lease_epoch != orig_epoch or ep.provider_runtime_id != orig_rt_id:
                    return ep
                return await self._sleep_unlocked(
                    ep, pause_reason="manual", detach_only=detach_only
                )
        finally:
            self._cancel_mode.pop(endpoint_id, None)

    async def update_endpoint(
        self,
        endpoint_id: str,
        req: UpdateEndpointRequest,
        *,
        validated_max_model_len: int | None = None,
        set_validated_max_model_len: bool = False,
        validator: Callable[[ModelEndpointRecord], Awaitable[dict[str, Any]]] | None = None,
    ) -> ModelEndpointRecord:
        """Atomically update endpoint config under per-endpoint lock."""
        runtime_bound_fields = {
            "model_name",
            "model_revision",
            "model_file",
            "quantization",
            "accelerator",
            "accelerator_fallback",
            "hunting_config",
            "engine",
            "max_model_len",
            "engine_config",
        }
        mutating_runtime = bool(req.model_fields_set & runtime_bound_fields)
        async with self._bounded_lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            if mutating_runtime and ep.state != "sleeping":
                raise EndpointError(
                    "ENDPOINT_MUST_BE_SLEEPING",
                    f"Endpoint '{endpoint_id}' is '{ep.state}'; sleep it before changing "
                    "model, model_file, quantization, accelerator, fallback/hunting config, "
                    "engine, max_model_len, or engine_config",
                    status_code=409,
                )
            if ep.state in ("hunting", "warming", "draining", "stopping"):
                raise EndpointError(
                    "ENDPOINT_BUSY",
                    f"Endpoint '{endpoint_id}' is transitioning ('{ep.state}'); retry shortly",
                    status_code=409,
                )
            overrides: dict[str, Any] = {}
            if validator is not None:
                overrides = await validator(ep)

            target_mode = req.lifecycle_mode or ep.lifecycle_mode
            keep_warm_val: bool | None = None
            pause_reason_val: EndpointPauseReason | None = None
            clear_pause = False
            reset_rewake = False

            if target_mode == "scale_to_zero":
                keep_warm_val = False
                clear_pause = True
                reset_rewake = True
            else:
                if "keep_warm_active" in req.model_fields_set and req.keep_warm_active is not None:
                    keep_warm_val = req.keep_warm_active
                    if req.keep_warm_active:
                        clear_pause = True
                        reset_rewake = True
                    else:
                        pause_reason_val = "manual"
                elif ep.lifecycle_mode != "always_on" and ep.state == "warm":
                    keep_warm_val = True
                    clear_pause = True
                    reset_rewake = True

            set_max_len = (
                "max_model_len" in req.model_fields_set
                or set_validated_max_model_len
                or bool(overrides.get("set_max_model_len"))
            )
            eff_max_len = (
                overrides["max_model_len"]
                if overrides.get("set_max_model_len")
                else (
                    validated_max_model_len
                    if set_validated_max_model_len
                    else (
                        req.max_model_len
                        if "max_model_len" in req.model_fields_set
                        else validated_max_model_len
                    )
                )
            )
            set_rev = "model_revision" in req.model_fields_set or bool(
                overrides.get("set_model_revision")
            )
            eff_rev = (
                overrides["model_revision"]
                if overrides.get("set_model_revision")
                else req.model_revision
            )
            set_file = "model_file" in req.model_fields_set or bool(
                overrides.get("set_model_file")
            )
            eff_file = (
                overrides["model_file"] if overrides.get("set_model_file") else req.model_file
            )
            set_cfg = "engine_config" in req.model_fields_set or bool(
                overrides.get("set_engine_config")
            )
            eff_cfg = (
                overrides["engine_config"]
                if overrides.get("set_engine_config")
                else req.engine_config
            )
            eff_engine = overrides.get("engine") or req.engine
            eff_hunting = (
                req.hunting_config.merge_into(ep.hunting_config)
                if req.hunting_config is not None
                else None
            )
            updated = await self.storage.update_endpoint_config(
                endpoint_id,
                name=req.name,
                lifecycle_mode=req.lifecycle_mode,
                keep_warm_active=keep_warm_val,
                pause_reason=pause_reason_val,
                clear_pause_reason=clear_pause,
                idle_ttl_seconds=req.idle_ttl_seconds,
                max_session_seconds=req.max_session_seconds,
                max_daily_cu=req.max_daily_cu,
                model_name=req.model_name,
                model_revision=eff_rev,
                set_model_revision=set_rev,
                model_file=eff_file,
                set_model_file=set_file,
                quantization=req.quantization,
                accelerator=req.accelerator,
                accelerator_fallback=req.accelerator_fallback,
                set_accelerator_fallback="accelerator_fallback" in req.model_fields_set,
                hunting_config=eff_hunting,
                set_hunting_config="hunting_config" in req.model_fields_set,
                schedule_config=req.schedule_config,
                set_schedule_config="schedule_config" in req.model_fields_set,
                engine=eff_engine,
                max_model_len=eff_max_len,
                set_max_model_len=set_max_len,
                engine_config=eff_cfg,
                set_engine_config=set_cfg,
                reset_rewake=reset_rewake,
            )
            if updated is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )

            # If max_daily_cu was lowered to/below today's accrued usage while warm, stop now.
            today = time.strftime("%Y-%m-%d", time.gmtime())
            used_today = updated.daily_estimated_cu if updated.daily_cu_date >= today else 0.0
            if updated.state == "warm" and used_today >= updated.max_daily_cu:
                if updated.lifecycle_mode == "always_on":
                    paused = await self.storage.update_endpoint_always_on_state(
                        updated.id,
                        keep_warm_active=False,
                        pause_reason="daily_budget",
                        rewake_attempts=0,
                        clear_next_rewake_at=True,
                    )
                    if paused is not None:
                        updated = paused
                if self._inflight.get(endpoint_id, 0) > 0:
                    draining = await self.storage.update_endpoint_state(
                        updated.id, state="draining"
                    )
                    if draining is not None:
                        updated = draining
                    self._emit_state_change(updated)
                    self._schedule_drain_sleep(
                        updated.id,
                        expected_epoch=updated.lease_epoch,
                        expected_rt_id=updated.provider_runtime_id,
                    )
                else:
                    updated = await self._sleep_unlocked(updated, pause_reason="daily_budget")
                return updated

            # If upgraded from scale_to_zero -> always_on while warm, persist its token to vault
            if (
                updated.lifecycle_mode == "always_on"
                and updated.state == "warm"
                and updated.provider_runtime_id
                and updated.id in self._worker_tokens
            ):
                await self._save_worker_token(
                    updated.id,
                    self._worker_tokens[updated.id],
                    lease_epoch=updated.lease_epoch,
                    provider_runtime_id=updated.provider_runtime_id,
                )

            self._emit_state_change(updated)
            return updated

    async def delete_endpoint(self, endpoint_id: str) -> None:
        """Atomically stop any active/unverified runtime and delete endpoint under one lock."""
        needs_drain = False
        orig_epoch: int | None = None
        orig_rt_id: str | None = None
        # Signal any active hunting or async wake loop immediately so sleep doesn't wait
        w_ev = self._wake_cancel.get(endpoint_id)
        if w_ev is not None:
            w_ev.set()
        ev = self._hunting_cancel.get(endpoint_id)
        if ev is not None:
            ev.set()
        async with self._bounded_lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            orig_epoch = ep.lease_epoch
            orig_rt_id = ep.provider_runtime_id
            if self._inflight.get(endpoint_id, 0) > 0:
                needs_drain = True
                if ep.state == "warm":
                    draining_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state="draining",
                        expected_state="warm",
                        expected_epoch=orig_epoch,
                    )
                    self._emit_state_change(draining_ep)
                self._schedule_drain_sleep(
                    ep.id, expected_epoch=orig_epoch, expected_rt_id=orig_rt_id
                )
        if needs_drain:
            await self._wait_inflight_drain(endpoint_id, max_wait_seconds=self._max_drain_seconds)
        lock_obj = self._lock_for(endpoint_id)
        async with self._bounded_lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            # Allow clean background drain completion of THIS SAME lease epoch (state='sleeping',
            # runtime cleared) without raising spurious 409; reject only genuine concurrent re-wake
            # or foreign runtime mutation (P2-03).
            same_epoch_drained = (
                ep.lease_epoch == orig_epoch
                and ep.state == "sleeping"
                and not ep.provider_runtime_id
                and not ep.session_name
            )
            if not same_epoch_drained and (
                ep.lease_epoch != orig_epoch or ep.provider_runtime_id != orig_rt_id
            ):
                raise EndpointError(
                    "ENDPOINT_BUSY",
                    f"Endpoint '{endpoint_id}' lease changed concurrently during delete",
                    status_code=409,
                )
            needs_stop = ep.state in ("warm", "warming", "draining", "stopping") or bool(
                ep.provider_runtime_id or ep.session_name
            )
            if needs_stop:
                await self._sleep_unlocked(ep)
            deleted = await self.storage.delete_endpoint_if_clean(endpoint_id)
            if not deleted:
                raise EndpointError(
                    "ENDPOINT_BUSY",
                    f"Endpoint '{endpoint_id}' could not be deleted safely because it is not idle",
                    status_code=409,
                )
            drain_task = self._drain_tasks.pop(endpoint_id, None)
            if drain_task is not None and not drain_task.done():
                drain_task.cancel()
            self._last_failure_counted_mono.pop(ep.id, None)
            self._cb_confirming.discard(ep.id)
            self._circuit_breaker_cooldown_until.pop(ep.id, None)
            self._adopted_manual_rearm.discard(ep.id)
            await self._delete_worker_token(ep.id)
            self._inflight.pop(endpoint_id, None)
            self._inflight_zero.pop(endpoint_id, None)
        if self._locks.get(endpoint_id) is lock_obj and not lock_obj.locked():
            self._locks.pop(endpoint_id, None)

    async def _record_worker_failure(self, ep: ModelEndpointRecord, err_code: str) -> None:
        """Atomically increment health_failures under CAS; trip circuit breaker at threshold.

        When ``_failure_dedup_window_seconds > 0``, rapid consecutive/concurrent failures on
        the same lease epoch coalesce into a single strike so client retry bursts cannot
        instantly trip the circuit breaker and terminate a healthy scarce GPU.
        """
        prev_marker: tuple[int, float] | None = None
        new_marker: tuple[int, float] | None = None
        if self._failure_dedup_window_seconds > 0:
            now_m = time.monotonic()
            prev_marker = self._last_failure_counted_mono.get(ep.id)
            if (
                prev_marker is not None
                and prev_marker[0] == ep.lease_epoch
                and (now_m - prev_marker[1]) < self._failure_dedup_window_seconds
            ):
                logger.info(
                    "Coalescing rapid worker failure (%s) on endpoint '%s' "
                    "(%.1fs < %.1fs dedup window; preserving runtime against retry bursts)",
                    err_code,
                    ep.id,
                    now_m - prev_marker[1],
                    self._failure_dedup_window_seconds,
                )
                return
            new_marker = (ep.lease_epoch, now_m)
            # Set synchronously before await so concurrent failures coalesce too.
            self._last_failure_counted_mono[ep.id] = new_marker

        updated, tripped = await self.storage.atomic_record_endpoint_worker_failure(
            ep.id,
            expected_epoch=ep.lease_epoch,
            threshold=_MAX_HEALTH_FAILURES,
            err_code=err_code,
        )
        if updated is None:
            if new_marker is not None and self._last_failure_counted_mono.get(ep.id) == new_marker:
                if prev_marker is None:
                    self._last_failure_counted_mono.pop(ep.id, None)
                else:
                    self._last_failure_counted_mono[ep.id] = prev_marker
            return
        if tripped:
            self._emit_state_change(updated)
            if self._circuit_breaker_confirm_probe:
                self._record_deploy_event(
                    ep.id,
                    f"连续失败达熔断阈值 ({updated.health_failures}/{_MAX_HEALTH_FAILURES}, "
                    f"{err_code}), 进入 {round(self._circuit_breaker_grace_seconds)}s "
                    "宽限期并复检健康状态...",
                    stage="draining",
                )
            self._schedule_drain_sleep(
                ep.id,
                expected_epoch=updated.lease_epoch,
                expected_rt_id=updated.provider_runtime_id,
                allow_reclaimed_absence=True,
                confirm_before_stop=self._circuit_breaker_confirm_probe,
                circuit_breaker_tripped=True,
            )

    async def _record_worker_success(self, ep: ModelEndpointRecord) -> None:
        self._last_failure_counted_mono.pop(ep.id, None)
        await self.storage.atomic_reset_endpoint_worker_failures(
            ep.id, expected_epoch=ep.lease_epoch
        )

    async def _validate_remote_response[T: BaseModel](
        self, ep: ModelEndpointRecord, model_cls: type[T], raw: dict[str, Any]
    ) -> T:
        try:
            validated = model_cls.model_validate(raw)
        except ValidationError as exc:
            logger.warning(
                "Remote runtime response validation failed for endpoint %s (%s): %s",
                ep.id,
                model_cls.__name__,
                exc.errors(include_url=False, include_input=False),
            )
            await self._record_worker_failure(ep, "ENDPOINT_INVALID_RESPONSE")
            raise EndpointError(
                "ENDPOINT_INVALID_RESPONSE",
                "Remote runtime returned malformed response schema",
                status_code=502,
            ) from exc
        await self._record_worker_success(ep)
        return validated

    async def _invoke_remote_json(
        self,
        ep: ModelEndpointRecord,
        path: str,
        payload: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
        request_timeout_seconds: int = 120,
        record_health: bool = True,
    ) -> dict[str, Any]:
        """Send JSON to remote loopback worker and download raw JSON response (never via stdout)."""
        provider = await self._provider_for_endpoint(ep)
        req_id = uuid.uuid4().hex[:10]
        job_id = f"ep-{ep.id}-{req_id}"
        req_name = f"gpuboats_ep_req_{req_id}.json"
        resp_name = f"gpuboats_ep_resp_{req_id}.json"
        remote_req = f"{_REMOTE_CONTENT_DIR}/{req_name}"
        remote_resp = f"{_REMOTE_CONTENT_DIR}/{resp_name}"
        session = ep.session_name or ep.id
        payload_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        stream_fn = getattr(provider, "execute_script_stream", None)

        # Single-roundtrip inline fast path for <= 48 KiB chat/translation requests:
        # collapses upload + exec + download + cleanup (4 CLIs) into 1 exec with
        # log_stdout_to_disk=False (zero prompt/response ever touches disk).
        if stream_fn is not None and len(payload_bytes) <= 48_000 and path == "/chat/completions":
            import base64

            b64_payload = base64.b64encode(payload_bytes).decode("ascii")
            resp_b64_chunks: list[str] = []

            async def _on_inline_line(line: str) -> None:
                s = line.strip()
                if s.startswith("GPUBOATS_JSON_B64:"):
                    resp_b64_chunks.append(s[len("GPUBOATS_JSON_B64:") :])

            with tempfile.TemporaryDirectory(prefix="boats-ep-fast-") as tmp:
                caller = Path(tmp) / "call_inline.py"
                caller.write_text(
                    "def _gpuboats_call():\n"
                    "    import base64, json, os, pathlib, sys, urllib.error, urllib.request\n"
                    "    base = pathlib.Path(\n"
                    f"        os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r}\n"
                    "    )\n"
                    "    tok = (base / '.gpuboats_ep_token').read_text(encoding='utf-8').strip()\n"
                    f"    data = base64.b64decode({b64_payload!r})\n"
                    "    hdrs = {'Content-Type': 'application/json', 'X-Worker-Token': tok, "
                    f"'X-Request-Id': {req_id!r}}}\n"
                    f"    url = 'http://127.0.0.1:{ep.worker_port}{path}'\n"
                    "    req = urllib.request.Request(\n"
                    "        url, data=data, headers=hdrs, method='POST'\n"
                    "    )\n"
                    "    try:\n"
                    "        with urllib.request.urlopen(req, timeout=150) as r:\n"
                    f"            raw_out = r.read({MAX_RESPONSE_BYTES} + 1)\n"
                    f"            if len(raw_out) > {MAX_RESPONSE_BYTES}:\n"
                    "                sys.stderr.write('RESPONSE_TOO_LARGE\\n')\n"
                    "                sys.exit(2)\n"
                    "            enc = base64.b64encode(raw_out).decode('ascii')\n"
                    "            print('GPUBOATS_JSON_B64:' + enc, flush=True)\n"
                    "    except urllib.error.HTTPError as he:\n"
                    "        if he.code in (400, 422):\n"
                    "            err_txt = he.read(4096).decode('utf-8', errors='replace')\n"
                    "            err_b = json.dumps({'__gpuboats_client_error__': he.code, "
                    "'message': err_txt}).encode('utf-8')\n"
                    "            print('GPUBOATS_JSON_B64:' + base64.b64encode(err_b)"
                    ".decode('ascii'), flush=True)\n"
                    "        else:\n"
                    "            raise\n"
                    "try:\n"
                    "    _gpuboats_call()\n"
                    "finally:\n"
                    "    del _gpuboats_call\n"
                    "    try:\n"
                    "        _gip = get_ipython()  # type: ignore[name-defined]\n"
                    "        if _gip is not None:\n"
                    "            _ih_l = _gip.user_ns.get('_ih')\n"
                    "            if isinstance(_ih_l, list) and len(_ih_l) > 8:\n"
                    "                del _ih_l[:-4]\n"
                    "    except Exception:\n"
                    "        pass\n",
                    encoding="utf-8",
                )
                res = await stream_fn(
                    ep.account_id,
                    session,
                    caller,
                    job_id=job_id,
                    on_stdout_line=_on_inline_line,
                    timeout_seconds=165,
                    cancel_event=cancel_event,
                )
                if res.cancelled:
                    abort_t = asyncio.create_task(
                        self._send_remote_cancel(provider, ep, session, req_id)
                    )
                    self._cleanup_tasks.add(abort_t)
                    abort_t.add_done_callback(self._cleanup_tasks.discard)
                    raise EndpointError(
                        "REQUEST_CANCELLED",
                        "Inference request was cancelled by caller",
                        status_code=499,
                    )
                if res.returncode != 0:
                    if "RESPONSE_TOO_LARGE" in (res.stderr or ""):
                        raise EndpointError(
                            "RESPONSE_TOO_LARGE",
                            f"Inference response exceeds {MAX_RESPONSE_BYTES} byte limit",
                            status_code=502,
                        )
                    if record_health:
                        await self._record_worker_failure(ep, "ENDPOINT_INVOKE_FAILED")
                    raise EndpointError(
                        "ENDPOINT_INVOKE_FAILED",
                        f"Remote worker call failed (rc={res.returncode})",
                        status_code=502,
                    )
                if not resp_b64_chunks:
                    if record_health:
                        await self._record_worker_failure(ep, "ENDPOINT_RESPONSE_MISSING")
                    raise EndpointError(
                        "ENDPOINT_RESPONSE_MISSING",
                        "Remote runtime returned empty inline response",
                        status_code=502,
                    )
                try:
                    raw_bytes = base64.b64decode("".join(resp_b64_chunks))
                    raw_obj = json.loads(raw_bytes.decode("utf-8"))
                    if not isinstance(raw_obj, dict):
                        raise TypeError("Remote worker JSON root must be an object")
                    parsed = dict(raw_obj)
                except (ValueError, TypeError) as exc:
                    if record_health:
                        await self._record_worker_failure(ep, "ENDPOINT_INVALID_RESPONSE")
                    raise EndpointError(
                        "ENDPOINT_INVALID_RESPONSE",
                        "Remote runtime returned invalid JSON response",
                        status_code=502,
                    ) from exc
                client_err_code = parsed.get("__gpuboats_client_error__")
                if isinstance(client_err_code, int) and 400 <= client_err_code < 500:
                    detail_msg = str(parsed.get("message") or "Invalid inference request")[:500]
                    raise EndpointError(
                        "ENDPOINT_BAD_REQUEST",
                        detail_msg,
                        status_code=client_err_code,
                    )
                return parsed

        with tempfile.TemporaryDirectory(prefix="boats-ep-call-") as tmp:
            tmp_dir = Path(tmp)
            req_file = tmp_dir / "req.json"
            req_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            try:
                up_req = await provider.upload(
                    ep.account_id, session, req_file, remote_req, job_id=job_id
                )
                if up_req.returncode != 0:
                    if record_health:
                        await self._record_worker_failure(ep, "ENDPOINT_UPLOAD_FAILED")
                    raise EndpointError(
                        "ENDPOINT_UPLOAD_FAILED",
                        f"Failed to upload inference payload (rc={up_req.returncode})",
                        status_code=502,
                    )

                response_limit = (
                    180 * 1024**2 if ep.capability == "audio" else MAX_RESPONSE_BYTES
                )
                req_timeout = max(30, int(request_timeout_seconds))
                caller = tmp_dir / "call.py"
                caller.write_text(
                    "def _gpuboats_call():\n"
                    "    import json, os, pathlib, sys, threading, time, urllib.error, "
                    "urllib.request\n"
                    "    base = pathlib.Path(\n"
                    f"        os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r}\n"
                    "    )\n"
                    "    tok = (base / '.gpuboats_ep_token').read_text(encoding='utf-8').strip()\n"
                    f"    req_p = base / {req_name!r}\n"
                    f"    resp_p = base / {resp_name!r}\n"
                    f"    max_b = {response_limit}\n"
                    f"    req_timeout = {req_timeout}\n"
                    "    done_ev = threading.Event()\n"
                    "    def _hb():\n"
                    "        t0 = time.monotonic()\n"
                    "        while not done_ev.wait(30.0):\n"
                    "            print(f'INVOKE_WAIT:{int(time.monotonic() - t0)}s', flush=True)\n"
                    "    if req_timeout > 120:\n"
                    "        threading.Thread(target=_hb, daemon=True).start()\n"
                    "    try:\n"
                    "        data = req_p.read_bytes()\n"
                    "        hdrs = {'Content-Type': 'application/json', 'X-Worker-Token': tok}\n"
                    f"        url = 'http://127.0.0.1:{ep.worker_port}{path}'\n"
                    "        req = urllib.request.Request(\n"
                    "            url, data=data, headers=hdrs, method='POST'\n"
                    "        )\n"
                    "        try:\n"
                    "            with urllib.request.urlopen(req, timeout=req_timeout) as r:\n"
                    "                raw_out = r.read(max_b + 1)\n"
                    "                if len(raw_out) > max_b:\n"
                    "                    sys.stderr.write('RESPONSE_TOO_LARGE\\n')\n"
                    "                    sys.exit(2)\n"
                    "                resp_p.write_bytes(raw_out)\n"
                    "        except urllib.error.HTTPError as he:\n"
                    "            if he.code in (400, 422):\n"
                    "                err_txt = he.read(4096).decode('utf-8', errors='replace')\n"
                    "                resp_p.write_text(json.dumps({\n"
                    "                    '__gpuboats_client_error__': he.code,\n"
                    "                    'message': err_txt,\n"
                    "                }), encoding='utf-8')\n"
                    "            else:\n"
                    "                raise\n"
                    "    finally:\n"
                    "        done_ev.set()\n"
                    "        req_p.unlink(missing_ok=True)\n"
                    "        now_s = time.time()\n"
                    "        for stale in base.glob('gpuboats_ep_*_*.json'):\n"
                    "            try:\n"
                    "                age_s = now_s - stale.stat().st_mtime\n"
                    "                if stale.name != resp_p.name and age_s > 300:\n"
                    "                    stale.unlink(missing_ok=True)\n"
                    "            except OSError:\n"
                    "                pass\n"
                    "try:\n"
                    "    _gpuboats_call()\n"
                    "finally:\n"
                    "    del _gpuboats_call\n"
                    "    try:\n"
                    "        _gip = get_ipython()  # type: ignore[name-defined]\n"
                    "        if _gip is not None:\n"
                    "            _ih_l = _gip.user_ns.get('_ih')\n"
                    "            if isinstance(_ih_l, list) and len(_ih_l) > 8:\n"
                    "                del _ih_l[:-4]\n"
                    "    except Exception:\n"
                    "        pass\n",
                    encoding="utf-8",
                )
                res = await provider.execute_script(
                    ep.account_id,
                    session,
                    caller,
                    job_id=job_id,
                    timeout_seconds=req_timeout + 60,
                    cancel_event=cancel_event,
                )
                if res.cancelled:
                    raise EndpointError(
                        "REQUEST_CANCELLED",
                        "Inference request was cancelled by caller",
                        status_code=499,
                    )
                if res.returncode != 0:
                    if "RESPONSE_TOO_LARGE" in (res.stderr or ""):
                        raise EndpointError(
                            "RESPONSE_TOO_LARGE",
                            f"Inference response exceeds {response_limit} byte limit",
                            status_code=502,
                        )
                    if record_health:
                        await self._record_worker_failure(ep, "ENDPOINT_INVOKE_FAILED")
                    raise EndpointError(
                        "ENDPOINT_INVOKE_FAILED",
                        f"Remote worker call failed (rc={res.returncode})",
                        status_code=502,
                    )

                local_resp = tmp_dir / "resp.json"
                dl = await provider.download(
                    ep.account_id,
                    session,
                    remote_resp,
                    local_resp,
                    job_id=job_id,
                    max_bytes=response_limit,
                )
                if dl.returncode != 0 or not local_resp.exists():
                    if "ARTIFACT_TOO_LARGE" in (dl.stderr or ""):
                        raise EndpointError(
                            "RESPONSE_TOO_LARGE",
                            f"Inference response exceeds {response_limit} byte limit",
                            status_code=502,
                        )
                    if record_health:
                        await self._record_worker_failure(ep, "ENDPOINT_RESPONSE_MISSING")
                    raise EndpointError(
                        "ENDPOINT_RESPONSE_MISSING",
                        "Failed to download inference response from runtime",
                        status_code=502,
                    )
                if local_resp.stat().st_size > response_limit:
                    local_resp.unlink(missing_ok=True)
                    raise EndpointError(
                        "RESPONSE_TOO_LARGE",
                        f"Inference response exceeds {response_limit} byte limit",
                        status_code=502,
                    )
                try:
                    raw_obj = json.loads(local_resp.read_text(encoding="utf-8"))
                    if not isinstance(raw_obj, dict):
                        raise TypeError("Remote worker JSON root must be an object")
                    parsed = dict(raw_obj)
                except (ValueError, TypeError, OSError) as exc:
                    if record_health:
                        await self._record_worker_failure(ep, "ENDPOINT_INVALID_RESPONSE")
                    raise EndpointError(
                        "ENDPOINT_INVALID_RESPONSE",
                        "Remote runtime returned invalid JSON response",
                        status_code=502,
                    ) from exc
                client_err_code = parsed.get("__gpuboats_client_error__")
                if isinstance(client_err_code, int) and 400 <= client_err_code < 500:
                    # Remote 4xx client input errors MUST NOT trip the worker circuit breaker.
                    detail_msg = str(parsed.get("message") or "Invalid inference request")[:500]
                    raise EndpointError(
                        "ENDPOINT_BAD_REQUEST",
                        detail_msg,
                        status_code=client_err_code,
                    )
                return parsed
            finally:
                # Run remote JSON cleanup asynchronously so HTTP inference latency is not
                # blocked by an extra Colab CLI round-trip, while keeping clean_task tracked
                # for graceful drain in shutdown() (P2-06, P2-12).
                clean_task = asyncio.create_task(
                    self._cleanup_remote_json_files(
                        provider, ep.account_id, session, job_id, req_name, resp_name
                    )
                )
                self._cleanup_tasks.add(clean_task)
                clean_task.add_done_callback(self._cleanup_tasks.discard)

    async def _cleanup_remote_json_files(
        self,
        provider: ComputeProvider,
        account_id: str,
        session: str,
        job_id: str,
        req_name: str,
        resp_name: str,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="boats-ep-clean-") as ctmp:
            cleaner = Path(ctmp) / "clean.py"
            cleaner.write_text(
                "import os, pathlib, time\n"
                "base = pathlib.Path(\n"
                f"    os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r}\n"
                ")\n"
                "now = time.time()\n"
                f"for name in ({req_name!r}, {resp_name!r}):\n"
                "    (base / name).unlink(missing_ok=True)\n"
                "for stale in base.glob('gpuboats_ep_*_*.json'):\n"
                "    try:\n"
                "        if (now - stale.stat().st_mtime) > 600:\n"
                "            stale.unlink(missing_ok=True)\n"
                "    except OSError:\n"
                "        pass\n",
                encoding="utf-8",
            )
            for attempt in range(2):
                try:
                    clean_res = await provider.execute_script(
                        account_id,
                        session,
                        cleaner,
                        job_id=f"{job_id}-clean-{attempt}",
                        timeout_seconds=30,
                    )
                    if clean_res.returncode == 0:
                        return
                    logger.warning(
                        "Remote JSON cleanup for %s exited rc=%d (attempt %d/2)",
                        job_id,
                        clean_res.returncode,
                        attempt + 1,
                    )
                except Exception as clean_exc:
                    logger.warning(
                        "Remote JSON cleanup for %s failed (attempt %d/2): %r",
                        job_id,
                        attempt + 1,
                        clean_exc,
                    )
                if attempt == 0:
                    await asyncio.sleep(0.2)

    def _on_bg_wake_done(self, task: asyncio.Task[Any]) -> None:
        self._bg_tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.warning("Background endpoint wake failed: %s", exc)

    def _schedule_drain_sleep(
        self,
        endpoint_id: str,
        *,
        expected_epoch: int | None = None,
        expected_rt_id: str | None = None,
        allow_reclaimed_absence: bool = False,
        confirm_before_stop: bool = False,
        pause_reason: EndpointPauseReason | None = None,
        detach_only: bool = False,
        circuit_breaker_tripped: bool = False,
    ) -> None:
        existing = self._drain_tasks.get(endpoint_id)
        if existing is not None and not existing.done():
            return

        if confirm_before_stop:
            # Mark synchronously before task scheduling so reap_idle_endpoints cannot
            # race ahead of the bounded circuit-breaker grace probe.
            self._cb_confirming.add(endpoint_id)

        async def _drain() -> None:
            force_stop = False
            try:
                # Hard-bounded drain wait OUTSIDE _lock_for so stuck invokes cannot hold
                # billed GPU forever (R-09).
                try:
                    async with asyncio.timeout(self._max_drain_seconds):
                        await self._inflight_event(endpoint_id).wait()
                except TimeoutError:
                    logger.warning(
                        "Endpoint %s drain exceeded %.1fs deadline; "
                        "cancelling %d in-flight call(s)",
                        endpoint_id,
                        self._max_drain_seconds,
                        self._inflight.get(endpoint_id, 0),
                    )
                    force_stop = True
                    for stuck in list(self._inflight_tasks.get(endpoint_id, ())):
                        if not stuck.done():
                            stuck.cancel()
                    try:
                        async with asyncio.timeout(5.0):
                            await self._inflight_event(endpoint_id).wait()
                    except TimeoutError:
                        pass

                # Pre-termination grace window for circuit-breaker drains: pause briefly
                # without client retry spam before deciding whether the GPU is truly dead.
                if (
                    confirm_before_stop
                    and not force_stop
                    and self._circuit_breaker_grace_seconds > 0
                ):
                    try:
                        await asyncio.wait_for(
                            self._shutdown_event.wait(),
                            timeout=self._circuit_breaker_grace_seconds,
                        )
                        return
                    except TimeoutError:
                        pass

                async with self._lock_for(endpoint_id):
                    ep = await self.storage.get_endpoint(endpoint_id)
                    if ep is None or ep.state != "draining":
                        return
                    if expected_epoch is not None and ep.lease_epoch != expected_epoch:
                        return
                    if expected_rt_id is not None and ep.provider_runtime_id != expected_rt_id:
                        return
                    if not force_stop and self._inflight.get(endpoint_id, 0) > 0:
                        return

                    if confirm_before_stop and not force_stop:
                        eff_acc = _effective_accelerator(ep)
                        now_ts = now_ms()
                        today = time.strftime("%Y-%m-%d", time.gmtime(now_ts / 1000.0))
                        used_today = ep.daily_estimated_cu if ep.daily_cu_date >= today else 0.0
                        guardrail_blocked = (
                            (self.settings.gpu_kill_switch and eff_acc != "CPU")
                            or ep.pause_reason is not None
                            or used_today >= ep.max_daily_cu
                            or (
                                ep.warmed_at is not None
                                and ep.warmed_at + ep.max_session_seconds * 1000 < now_ts
                            )
                        )
                        if not guardrail_blocked:
                            probe_res = "failed"
                            try:
                                provider = await self._provider_for_endpoint(ep)
                                tok = await self._load_worker_token(ep)
                                probe_res = await self._probe_remote_healthz(provider, ep, tok)
                                if probe_res == "lock_busy":
                                    retry_wait = min(
                                        5.0, max(0.05, self._circuit_breaker_grace_seconds)
                                    )
                                    await asyncio.sleep(retry_wait)
                                    probe_res = await self._probe_remote_healthz(provider, ep, tok)
                            except Exception:
                                probe_res = "failed"
                            if probe_res == "ok":
                                recovered = await self.storage.atomic_recover_draining_endpoint(
                                    ep.id,
                                    expected_epoch=ep.lease_epoch,
                                    expected_runtime_id=ep.provider_runtime_id,
                                )
                                if recovered is not None:
                                    self._last_failure_counted_mono.pop(ep.id, None)
                                    self._emit_state_change(recovered)
                                    self._record_deploy_event(
                                        ep.id,
                                        "宽限期健康复检通过, 远端节点已恢复, "
                                        "保留当前算力卡 (未释放)",
                                        stage="ready",
                                    )
                                    logger.info(
                                        "Circuit breaker grace probe recovered endpoint %s "
                                        "(epoch=%d); preserved runtime %s",
                                        ep.id,
                                        ep.lease_epoch,
                                        ep.provider_runtime_id,
                                    )
                                    return
                            self._record_deploy_event(
                                ep.id,
                                "宽限期健康复检仍失败, 确认节点异常, 开始释放算力卡",
                                stage="draining",
                            )

                    reclaimed_ok = allow_reclaimed_absence or (
                        ep.health_failures >= _MAX_HEALTH_FAILURES
                    )
                    slept = await self._sleep_unlocked(
                        ep,
                        force_drain=force_stop,
                        pause_reason=pause_reason,
                        allow_reclaimed_absence=reclaimed_ok,
                        detach_only=detach_only,
                        circuit_breaker_tripped=circuit_breaker_tripped,
                    )
                    if (
                        slept.lifecycle_mode == "always_on"
                        and slept.keep_warm_active
                        and slept.pause_reason is None
                    ):
                        await self.storage.update_endpoint_always_on_state(
                            slept.id,
                            next_rewake_at=now_ms() + _SELF_HEAL_BACKOFF_SECONDS[0] * 1000,
                        )
            finally:
                if confirm_before_stop:
                    self._cb_confirming.discard(endpoint_id)
                if self._drain_tasks.get(endpoint_id) is asyncio.current_task():
                    self._drain_tasks.pop(endpoint_id, None)

        task = asyncio.create_task(_drain())
        self._drain_tasks[endpoint_id] = task
        self._bg_tasks.add(task)
        task.add_done_callback(self._on_bg_wake_done)

    def _schedule_self_heal_wake(
        self, endpoint_id: str, *, reference_now_ms: int | None = None
    ) -> None:
        existing = self._self_heal_tasks.get(endpoint_id)
        if existing is not None and not existing.done():
            return

        async def _run_self_heal() -> None:
            try:
                async with self._lock_for(endpoint_id):
                    ep = await self.storage.get_endpoint(endpoint_id)
                    if ep is None:
                        return
                    if (
                        not _is_active_always_on(ep)
                        or ep.pause_reason is not None
                        or ep.provider_mode != self._current_provider_mode()
                        or ep.state not in ("sleeping", "error")
                        or ep.provider_runtime_id
                        or ep.session_name
                    ):
                        return
                    if self._account_abuse_halted_at.get(ep.account_id) is not None:
                        paused = await self.storage.update_endpoint_always_on_state(
                            ep.id,
                            keep_warm_active=False,
                            pause_reason="anti_abuse_guard",
                            rewake_attempts=0,
                            clear_next_rewake_at=True,
                        )
                        self._emit_state_change(paused)
                        return
                    if self.settings.gpu_kill_switch and ep.accelerator.upper() != "CPU":
                        paused = await self.storage.update_endpoint_always_on_state(
                            ep.id,
                            keep_warm_active=False,
                            pause_reason="kill_switch",
                            rewake_attempts=0,
                            clear_next_rewake_at=True,
                        )
                        self._emit_state_change(paused)
                        return
                    check_ts = reference_now_ms if reference_now_ms is not None else now_ms()
                    if ep.next_rewake_at is not None and check_ts < ep.next_rewake_at:
                        return
                    try:
                        woken = await self._wake_unlocked(ep)
                        if woken.state == "warm":
                            healed = await self.storage.update_endpoint_always_on_state(
                                woken.id,
                                keep_warm_active=True,
                                clear_pause_reason=True,
                                rewake_attempts=0,
                                clear_next_rewake_at=True,
                            )
                            self._emit_state_change(healed)
                    except EndpointError as wake_exc:
                        terminal_pause_map: dict[str, EndpointPauseReason] = {
                            "BUDGET_EXCEEDED": "daily_budget",
                            "MONTHLY_BUDGET_EXCEEDED": "monthly_budget",
                            "ACCOUNT_NOT_ACTIVE": "account_inactive",
                            "GPU_KILL_SWITCH_ACTIVE": "kill_switch",
                            "HUNT_RATE_LIMITED": "hunt_rate_limited",
                        }
                        mapped = terminal_pause_map.get(wake_exc.error_code)
                        if mapped is not None:
                            paused = await self.storage.update_endpoint_always_on_state(
                                ep.id,
                                keep_warm_active=False,
                                pause_reason=mapped,
                                rewake_attempts=0,
                                clear_next_rewake_at=True,
                            )
                            self._emit_state_change(paused)
                        else:
                            attempts = ep.rewake_attempts + 1
                            if attempts >= _MAX_SELF_HEAL_ATTEMPTS:
                                exhausted_ep = (
                                    await self.storage.update_endpoint_always_on_state(
                                        ep.id,
                                        keep_warm_active=False,
                                        pause_reason="self_heal_exhausted",
                                        rewake_attempts=attempts,
                                        clear_next_rewake_at=True,
                                    )
                                )
                                self._emit_state_change(exhausted_ep)
                            else:
                                backoff_s = _SELF_HEAL_BACKOFF_SECONDS[attempts]
                                done_ts = (
                                    max(now_ms(), reference_now_ms)
                                    if reference_now_ms is not None
                                    else now_ms()
                                )
                                await self.storage.update_endpoint_always_on_state(
                                    ep.id,
                                    rewake_attempts=attempts,
                                    next_rewake_at=done_ts + backoff_s * 1000,
                                )
            finally:
                if self._self_heal_tasks.get(endpoint_id) is asyncio.current_task():
                    self._self_heal_tasks.pop(endpoint_id, None)

        task = asyncio.create_task(_run_self_heal())
        self._self_heal_tasks[endpoint_id] = task
        self._bg_tasks.add(task)
        task.add_done_callback(self._on_bg_wake_done)

    async def wait_self_heal_tasks(self, *, timeout_seconds: float = 30.0) -> None:
        """Await any in-flight self-heal recovery tasks (primarily for tests & diagnostics)."""
        tasks = [t for t in list(self._self_heal_tasks.values()) if not t.done()]
        if tasks:
            await asyncio.wait(tasks, timeout=timeout_seconds)

    @asynccontextmanager
    async def _acquire_invoke_lease(
        self, endpoint_id: str, *, expected_cap: str, wait: bool
    ) -> AsyncGenerator[ModelEndpointRecord]:
        """Hold an in-flight lease while invoking so sleep/reap cannot tear down active GPU."""
        # Fast-fail lock-free snapshot check so concurrent wait=false / draining callers never
        # pile up behind a minute-long remote cold start or drain (Pi Shard 1 P1-1).
        snap = await self.storage.get_endpoint(endpoint_id)
        if snap is None:
            raise EndpointError(
                "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
            )
        if snap.capability != expected_cap:
            raise EndpointError(
                "CAPABILITY_MISMATCH",
                f"Endpoint '{snap.id}' has capability '{snap.capability}', "
                f"expected '{expected_cap}'",
                status_code=400,
            )
        if snap.state == "hunting":
            raise EndpointError(
                "ENDPOINT_HUNTING",
                f"Endpoint '{snap.id}' is hunting for an available GPU "
                f"({snap.hunting_status_detail or 'retrying'}); retry shortly",
                status_code=503,
                retry_after=30,
            )
        if snap.state in ("draining", "stopping"):
            raise EndpointError(
                "ENDPOINT_DRAINING",
                f"Endpoint '{snap.id}' is draining active requests before sleep; retry shortly",
                status_code=503,
                retry_after=15,
            )
        if snap.id in self._unverified_startup_endpoints:
            raise EndpointError(
                "ENDPOINT_VERIFYING",
                f"Endpoint '{snap.id}' is verifying its remote worker after restart; retry shortly",
                status_code=503,
                retry_after=5,
            )
        self._assert_invoke_not_paused(snap)
        if not wait and (
            snap.state == "warming"
            or (snap.state != "warm" and self._lock_for(endpoint_id).locked())
        ):
            raise EndpointError(
                "ENDPOINT_WARMING",
                f"Endpoint '{snap.id}' is waking up; retry after 15s or pass wait=true",
                status_code=503,
                retry_after=15,
            )

        async with self._lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            if ep.capability != expected_cap:
                raise EndpointError(
                    "CAPABILITY_MISMATCH",
                    f"Endpoint '{ep.id}' has capability '{ep.capability}', "
                    f"expected '{expected_cap}'",
                    status_code=400,
                )
            if ep.state == "hunting":
                raise EndpointError(
                    "ENDPOINT_HUNTING",
                    f"Endpoint '{ep.id}' is hunting for an available GPU "
                    f"({ep.hunting_status_detail or 'retrying'}); retry shortly",
                    status_code=503,
                    retry_after=30,
                )
            if ep.state in ("draining", "stopping"):
                raise EndpointError(
                    "ENDPOINT_DRAINING",
                    f"Endpoint '{ep.id}' is draining active requests before sleep; retry shortly",
                    status_code=503,
                    retry_after=15,
                )

            if ep.state == "warm" and ep.provider_mode != self._current_provider_mode():
                raise EndpointError(
                    "CROSS_MODE_ENDPOINT_MISMATCH",
                    f"Endpoint '{ep.id}' is warm in '{ep.provider_mode}' mode; "
                    f"cannot invoke in '{self._current_provider_mode()}' mode",
                    status_code=409,
                )

            # Enforce max_session_seconds BEFORE admitting new requests (P1-11 / R-09)
            # Active always_on endpoints intentionally bypass max_session_seconds eviction.
            now_invoke_ms = now_ms()
            if (
                not _is_active_always_on(ep)
                and ep.state == "warm"
                and ep.warmed_at is not None
                and ep.warmed_at + ep.max_session_seconds * 1000 <= now_invoke_ms
            ):
                if self._inflight.get(ep.id, 0) > 0 or not wait:
                    draining_ep = await self.storage.update_endpoint_state(
                        ep.id, state="draining"
                    )
                    self._emit_state_change(draining_ep)
                    self._schedule_drain_sleep(
                        ep.id,
                        expected_epoch=ep.lease_epoch,
                        expected_rt_id=ep.provider_runtime_id,
                    )
                    raise EndpointError(
                        "ENDPOINT_DRAINING",
                        f"Endpoint '{ep.id}' reached max_session_seconds and is releasing GPU; "
                        "retry shortly",
                        status_code=503,
                        retry_after=15,
                    )
                ep = await self._sleep_unlocked(ep, now_ts=now_invoke_ms)

            provider = await self._provider_for_endpoint(ep)
            loaded_tok = (
                await self._load_worker_token(ep)
                if ep.state == "warm" and provider.capabilities().name != "mock"
                else None
            )
            needs_token_recycle = (
                ep.state == "warm"
                and provider.capabilities().name != "mock"
                and loaded_tok is None
            )
            if ep.id in self._unverified_startup_endpoints:
                raise EndpointError(
                    "ENDPOINT_VERIFYING",
                    f"Endpoint '{ep.id}' is verifying its remote worker after restart; "
                    "retry shortly",
                    status_code=503,
                    retry_after=5,
                )
            self._assert_invoke_not_paused(ep)
            if ep.state != "warm" or not ep.provider_runtime_id or needs_token_recycle:
                if expected_cap == "audio":
                    raise EndpointError("AUDIO_NOT_READY", "Adopt a GPU first", status_code=503)
                if not wait:
                    task = asyncio.create_task(self.wake(ep.id))
                    self._bg_tasks.add(task)
                    task.add_done_callback(self._on_bg_wake_done)
                    raise EndpointError(
                        "ENDPOINT_WARMING",
                        f"Endpoint '{ep.id}' is waking up; retry after 45s or pass wait=true",
                        status_code=503,
                        retry_after=45,
                    )
                ep = await self._wake_unlocked(ep)
                if ep.state == "hunting":
                    raise EndpointError(
                        "ENDPOINT_HUNTING",
                        f"Endpoint '{ep.id}' entered GPU hunting mode "
                        f"({ep.hunting_status_detail or 'retrying'}); retry shortly",
                        status_code=503,
                        retry_after=30,
                    )
                if ep.lifecycle_mode == "always_on" and ep.pause_reason is None:
                    resumed = await self.storage.update_endpoint_always_on_state(
                        ep.id,
                        keep_warm_active=True,
                        clear_pause_reason=True,
                        rewake_attempts=0,
                        clear_next_rewake_at=True,
                    )
                    if resumed is not None:
                        ep = resumed

            assert ep.provider_runtime_id is not None
            rate = self._billing_rate_for_endpoint(ep)
            min_req_cu = round(rate * (10.0 / 3600.0), 6)
            meter_status, used_cu, cap_cu = (
                await self.storage.atomic_touch_and_meter_warm_endpoint(
                    ep.id,
                    expected_runtime_id=ep.provider_runtime_id,
                    rate_per_hr=rate,
                    min_delta_cu=min_req_cu,
                )
            )
            if meter_status in ("budget_exceeded", "monthly_budget_exceeded"):
                p_reason: EndpointPauseReason = (
                    "monthly_budget"
                    if meter_status == "monthly_budget_exceeded"
                    else "daily_budget"
                )
                if ep.lifecycle_mode == "always_on":
                    await self.storage.update_endpoint_always_on_state(
                        ep.id,
                        keep_warm_active=False,
                        pause_reason=p_reason,
                        rewake_attempts=0,
                        clear_next_rewake_at=True,
                    )
                if self._inflight.get(ep.id, 0) > 0:
                    draining_ep = await self.storage.update_endpoint_state(
                        ep.id, state="draining"
                    )
                    self._emit_state_change(draining_ep)
                    self._schedule_drain_sleep(
                        ep.id,
                        expected_epoch=ep.lease_epoch,
                        expected_rt_id=ep.provider_runtime_id,
                    )
                else:
                    await self._sleep_unlocked(ep, pause_reason=p_reason)
                err_code = (
                    "MONTHLY_BUDGET_EXCEEDED"
                    if meter_status == "monthly_budget_exceeded"
                    else "BUDGET_EXCEEDED"
                )
                cap_kind = "monthly" if meter_status == "monthly_budget_exceeded" else "daily"
                raise EndpointError(
                    err_code,
                    f"Endpoint '{ep.id}' reached {cap_kind} CU cap ({used_cu:.4f}/{cap_cu:.2f}); "
                    "runtime has been put to sleep",
                    status_code=422,
                )
            if meter_status != "ok":
                raise EndpointError(
                    "ENDPOINT_NOT_READY",
                    f"Endpoint '{ep.id}' state changed concurrently; retry request",
                    status_code=503,
                    retry_after=5,
                )
            self._inflight[endpoint_id] = self._inflight.get(endpoint_id, 0) + 1
            self._inflight_event(endpoint_id).clear()
            owner_task = asyncio.current_task()
            if owner_task is not None:
                self._inflight_tasks.setdefault(endpoint_id, set()).add(owner_task)

        try:
            yield ep
        finally:
            cur_task = asyncio.current_task()
            tset = self._inflight_tasks.get(endpoint_id)
            if tset is not None:
                if owner_task is not None:
                    tset.discard(owner_task)
                if cur_task is not None:
                    tset.discard(cur_task)
                if not tset:
                    self._inflight_tasks.pop(endpoint_id, None)
            rem = max(0, self._inflight.get(endpoint_id, 0) - 1)
            self._inflight[endpoint_id] = rem
            if rem == 0:
                self._inflight_event(endpoint_id).set()

    async def invoke_audio(
        self, endpoint_id: str, model: str, wav: bytes
    ) -> tuple[bytes, dict[str, str]]:
        if model not in ("stem-fission", "cleaninvert"):
            raise EndpointError("INVALID_MODEL", "Unknown audio model", status_code=404)
        async with self._acquire_invoke_lease(
            endpoint_id, expected_cap="audio", wait=False
        ) as ep:
            raw = await self._invoke_remote_json(
                ep, "/audio/" + model, {"wav": base64.b64encode(wav).decode()},
                request_timeout_seconds=1800,
            )
            return base64.b64decode(raw["wav"], validate=True), {
                f"X-CUDA-{k}-Bytes": str(int(raw[k])) for k in ("resident", "peak", "reserved")
            }

    async def invoke_embeddings(
        self, endpoint_id: str, req: EndpointEmbeddingsRequest
    ) -> EndpointEmbeddingsResponse:
        async with self._acquire_invoke_lease(
            endpoint_id, expected_cap="embedding", wait=req.wait
        ) as ep:
            provider = await self._provider_for_endpoint(ep)
            texts = [req.input] if isinstance(req.input, str) else list(req.input)
            if provider.capabilities().name == "mock":
                items = [
                    EndpointEmbeddingItem(index=i, embedding=_deterministic_mock_embedding(t))
                    for i, t in enumerate(texts)
                ]
                pt = sum(len(t.split()) for t in texts)
                return EndpointEmbeddingsResponse(
                    model=ep.model_name,
                    data=items,
                    usage={"prompt_tokens": pt, "total_tokens": len(texts)},
                )
            raw = await self._invoke_remote_json(
                ep, "/embeddings", {"input": texts, "normalize": req.normalize}
            )
            return await self._validate_remote_response(ep, EndpointEmbeddingsResponse, raw)

    async def invoke_rerank(
        self, endpoint_id: str, req: EndpointRerankRequest
    ) -> EndpointRerankResponse:
        async with self._acquire_invoke_lease(
            endpoint_id, expected_cap="rerank", wait=req.wait
        ) as ep:
            provider = await self._provider_for_endpoint(ep)
            if provider.capabilities().name == "mock":
                q_terms = set(req.query.lower().split())
                scored: list[tuple[int, float]] = []
                for idx, doc in enumerate(req.documents):
                    d_terms = set(doc.lower().split())
                    overlap = len(q_terms & d_terms)
                    score = round((overlap + 0.1) / (len(q_terms) + 1.0), 6)
                    scored.append((idx, score))
                scored.sort(key=lambda x: x[1], reverse=True)
                top_n = req.top_n or len(scored)
                results = [
                    EndpointRerankResult(
                        index=idx,
                        relevance_score=sc,
                        document={"text": req.documents[idx]} if req.return_documents else None,
                    )
                    for idx, sc in scored[:top_n]
                ]
                return EndpointRerankResponse(model=ep.model_name, results=results)
            raw = await self._invoke_remote_json(
                ep,
                "/rerank",
                {
                    "query": req.query,
                    "documents": req.documents,
                    "top_n": req.top_n,
                    "return_documents": req.return_documents,
                },
            )
            return await self._validate_remote_response(ep, EndpointRerankResponse, raw)

    @staticmethod
    def _max_concurrency_for(ep: ModelEndpointRecord) -> int:
        if _resolve_endpoint_engine(ep) == "llamacpp":
            raw = ep.engine_config.get("parallel_slots")
            if isinstance(raw, int) and 1 <= raw <= 16:
                return raw
            return 2
        if ep.capability in ("embedding", "rerank"):
            return 4
        return 4

    @staticmethod
    def _build_chat_payload(req: EndpointChatRequest, *, stream: bool) -> dict[str, Any]:
        norm_messages: list[dict[str, Any]] = []
        for m in req.messages:
            entry: dict[str, Any] = {
                "role": "system" if m.role == "developer" else m.role,
                "content": m.content,
            }
            if m.name is not None:
                entry["name"] = m.name
            if m.tool_call_id is not None:
                entry["tool_call_id"] = m.tool_call_id
            if m.tool_calls is not None:
                entry["tool_calls"] = m.tool_calls
            if m.reasoning_content is not None:
                entry["reasoning_content"] = m.reasoning_content
            norm_messages.append(entry)
        chat_payload: dict[str, Any] = {
            "messages": norm_messages,
            "max_tokens": req.resolved_max_tokens(),
            "temperature": req.resolved_temperature(),
            "stream": stream,
        }
        if req.top_p is not None:
            chat_payload["top_p"] = req.top_p
        if req.top_k is not None:
            chat_payload["top_k"] = req.top_k
        if req.min_p is not None:
            chat_payload["min_p"] = req.min_p
        if req.repeat_penalty is not None:
            chat_payload["repeat_penalty"] = req.repeat_penalty
        if req.dry_multiplier is not None:
            chat_payload["dry_multiplier"] = req.dry_multiplier
        if req.dry_base is not None:
            chat_payload["dry_base"] = req.dry_base
        if req.dry_allowed_length is not None:
            chat_payload["dry_allowed_length"] = req.dry_allowed_length
        if req.dry_penalty_last_n is not None:
            chat_payload["dry_penalty_last_n"] = req.dry_penalty_last_n
        if req.stop is not None:
            chat_payload["stop"] = req.stop
        if req.frequency_penalty is not None:
            chat_payload["frequency_penalty"] = req.frequency_penalty
        if req.presence_penalty is not None:
            chat_payload["presence_penalty"] = req.presence_penalty
        if req.enable_thinking is not None:
            chat_payload["enable_thinking"] = req.enable_thinking
        if req.reasoning_effort is not None:
            chat_payload["reasoning_effort"] = req.reasoning_effort
        if req.reasoning_budget_tokens is not None:
            chat_payload["reasoning_budget_tokens"] = req.reasoning_budget_tokens
        if req.reasoning_budget_message is not None:
            chat_payload["reasoning_budget_message"] = req.reasoning_budget_message
        if req.tools is not None:
            chat_payload["tools"] = req.tools
        if req.tool_choice is not None:
            chat_payload["tool_choice"] = req.tool_choice
        if req.parallel_tool_calls is not None:
            chat_payload["parallel_tool_calls"] = req.parallel_tool_calls
        return chat_payload

    async def _acquire_concurrency_slot(
        self,
        ep: ModelEndpointRecord,
        *,
        cancel_event: asyncio.Event | None = None,
        wait_seconds: float = 45.0,
    ) -> None:
        """Acquire a concurrency slot, queuing briefly for bursts (e.g. webpage translators)."""
        max_conc = self._max_concurrency_for(ep)
        deadline = time.monotonic() + wait_seconds
        while True:
            cur_conc = self._concurrency_counts.get(ep.id, 0)
            if cur_conc < max_conc:
                self._concurrency_counts[ep.id] = cur_conc + 1
                return
            if cancel_event is not None and cancel_event.is_set():
                raise EndpointError(
                    "REQUEST_CANCELLED",
                    "Inference request was cancelled while waiting for a slot",
                    status_code=499,
                )
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise EndpointError(
                    "ENDPOINT_CONCURRENCY_EXCEEDED",
                    f"Endpoint '{ep.id}' concurrency limit ({max_conc}) reached; retry shortly",
                    status_code=429,
                    retry_after=2,
                )
            ev = self._concurrency_events.get(ep.id)
            if ev is None:
                ev = asyncio.Event()
                self._concurrency_events[ep.id] = ev
            ev.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(ev.wait(), timeout=min(rem, 0.5))

    async def invoke_chat(
        self,
        endpoint_id: str,
        req: EndpointChatRequest,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> EndpointChatResponse:
        async with self._acquire_invoke_lease(
            endpoint_id, expected_cap="llm", wait=req.wait
        ) as ep:
            await self._acquire_concurrency_slot(ep, cancel_event=cancel_event)
            try:
                provider = await self._provider_for_endpoint(ep)
                if provider.capabilities().name == "mock":
                    last_user = next(
                        (m.content for m in reversed(req.messages) if m.role == "user"),
                        req.messages[-1].content,
                    )
                    reply = f"[mock {ep.model_name}] Received: {last_user[:160]}"
                    return EndpointChatResponse(
                        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
                        created=int(time.time()),
                        model=ep.model_name,
                        choices=[
                            EndpointChatChoice(
                                index=0,
                                message=EndpointChatResponseMessage(
                                    role="assistant", content=reply
                                ),
                                finish_reason="stop",
                            )
                        ],
                        usage={
                            "prompt_tokens": len(last_user.split()),
                            "completion_tokens": len(reply.split()),
                            "total_tokens": len(last_user.split()) + len(reply.split()),
                        },
                    )
                chat_payload = self._build_chat_payload(req, stream=False)
                raw = await self._invoke_remote_json(
                    ep, "/chat/completions", chat_payload, cancel_event=cancel_event
                )
                return await self._validate_remote_response(ep, EndpointChatResponse, raw)
            finally:
                self._release_concurrency(ep.id)

    async def open_chat_stream(
        self,
        endpoint_id: str,
        req: EndpointChatRequest,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> ChatStreamHandle:
        """Acquire endpoint lease & slot eagerly; return independently closable handle."""
        lease_cm = self._acquire_invoke_lease(endpoint_id, expected_cap="llm", wait=req.wait)
        ep = await lease_cm.__aenter__()
        try:
            await self._acquire_concurrency_slot(ep, cancel_event=cancel_event)
        except BaseException:
            await lease_cm.__aexit__(None, None, None)
            raise
        try:
            provider = await self._provider_for_endpoint(ep)
        except BaseException:
            self._release_concurrency(ep.id)
            await lease_cm.__aexit__(None, None, None)
            raise

        async def _release_handle() -> None:
            self._release_concurrency(ep.id)
            await lease_cm.__aexit__(None, None, None)

        async def _stream_gen() -> AsyncGenerator[str]:
            if provider.capabilities().name == "mock":
                last_user = next(
                    (m.content for m in reversed(req.messages) if m.role == "user"),
                    req.messages[-1].content,
                )
                reply = f"[mock {ep.model_name}] Received: {last_user[:160]}"
                cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                ts = int(time.time())
                words = reply.split(" ")
                for idx, word in enumerate(words):
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    piece = word if idx == 0 else f" {word}"
                    delta: dict[str, Any] = {"content": piece}
                    if idx == 0:
                        delta["role"] = "assistant"
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": ts,
                        "model": ep.model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                final_chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": ts,
                    "model": ep.model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": len(last_user.split()),
                        "completion_tokens": len(words),
                        "total_tokens": len(last_user.split()) + len(words),
                    },
                }
                yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
                return

            stream_fn = getattr(provider, "execute_script_stream", None)
            chat_payload = self._build_chat_payload(req, stream=True)
            if stream_fn is None:
                chat_payload["stream"] = False
                raw = await self._invoke_remote_json(
                    ep, "/chat/completions", chat_payload, cancel_event=cancel_event
                )
                res = await self._validate_remote_response(ep, EndpointChatResponse, raw)
                choice0 = res.choices[0] if res.choices else None
                content = choice0.message.content if choice0 is not None else ""
                reasoning = (
                    choice0.message.reasoning_content if choice0 is not None else None
                )
                tool_calls = choice0.message.tool_calls if choice0 is not None else None
                finish_reason = choice0.finish_reason if choice0 is not None else "stop"
                delta_obj: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning:
                    delta_obj["reasoning_content"] = reasoning
                if tool_calls:
                    delta_obj["tool_calls"] = tool_calls
                c1 = {
                    "id": res.id,
                    "object": "chat.completion.chunk",
                    "created": res.created,
                    "model": res.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta_obj,
                            "finish_reason": None,
                        }
                    ],
                }
                c2 = {
                    "id": res.id,
                    "object": "chat.completion.chunk",
                    "created": res.created,
                    "model": res.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": res.usage,
                }
                yield f"data: {json.dumps(c1, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps(c2, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
                return

            async for sse_line in self._invoke_remote_sse_stream(
                ep,
                provider,
                stream_fn,
                "/chat/completions",
                chat_payload,
                cancel_event=cancel_event,
            ):
                yield sse_line

        return ChatStreamHandle(_stream_gen, _release_handle)

    def _assert_invoke_not_paused(self, ep: ModelEndpointRecord) -> None:
        """Prevent implicit inference retries from bypassing pauses or triggering auto-hunting."""
        if ep.state == "warm":
            return
        if ep.lifecycle_mode == "always_on" and ep.pause_reason is not None:
            raise EndpointError(
                "ENDPOINT_PAUSED",
                f"Always-on endpoint '{ep.id}' is paused ({ep.pause_reason}); "
                "resume it explicitly via POST /wake before invoking.",
                status_code=503,
            )
        if ep.pause_reason in ("anti_abuse_guard", "hunt_rate_limited"):
            raise EndpointError(
                "ENDPOINT_PAUSED",
                f"Endpoint '{ep.id}' is paused ({ep.pause_reason}); "
                "adopt a browser session or call POST /wake explicitly after cooldown.",
                status_code=503,
                retry_after=60,
            )
        if ep.id in self._adopted_manual_rearm:
            raise EndpointError(
                "ENDPOINT_PAUSED",
                f"Browser-adopted endpoint '{ep.id}' is no longer warm; "
                "re-adopt a browser session or call POST /wake explicitly "
                "instead of auto-allocating.",
                status_code=503,
                retry_after=30,
            )
        cb_until = self._circuit_breaker_cooldown_until.get(ep.id)
        if cb_until is not None:
            rem = cb_until - time.monotonic()
            if rem > 0:
                raise EndpointError(
                    "ENDPOINT_PAUSED",
                    f"Endpoint '{ep.id}' recently stopped after health circuit-breaker; "
                    f"wait {max(5, int(rem))}s or call POST /wake explicitly.",
                    status_code=503,
                    retry_after=max(5, int(rem)),
                )
            self._circuit_breaker_cooldown_until.pop(ep.id, None)

    async def _reap_finished_stream_task(
        self, task: asyncio.Task[None], local_cancel: asyncio.Event
    ) -> None:
        """Let a completed `colab exec` stream process exit cleanly before escalating cancel."""
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=10.0)
            return
        except TimeoutError:
            pass
        except Exception:
            logger.debug("Completed stream task ended with error during grace wait", exc_info=True)
            return
        local_cancel.set()
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except TimeoutError:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        except Exception:
            logger.debug("Completed stream task ended with error during teardown", exc_info=True)

    async def _send_remote_cancel(
        self,
        provider: ComputeProvider,
        ep: ModelEndpointRecord,
        session: str,
        req_id: str,
    ) -> None:
        """Best-effort abort of an active upstream generation inside the remote worker."""
        try:
            with tempfile.TemporaryDirectory(prefix="boats-ep-cancel-") as tmp:
                sc = Path(tmp) / "cancel.py"
                sc.write_text(
                    "import json, os, pathlib, urllib.request\n"
                    "base = pathlib.Path(\n"
                    f"    os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r}\n"
                    ")\n"
                    "tok = (base / '.gpuboats_ep_token').read_text(encoding='utf-8').strip()\n"
                    f"data = json.dumps({{'request_id': {req_id!r}}}).encode('utf-8')\n"
                    f"req = urllib.request.Request('http://127.0.0.1:{ep.worker_port}/cancel', "
                    "data=data, headers={'Content-Type': 'application/json', "
                    "'X-Worker-Token': tok}, method='POST')\n"
                    "try:\n"
                    "    urllib.request.urlopen(req, timeout=5).read()\n"
                    "except Exception:\n"
                    "    pass\n",
                    encoding="utf-8",
                )
                await provider.execute_script(
                    ep.account_id,
                    session,
                    sc,
                    job_id=f"ep-{ep.id}-cancel-{req_id}",
                    timeout_seconds=15,
                )
        except Exception:
            logger.debug("Best-effort remote cancel skipped for %s/%s", ep.id, req_id)

    def _release_concurrency(self, endpoint_id: str) -> None:
        rem = max(0, self._concurrency_counts.get(endpoint_id, 1) - 1)
        if rem == 0:
            self._concurrency_counts.pop(endpoint_id, None)
        else:
            self._concurrency_counts[endpoint_id] = rem
        ev = self._concurrency_events.get(endpoint_id)
        if ev is not None:
            ev.set()

    async def _invoke_remote_sse_stream(
        self,
        ep: ModelEndpointRecord,
        provider: ComputeProvider,
        stream_fn: Callable[..., Awaitable[Any]],
        path: str,
        payload: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncGenerator[str]:
        """Relay true incremental SSE lines from remote loopback worker over stdout framing."""
        req_id = uuid.uuid4().hex[:10]
        job_id = f"ep-{ep.id}-{req_id}"
        req_name = f"gpuboats_ep_req_{req_id}.json"
        remote_req = f"{_REMOTE_CONTENT_DIR}/{req_name}"
        session = ep.session_name or ep.id
        local_cancel = cancel_event or asyncio.Event()
        exec_cancel = asyncio.Event()
        # Bounded queue propagates backpressure from slow HTTP clients
        queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue(maxsize=64)
        uploaded_attempted = False
        task: asyncio.Task[None] | None = None
        cancel_bridge_task: asyncio.Task[None] | None = None

        try:
            with tempfile.TemporaryDirectory(prefix="boats-ep-stream-") as tmp:
                tmp_dir = Path(tmp)
                payload_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                inline_stream = len(payload_bytes) <= 48_000
                if not inline_stream:
                    req_file = tmp_dir / "req.json"
                    req_file.write_bytes(payload_bytes)
                    uploaded_attempted = True
                    up_req = await provider.upload(
                        ep.account_id, session, req_file, remote_req, job_id=job_id
                    )
                    if up_req.returncode != 0:
                        await self._record_worker_failure(ep, "ENDPOINT_UPLOAD_FAILED")
                        err_ev = {
                            "error": {
                                "code": "ENDPOINT_UPLOAD_FAILED",
                                "message": "Failed to upload streaming payload to worker.",
                            }
                        }
                        yield f"data: {json.dumps(err_ev)}\n\n"
                        return

                caller = tmp_dir / "call_stream.py"
                if inline_stream:
                    import base64

                    b64_payload = base64.b64encode(payload_bytes).decode("ascii")
                    data_loader = f"        data = base64.b64decode({b64_payload!r})\n"
                    cleanup_line = "        pass\n"
                else:
                    data_loader = "        data = req_p.read_bytes()\n"
                    cleanup_line = "        req_p.unlink(missing_ok=True)\n"
                caller.write_text(
                    "def _gpuboats_call():\n"
                    "    import base64, json, os, pathlib, sys, urllib.error, urllib.request\n"
                    "    base = pathlib.Path(\n"
                    f"        os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r}\n"
                    "    )\n"
                    "    tok = (base / '.gpuboats_ep_token').read_text(encoding='utf-8').strip()\n"
                    f"    req_p = base / {req_name!r}\n"
                    "    try:\n"
                    f"{data_loader}"
                    "        hdrs = {'Content-Type': 'application/json', 'X-Worker-Token': tok, "
                    f"'X-Request-Id': {req_id!r}}}\n"
                    f"        url = 'http://127.0.0.1:{ep.worker_port}{path}'\n"
                    "        req = urllib.request.Request(\n"
                    "            url, data=data, headers=hdrs, method='POST'\n"
                    "        )\n"
                    "        try:\n"
                    "            with urllib.request.urlopen(req, timeout=240) as r:\n"
                    "                for raw in r:\n"
                    "                    line = raw.decode('utf-8', errors='replace').strip()\n"
                    "                    if not line:\n"
                    "                        continue\n"
                    "                    if line.startswith('data:'):\n"
                    "                        val = line[5:].strip()\n"
                    "                        if val == '[DONE]':\n"
                    "                            print('GPUBOATS_DONE', flush=True)\n"
                    "                            break\n"
                    "                        print('GPUBOATS_SSE:' + val, flush=True)\n"
                    "        except urllib.error.HTTPError as he:\n"
                    "            err_txt = he.read(2048).decode('utf-8', errors='replace')\n"
                    "            err_obj = {'status': he.code, 'message': err_txt}\n"
                    "            print('GPUBOATS_ERR:' + json.dumps(err_obj), flush=True)\n"
                    "            if he.code >= 500:\n"
                    "                sys.exit(1)\n"
                    "    finally:\n"
                    f"{cleanup_line}"
                    "try:\n"
                    "    _gpuboats_call()\n"
                    "finally:\n"
                    "    del _gpuboats_call\n"
                    "    try:\n"
                    "        _gip = get_ipython()  # type: ignore[name-defined]\n"
                    "        if _gip is not None:\n"
                    "            _ih_l = _gip.user_ns.get('_ih')\n"
                    "            if isinstance(_ih_l, list) and len(_ih_l) > 8:\n"
                    "                del _ih_l[:-4]\n"
                    "    except Exception:\n"
                    "        pass\n",
                    encoding="utf-8",
                )

                async def _enqueue(item: tuple[str, str]) -> None:
                    while not local_cancel.is_set():
                        try:
                            await asyncio.wait_for(queue.put(item), timeout=1.0)
                            return
                        except TimeoutError:
                            continue

                async def _on_line(line: str) -> None:
                    stripped = line.strip()
                    if stripped.startswith("GPUBOATS_SSE:"):
                        await _enqueue(("sse", stripped[len("GPUBOATS_SSE:") :]))
                    elif stripped == "GPUBOATS_DONE":
                        await _enqueue(("done", ""))
                    elif stripped.startswith("GPUBOATS_ERR:"):
                        await _enqueue(("err", stripped[len("GPUBOATS_ERR:") :]))

                async def _runner() -> None:
                    try:
                        res = await stream_fn(
                            ep.account_id,
                            session,
                            caller,
                            job_id=job_id,
                            on_stdout_line=_on_line,
                            timeout_seconds=260,
                            cancel_event=exec_cancel,
                        )
                        await _enqueue(("exit", str(res.returncode)))
                    except Exception:
                        logger.warning(
                            "Streaming transport error on endpoint '%s' (req=%s)",
                            ep.id,
                            req_id,
                            exc_info=False,
                        )
                        await _enqueue(("exc", "Streaming transport error; retry request."))

                async def _bridge_cancel() -> None:
                    await local_cancel.wait()
                    if not saw_done:
                        exec_cancel.set()

                saw_done = False
                task = asyncio.create_task(_runner())
                cancel_bridge_task = asyncio.create_task(_bridge_cancel())
                saw_err = False
                saw_client_err = False
                outcome_recorded = False
                while True:
                    kind, data_str = await queue.get()
                    if kind == "sse":
                        yield f"data: {data_str}\n\n"
                    elif kind == "done":
                        saw_done = True
                        if not saw_err and not outcome_recorded:
                            outcome_recorded = True
                            await self._record_worker_success(ep)
                        yield "data: [DONE]\n\n"
                    elif kind == "err":
                        saw_err = True
                        try:
                            err_obj = json.loads(data_str)
                            st_code = int(err_obj.get("status", 502))
                            msg = str(err_obj.get("message", "Engine error"))[:500]
                        except ValueError:
                            st_code, msg = 502, "Engine returned an invalid error response."
                        if 400 <= st_code < 500:
                            saw_client_err = True
                        elif not outcome_recorded:
                            outcome_recorded = True
                            await self._record_worker_failure(ep, "ENDPOINT_STREAM_ERROR")
                        yield (
                            "data: "
                            + json.dumps(
                                {"error": {"code": f"HTTP_{st_code}", "message": msg}},
                                ensure_ascii=False,
                            )
                            + "\n\n"
                        )
                    elif kind == "exc":
                        saw_err = True
                        if not outcome_recorded:
                            outcome_recorded = True
                            await self._record_worker_failure(ep, "ENDPOINT_STREAM_FAILED")
                        yield (
                            "data: "
                            + json.dumps(
                                {"error": {"code": "ENDPOINT_STREAM_FAILED", "message": data_str}},
                                ensure_ascii=False,
                            )
                            + "\n\n"
                        )
                        break
                    elif kind == "exit":
                        rc = int(data_str)
                        if rc == 0 and saw_done and not saw_err:
                            if not outcome_recorded:
                                outcome_recorded = True
                                await self._record_worker_success(ep)
                        elif not local_cancel.is_set() and not saw_client_err and not saw_err:
                            if not outcome_recorded:
                                outcome_recorded = True
                                await self._record_worker_failure(ep, "ENDPOINT_INVOKE_FAILED")
                            err_code = (
                                "ENDPOINT_STREAM_TRUNCATED"
                                if rc == 0
                                else "ENDPOINT_STREAM_ERROR"
                            )
                            err_msg = (
                                "Stream ended prematurely without completion marker."
                                if rc == 0
                                else "Remote inference stream terminated unexpectedly."
                            )
                            yield (
                                "data: "
                                + json.dumps(
                                    {"error": {"code": err_code, "message": err_msg}},
                                    ensure_ascii=False,
                                )
                                + "\n\n"
                            )
                        break
        finally:
            if cancel_bridge_task is not None and not cancel_bridge_task.done():
                cancel_bridge_task.cancel()
            if saw_done:
                if task is not None and not task.done():
                    reap_t = asyncio.create_task(
                        self._reap_finished_stream_task(task, exec_cancel)
                    )
                    self._cleanup_tasks.add(reap_t)
                    reap_t.add_done_callback(self._cleanup_tasks.discard)
            else:
                was_cancelled = local_cancel.is_set()
                if task is not None and not task.done():
                    local_cancel.set()
                    exec_cancel.set()
                    was_cancelled = True
                if was_cancelled:
                    abort_task = asyncio.create_task(
                        self._send_remote_cancel(provider, ep, session, req_id)
                    )
                    self._cleanup_tasks.add(abort_task)
                    abort_task.add_done_callback(self._cleanup_tasks.discard)
                if uploaded_attempted:
                    clean_task = asyncio.create_task(
                        self._cleanup_remote_json_files(
                            provider,
                            ep.account_id,
                            session,
                            job_id,
                            req_name,
                            f"unused_{req_id}.json",
                        )
                    )
                    self._cleanup_tasks.add(clean_task)
                    clean_task.add_done_callback(self._cleanup_tasks.discard)
                if task is not None and not task.done():
                    try:
                        await asyncio.wait_for(task, timeout=5.0)
                    except TimeoutError:
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await task
                    except asyncio.CancelledError:
                        task.cancel()
                        raise

    async def reap_stale_endpoints(
        self, *, now: int | None = None, include_warming: bool = False
    ) -> int:
        """Accrue idle warm CU, run always-on keep-alive/self-heal, stop stale/over-budget,
        and retry failed cleanup."""
        scan_ts = now if now is not None else now_ms()
        stale = await self.storage.find_stale_endpoints(now=scan_ts)
        needing_cleanup = await self.storage.find_endpoints_needing_cleanup(
            include_warming=True
        )
        warm_eps = await self.storage.list_warm_endpoints()
        always_on_eps = await self.storage.list_always_on_endpoints()
        seen: set[str] = set()
        reaped = 0
        for cand in [*stale, *needing_cleanup, *warm_eps, *always_on_eps]:
            if cand.id in seen:
                continue
            seen.add(cand.id)
            # If a live wake (sync or async) is active, do not reap or block on this endpoint.
            async_wake_t = self._async_wake_tasks.get(cand.id)
            if (
                cand.state == "warming"
                and not include_warming
                and (
                    self._lock_for(cand.id).locked()
                    or (async_wake_t is not None and not async_wake_t.done())
                )
            ):
                continue
            try:
                async with self._lock_for(cand.id):
                    ep = await self.storage.get_endpoint(cand.id)
                    if ep is None:
                        continue
                    # Never accrue CU or mutate cross-mode endpoints during reap (R-05 P1-B)
                    if ep.state != "sleeping" and ep.provider_mode != self._current_provider_mode():
                        continue
                    # Re-read wall clock AFTER acquiring per-endpoint lock (P1-12)
                    ep_ts = now if now is not None else now_ms()
                    active_always_on = _is_active_always_on(ep)
                    should_sleep = False
                    sleep_pause_reason: EndpointPauseReason | None = None
                    allow_reclaimed = False
                    keepalive_cb_tripped = False
                    reap_detach_only = False

                    if ep.state in ("warm", "draining"):
                        # On Control Plane startup (or deferred lock_busy retry), probe remote
                        # /healthz BEFORE caching vault token, accruing CU, or serving traffic.
                        startup_probed_ok = False
                        needs_startup_verify = (
                            include_warming or ep.id in self._unverified_startup_endpoints
                        ) and ep.state == "warm"
                        if needs_startup_verify:
                            provider = await self._provider_for_endpoint(ep)
                            caps = provider.capabilities()
                            if caps.name != "mock":
                                tok = await self._load_worker_token(ep, cache=False)
                                if tok is None:
                                    self._unverified_startup_endpoints.discard(ep.id)
                                    self._startup_verify_failures.pop(ep.id, None)
                                    should_sleep = True
                                    allow_reclaimed = True
                                    if ep.adopted_external:
                                        vm_still_present = True
                                        if caps.supports_session_list and ep.provider_runtime_id:
                                            try:
                                                live_sess = await provider.list_sessions(
                                                    ep.account_id
                                                )
                                                vm_still_present = any(
                                                    s.endpoint_id == ep.provider_runtime_id
                                                    for s in live_sess
                                                )
                                            except Exception:
                                                vm_still_present = True
                                        reap_detach_only = vm_still_present
                                else:
                                    probe = await self._probe_remote_healthz(provider, ep, tok)
                                    if probe == "ok":
                                        self._worker_tokens[ep.id] = tok
                                        self._unverified_startup_endpoints.discard(ep.id)
                                        self._startup_verify_failures.pop(ep.id, None)
                                        await self.storage.update_endpoint_keepalive(
                                            ep.id,
                                            expected_epoch=ep.lease_epoch,
                                            keepalive_at=ep_ts,
                                        )
                                        ep = ep.model_copy(update={"last_keepalive_at": ep_ts})
                                        startup_probed_ok = True
                                    elif probe == "lock_busy":
                                        self._unverified_startup_endpoints.add(ep.id)
                                        continue
                                    elif ep.adopted_external:
                                        # Adopted browser VM: never destroy a live user-owned GPU
                                        # on a single transient startup /healthz flake after
                                        # Control Plane restart. Defer one reaper tick so transient
                                        # Colab WS drops recover in place; if still failing, detach
                                        # only when the VM is still live (clean up normally only
                                        # when list_sessions confirms the VM is already gone).
                                        fails = self._startup_verify_failures.get(ep.id, 0) + 1
                                        self._startup_verify_failures[ep.id] = fails
                                        if fails < 2:
                                            self._unverified_startup_endpoints.add(ep.id)
                                            logger.warning(
                                                "Startup /healthz probe failed for adopted "
                                                "endpoint %s (attempt %d/2); deferring one reaper "
                                                "tick before detach (browser VM preserved)",
                                                ep.id,
                                                fails,
                                            )
                                            continue
                                        self._unverified_startup_endpoints.discard(ep.id)
                                        self._startup_verify_failures.pop(ep.id, None)
                                        vm_still_present = True
                                        if caps.supports_session_list and ep.provider_runtime_id:
                                            try:
                                                live_sess = await provider.list_sessions(
                                                    ep.account_id
                                                )
                                                vm_still_present = any(
                                                    s.endpoint_id == ep.provider_runtime_id
                                                    for s in live_sess
                                                )
                                            except Exception:
                                                vm_still_present = True
                                        should_sleep = True
                                        allow_reclaimed = True
                                        reap_detach_only = vm_still_present
                                    else:
                                        self._unverified_startup_endpoints.discard(ep.id)
                                        self._startup_verify_failures.pop(ep.id, None)
                                        should_sleep = True
                                        allow_reclaimed = True

                        if not should_sleep:
                            eff_acc = _effective_accelerator(ep)
                            rate = self._billing_rate_for_endpoint(ep, eff_acc)
                            exhausted, used_cu, cap_cu = (
                                await self.storage.atomic_accrue_idle_warm_cu(
                                    ep.id, rate_per_hr=rate, now_ts=ep_ts
                                )
                            )
                            max_sess_expired = (
                                not active_always_on
                                and ep.warmed_at is not None
                                and ep.warmed_at + ep.max_session_seconds * 1000 < ep_ts
                            )
                            idle_expired = (
                                not active_always_on
                                and ep.idle_ttl_seconds > 0
                                and ep.last_invoked_at is not None
                                and ep.last_invoked_at + ep.idle_ttl_seconds * 1000 < ep_ts
                            )
                            kill_switch_hit = (
                                self.settings.gpu_kill_switch and eff_acc != "CPU"
                            )
                            if kill_switch_hit:
                                sleep_pause_reason = "kill_switch"
                            elif exhausted:
                                sleep_pause_reason = (
                                    "daily_budget" if used_cu >= cap_cu else "monthly_budget"
                                )

                            if self._inflight.get(cand.id, 0) > 0:
                                if (
                                    exhausted or max_sess_expired or kill_switch_hit
                                ) and ep.state == "warm":
                                    if active_always_on and sleep_pause_reason is not None:
                                        await self.storage.update_endpoint_always_on_state(
                                            ep.id,
                                            keep_warm_active=False,
                                            pause_reason=sleep_pause_reason,
                                            rewake_attempts=0,
                                            clear_next_rewake_at=True,
                                        )
                                    draining_ep = await self.storage.update_endpoint_state(
                                        ep.id, state="draining"
                                    )
                                    self._emit_state_change(draining_ep)
                                    self._schedule_drain_sleep(
                                        ep.id,
                                        expected_epoch=ep.lease_epoch,
                                        expected_rt_id=ep.provider_runtime_id,
                                    )
                                elif ep.state == "draining":
                                    self._schedule_drain_sleep(
                                        ep.id,
                                        expected_epoch=ep.lease_epoch,
                                        expected_rt_id=ep.provider_runtime_id,
                                    )
                                continue

                            drain_task = self._drain_tasks.get(ep.id)
                            cb_confirming = (
                                ep.state == "draining"
                                and ep.id in self._cb_confirming
                                and drain_task is not None
                                and not drain_task.done()
                            )
                            should_sleep = (
                                (ep.state == "draining" and not cb_confirming)
                                or exhausted
                                or max_sess_expired
                                or idle_expired
                                or kill_switch_hit
                            )

                            # Periodic lightweight /healthz keep-alive probe for idle active
                            # always-on endpoints AND extended-idle scale-to-zero endpoints
                            # (>30m or 0=manual) within their idle window — updates ONLY
                            # last_keepalive_at (never last_health_at or last_invoked_at).
                            needs_keepalive = active_always_on or (
                                ep.lifecycle_mode == "scale_to_zero"
                                and (ep.idle_ttl_seconds == 0 or ep.idle_ttl_seconds > 1800)
                            )
                            if (
                                not should_sleep
                                and not startup_probed_ok
                                and needs_keepalive
                                and ep.state == "warm"
                            ):
                                last_act = max(
                                    ep.last_invoked_at or 0,
                                    ep.last_keepalive_at or 0,
                                    ep.warmed_at or 0,
                                )
                                ka_ms = self.settings.endpoint_keepalive_interval_seconds * 1000
                                if ep_ts - last_act >= ka_ms:
                                    provider = await self._provider_for_endpoint(ep)
                                    tok = await self._load_worker_token(ep)
                                    probe = await self._probe_remote_healthz(provider, ep, tok)
                                    if probe == "ok":
                                        await self.storage.update_endpoint_keepalive(
                                            ep.id,
                                            expected_epoch=ep.lease_epoch,
                                            keepalive_at=ep_ts,
                                        )
                                        if ep.health_failures > 0:
                                            await self._record_worker_success(ep)
                                    elif probe == "failed":
                                        rec_fn = self.storage.atomic_record_endpoint_worker_failure
                                        updated_f, tripped = await rec_fn(
                                            ep.id,
                                            expected_epoch=ep.lease_epoch,
                                            threshold=_MAX_HEALTH_FAILURES,
                                            err_code="KEEPALIVE_FAILED",
                                        )
                                        if tripped and updated_f is not None:
                                            ep = updated_f
                                            should_sleep = True
                                            allow_reclaimed = True
                                            keepalive_cb_tripped = True

                    elif ep.state in ("warming", "stopping", "error") and (
                        ep.provider_runtime_id or ep.session_name
                    ):
                        if self._inflight.get(cand.id, 0) > 0:
                            continue
                        if ep.state == "error" and _is_detach_preserved_error(ep):
                            # Detach / adoption rollback failed while preserving the external
                            # browser Colab VM. Never auto-call destructive `colab stop`;
                            # keep the binding retained for explicit operator retry/release.
                            continue
                        bg_wake = self._async_wake_tasks.get(cand.id)
                        if (
                            ep.state == "warming"
                            and not include_warming
                            and bg_wake is not None
                            and not bg_wake.done()
                        ):
                            continue
                        if ep.state == "warming" and ep.adopted_external:
                            reap_detach_only = True
                        should_sleep = True
                        allow_reclaimed = ep.state in ("stopping", "error")

                    if should_sleep:
                        ep = await self._sleep_unlocked(
                            ep,
                            now_ts=ep_ts,
                            pause_reason=sleep_pause_reason,
                            allow_reclaimed_absence=allow_reclaimed,
                            detach_only=reap_detach_only,
                            circuit_breaker_tripped=keepalive_cb_tripped,
                        )
                        reaped += 1
                        # If an active always-on endpoint was cleaned up after unexpected drop
                        # (no manual/budget/kill-switch pause), arm bounded self-heal retry.
                        if (
                            ep.lifecycle_mode == "always_on"
                            and ep.keep_warm_active
                            and ep.pause_reason is None
                        ):
                            backoff_s = _SELF_HEAL_BACKOFF_SECONDS[
                                min(ep.rewake_attempts, _MAX_SELF_HEAL_ATTEMPTS - 1)
                            ]
                            ep_armed = await self.storage.update_endpoint_always_on_state(
                                ep.id,
                                next_rewake_at=ep_ts + backoff_s * 1000,
                            )
                            if ep_armed is not None:
                                ep = ep_armed
                        continue

                    # Self-heal re-wake scheduling (fenced to matching provider_mode, non-blocking)
                    if (
                        _is_active_always_on(ep)
                        and ep.pause_reason is None
                        and ep.provider_mode == self._current_provider_mode()
                        and ep.state in ("sleeping", "error")
                        and not ep.provider_runtime_id
                        and not ep.session_name
                    ):
                        if self.settings.gpu_kill_switch and ep.accelerator.upper() != "CPU":
                            paused = await self.storage.update_endpoint_always_on_state(
                                ep.id,
                                keep_warm_active=False,
                                pause_reason="kill_switch",
                                rewake_attempts=0,
                                clear_next_rewake_at=True,
                            )
                            self._emit_state_change(paused)
                            continue
                        if ep.next_rewake_at is not None and ep_ts < ep.next_rewake_at:
                            continue
                        self._schedule_self_heal_wake(ep.id, reference_now_ms=now)
            except EndpointError as exc:
                logger.warning("Reap/cleanup deferred for endpoint %s: %s", cand.id, exc.message)
        for hunt_ep in await self.storage.list_hunting_endpoints():
            if hunt_ep.provider_mode != self._current_provider_mode():
                continue
            if self.settings.gpu_kill_switch and any(
                t.accelerator.upper() != "CPU" for t in _effective_fallback_ladder(hunt_ep)
            ):
                async with self._lock_for(hunt_ep.id):
                    cur_h = await self.storage.get_endpoint(hunt_ep.id)
                    if cur_h is not None and cur_h.state == "hunting":
                        await self._sleep_unlocked(cur_h, pause_reason="kill_switch")
                        reaped += 1
            elif hunt_ep.id not in self._hunting_tasks:
                self._schedule_hunting_loop(hunt_ep.id)
        if now is None:
            with contextlib.suppress(Exception):
                await self.tick_scheduled_wakes()
        if self.artifact_store is not None:
            for tomb in await self.storage.list_tombstoned_image_generations(limit=50):
                all_gone = True
                for img in tomb.images:
                    try:
                        await self.artifact_store.delete(img.object_key)
                    except FileNotFoundError:
                        continue
                    except Exception:
                        all_gone = False
                if all_gone:
                    await self.storage.hard_delete_image_generation(tomb.id)
        return reaped

    def _staged_media_refs_root(self) -> Path:
        return self.settings.data_dir / "staged_media_refs"

    def _stage_media_references(
        self, task_id: str, ref_infos: list[tuple[bytes, str, str]]
    ) -> list[tuple[Path, str, str]]:
        if not ref_infos:
            return []
        root = self._staged_media_refs_root()
        root.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(root, 0o700)
        task_dir = root / task_id
        task_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(task_dir, 0o700)
        staged: list[tuple[Path, str, str]] = []
        for idx, (raw_bytes, ext, sha) in enumerate(ref_infos):
            out_path = task_dir / f"ref_{idx}.{ext}"
            out_path.write_bytes(raw_bytes)
            with contextlib.suppress(OSError):
                os.chmod(out_path, 0o600)
            staged.append((out_path, ext, sha))
        return staged

    def _cleanup_staged_media_refs(self, task_id: str) -> None:
        shutil.rmtree(self._staged_media_refs_root() / task_id, ignore_errors=True)

    def _purge_all_staged_media_refs(self) -> None:
        shutil.rmtree(self._staged_media_refs_root(), ignore_errors=True)

    def _schedule_timed_wake(self, endpoint_id: str, *, allow_hunt: bool) -> None:
        """Launch a non-blocking background wake triggered by StudioScheduleConfig."""

        async def _runner() -> None:
            try:
                await self.wake(endpoint_id, allow_hunt=allow_hunt)
            except EndpointError as exc:
                logger.info(
                    "Scheduled wake for endpoint %s did not complete: %s (%s)",
                    endpoint_id,
                    exc.error_code,
                    exc.message,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Scheduled wake failed for endpoint %s: %s", endpoint_id, exc)

        task = asyncio.create_task(_runner())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def tick_scheduled_wakes(self, *, now_utc: datetime | None = None) -> int:
        """Evaluate Asia/Singapore & Asia/Tokyo scheduled service wakes and trigger due slots."""
        ref_utc = now_utc if now_utc is not None else datetime.now(UTC)
        if ref_utc.tzinfo is None:
            ref_utc = ref_utc.replace(tzinfo=UTC)
        triggered = 0
        for ep in await self.storage.list_scheduled_endpoints():
            sched = ep.schedule_config
            if sched is None or not sched.enabled:
                continue
            if self.settings.gpu_kill_switch and any(
                t.accelerator.upper() != "CPU" for t in _effective_fallback_ladder(ep)
            ):
                continue
            tz = ZoneInfo(sched.timezone)
            local_now = ref_utc.astimezone(tz)
            hh_str, mm_str = sched.time_hhmm.split(":", 1)
            hh, mm = int(hh_str), int(mm_str)
            if sched.repeat == "once":
                if not sched.once_date:
                    continue
                try:
                    y_s, m_s, d_s = sched.once_date.split("-", 2)
                    slot_dt = datetime(int(y_s), int(m_s), int(d_s), hh, mm, 0, tzinfo=tz)
                except ValueError:
                    continue
            else:
                if sched.repeat == "weekdays" and local_now.weekday() >= 5:
                    continue
                slot_dt = local_now.replace(hour=hh, minute=mm, second=0, microsecond=0)
            delta_s = (local_now - slot_dt).total_seconds()
            if not (0.0 <= delta_s < 180.0):
                continue
            slot_key = f"{slot_dt.strftime('%Y-%m-%d')}@{sched.time_hhmm}@{sched.timezone}"
            if sched.last_triggered_key == slot_key:
                continue
            updated_sched = sched.model_copy(
                update={
                    "last_triggered_key": slot_key,
                    "enabled": False if sched.repeat == "once" else sched.enabled,
                }
            )
            await self.storage.update_endpoint_config(
                ep.id,
                schedule_config=updated_sched,
                set_schedule_config=True,
            )
            if ep.state in ("warm", "warming", "hunting"):
                logger.info(
                    "Scheduled wake slot %s skipped for endpoint %s (already %s)",
                    slot_key,
                    ep.id,
                    ep.state,
                )
                continue
            self._schedule_timed_wake(ep.id, allow_hunt=(sched.behavior == "hunt"))
            triggered += 1
        return triggered

    async def reconcile_startup_media_tasks(self) -> int:
        """Converge any non-terminal async media tasks left behind before a restart."""
        await asyncio.to_thread(self._purge_all_staged_media_refs)
        return await self.storage.reconcile_orphaned_media_tasks()

    async def shutdown_media_consumers(self, *, timeout_seconds: float = 10.0) -> None:
        """Stop per-endpoint async media task consumers cleanly within a bounded timeout."""
        tasks = [t for t in list(self._media_consumers.values()) if not t.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=max(0.1, timeout_seconds),
                )
            except TimeoutError:
                logger.warning(
                    "Timed out waiting %.1fs for %d media consumer(s) to exit",
                    timeout_seconds,
                    len(tasks),
                )
        for tid in list(self._media_pending_payloads.keys()):
            self._cleanup_staged_media_refs(tid)
        self._media_consumers.clear()
        self._media_queues.clear()
        self._media_pending_payloads.clear()
        self._media_active_worker_jobs.clear()
        self._media_cancel_events.clear()

    async def list_media_models(
        self, *, accelerator: str | None = None
    ) -> list[dict[str, Any]]:
        """Return merged built-in and user-registered custom media models."""
        items = [serialize_image_preset(p, accelerator=accelerator) for p in list_image_presets()]
        customs = await self.storage.list_custom_media_models()
        for rec in customs:
            spec = self._custom_record_to_preset(rec)
            items.append(serialize_image_preset(spec, accelerator=accelerator))
        return items

    @staticmethod
    def _custom_record_to_preset(rec: Any) -> ImagePresetSpec:
        defaults = rec.defaults if isinstance(rec.defaults, dict) else {}
        return build_custom_model_preset(
            model_id=rec.id,
            display_name=rec.display_name,
            family=rec.family,
            repo_id=rec.primary_repo_id,
            repo_file=rec.primary_repo_file,
            filename=rec.primary_filename,
            subdir=rec.primary_subdir,
            size_gib=rec.size_gib,
            supported_modes=tuple(rec.supported_modes) if rec.supported_modes else None,
            default_width=defaults.get("width"),
            default_height=defaults.get("height"),
            default_steps=defaults.get("steps"),
            default_cfg=defaults.get("cfg"),
            default_sampler=defaults.get("sampler"),
            default_scheduler=defaults.get("scheduler"),
            default_negative_prompt=defaults.get("negative_prompt"),
            min_gpu_tier=rec.min_gpu_tier,
            description=rec.description,
        )

    async def resolve_media_preset(self, preset_key: str) -> ImagePresetSpec | None:
        builtin = get_image_preset(preset_key)
        if builtin is not None:
            return builtin
        custom = await self.storage.get_custom_media_model(preset_key.strip().lower())
        if custom is not None:
            return self._custom_record_to_preset(custom)
        return None

    async def resolve_media_loras(
        self,
        preset: ImagePresetSpec,
        lora_attachments: list[MediaLoraAttachment] | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Validate requested LoRAs and return (worker_lora_specs, gallery_lora_metadata)."""
        if not lora_attachments:
            return [], []
        if len(lora_attachments) > MAX_LORAS_PER_REQUEST:
            raise EndpointError(
                "INVALID_LORA_CONFIG",
                f"At most {MAX_LORAS_PER_REQUEST} LoRAs may be attached per request",
                status_code=422,
            )
        worker_specs: list[dict[str, Any]] = []
        gallery_meta: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for att in lora_attachments:
            if att.lora_id in seen_ids:
                continue
            seen_ids.add(att.lora_id)
            if not (-2.0 <= float(att.strength) <= 2.0):
                raise EndpointError(
                    "INVALID_LORA_CONFIG",
                    f"LoRA '{att.lora_id}' strength must be between -2.0 and 2.0",
                    status_code=422,
                )
            rec: CustomMediaLoraRecord | None = await self.storage.get_custom_media_lora(
                att.lora_id
            )
            if rec is None:
                raise EndpointError(
                    "INVALID_LORA_CONFIG",
                    f"Unknown LoRA '{att.lora_id}'",
                    status_code=422,
                )
            if rec.family != preset.family:
                raise EndpointError(
                    "INVALID_LORA_CONFIG",
                    f"LoRA '{rec.id}' (family '{rec.family}') is incompatible with "
                    f"model '{preset.id}' (family '{preset.family}')",
                    status_code=422,
                )
            worker_specs.append(
                {
                    "id": rec.id,
                    "repo_id": rec.repo_id,
                    "repo_file": rec.repo_file,
                    "filename": rec.filename,
                    "size_gib": rec.size_gib,
                    "strength": float(att.strength),
                    "source_type": rec.source_type,
                    "source_url": rec.source_url,
                    "object_key": rec.object_key,
                    "sha256": rec.sha256,
                }
            )
            gallery_meta.append(
                {
                    "lora_id": rec.id,
                    "display_name": rec.display_name,
                    "strength": float(att.strength),
                }
            )
        return worker_specs, gallery_meta

    @staticmethod
    def _validate_accelerator_for_preset(preset: ImagePresetSpec, accelerator: str) -> None:
        fit_status, fit_note = evaluate_preset_accelerator_fit(preset, accelerator)
        if fit_status == "incompatible":
            raise EndpointError(
                "ACCELERATOR_INCOMPATIBLE_WITH_MODEL",
                fit_note,
                status_code=422,
            )

    async def invoke_image_generation(
        self,
        endpoint_id: str,
        req: EndpointImageGenerationRequest,
        *,
        owner_id: str | None = None,
        external_asset_urls: bool = False,
        public_origin: str | None = None,
    ) -> EndpointImageGenerationResponse:
        """OpenAI-compatible txt2img generation persisted to ArtifactObjectStore & SQLite."""
        return await self._run_image_studio_request(
            endpoint_id,
            mode="txt2img",
            model_or_preset=req.model,
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            n=req.n,
            size=req.size,
            width=req.width,
            height=req.height,
            steps=req.steps,
            cfg=req.cfg,
            seed=req.seed,
            denoise=1.0,
            loras=req.loras,
            expand_prompt=req.expand_prompt,
            response_format=req.response_format,
            wait=req.wait,
            reference_images=None,
            owner_id=owner_id,
            external_asset_urls=external_asset_urls,
            public_origin=public_origin,
        )

    async def invoke_image_edit(
        self,
        endpoint_id: str,
        *,
        reference_bytes: bytes | None = None,
        reference_images: list[bytes] | None = None,
        prompt: str,
        mode: ImageMode = "img2img",
        model: str | None = None,
        negative_prompt: str | None = None,
        n: int = 1,
        size: str | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        seed: int | None = None,
        denoise: float = 0.65,
        loras: list[MediaLoraAttachment] | None = None,
        expand_prompt: bool = False,
        response_format: str = "url",
        wait: bool = True,
        owner_id: str | None = None,
        external_asset_urls: bool = False,
        public_origin: str | None = None,
    ) -> EndpointImageGenerationResponse:
        """OpenAI-compatible img2img / multi-ref edit generation with strict upload checks."""
        if mode not in ("img2img", "edit"):
            raise EndpointError(
                "UNSUPPORTED_IMAGE_MODE",
                f"Edit endpoint requires mode 'img2img' or 'edit' (got '{mode}')",
                status_code=422,
            )
        refs: list[bytes] = []
        if reference_images is not None:
            refs = list(reference_images)
        elif reference_bytes is not None:
            refs = [reference_bytes]
        if not refs:
            raise EndpointError(
                "INVALID_IMAGE_UPLOAD",
                "At least one reference image is required",
                status_code=400,
            )
        if len(refs) > MAX_REFERENCE_IMAGES:
            raise EndpointError(
                "TOO_MANY_REFERENCE_IMAGES",
                f"At most {MAX_REFERENCE_IMAGES} reference images are allowed per request",
                status_code=422,
            )
        for raw_img in refs:
            if len(raw_img) > MAX_UPLOAD_IMAGE_BYTES:
                raise EndpointError(
                    "IMAGE_TOO_LARGE",
                    f"Uploaded image exceeds maximum size ({MAX_UPLOAD_IMAGE_BYTES} bytes)",
                    status_code=413,
                )
            try:
                await asyncio.to_thread(validate_and_inspect_image_bytes, raw_img)
            except ValueError as exc:
                raise EndpointError("INVALID_IMAGE_UPLOAD", str(exc), status_code=400) from exc
        return await self._run_image_studio_request(
            endpoint_id,
            mode=mode,
            model_or_preset=model,
            prompt=prompt,
            negative_prompt=negative_prompt,
            n=n,
            size=size,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            denoise=denoise,
            loras=loras,
            expand_prompt=expand_prompt,
            response_format=response_format,
            wait=wait,
            reference_images=refs,
            owner_id=owner_id,
            external_asset_urls=external_asset_urls,
            public_origin=public_origin,
        )

    async def _validate_and_prepare_media_request(
        self,
        endpoint_id: str,
        *,
        mode: ImageMode,
        model_or_preset: str | None,
        prompt: str,
        negative_prompt: str | None,
        n: int,
        size: str | None,
        width: int | None,
        height: int | None,
        steps: int | None,
        cfg: float | None,
        seed: int | None,
        denoise: float,
        loras: list[MediaLoraAttachment] | None,
        response_format: str,
        wait: bool,
        reference_images: list[bytes] | None,
        expand_prompt: bool = False,
    ) -> dict[str, Any]:
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise EndpointError("INVALID_REQUEST", "prompt must not be empty", status_code=422)
        if response_format not in ("url", "b64_json"):
            raise EndpointError(
                "INVALID_REQUEST",
                "response_format must be 'url' or 'b64_json'",
                status_code=422,
            )
        if mode != "txt2img" and not (0.1 <= float(denoise) <= 1.0):
            raise EndpointError(
                "INVALID_REQUEST",
                "denoise must be between 0.1 and 1.0",
                status_code=422,
            )
        if self.artifact_store is None:
            raise EndpointError(
                "ARTIFACT_STORE_UNAVAILABLE",
                "Artifact object store must be configured before image generation",
                status_code=503,
            )
        ep_snap = await self.storage.get_endpoint(endpoint_id)
        if ep_snap is None:
            raise EndpointError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        if ep_snap.capability != "image":
            raise EndpointError(
                "CAPABILITY_MISMATCH",
                f"Endpoint '{endpoint_id}' capability is '{ep_snap.capability}', expected 'image'",
                status_code=400,
            )

        raw_model = (model_or_preset or "").strip()
        if not raw_model or raw_model.lower() in ("default", "auto"):
            if ep_snap.model_name == "studio/comfyui":
                eng_cfg = ep_snap.engine_config or {}
                prewarm_id = str(eng_cfg.get("prewarm_model_id") or "").strip()
                preset_key = prewarm_id or "minimax-h3-image"
            else:
                preset_key = ep_snap.model_name.strip()
        else:
            preset_key = raw_model
        preset = await self.resolve_media_preset(preset_key)
        if preset is None:
            all_ids = [p.id for p in list_image_presets()]
            all_ids.extend(c.id for c in await self.storage.list_custom_media_models())
            raise EndpointError(
                "UNKNOWN_PRESET",
                f"Unsupported image preset '{preset_key}'. Choose one of: " + ", ".join(all_ids),
                status_code=422,
            )
        if mode not in preset.supported_modes:
            raise EndpointError(
                "UNSUPPORTED_IMAGE_MODE",
                f"Preset '{preset.id}' does not support mode '{mode}' "
                f"(supported: {', '.join(preset.supported_modes)})",
                status_code=422,
            )
        refs = list(reference_images or [])
        if mode in ("img2img", "edit") and not refs:
            raise EndpointError(
                "INVALID_IMAGE_UPLOAD",
                f"Mode '{mode}' requires at least one reference image",
                status_code=400,
            )
        if len(refs) > preset.max_reference_images:
            raise EndpointError(
                "TOO_MANY_REFERENCE_IMAGES",
                f"Preset '{preset.id}' supports at most {preset.max_reference_images} "
                f"reference image(s), got {len(refs)}",
                status_code=422,
            )

        ref_infos: list[tuple[bytes, str, str]] = []
        for raw_img in refs:
            if len(raw_img) > MAX_UPLOAD_IMAGE_BYTES:
                raise EndpointError(
                    "IMAGE_TOO_LARGE",
                    f"Uploaded image exceeds maximum size ({MAX_UPLOAD_IMAGE_BYTES} bytes)",
                    status_code=413,
                )
            try:
                ext, _, _ = await asyncio.to_thread(validate_and_inspect_image_bytes, raw_img)
            except ValueError as exc:
                raise EndpointError("INVALID_IMAGE_UPLOAD", str(exc), status_code=400) from exc
            sha = await asyncio.to_thread(lambda b: hashlib.sha256(b).hexdigest(), raw_img)
            ref_infos.append((raw_img, ext, sha))

        worker_loras, gallery_loras = await self.resolve_media_loras(preset, loras)

        batch_size = max(1, min(4, int(n)))
        try:
            dim_req = EndpointImageGenerationRequest(
                model=preset.id,
                prompt=cleaned_prompt,
                negative_prompt=negative_prompt,
                n=batch_size,
                size=size,
                width=width,
                height=height,
                steps=steps,
                cfg=cfg,
                seed=seed,
                response_format="b64_json" if response_format == "b64_json" else "url",
                wait=wait,
            )
            res_w, res_h = dim_req.resolved_dimensions(preset.default_width, preset.default_height)
        except ValueError as exc:
            raise EndpointError("INVALID_REQUEST", str(exc), status_code=422) from exc

        if ep_snap.state == "warm":
            self._validate_accelerator_for_preset(preset, _effective_accelerator(ep_snap))

        return {
            "ep_snap": ep_snap,
            "preset": preset,
            "mode": mode,
            "prompt": cleaned_prompt,
            "negative_prompt": (
                preset.default_negative_prompt if negative_prompt is None else negative_prompt
            ),
            "width": res_w,
            "height": res_h,
            "steps": steps if steps is not None else preset.default_steps,
            "cfg": cfg if cfg is not None else preset.default_cfg,
            "seed": seed if seed is not None else secrets.randbelow(2**31 - 1),
            "batch_size": batch_size,
            "denoise": (
                1.0 if mode in ("txt2img", "edit") else max(0.1, min(1.0, float(denoise)))
            ),
            "worker_loras": worker_loras,
            "gallery_loras": gallery_loras,
            "ref_infos": ref_infos,
            "expand_prompt": bool(expand_prompt and preset.family == "minimax_h3_image"),
            "response_format": response_format,
            "wait": wait,
        }

    async def _persist_media_outputs(
        self,
        *,
        ep: ModelEndpointRecord,
        gen_id: str,
        created_ms: int,
        owner_id: str | None,
        prep: dict[str, Any],
        eff_acc: str,
        png_payloads: list[tuple[int, bytes, int, int]],
        timings_ms: dict[str, int],
        task_id: str | None = None,
        total_steps: int = 1,
        cancel_ev: asyncio.Event | None = None,
        external_asset_urls: bool = False,
        public_origin: str | None = None,
    ) -> EndpointImageGenerationResponse:
        assert self.artifact_store is not None
        preset: ImagePresetSpec = prep["preset"]
        resp_fmt: str = prep["response_format"]
        ref_shas = [sha for _, _, sha in prep["ref_infos"]]
        ref_sha = ref_shas[0] if ref_shas else None
        assets: list[ImageGenerationAssetRecord] = []
        data_items: list[EndpointImageDataItem] = []
        seeds_out: list[int] = []
        uploaded_keys: list[str] = []
        recorded_w = png_payloads[0][2] if png_payloads else int(prep["width"])
        recorded_h = png_payloads[0][3] if png_payloads else int(prep["height"])
        try:
            for idx, (cur_seed, raw_png, actual_w, actual_h) in enumerate(png_payloads):
                if cancel_ev is not None and cancel_ev.is_set():
                    raise _MediaTaskCancelled()
                ext = (
                    "webp"
                    if len(raw_png) >= 12 and raw_png[:4] == b"RIFF" and raw_png[8:12] == b"WEBP"
                    else "png"
                )
                obj_key = f"image-studio/{ep.id}/{gen_id}/{idx}.{ext}"
                sha = await asyncio.to_thread(lambda b: hashlib.sha256(b).hexdigest(), raw_png)
                await self.artifact_store.put_bytes(obj_key, raw_png)
                uploaded_keys.append(obj_key)
                if cancel_ev is not None and cancel_ev.is_set():
                    raise _MediaTaskCancelled()
                stable_gallery_url = f"/api/v1/image-studio/generations/{gen_id}/images/{idx}"
                assets.append(
                    ImageGenerationAssetRecord(
                        index=idx,
                        object_key=obj_key,
                        sha256=sha,
                        size_bytes=len(raw_png),
                        width=actual_w,
                        height=actual_h,
                        seed=cur_seed,
                        url=stable_gallery_url,
                    )
                )
                seeds_out.append(cur_seed)
                if resp_fmt == "b64_json":
                    data_items.append(
                        EndpointImageDataItem(
                            b64_json=base64.b64encode(raw_png).decode("ascii"),
                            seed=cur_seed,
                        )
                    )
                else:
                    signed_url = self.sign_image_asset_url(
                        gen_id,
                        idx,
                        external_path=external_asset_urls,
                        base_origin=public_origin,
                    )
                    data_items.append(EndpointImageDataItem(url=signed_url, seed=cur_seed))

            record = ImageGenerationRecord(
                id=gen_id,
                endpoint_id=ep.id,
                owner_id=owner_id,
                preset_id=preset.id,
                mode=prep["mode"],
                prompt=prep["prompt"],
                negative_prompt=prep["negative_prompt"],
                width=recorded_w,
                height=recorded_h,
                steps=int(prep["steps"]),
                cfg=float(prep["cfg"]),
                denoise=float(prep["denoise"]),
                batch_size=len(assets),
                active_accelerator=eff_acc,
                reference_sha256=ref_sha,
                reference_sha256s=ref_shas,
                loras=list(prep["gallery_loras"]),
                images=assets,
                timings_ms=timings_ms,
                created_at=created_ms,
            )
            if task_id is not None:
                if cancel_ev is not None and cancel_ev.is_set():
                    raise _MediaTaskCancelled()
                done_ts = now_ms()
                committed = await self.storage.complete_image_generation_with_task(
                    record,
                    task_id=task_id,
                    total_steps=total_steps,
                    done_ts=done_ts,
                )
                if not committed:
                    raise _MediaTaskCancelled()
            else:
                await self.storage.create_image_generation(record)
        except BaseException:
            for k in uploaded_keys:
                with contextlib.suppress(Exception):
                    await self.artifact_store.delete(k)
            raise

        return EndpointImageGenerationResponse(
            created=int(created_ms // 1000),
            generation_id=gen_id,
            endpoint_id=ep.id,
            preset_id=preset.id,
            mode=prep["mode"],
            seeds=seeds_out,
            data=data_items,
        )

    async def _download_remote_image_outputs(
        self,
        *,
        provider: ComputeProvider,
        ep: ModelEndpointRecord,
        session: str,
        gen_id: str,
        batch_size: int,
        base_seed: int,
        out_paths: Any,
        resolved_seeds: Any,
    ) -> list[tuple[int, bytes, int, int]]:
        if not isinstance(out_paths, list) or len(out_paths) != batch_size:
            got_cnt = len(out_paths) if isinstance(out_paths, list) else 0
            raise EndpointError(
                "IMAGE_GENERATION_FAILED",
                f"Remote image worker returned {got_cnt} outputs (expected {batch_size})",
                status_code=502,
            )
        expected_prefix = f"{_REMOTE_CONTENT_DIR}/gpuboats_out/{gen_id}_"
        max_single_bytes = 64 * 1024 * 1024
        max_total_bytes = batch_size * max_single_bytes
        total_downloaded = 0
        png_payloads: list[tuple[int, bytes, int, int]] = []
        with tempfile.TemporaryDirectory(prefix="boats-img-out-") as tmp_out:
            for idx, rpath in enumerate(out_paths):
                rpath_str = str(rpath)
                expected_webp = f"{expected_prefix}{idx}.webp"
                expected_png = f"{expected_prefix}{idx}.png"
                if rpath_str == expected_webp:
                    expected_ext = "webp"
                elif rpath_str == expected_png:
                    expected_ext = "png"
                else:
                    raise EndpointError(
                        "IMAGE_OUTPUT_PATH_INVALID",
                        f"Remote worker returned unexpected output path at index {idx}",
                        status_code=502,
                    )
                local_out = Path(tmp_out) / f"{idx}.{expected_ext}"
                dl_res = None
                for dl_attempt in range(1, 4):
                    if dl_attempt > 1:
                        local_out.unlink(missing_ok=True)
                    dl_res = await provider.download(
                        ep.account_id,
                        session,
                        rpath_str,
                        local_out,
                        job_id=f"ep-{ep.id}-{gen_id}",
                        max_bytes=max_single_bytes,
                    )
                    if dl_res.returncode == 0 and local_out.exists():
                        break
                    if "ARTIFACT_TOO_LARGE" in (dl_res.stderr or "") or dl_attempt == 3:
                        break
                    logger.warning(
                        "Transient output image %d download failure (attempt %d/3, rc=%s) "
                        "on %s; retrying in 2s",
                        idx,
                        dl_attempt,
                        dl_res.returncode,
                        ep.id,
                    )
                    await asyncio.sleep(2.0)
                assert dl_res is not None
                if dl_res.returncode != 0 or not local_out.exists():
                    raise EndpointError(
                        "IMAGE_DOWNLOAD_FAILED",
                        f"Failed to download output image {idx} (rc={dl_res.returncode})",
                        status_code=502,
                    )
                raw_bytes = local_out.read_bytes()
                total_downloaded += len(raw_bytes)
                if total_downloaded > max_total_bytes:
                    raise EndpointError(
                        "IMAGE_OUTPUT_TOO_LARGE",
                        "Aggregate remote output exceeds maximum size cap",
                        status_code=502,
                    )
                try:
                    fmt, actual_w, actual_h = await asyncio.to_thread(
                        validate_and_inspect_image_bytes,
                        raw_bytes,
                        max_bytes=max_single_bytes,
                        max_dim=MAX_OUTPUT_IMAGE_DIM,
                        max_pixels=MAX_OUTPUT_IMAGE_PIXELS,
                    )
                except ValueError as exc:
                    raise EndpointError(
                        "IMAGE_OUTPUT_INVALID",
                        f"Remote output {idx} is not a valid image: {exc}",
                        status_code=502,
                    ) from exc
                if fmt != expected_ext:
                    raise EndpointError(
                        "IMAGE_OUTPUT_INVALID",
                        f"Remote output {idx} must be {expected_ext.upper()} (got {fmt})",
                        status_code=502,
                    )
                cur_seed = (
                    int(resolved_seeds[idx])
                    if isinstance(resolved_seeds, list) and idx < len(resolved_seeds)
                    else base_seed + idx
                )
                png_payloads.append((cur_seed, raw_bytes, actual_w, actual_h))
        return png_payloads

    @staticmethod
    def _remote_lora_cache_filename(repo_id: str, repo_file: str, filename: str) -> str:
        tag = hashlib.sha256(f"{repo_id}:{repo_file}".encode()).hexdigest()[:12]
        return f"{tag}_{filename.lower()}"

    @staticmethod
    def _strip_lora_control_fields(worker_loras: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "id": lr["id"],
                "repo_id": lr["repo_id"],
                "repo_file": lr["repo_file"],
                "filename": lr["filename"],
                "size_gib": lr["size_gib"],
                "strength": lr["strength"],
            }
            for lr in worker_loras
        ]

    async def _stage_remote_non_hf_loras(
        self,
        *,
        provider: ComputeProvider,
        ep: ModelEndpointRecord,
        session: str,
        gen_id: str,
        worker_loras: Sequence[dict[str, Any]],
        task_id: str | None = None,
        cancel_ev: asyncio.Event | None = None,
    ) -> None:
        """Ensure uploaded and direct-URL LoRAs exist in remote ComfyUI models/loras/ cache."""
        non_hf = [lr for lr in worker_loras if lr.get("source_type") in ("upload", "url")]
        if not non_hf:
            return

        def _check_cancel() -> None:
            if cancel_ev is not None and cancel_ev.is_set():
                raise _MediaTaskCancelled()

        _check_cancel()
        rt_key = ep.provider_runtime_id or session
        prev_entry = self._verified_remote_loras.get(ep.id)
        if prev_entry is None or prev_entry[0] != rt_key:
            cached_for_rt: dict[str, str] = {}
            self._verified_remote_loras[ep.id] = (rt_key, cached_for_rt)
        else:
            cached_for_rt = prev_entry[1]

        upload_items: list[tuple[dict[str, Any], Path, str, str]] = []
        url_items: list[dict[str, str]] = []
        lora_dir = self.settings.data_dir / "media_loras"
        for lr in non_hf:
            local_cache_name = self._remote_lora_cache_filename(
                str(lr["repo_id"]), str(lr["repo_file"]), str(lr["filename"])
            )
            remote_path = f"{_REMOTE_CONTENT_DIR}/.gpuboats_comfyui/models/loras/{local_cache_name}"
            if lr.get("source_type") == "upload":
                obj_key = str(lr.get("object_key") or "").strip()
                expected_sha = str(lr.get("sha256") or "").strip().lower()
                if not obj_key or not expected_sha:
                    raise EndpointError(
                        "LORA_FILE_MISSING",
                        f"Uploaded LoRA '{lr['id']}' is missing its stored file metadata",
                        status_code=404,
                    )
                if cached_for_rt.get(remote_path) == expected_sha:
                    continue
                local_path = safe_resolve_under(lora_dir, obj_key)
                if not await asyncio.to_thread(local_path.exists):
                    raise EndpointError(
                        "LORA_FILE_MISSING",
                        f"Uploaded LoRA '{lr['id']}' file is missing on server; re-upload it",
                        status_code=404,
                    )
                upload_items.append((lr, local_path, expected_sha, remote_path))
            elif lr.get("source_type") == "url":
                src_url = str(lr.get("source_url") or "").strip()
                try:
                    src_url = validate_public_https_lora_url(src_url)
                except ValueError as exc:
                    raise EndpointError("INVALID_LORA_CONFIG", str(exc), status_code=422) from exc
                if cached_for_rt.get(remote_path) == f"url:{src_url}":
                    continue
                url_items.append(
                    {
                        "id": str(lr["id"]),
                        "url": src_url,
                        "remote_path": remote_path,
                    }
                )

        if upload_items:
            _check_cancel()
            check_paths = [rpath for _, _, _, rpath in upload_items]
            check_lit = json.dumps(check_paths)
            check_script = (
                "import hashlib, json\n"
                "from pathlib import Path\n"
                f"paths = json.loads({check_lit!r})\n"
                "out = {}\n"
                "for p in paths:\n"
                "    fp = Path(p)\n"
                "    fp.parent.mkdir(parents=True, exist_ok=True)\n"
                "    if fp.exists():\n"
                "        h = hashlib.sha256()\n"
                "        with fp.open('rb') as f:\n"
                "            while True:\n"
                "                b = f.read(1048576)\n"
                "                if not b:\n"
                "                    break\n"
                "                h.update(b)\n"
                "        out[p] = h.hexdigest()\n"
                "    else:\n"
                "        out[p] = ''\n"
                "print('LORA_SHA:' + json.dumps(out))\n"
            )
            remote_shas: dict[str, str] = {}
            with tempfile.TemporaryDirectory(prefix="boats-lora-chk-") as td:
                chk_file = Path(td) / "check_loras.py"
                await asyncio.to_thread(chk_file.write_text, check_script, "utf-8")
                chk_res = None
                for chk_attempt in range(1, 4):
                    _check_cancel()
                    chk_res = await provider.execute_script(
                        ep.account_id,
                        session,
                        chk_file,
                        job_id=f"ep-{ep.id}-{gen_id}-lchk",
                        timeout_seconds=90,
                        cancel_event=cancel_ev,
                    )
                    if chk_res.returncode == 0:
                        break
                    if chk_res.returncode != -15 or chk_attempt == 3:
                        break
                    await asyncio.sleep(2.0)
                if chk_res is not None and chk_res.returncode == 0:
                    for line in (chk_res.stdout or "").splitlines():
                        if line.startswith("LORA_SHA:"):
                            with contextlib.suppress(Exception):
                                parsed = json.loads(line[9:])
                                if isinstance(parsed, dict):
                                    remote_shas = {str(k): str(v) for k, v in parsed.items()}
                            break
            pending_uploads: list[tuple[dict[str, Any], Path, str, str]] = []
            for item in upload_items:
                _lr, _lp, expected_sha, remote_path = item
                if remote_shas.get(remote_path) == expected_sha:
                    cached_for_rt[remote_path] = expected_sha
                else:
                    pending_uploads.append(item)
            if pending_uploads and task_id is not None:
                await self.storage.update_media_generation_task(
                    task_id,
                    status="downloading",
                    progress_stage="downloading",
                    progress_detail="Syncing uploaded LoRA weights to remote GPU...",
                    only_if_non_terminal=True,
                )
            for lr, local_path, expected_sha, remote_path in pending_uploads:
                _check_cancel()
                tmp_remote = f"{remote_path}.tmp_{secrets.token_hex(4)}"
                up_res = None
                for up_attempt in range(1, 4):
                    _check_cancel()
                    up_res = await provider.upload(
                        ep.account_id,
                        session,
                        local_path,
                        tmp_remote,
                        job_id=f"ep-{ep.id}-{gen_id}-lora-{lr['id']}",
                    )
                    if up_res.returncode == 0:
                        break
                    if up_attempt < 3:
                        await asyncio.sleep(2.0)
                assert up_res is not None
                if up_res.returncode != 0:
                    raise EndpointError(
                        "LORA_UPLOAD_FAILED",
                        f"Failed to upload LoRA '{lr['id']}' to remote GPU "
                        f"(rc={up_res.returncode})",
                        status_code=502,
                    )
                _check_cancel()
                ver_lit = json.dumps(
                    {
                        "tmp": tmp_remote,
                        "dst": remote_path,
                        "sha256": expected_sha,
                    }
                )
                ver_script = (
                    "import hashlib, json, os\n"
                    "from pathlib import Path\n"
                    f"cfg = json.loads({ver_lit!r})\n"
                    "tmp = Path(cfg['tmp'])\n"
                    "dst = Path(cfg['dst'])\n"
                    "if not tmp.exists() and dst.exists():\n"
                    "    target = dst\n"
                    "else:\n"
                    "    target = tmp\n"
                    "try:\n"
                    "    h = hashlib.sha256()\n"
                    "    with target.open('rb') as f:\n"
                    "        while True:\n"
                    "            b = f.read(1048576)\n"
                    "            if not b:\n"
                    "                break\n"
                    "            h.update(b)\n"
                    "    got = h.hexdigest()\n"
                    "    if got != cfg['sha256']:\n"
                    "        raise ValueError(f'SHA-256 mismatch: {got} != {cfg[\"sha256\"]}')\n"
                    "    if target == tmp:\n"
                    "        os.replace(tmp, dst)\n"
                    "except Exception:\n"
                    "    tmp.unlink(missing_ok=True)\n"
                    "    raise\n"
                )
                with tempfile.TemporaryDirectory(prefix="boats-lora-ver-") as td:
                    ver_file = Path(td) / "verify_lora.py"
                    await asyncio.to_thread(ver_file.write_text, ver_script, "utf-8")
                    ver_res = None
                    for ver_attempt in range(1, 4):
                        _check_cancel()
                        ver_res = await provider.execute_script(
                            ep.account_id,
                            session,
                            ver_file,
                            job_id=f"ep-{ep.id}-{gen_id}-lver",
                            timeout_seconds=90,
                            cancel_event=cancel_ev,
                        )
                        if ver_res.returncode == 0:
                            break
                        if ver_res.returncode != -15 or ver_attempt == 3:
                            break
                        await asyncio.sleep(2.0)
                assert ver_res is not None
                if ver_res.returncode != 0:
                    err_tail = (ver_res.stderr or ver_res.stdout or "").strip()[-300:]
                    raise EndpointError(
                        "LORA_UPLOAD_FAILED",
                        f"Uploaded LoRA '{lr['id']}' integrity check failed: {err_tail}",
                        status_code=502,
                    )
                cached_for_rt[remote_path] = expected_sha

        if url_items:
            _check_cancel()
            if task_id is not None:
                await self.storage.update_media_generation_task(
                    task_id,
                    status="downloading",
                    progress_stage="downloading",
                    progress_detail="Downloading direct-URL LoRA weights on remote GPU...",
                    only_if_non_terminal=True,
                )
            items_lit = json.dumps(url_items)
            dl_script = "\n".join(
                [
                    "import http.client, ipaddress, json, os, socket, ssl, struct",
                    "from pathlib import Path",
                    "from urllib.parse import urljoin, urlsplit",
                    f"ITEMS = json.loads({items_lit!r})",
                    "MAX_BYTES = 2 * 1024 * 1024 * 1024",
                    "MAX_HDR_BYTES = 8 * 1024 * 1024",
                    "MAX_HOPS = 5",
                    "DTYPE_SIZES = {",
                    "    'BOOL': 1, 'U8': 1, 'I8': 1, 'F8_E5M2': 1, 'F8_E4M3': 1,",
                    "    'I16': 2, 'U16': 2, 'F16': 2, 'BF16': 2,",
                    "    'I32': 4, 'U32': 4, 'F32': 4, 'I64': 8, 'U64': 8, 'F64': 8,",
                    "}",
                    "SSL_CTX = ssl.create_default_context()",
                    "def _resolve_public_ips(u):",
                    "    p = urlsplit(u)",
                    "    if p.scheme.lower() != 'https':",
                    "        raise ValueError(f'Non-HTTPS URL blocked: {p.scheme}')",
                    "    if p.username or p.password:",
                    "        raise ValueError('Embedded URL credentials blocked')",
                    "    host = (p.hostname or '').strip().lower().rstrip('.')",
                    "    bad_hosts = {'localhost', 'metadata.google.internal', 'metadata'}",
                    "    if not host or host in bad_hosts:",
                    "        raise ValueError('Private host blocked')",
                    "    if host.endswith(('.localhost', '.local', '.internal')):",
                    "        raise ValueError('Internal host blocked')",
                    "    port = p.port or 443",
                    "    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)",
                    "    ips = []",
                    "    for fam, _st, _pr, _cn, sa in infos:",
                    "        ip_str = sa[0]",
                    "        ip = ipaddress.ip_address(ip_str)",
                    "        if not ip.is_global:",
                    "            raise ValueError(f'Non-public IP blocked: {ip}')",
                    "        if (fam, ip_str) not in ips:",
                    "            ips.append((fam, ip_str))",
                    "    if not ips:",
                    "        raise ValueError('No public IP resolved')",
                    "    path = p.path or '/'",
                    "    if p.query:",
                    "        path = f'{path}?{p.query}'",
                    "    return host, port, path, ips",
                    "class _PinnedHTTPS(http.client.HTTPSConnection):",
                    "    def __init__(self, host, port, ips, timeout=180):",
                    "        super().__init__(host, port=port, timeout=timeout, context=SSL_CTX)",
                    "        self._pinned_ips = ips",
                    "    def connect(self):",
                    "        last_err = None",
                    "        for fam, ip_str in self._pinned_ips:",
                    "            raw_sock = None",
                    "            try:",
                    "                raw_sock = socket.socket(fam, socket.SOCK_STREAM)",
                    "                raw_sock.settimeout(self.timeout)",
                    "                raw_sock.connect((ip_str, self.port))",
                    "                self.sock = self._context.wrap_socket(",
                    "                    raw_sock, server_hostname=self.host",
                    "                )",
                    "                return",
                    "            except OSError as exc:",
                    "                last_err = exc",
                    "                if raw_sock is not None:",
                    "                    try:",
                    "                        raw_sock.close()",
                    "                    except OSError:",
                    "                        pass",
                    "        raise OSError(f'Failed to connect to validated IPs: {last_err}')",
                    "def _validate_st(fp):",
                    "    sz = fp.stat().st_size",
                    "    if sz < 16:",
                    "        raise ValueError('Downloaded file too small')",
                    "    with fp.open('rb') as f:",
                    "        hlen = struct.unpack('<Q', f.read(8))[0]",
                    "        if hlen < 2 or hlen > MAX_HDR_BYTES or 8 + hlen > sz:",
                    "            raise ValueError(",
                    "                'Downloaded payload is not a valid .safetensors file '",
                    "                '(possible HTML/Cloudflare or login wall)'",
                    "            )",
                    "        meta = json.loads(f.read(hlen).decode('utf-8'))",
                    "    if not isinstance(meta, dict) or not meta:",
                    "        raise ValueError('Invalid safetensors JSON header')",
                    "    data_len = sz - 8 - hlen",
                    "    tensors = 0",
                    "    max_end = 0",
                    "    for k, v in meta.items():",
                    "        if k == '__metadata__':",
                    "            if not isinstance(v, dict):",
                    "                raise ValueError('Invalid __metadata__')",
                    "            continue",
                    "        if not isinstance(v, dict):",
                    "            raise ValueError(f'Invalid tensor entry: {k}')",
                    "        dt = v.get('dtype')",
                    "        sh = v.get('shape')",
                    "        offs = v.get('data_offsets')",
                    "        if not isinstance(dt, str) or dt not in DTYPE_SIZES:",
                    "            raise ValueError(f'Unsupported dtype: {dt}')",
                    "        if not isinstance(sh, list) or len(sh) > 16:",
                    "            raise ValueError(f'Invalid shape: {k}')",
                    "        if not isinstance(offs, list) or len(offs) != 2:",
                    "            raise ValueError(f'Invalid offsets: {k}')",
                    "        s0, e0 = offs[0], offs[1]",
                    "        if (",
                    "            not isinstance(s0, int) or isinstance(s0, bool)",
                    "            or not isinstance(e0, int) or isinstance(e0, bool)",
                    "            or s0 < 0 or e0 < s0 or e0 > data_len",
                    "        ):",
                    "            raise ValueError(f'Out-of-bounds offsets: {k}')",
                    "        elems = 1",
                    "        for d in sh:",
                    "            if not isinstance(d, int) or isinstance(d, bool) or d < 0:",
                    "                raise ValueError(f'Invalid dim: {k}')",
                    "            elems *= d",
                    "            if elems > data_len:",
                    "                break",
                    "        if e0 - s0 != elems * DTYPE_SIZES[dt]:",
                    "            raise ValueError(f'Tensor byte size mismatch: {k}')",
                    "        tensors += 1",
                    "        if e0 > max_end:",
                    "            max_end = e0",
                    "    if tensors == 0 or max_end != data_len:",
                    "        raise ValueError('Incomplete or empty safetensors payload')",
                    "def _download_pinned(url, part):",
                    "    cur = url",
                    "    for _hop in range(MAX_HOPS + 1):",
                    "        host, port, path, ips = _resolve_public_ips(cur)",
                    "        conn = _PinnedHTTPS(host, port, ips, timeout=180)",
                    "        try:",
                    "            hdrs = {'Host': host, 'User-Agent': 'Mozilla/5.0 GPU.Boats/1.0'}",
                    "            conn.request('GET', path, headers=hdrs)",
                    "            resp = conn.getresponse()",
                    "            if resp.status in (301, 302, 303, 307, 308):",
                    "                loc = resp.getheader('Location')",
                    "                resp.close()",
                    "                conn.close()",
                    "                if not loc:",
                    "                    raise ValueError('Redirect missing Location header')",
                    "                cur = urljoin(cur, loc)",
                    "                continue",
                    "            if resp.status != 200:",
                    "                status = resp.status",
                    "                resp.close()",
                    "                raise ValueError(f'HTTP {status} downloading LoRA')",
                    "            cl_hdr = resp.getheader('Content-Length') or ''",
                    "            expected_cl = int(cl_hdr) if cl_hdr.isdigit() else None",
                    "            if expected_cl is not None and expected_cl > MAX_BYTES:",
                    "                resp.close()",
                    "                raise ValueError('Remote LoRA exceeds 2 GiB safety cap')",
                    "            total = 0",
                    "            with part.open('wb') as out:",
                    "                while True:",
                    "                    chunk = resp.read(1048576)",
                    "                    if not chunk:",
                    "                        break",
                    "                    total += len(chunk)",
                    "                    if total > MAX_BYTES:",
                    "                        raise ValueError('Remote LoRA exceeds 2 GiB cap')",
                    "                    out.write(chunk)",
                    "            if expected_cl is not None and total != expected_cl:",
                    "                raise ValueError(",
                    "                    f'Truncated download ({total} != {expected_cl} bytes)'",
                    "                )",
                    "            return total",
                    "        finally:",
                    "            conn.close()",
                    "    raise ValueError('Too many redirects downloading LoRA')",
                    "for it in ITEMS:",
                    "    dst = Path(it['remote_path'])",
                    "    dst.parent.mkdir(parents=True, exist_ok=True)",
                    "    if dst.exists() and dst.stat().st_size >= 16:",
                    "        print('LORA_URL_CACHED:' + it['id'])",
                    "        continue",
                    "    part = dst.with_suffix('.part')",
                    "    try:",
                    "        total = _download_pinned(it['url'], part)",
                    "        _validate_st(part)",
                    "        os.replace(part, dst)",
                    "        print(f\"LORA_URL_OK:{it['id']}:{total}\")",
                    "    except Exception:",
                    "        part.unlink(missing_ok=True)",
                    "        raise",
                ]
            )
            with tempfile.TemporaryDirectory(prefix="boats-lora-url-") as td:
                dl_file = Path(td) / "download_url_loras.py"
                await asyncio.to_thread(dl_file.write_text, dl_script, "utf-8")
                dl_res = None
                for dl_attempt in range(1, 3):
                    _check_cancel()
                    dl_res = await provider.execute_script(
                        ep.account_id,
                        session,
                        dl_file,
                        job_id=f"ep-{ep.id}-{gen_id}-lurl",
                        timeout_seconds=360,
                        cancel_event=cancel_ev,
                    )
                    if dl_res.returncode == 0:
                        break
                    if dl_res.returncode != -15 or dl_attempt == 2:
                        break
                    await asyncio.sleep(2.0)
                assert dl_res is not None
                if dl_res.returncode != 0:
                    err_tail = (dl_res.stderr or dl_res.stdout or "").strip()[-400:]
                    raise EndpointError(
                        "LORA_DOWNLOAD_FAILED",
                        f"Failed to download direct-URL LoRA on remote GPU: {err_tail}",
                        status_code=502,
                    )
                for it in url_items:
                    cached_for_rt[it["remote_path"]] = f"url:{it['url']}"

    async def _upload_remote_references(
        self,
        *,
        provider: ComputeProvider,
        ep: ModelEndpointRecord,
        session: str,
        gen_id: str,
        ref_infos: Sequence[tuple[bytes | Path, str, str]],
    ) -> list[str]:
        remote_paths: list[str] = []
        if not ref_infos:
            return remote_paths
        with tempfile.TemporaryDirectory(prefix="boats-img-in-") as tmp_in:
            for ridx, (raw_or_path, ref_ext, _) in enumerate(ref_infos):
                remote_in = f"{_REMOTE_CONTENT_DIR}/gpuboats_in/{gen_id}_ref{ridx}.{ref_ext}"
                if isinstance(raw_or_path, Path):
                    local_in = raw_or_path
                else:
                    local_in = Path(tmp_in) / f"ref_{ridx}.{ref_ext}"
                    local_in.write_bytes(raw_or_path)
                up_res = await provider.upload(
                    ep.account_id,
                    session,
                    local_in,
                    remote_in,
                    job_id=f"ep-{ep.id}-{gen_id}",
                )
                if up_res.returncode != 0:
                    raise EndpointError(
                        "IMAGE_UPLOAD_FAILED",
                        f"Failed to upload reference image {ridx} (rc={up_res.returncode})",
                        status_code=502,
                    )
                remote_paths.append(remote_in)
        return remote_paths

    async def _run_image_studio_request(
        self,
        endpoint_id: str,
        *,
        mode: ImageMode,
        model_or_preset: str | None,
        prompt: str,
        negative_prompt: str | None,
        n: int,
        size: str | None,
        width: int | None,
        height: int | None,
        steps: int | None,
        cfg: float | None,
        seed: int | None,
        denoise: float,
        loras: list[MediaLoraAttachment] | None = None,
        expand_prompt: bool = False,
        response_format: str = "url",
        wait: bool = True,
        reference_bytes: bytes | None = None,
        reference_images: list[bytes] | None = None,
        owner_id: str | None = None,
        external_asset_urls: bool = False,
        public_origin: str | None = None,
    ) -> EndpointImageGenerationResponse:
        refs = (
            list(reference_images)
            if reference_images is not None
            else ([reference_bytes] if reference_bytes is not None else None)
        )
        prep = await self._validate_and_prepare_media_request(
            endpoint_id,
            mode=mode,
            model_or_preset=model_or_preset,
            prompt=prompt,
            negative_prompt=negative_prompt,
            n=n,
            size=size,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            denoise=denoise,
            loras=loras,
            response_format=response_format,
            wait=wait,
            reference_images=refs,
            expand_prompt=expand_prompt,
        )
        preset: ImagePresetSpec = prep["preset"]
        gen_id = f"gen-{secrets.token_hex(8)}"
        created_ms = now_ms()
        batch_size = int(prep["batch_size"])
        base_seed = int(prep["seed"])
        res_w = int(prep["width"])
        res_h = int(prep["height"])

        async with self._acquire_invoke_lease(endpoint_id, expected_cap="image", wait=wait) as ep:
            eff_acc = _effective_accelerator(ep)
            self._validate_accelerator_for_preset(preset, eff_acc)
            if eff_acc == "T4":
                res_w = min(res_w, 1280)
                res_h = min(res_h, 1280)
                prep["width"] = res_w
                prep["height"] = res_h
            provider = await self._provider_for_endpoint(ep)
            caps = provider.capabilities()

            png_payloads: list[tuple[int, bytes, int, int]] = []
            timings_ms: dict[str, int] = {}
            ref_tag = ",".join(sha[:8] for _, _, sha in prep["ref_infos"])
            lora_tag = ",".join(
                f"{lr['lora_id']}:{lr['strength']}" for lr in prep["gallery_loras"]
            )

            if caps.name == "mock":
                t0 = time.monotonic()
                for idx in range(batch_size):
                    cur_seed = base_seed + idx
                    raw_png = await asyncio.to_thread(
                        synthesize_deterministic_png,
                        res_w,
                        res_h,
                        prompt=f"{preset.id}:{mode}:{prep['prompt']}:{ref_tag}:{lora_tag}",
                        seed=cur_seed,
                    )
                    fmt, actual_w, actual_h = await asyncio.to_thread(
                        validate_and_inspect_image_bytes, raw_png
                    )
                    if fmt != "png":
                        raise EndpointError(
                            "IMAGE_GENERATION_FAILED",
                            "Mock generator produced non-PNG output",
                            status_code=500,
                        )
                    png_payloads.append((cur_seed, raw_png, actual_w, actual_h))
                elapsed_ms = max(1, int((time.monotonic() - t0) * 1000))
                timings_ms = {"download_ms": 0, "sample_ms": elapsed_ms, "total_ms": elapsed_ms}
            else:
                session = ep.session_name or ep.id
                try:
                    remote_in_paths = await self._upload_remote_references(
                        provider=provider,
                        ep=ep,
                        session=session,
                        gen_id=gen_id,
                        ref_infos=prep["ref_infos"],
                    )
                    await self._stage_remote_non_hf_loras(
                        provider=provider,
                        ep=ep,
                        session=session,
                        gen_id=gen_id,
                        worker_loras=prep["worker_loras"],
                    )
                    worker_payload: dict[str, Any] = {
                        "generation_id": gen_id,
                        "preset_id": preset.id,
                        "preset_spec": serialize_image_preset(preset, accelerator=eff_acc),
                        "loras": self._strip_lora_control_fields(prep["worker_loras"]),
                        "mode": mode,
                        "prompt": prep["prompt"],
                        "negative_prompt": prep["negative_prompt"],
                        "width": res_w,
                        "height": res_h,
                        "steps": int(prep["steps"]),
                        "cfg": float(prep["cfg"]),
                        "seed": base_seed,
                        "batch_size": batch_size,
                        "denoise": float(prep["denoise"]),
                        "expand_prompt": bool(prep.get("expand_prompt", False)),
                        "input_image_path": remote_in_paths[0] if remote_in_paths else None,
                        "input_image_paths": remote_in_paths,
                    }
                    remote_resp = await self._invoke_remote_json(
                        ep,
                        "/v1/image/generate",
                        worker_payload,
                        request_timeout_seconds=900,
                    )
                    raw_timings = remote_resp.get("timings_ms") or {}
                    timings_ms = {
                        str(k): int(v)
                        for k, v in raw_timings.items()
                        if isinstance(v, (int, float))
                    }
                    png_payloads = await self._download_remote_image_outputs(
                        provider=provider,
                        ep=ep,
                        session=session,
                        gen_id=gen_id,
                        batch_size=batch_size,
                        base_seed=base_seed,
                        out_paths=remote_resp.get("output_paths") or [],
                        resolved_seeds=remote_resp.get("resolved_seeds") or [],
                    )
                finally:
                    with contextlib.suppress(Exception):
                        await self._invoke_remote_json(
                            ep, "/v1/image/cleanup", {"generation_id": gen_id}
                        )

            return await self._persist_media_outputs(
                ep=ep,
                gen_id=gen_id,
                created_ms=created_ms,
                owner_id=owner_id,
                prep=prep,
                eff_acc=eff_acc,
                png_payloads=png_payloads,
                timings_ms=timings_ms,
                external_asset_urls=external_asset_urls,
                public_origin=public_origin,
            )

    # --- Async Media Studio Generation Queue ---

    async def submit_media_task(
        self,
        endpoint_id: str,
        *,
        mode: ImageMode,
        model_or_preset: str | None,
        prompt: str,
        negative_prompt: str | None = None,
        n: int = 1,
        size: str | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        seed: int | None = None,
        denoise: float = 0.65,
        loras: list[MediaLoraAttachment] | None = None,
        expand_prompt: bool = False,
        reference_images: list[bytes] | None = None,
        owner_id: str | None = None,
    ) -> MediaGenerationTaskRecord:
        """Validate and enqueue an async media generation task (HTTP 202)."""
        prep = await self._validate_and_prepare_media_request(
            endpoint_id,
            mode=mode,
            model_or_preset=model_or_preset,
            prompt=prompt,
            negative_prompt=negative_prompt,
            n=n,
            size=size,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            denoise=denoise,
            loras=loras,
            response_format="url",
            wait=True,
            reference_images=reference_images,
            expand_prompt=expand_prompt,
        )
        ep_snap: ModelEndpointRecord = prep["ep_snap"]
        if ep_snap.state == "hunting":
            retry_after = 15
            if ep_snap.next_hunt_at is not None:
                retry_after = max(5, min(300, int((ep_snap.next_hunt_at - now_ms()) // 1000)))
            raise EndpointError(
                "ENDPOINT_HUNTING",
                f"Endpoint '{endpoint_id}' is currently hunting for a GPU",
                status_code=503,
                retry_after=retry_after,
            )
        if ep_snap.daily_estimated_cu >= ep_snap.max_daily_cu:
            raise EndpointError(
                "DAILY_BUDGET_EXCEEDED",
                f"Endpoint '{endpoint_id}' has reached its daily CU budget "
                f"({ep_snap.daily_estimated_cu:.2f}/{ep_snap.max_daily_cu:.2f} CU)",
                status_code=429,
            )

        active_count = await self.storage.count_active_media_tasks_for_endpoint(endpoint_id)
        if active_count >= MAX_PENDING_MEDIA_TASKS_PER_ENDPOINT:
            raise EndpointError(
                "QUEUE_FULL",
                f"Endpoint '{endpoint_id}' already has {active_count} active media tasks "
                f"(max {MAX_PENDING_MEDIA_TASKS_PER_ENDPOINT})",
                status_code=429,
            )

        preset: ImagePresetSpec = prep["preset"]
        task_id = f"mtask-{secrets.token_hex(8)}"
        raw_ref_infos: list[tuple[bytes, str, str]] = prep.get("ref_infos") or []
        staged_ref_infos = await asyncio.to_thread(
            self._stage_media_references, task_id, raw_ref_infos
        )
        prep["ref_infos"] = staged_ref_infos

        ts = now_ms()
        record = MediaGenerationTaskRecord(
            id=task_id,
            endpoint_id=endpoint_id,
            owner_id=owner_id,
            media_kind=preset.media_kind,
            preset_id=preset.id,
            mode=mode,
            status="queued",
            progress_stage="queued",
            progress_step=0,
            progress_total=max(1, int(prep["steps"]) * int(prep["batch_size"])),
            progress_detail="Queued",
            prompt=prep["prompt"],
            loras=list(prep["gallery_loras"]),
            active_accelerator=ep_snap.active_accelerator,
            created_at=ts,
            updated_at=ts,
        )
        try:
            await self.storage.create_media_generation_task(record)
        except BaseException:
            self._cleanup_staged_media_refs(task_id)
            raise
        self._media_pending_payloads[task_id] = {
            "prep": prep,
            "owner_id": owner_id,
        }
        self._media_cancel_events[task_id] = asyncio.Event()
        q = self._media_queues.setdefault(endpoint_id, asyncio.Queue())
        await q.put(task_id)
        consumer = self._media_consumers.get(endpoint_id)
        if consumer is None or consumer.done():
            t = asyncio.create_task(self._media_task_consumer(endpoint_id))
            self._media_consumers[endpoint_id] = t
        return record

    async def get_media_task(self, task_id: str) -> MediaGenerationTaskRecord | None:
        return await self.storage.get_media_generation_task(task_id)

    async def list_media_tasks(
        self,
        *,
        endpoint_id: str | None = None,
        owner_id: str | None = None,
        active_only: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[MediaGenerationTaskRecord]:
        return await self.storage.list_media_generation_tasks(
            endpoint_id=endpoint_id,
            owner_id=owner_id,
            active_only=active_only,
            limit=limit,
            offset=offset,
        )

    async def cancel_media_task(self, task_id: str) -> MediaGenerationTaskRecord:
        existing = await self.storage.get_media_generation_task(task_id)
        if existing is None:
            raise EndpointError("NOT_FOUND", f"Media task '{task_id}' not found", status_code=404)
        if existing.status in ("succeeded", "failed", "cancelled"):
            return existing
        cancel_ev = self._media_cancel_events.get(task_id)
        if cancel_ev is not None:
            cancel_ev.set()
        if existing.status == "queued":
            ts = now_ms()
            updated = await self.storage.update_media_generation_task(
                task_id,
                status="cancelled",
                progress_stage="cancelled",
                progress_detail="Cancelled while queued",
                finished_at=ts,
                now_ts=ts,
                only_if_status="queued",
            )
            if updated is not None:
                self._media_pending_payloads.pop(task_id, None)
                self._media_cancel_events.pop(task_id, None)
                self._cleanup_staged_media_refs(task_id)
                return updated
            # Consumer raced and already transitioned this task out of queued; re-read state.
            existing = await self.storage.get_media_generation_task(task_id)
            if existing is None:
                raise EndpointError(
                    "NOT_FOUND", f"Media task '{task_id}' not found", status_code=404
                )
            if existing.status in ("succeeded", "failed", "cancelled"):
                return existing
        active = self._media_active_worker_jobs.get(task_id)
        if active is not None:
            ep_id, worker_job_id = active
            ep = await self.storage.get_endpoint(ep_id)
            if ep is not None and ep.state == "warm":
                with contextlib.suppress(Exception):
                    await self._invoke_remote_json(
                        ep,
                        "/v1/image/jobs/cancel",
                        {"worker_job_id": worker_job_id},
                        request_timeout_seconds=15,
                        record_health=False,
                    )
        updated = await self.storage.update_media_generation_task(
            task_id,
            progress_detail="Cancellation requested...",
            only_if_non_terminal=True,
        )
        if updated is not None:
            return updated
        latest = await self.storage.get_media_generation_task(task_id)
        return latest or existing

    async def _media_task_consumer(self, endpoint_id: str) -> None:
        q = self._media_queues.get(endpoint_id)
        if q is None:
            return
        while True:
            try:
                task_id = await asyncio.wait_for(q.get(), timeout=30.0)
            except TimeoutError:
                if q.empty():
                    self._media_consumers.pop(endpoint_id, None)
                    return
                continue
            try:
                await self._execute_media_task(endpoint_id, task_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Unhandled error executing media task %s", task_id)
                ts = now_ms()
                with contextlib.suppress(Exception):
                    await self.storage.update_media_generation_task(
                        task_id,
                        status="failed",
                        progress_stage="failed",
                        error_code="MEDIA_TASK_FAILED",
                        error_message=_sanitize_error_text(str(exc)),
                        finished_at=ts,
                        now_ts=ts,
                        only_if_non_terminal=True,
                    )
            finally:
                self._media_pending_payloads.pop(task_id, None)
                self._media_active_worker_jobs.pop(task_id, None)
                self._media_cancel_events.pop(task_id, None)
                self._cleanup_staged_media_refs(task_id)
                q.task_done()

    async def _execute_media_task(self, endpoint_id: str, task_id: str) -> None:
        task_rec = await self.storage.get_media_generation_task(task_id)
        if task_rec is None or task_rec.status in ("succeeded", "failed", "cancelled"):
            return
        pending = self._media_pending_payloads.get(task_id)
        if pending is None:
            return
        cancel_ev = self._media_cancel_events.setdefault(task_id, asyncio.Event())
        if cancel_ev.is_set():
            ts = now_ms()
            await self.storage.update_media_generation_task(
                task_id,
                status="cancelled",
                progress_stage="cancelled",
                progress_detail="Cancelled before start",
                finished_at=ts,
                now_ts=ts,
                only_if_non_terminal=True,
            )
            return

        prep: dict[str, Any] = pending["prep"]
        owner_id: str | None = pending["owner_id"]
        preset: ImagePresetSpec = prep["preset"]
        batch_size = int(prep["batch_size"])
        base_seed = int(prep["seed"])
        res_w = int(prep["width"])
        res_h = int(prep["height"])
        total_steps = max(1, int(prep["steps"]) * batch_size)
        gen_id = f"gen-{secrets.token_hex(8)}"
        started_ts = now_ms()

        try:
            async with self._acquire_invoke_lease(
                endpoint_id, expected_cap="image", wait=True
            ) as ep:
                if cancel_ev.is_set():
                    ts = now_ms()
                    await self.storage.update_media_generation_task(
                        task_id,
                        status="cancelled",
                        progress_stage="cancelled",
                        progress_detail="Cancelled before start",
                        finished_at=ts,
                        now_ts=ts,
                        only_if_non_terminal=True,
                    )
                    return

                eff_acc = _effective_accelerator(ep)
                self._validate_accelerator_for_preset(preset, eff_acc)
                if eff_acc == "T4":
                    res_w = min(res_w, 1280)
                    res_h = min(res_h, 1280)
                    prep["width"] = res_w
                    prep["height"] = res_h

                claimed = await self.storage.update_media_generation_task(
                    task_id,
                    status="running",
                    progress_stage="running",
                    progress_step=0,
                    progress_total=total_steps,
                    progress_detail=f"Starting on {eff_acc}",
                    active_accelerator=eff_acc,
                    started_at=started_ts,
                    only_if_non_terminal=True,
                )
                if claimed is None or cancel_ev.is_set():
                    if claimed is not None:
                        ts = now_ms()
                        await self.storage.update_media_generation_task(
                            task_id,
                            status="cancelled",
                            progress_stage="cancelled",
                            progress_detail="Cancelled before start",
                            finished_at=ts,
                            now_ts=ts,
                            only_if_non_terminal=True,
                        )
                    return

                provider = await self._provider_for_endpoint(ep)
                caps = provider.capabilities()
                png_payloads: list[tuple[int, bytes, int, int]] = []
                timings_ms: dict[str, int] = {}
                ref_tag = ",".join(sha[:8] for _, _, sha in prep["ref_infos"])
                lora_tag = ",".join(
                    f"{lr['lora_id']}:{lr['strength']}" for lr in prep["gallery_loras"]
                )

                if caps.name == "mock":
                    t0 = time.monotonic()
                    for idx in range(batch_size):
                        if cancel_ev.is_set():
                            raise _MediaTaskCancelled()
                        cur_seed = base_seed + idx
                        await self.storage.update_media_generation_task(
                            task_id,
                            status="running",
                            progress_stage="sampling",
                            progress_step=min(total_steps, (idx + 1) * int(prep["steps"])),
                            progress_total=total_steps,
                            progress_detail=f"Mock sampling image {idx + 1}/{batch_size}",
                            only_if_non_terminal=True,
                        )
                        raw_png = await asyncio.to_thread(
                            synthesize_deterministic_png,
                            res_w,
                            res_h,
                            prompt=f"{preset.id}:{prep['mode']}:{prep['prompt']}:{ref_tag}:{lora_tag}",
                            seed=cur_seed,
                        )
                        _, actual_w, actual_h = await asyncio.to_thread(
                            validate_and_inspect_image_bytes, raw_png
                        )
                        png_payloads.append((cur_seed, raw_png, actual_w, actual_h))
                    elapsed_ms = max(1, int((time.monotonic() - t0) * 1000))
                    timings_ms = {
                        "download_ms": 0,
                        "sample_ms": elapsed_ms,
                        "total_ms": elapsed_ms,
                    }
                else:
                    session = ep.session_name or ep.id
                    worker_job_id = f"wj-{secrets.token_hex(6)}"
                    remote_job_submitted = False
                    remote_job_terminal = False
                    try:
                        if cancel_ev.is_set():
                            raise _MediaTaskCancelled()
                        remote_in_paths = await self._upload_remote_references(
                            provider=provider,
                            ep=ep,
                            session=session,
                            gen_id=gen_id,
                            ref_infos=prep["ref_infos"],
                        )
                        if cancel_ev.is_set():
                            raise _MediaTaskCancelled()
                        await self._stage_remote_non_hf_loras(
                            provider=provider,
                            ep=ep,
                            session=session,
                            gen_id=gen_id,
                            worker_loras=prep["worker_loras"],
                            task_id=task_id,
                            cancel_ev=cancel_ev,
                        )
                        if cancel_ev.is_set():
                            raise _MediaTaskCancelled()
                        worker_payload: dict[str, Any] = {
                            "worker_job_id": worker_job_id,
                            "generation_id": gen_id,
                            "preset_id": preset.id,
                            "preset_spec": serialize_image_preset(preset, accelerator=eff_acc),
                            "loras": self._strip_lora_control_fields(prep["worker_loras"]),
                            "mode": prep["mode"],
                            "prompt": prep["prompt"],
                            "negative_prompt": prep["negative_prompt"],
                            "width": res_w,
                            "height": res_h,
                            "steps": int(prep["steps"]),
                            "cfg": float(prep["cfg"]),
                            "seed": base_seed,
                            "batch_size": batch_size,
                            "denoise": float(prep["denoise"]),
                            "expand_prompt": bool(prep.get("expand_prompt", False)),
                            "input_image_path": remote_in_paths[0] if remote_in_paths else None,
                            "input_image_paths": remote_in_paths,
                        }
                        self._media_active_worker_jobs[task_id] = (ep.id, worker_job_id)
                        remote_job_submitted = True
                        for sub_attempt in range(1, 4):
                            try:
                                await self._invoke_remote_json(
                                    ep,
                                    "/v1/image/jobs",
                                    worker_payload,
                                    request_timeout_seconds=60,
                                    record_health=sub_attempt == 3,
                                )
                                break
                            except EndpointError as sub_exc:
                                if (
                                    sub_exc.error_code
                                    in (
                                        "ENDPOINT_INVOKE_FAILED",
                                        "ENDPOINT_UPLOAD_FAILED",
                                        "ENDPOINT_RESPONSE_MISSING",
                                    )
                                    and sub_attempt < 3
                                ):
                                    logger.warning(
                                        "Transient media submit error (%d/3) on %s (%s): %s",
                                        sub_attempt,
                                        ep.id,
                                        task_id,
                                        sub_exc.message,
                                    )
                                    await asyncio.sleep(2.0 * sub_attempt)
                                    continue
                                raise
                        await self._record_worker_success(ep)

                        deadline = time.monotonic() + 1800.0
                        final_snap: dict[str, Any] | None = None
                        consecutive_poll_errors = 0
                        max_transient_poll_errors = 5
                        while time.monotonic() < deadline:
                            if cancel_ev.is_set():
                                with contextlib.suppress(Exception):
                                    await self._invoke_remote_json(
                                        ep,
                                        "/v1/image/jobs/cancel",
                                        {"worker_job_id": worker_job_id},
                                        request_timeout_seconds=15,
                                        record_health=False,
                                    )
                            try:
                                snap = await self._invoke_remote_json(
                                    ep,
                                    "/v1/image/jobs/status",
                                    {"worker_job_id": worker_job_id},
                                    request_timeout_seconds=30,
                                    record_health=False,
                                )
                                consecutive_poll_errors = 0
                                await self._record_worker_success(ep)
                            except EndpointError as poll_exc:
                                if poll_exc.error_code in (
                                    "ENDPOINT_INVOKE_FAILED",
                                    "ENDPOINT_UPLOAD_FAILED",
                                    "ENDPOINT_RESPONSE_MISSING",
                                ):
                                    consecutive_poll_errors += 1
                                    logger.warning(
                                        "Transient media poll error (%d/%d) on %s (%s): %s",
                                        consecutive_poll_errors,
                                        max_transient_poll_errors,
                                        ep.id,
                                        task_id,
                                        poll_exc.message,
                                    )
                                    if consecutive_poll_errors >= max_transient_poll_errors:
                                        await self._record_worker_failure(ep, poll_exc.error_code)
                                        raise
                                    await asyncio.sleep(
                                        min(10.0, 2.0 * consecutive_poll_errors)
                                    )
                                    continue
                                raise
                            w_status = str(snap.get("status") or "running")
                            w_phase = str(snap.get("phase") or w_status)
                            w_step = int(snap.get("progress_step") or 0)
                            w_total = int(snap.get("progress_total") or total_steps)
                            w_detail = str(snap.get("progress_detail") or "")
                            mapped_status = (
                                "downloading" if w_status == "downloading" else "running"
                            )
                            if w_status in ("queued", "downloading", "running"):
                                await self.storage.update_media_generation_task(
                                    task_id,
                                    status=mapped_status,
                                    progress_stage=w_phase,
                                    progress_step=w_step,
                                    progress_total=w_total,
                                    progress_detail=w_detail,
                                    only_if_non_terminal=True,
                                )
                                await self.storage.update_endpoint_state(
                                    ep.id,
                                    state="warm",
                                    expected_state="warm",
                                    last_invoked_at=now_ms(),
                                )
                                poll_sleep = (
                                    0.5
                                    if cancel_ev.is_set()
                                    else (6.0 if w_status == "downloading" else 2.5)
                                )
                                await asyncio.sleep(poll_sleep)
                                continue
                            final_snap = snap
                            remote_job_terminal = True
                            break

                        if final_snap is None:
                            raise EndpointError(
                                "MEDIA_TASK_TIMEOUT",
                                "Remote media job timed out",
                                status_code=504,
                            )
                        f_status = str(final_snap.get("status") or "failed")
                        if f_status == "cancelled":
                            raise _MediaTaskCancelled()
                        if f_status != "succeeded":
                            err_msg = _sanitize_error_text(
                                str(final_snap.get("error") or "Remote worker failed")
                            )
                            err_code = (
                                "INSUFFICIENT_REMOTE_DISK"
                                if "INSUFFICIENT_REMOTE_DISK" in err_msg
                                else "IMAGE_GENERATION_FAILED"
                            )
                            raise EndpointError(err_code, err_msg, status_code=502)

                        if cancel_ev.is_set():
                            raise _MediaTaskCancelled()

                        await self.storage.update_media_generation_task(
                            task_id,
                            status="uploading",
                            progress_stage="uploading",
                            progress_step=total_steps,
                            progress_total=total_steps,
                            progress_detail="Archiving outputs to gallery",
                            only_if_non_terminal=True,
                        )
                        raw_timings = final_snap.get("timings_ms") or {}
                        timings_ms = {
                            str(k): int(v)
                            for k, v in raw_timings.items()
                            if isinstance(v, (int, float))
                        }
                        png_payloads = await self._download_remote_image_outputs(
                            provider=provider,
                            ep=ep,
                            session=session,
                            gen_id=gen_id,
                            batch_size=batch_size,
                            base_seed=base_seed,
                            out_paths=final_snap.get("output_paths") or [],
                            resolved_seeds=final_snap.get("resolved_seeds") or [],
                        )
                    finally:
                        if remote_job_submitted and not remote_job_terminal:
                            with contextlib.suppress(Exception):
                                await self._invoke_remote_json(
                                    ep,
                                    "/v1/image/jobs/cancel",
                                    {"worker_job_id": worker_job_id},
                                    request_timeout_seconds=15,
                                    record_health=False,
                                )
                            cancel_deadline = time.monotonic() + 20.0
                            while time.monotonic() < cancel_deadline:
                                try:
                                    csnap = await self._invoke_remote_json(
                                        ep,
                                        "/v1/image/jobs/status",
                                        {"worker_job_id": worker_job_id},
                                        request_timeout_seconds=10,
                                        record_health=False,
                                    )
                                except Exception:
                                    break
                                if str(csnap.get("status") or "") in (
                                    "succeeded",
                                    "failed",
                                    "cancelled",
                                ):
                                    break
                                await asyncio.sleep(0.5)
                        with contextlib.suppress(Exception):
                            await self._invoke_remote_json(
                                ep,
                                "/v1/image/cleanup",
                                {"generation_id": gen_id},
                                record_health=False,
                            )

                if cancel_ev.is_set():
                    raise _MediaTaskCancelled()

                await self.storage.update_media_generation_task(
                    task_id,
                    status="uploading",
                    progress_stage="uploading",
                    progress_step=total_steps,
                    progress_total=total_steps,
                    progress_detail="Persisting to gallery",
                    only_if_non_terminal=True,
                )
                await self._persist_media_outputs(
                    ep=ep,
                    gen_id=gen_id,
                    created_ms=now_ms(),
                    owner_id=owner_id,
                    prep=prep,
                    eff_acc=eff_acc,
                    png_payloads=png_payloads,
                    timings_ms=timings_ms,
                    task_id=task_id,
                    total_steps=total_steps,
                    cancel_ev=cancel_ev,
                )
        except _MediaTaskCancelled:
            ts = now_ms()
            await self.storage.update_media_generation_task(
                task_id,
                status="cancelled",
                progress_stage="cancelled",
                progress_detail="Cancelled",
                finished_at=ts,
                now_ts=ts,
                only_if_non_terminal=True,
            )
        except EndpointError as exc:
            ts = now_ms()
            await self.storage.update_media_generation_task(
                task_id,
                status="failed",
                progress_stage="failed",
                error_code=exc.error_code,
                error_message=_sanitize_error_text(exc.message),
                finished_at=ts,
                now_ts=ts,
                only_if_non_terminal=True,
            )
        except Exception as exc:
            ts = now_ms()
            await self.storage.update_media_generation_task(
                task_id,
                status="failed",
                progress_stage="failed",
                error_code="MEDIA_TASK_FAILED",
                error_message=_sanitize_error_text(str(exc)),
                finished_at=ts,
                now_ts=ts,
                only_if_non_terminal=True,
            )

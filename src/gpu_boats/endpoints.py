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
import secrets
import tempfile
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from gpu_boats.config import Settings
from gpu_boats.estimator import get_cu_rate_per_hour
from gpu_boats.image_presets import (
    MAX_UPLOAD_IMAGE_BYTES,
    ImageMode,
    get_image_preset,
    list_image_presets,
    serialize_image_preset,
    synthesize_deterministic_png,
    validate_and_inspect_image_bytes,
)
from gpu_boats.models import (
    AcceleratorTierSpec,
    AccountStatus,
    ChatMessage,
    EndpointChatChoice,
    EndpointChatRequest,
    EndpointChatResponse,
    EndpointEmbeddingItem,
    EndpointEmbeddingsRequest,
    EndpointEmbeddingsResponse,
    EndpointImageDataItem,
    EndpointImageGenerationRequest,
    EndpointImageGenerationResponse,
    EndpointPauseReason,
    EndpointRerankRequest,
    EndpointRerankResponse,
    EndpointRerankResult,
    ImageGenerationAssetRecord,
    ImageGenerationRecord,
    ModelEndpointRecord,
    UpdateEndpointRequest,
)
from gpu_boats.object_store import ArtifactObjectStore
from gpu_boats.providers.base import (
    ComputeProvider,
    PreCreateValidationError,
    ProviderCapacityError,
)
from gpu_boats.providers.registry import ProviderRegistry
from gpu_boats.security import CredentialVault, LogSanitizer, VaultLockTimeoutError
from gpu_boats.storage import Storage, now_ms

logger = logging.getLogger(__name__)


def _sanitize_error_text(msg: str, *, max_len: int = 500) -> str:
    return LogSanitizer().sanitize_line(msg).strip()[:max_len]

MAX_RESPONSE_BYTES = 16 * 1024 * 1024  # 16 MB hard cap on downloaded inference JSON
_MAX_HEALTH_FAILURES = 3  # Consecutive remote worker failures before circuit-breaker drain (Pi P2)
_REMOTE_CONTENT_DIR = "/content"  # Maps to /content on Colab or $GPUBOATS_WORKDIR elsewhere
ENDPOINT_TOKEN_VAULT_NAMESPACE = "endpoint_token"
_SELF_HEAL_BACKOFF_SECONDS: tuple[int, ...] = (60, 180, 600)
_MAX_SELF_HEAL_ATTEMPTS = len(_SELF_HEAL_BACKOFF_SECONDS)


def _is_active_always_on(ep: ModelEndpointRecord) -> bool:
    return ep.lifecycle_mode == "always_on" and ep.keep_warm_active


def _effective_accelerator(ep: ModelEndpointRecord) -> str:
    return (ep.active_accelerator or ep.accelerator).upper()


def _effective_fallback_ladder(ep: ModelEndpointRecord) -> list[AcceleratorTierSpec]:
    if ep.accelerator_fallback:
        return list(ep.accelerator_fallback)
    return [AcceleratorTierSpec(accelerator=ep.accelerator.upper(), high_mem=False)]


def _is_non_transient_hunt_error(exc: BaseException) -> tuple[bool, EndpointPauseReason | None]:
    if isinstance(exc, PreCreateValidationError):
        if "cancel" in str(exc).lower():
            return False, None
        return True, None
    low = str(exc).lower()
    if any(
        tok in low
        for tok in (
            "401",
            "403",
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
        return exc.confirmed_no_runtime
    if isinstance(exc, PreCreateValidationError):
        return False
    low = str(exc).lower()
    is_auth_or_quota = any(
        tok in low
        for tok in (
            "401",
            "403",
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
) -> str:
    """Invoke provider.create_runtime, forwarding optional high_mem/fast_fail when supported."""
    kwargs: dict[str, Any] = {"job_id": job_id, "cancel_event": cancel_event}
    params = inspect.signature(provider.create_runtime).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw or "high_mem" in params:
        kwargs["high_mem"] = high_mem
    if accepts_var_kw or "fast_fail" in params:
        kwargs["fast_fail"] = fast_fail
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
    if acc in ("A100", "H100", "G4"):
        return ["--highvram"]
    # ComfyUI v0.49.0 uses Dynamic VRAM by default (no --normalvram CLI flag)
    return []


def _build_comfyui_worker_script(ep: ModelEndpointRecord) -> str:
    """Generate a loopback-only (127.0.0.1) headless ComfyUI worker script."""
    acc = _effective_accelerator(ep)
    presets_payload = [serialize_image_preset(p) for p in list_image_presets()]
    worker_cfg = {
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
    }
    cfg_literal = repr(json.dumps(worker_cfg, ensure_ascii=True))
    return "\n".join(
        [
            '"""GPU.Boats loopback-only headless ComfyUI image worker (127.0.0.1 only)."""',
            "import atexit, hmac, json, os, shutil, signal, subprocess, sys, threading, "
            "time, urllib.error, urllib.request, uuid",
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
            "COMFY_DIR = BASE_DIR / '.gpuboats_comfyui'",
            "COMFY_MARKER = COMFY_DIR / '.gpuboats_managed_ref'",
            "HF_CACHE_DIR = BASE_DIR / '.gpuboats_hf_cache'",
            "IN_DIR = BASE_DIR / 'gpuboats_in'",
            "OUT_DIR = BASE_DIR / 'gpuboats_out'",
            "HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)",
            "IN_DIR.mkdir(parents=True, exist_ok=True)",
            "OUT_DIR.mkdir(parents=True, exist_ok=True)",
            "",
            "_comfy_proc = None",
            "_active_subproc = None",
            "_srv = None",
            "_gen_lock = threading.Lock()",
            "_phase = 'installing_comfyui'",
            "_lru_order = []",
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
            "    _terminate_proc_group(_active_subproc, wait_s=3.0)",
            "    _active_subproc = None",
            "    _terminate_proc_group(_comfy_proc, wait_s=5.0)",
            "    _comfy_proc = None",
            "atexit.register(_stop_comfy)",
            "",
            "def _handle_shutdown_signal(signum, _frame):",
            "    _stop_comfy()",
            "    if _srv is not None:",
            "        threading.Thread(target=_srv.shutdown, daemon=True).start()",
            "    raise SystemExit(128 + signum)",
            "signal.signal(signal.SIGTERM, _handle_shutdown_signal)",
            "signal.signal(signal.SIGINT, _handle_shutdown_signal)",
            "",
            "def _run_cmd(argv, cwd=None, timeout=300, capture=False):",
            "    global _active_subproc",
            "    proc = subprocess.Popen(",
            "        argv,",
            "        cwd=cwd,",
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
            "        'CLIPTextEncode', 'TextEncodeQwenImageEdit', 'EmptyLatentImage',",
            "        'EmptySD3LatentImage', 'LoadImage', 'ImageScale', 'VAEEncode',",
            "        'RepeatLatentBatch', 'KSampler', 'VAEDecode', 'SaveImage',",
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
            "    for needed_type in ('cosmos', 'qwen_image'):",
            "        if needed_type not in clip_types:",
            "            raise RuntimeError(f'CLIPLoader missing type: {needed_type}')",
            "",
            "def _ensure_comfyui():",
            "    global _comfy_proc, _phase",
            "    _phase = 'installing_comfyui'",
            "    if COMFY_DIR.exists():",
            "        _verify_managed_comfy_checkout()",
            "    else:",
            "        _run_cmd(",
            "            ['git', '-c', 'advice.detachedHead=false', 'clone', '--depth', '1',",
            "             '--branch', COMFY_REF, COMFY_REPO, str(COMFY_DIR)],",
            "            timeout=240,",
            "        )",
            "        COMFY_MARKER.write_text(COMFY_REF, encoding='utf-8')",
            "    _run_cmd(",
            "        [sys.executable, '-m', 'pip', 'install', '-q',",
            "         'huggingface_hub', 'hf_transfer'],",
            "        timeout=180,",
            "    )",
            "    req_file = COMFY_DIR / 'requirements.txt'",
            "    if req_file.exists():",
            "        _run_cmd(",
            "            [sys.executable, '-m', 'pip', 'install', '-q', '-r', str(req_file)],",
            "            timeout=420,",
            "        )",
            "    _phase = 'starting_comfyui'",
            "    cmd = [sys.executable, '-u', str(COMFY_DIR / 'main.py'),",
            "           '--listen', '127.0.0.1', '--port', str(COMFY_PORT),",
            "           '--disable-auto-launch', '--disable-all-custom-nodes', *VRAM_FLAGS]",
            "    comfy_env = dict(os.environ)",
            "    comfy_env['PYTHONPATH'] = str(COMFY_DIR)",
            "    _comfy_proc = subprocess.Popen(",
            "        cmd, cwd=str(COMFY_DIR), env=comfy_env, start_new_session=True",
            "    )",
            "    deadline = time.monotonic() + 240",
            "    while time.monotonic() < deadline:",
            "        if _comfy_proc.poll() is not None:",
            "            raise RuntimeError(f'ComfyUI exited early (rc={_comfy_proc.returncode})')",
            "        try:",
            "            with urllib.request.urlopen(",
            "                f'http://127.0.0.1:{COMFY_PORT}/system_stats', timeout=2",
            "            ) as r:",
            "                if r.status == 200:",
            "                    _validate_comfyui_nodes()",
            "                    _phase = 'ready'",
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
            "def _evict_lru_for_disk(active_preset_id):",
            "    if _free_disk_gib() >= MIN_FREE_DISK_GIB:",
            "        return",
            "    models_root = (COMFY_DIR / 'models').resolve()",
            "    cache_root = HF_CACHE_DIR.resolve()",
            "    active_files = {",
            "        (a['subdir'], a['filename']) for a in PRESETS[active_preset_id]['assets']",
            "    }",
            "    for pid in list(_lru_order):",
            "        if pid == active_preset_id or pid not in PRESETS:",
            "            continue",
            "        for a in PRESETS[pid]['assets']:",
            "            if a.get('shared'):",
            "                continue",
            "            if (a['subdir'], a['filename']) in active_files:",
            "                continue",
            "            fp = COMFY_DIR / 'models' / a['subdir'] / a['filename']",
            "            if not (fp.is_symlink() or fp.exists()):",
            "                continue",
            "            if not fp.parent.resolve().is_relative_to(models_root):",
            "                continue",
            "            real_fp = fp.resolve() if fp.is_symlink() else fp.resolve()",
            "            try:",
            "                fp.unlink()",
            "            except OSError:",
            "                pass",
            "            if real_fp.exists() and real_fp.is_relative_to(cache_root):",
            "                still_ref = False",
            "                for other in models_root.rglob('*'):",
            "                    if other.is_symlink():",
            "                        try:",
            "                            if other.resolve() == real_fp:",
            "                                still_ref = True",
            "                                break",
            "                        except OSError:",
            "                            pass",
            "                if not still_ref:",
            "                    try:",
            "                        real_fp.unlink()",
            "                    except OSError:",
            "                        pass",
            "        if _free_disk_gib() >= MIN_FREE_DISK_GIB:",
            "            return",
            "",
            "def _ensure_preset_weights(preset_id):",
            "    global _phase",
            "    preset = PRESETS[preset_id]",
            "    os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'",
            "    from huggingface_hub import hf_hub_download",
            "    t0 = time.monotonic()",
            "    for asset in preset['assets']:",
            "        dest_dir = COMFY_DIR / 'models' / asset['subdir']",
            "        dest_dir.mkdir(parents=True, exist_ok=True)",
            "        final_path = dest_dir / asset['filename']",
            "        if final_path.exists() and final_path.stat().st_size > 1_000_000:",
            "            continue",
            "        _evict_lru_for_disk(preset_id)",
            "        if _free_disk_gib() < max(4.0, float(asset.get('size_gib') or 1.0) + 1.0):",
            "            raise OSError('INSUFFICIENT_REMOTE_DISK')",
            "        _phase = 'downloading_model'",
            "        cached = hf_hub_download(",
            "            repo_id=asset['repo_id'],",
            "            filename=asset['repo_file'],",
            "            cache_dir=str(HF_CACHE_DIR),",
            "        )",
            "        if final_path.is_symlink() or final_path.exists():",
            "            final_path.unlink()",
            "        os.symlink(cached, final_path)",
            "    if preset_id in _lru_order:",
            "        _lru_order.remove(preset_id)",
            "    _lru_order.append(preset_id)",
            "    return int((time.monotonic() - t0) * 1000)",
            "",
            "def _build_graph(preset, req, input_name, prefix, seed_override=None):",
            "    mode = req['mode']",
            "    prompt = req['prompt']",
            "    neg = req.get('negative_prompt')",
            "    if neg is None:",
            "        neg = preset['default_negative_prompt']",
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
            "    denoise = 1.0 if mode == 'txt2img' else max(0.1, min(1.0, raw_dn))",
            "    assets = preset['assets']",
            "    primary = next((a for a in assets if not a.get('shared')), assets[-1])",
            "    if preset['family'] == 'sdxl':",
            "        g = {",
            "            '1': {",
            "                'class_type': 'CheckpointLoaderSimple',",
            "                'inputs': {'ckpt_name': primary['filename']},",
            "            },",
            "            '2': {",
            "                'class_type': 'CLIPTextEncode',",
            "                'inputs': {'text': prompt, 'clip': ['1', 1]},",
            "            },",
            "            '3': {",
            "                'class_type': 'CLIPTextEncode',",
            "                'inputs': {'text': neg, 'clip': ['1', 1]},",
            "            },",
            "        }",
            "        if mode == 'txt2img':",
            "            g['4'] = {",
            "                'class_type': 'EmptyLatentImage',",
            "                'inputs': {'width': w, 'height': h, 'batch_size': batch},",
            "            }",
            "            lat = ['4', 0]",
            "        else:",
            "            g['10'] = {",
            "                'class_type': 'LoadImage',",
            "                'inputs': {'image': input_name},",
            "            }",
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
            "            'model': ['1', 0], 'positive': ['2', 0],",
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
            "    is_qwen = preset['family'] == 'qwen_image'",
            "    clip_type = 'qwen_image' if is_qwen else 'cosmos'",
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
            "    if mode == 'edit' and is_qwen:",
            "        g['10'] = {'class_type': 'LoadImage', 'inputs': {'image': input_name}}",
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
            "        g['4'] = {",
            "            'class_type': 'CLIPTextEncode',",
            "            'inputs': {'text': prompt, 'clip': ['2', 0]},",
            "        }",
            "        g['5'] = {",
            "            'class_type': 'CLIPTextEncode',",
            "            'inputs': {'text': neg, 'clip': ['2', 0]},",
            "        }",
            "        if mode == 'txt2img':",
            "            g['6'] = {",
            "                'class_type': 'EmptySD3LatentImage',",
            "                'inputs': {'width': w, 'height': h, 'batch_size': batch},",
            "            }",
            "        else:",
            "            g['10'] = {'class_type': 'LoadImage', 'inputs': {'image': input_name}}",
            "            g['12'] = {",
            "                'class_type': 'ImageScale',",
            "                'inputs': {",
            "                    'image': ['10', 0], 'upscale_method': 'lanczos',",
            "                    'width': w, 'height': h, 'crop': 'center',",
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
            "        'model': ['1', 0], 'positive': ['4', 0],",
            "        'negative': ['5', 0], 'latent_image': lat,",
            "        'seed': seed, 'steps': steps, 'cfg': cfg,",
            "        'sampler_name': preset['default_sampler'],",
            "        'scheduler': preset['default_scheduler'], 'denoise': denoise,",
            "    }}",
            "    g['8'] = {",
            "        'class_type': 'VAEDecode',",
            "        'inputs': {'samples': ['7', 0], 'vae': ['3', 0]},",
            "    }",
            "    g['9'] = {",
            "        'class_type': 'SaveImage',",
            "        'inputs': {'images': ['8', 0], 'filename_prefix': prefix},",
            "    }",
            "    return g",
            "",
            "def _run_comfy_prompt(graph):",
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
            "    deadline = time.monotonic() + 600",
            "    while time.monotonic() < deadline:",
            "        with urllib.request.urlopen(",
            "            f'http://127.0.0.1:{COMFY_PORT}/history/{prompt_id}', timeout=15",
            "        ) as hresp:",
            "            hist = json.loads(hresp.read().decode('utf-8'))",
            "        if prompt_id in hist:",
            "            entry = hist[prompt_id]",
            "            status_obj = entry.get('status') or {}",
            "            if status_obj.get('status_str') == 'error':",
            "                raise RuntimeError(f'ComfyUI execution error: {status_obj}')",
            "            outputs = entry.get('outputs') or {}",
            "            files = []",
            "            for node_out in outputs.values():",
            "                for img in node_out.get('images') or []:",
            "                    sub = img.get('subfolder') or ''",
            "                    fn = img.get('filename')",
            "                    if fn:",
            "                        files.append(COMFY_DIR / 'output' / sub / fn)",
            "            if files:",
            "                return files",
            "        time.sleep(0.5)",
            "    raise TimeoutError('ComfyUI generation timed out')",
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
            "            self._send_json(200, {",
            "                'status': 'ok', 'engine': 'comfyui', 'accelerator': ACCELERATOR,",
            "                'phase': _phase, 'free_disk_gb': _free_disk_gib(),",
            "                'downloaded_presets': list(_lru_order),",
            "            })",
            "            return",
            "        self._send_json(404, {'error': 'not_found'})",
            "    def do_POST(self):",
            "        global _phase",
            "        if not self._auth_ok():",
            "            self._send_json(401, {'error': 'unauthorized'})",
            "            return",
            "        nbytes = int(self.headers.get('Content-Length') or 0)",
            "        try:",
            "            body = json.loads(self.rfile.read(nbytes).decode('utf-8'))",
            "        except Exception:",
            "            self._send_json(400, {'error': 'INVALID_JSON'})",
            "            return",
            "        if self.path == '/v1/image/cleanup':",
            "            gid = str(body.get('generation_id') or '').strip()",
            "            if gid and all(c.isalnum() or c in '-_' for c in gid):",
            "                for p in OUT_DIR.glob(f'{gid}_*.png'):",
            "                    _safe_unlink(p)",
            "                for p in IN_DIR.glob(f'{gid}.*'):",
            "                    _safe_unlink(p)",
            "            self._send_json(200, {'cleaned': True})",
            "            return",
            "        if self.path != '/v1/image/generate':",
            "            self._send_json(404, {'error': 'not_found'})",
            "            return",
            "        preset_id = str(body.get('preset_id') or '').strip().lower()",
            "        if preset_id not in PRESETS:",
            "            self._send_json(422, {'error': 'UNKNOWN_PRESET'})",
            "            return",
            "        preset = PRESETS[preset_id]",
            "        mode = str(body.get('mode') or 'txt2img')",
            "        if mode not in preset['supported_modes']:",
            "            self._send_json(422, {'error': 'UNSUPPORTED_IMAGE_MODE'})",
            "            return",
            "        gen_id = str(body.get('generation_id') or uuid.uuid4().hex[:12])",
            "        batch = max(1, min(4, int(body.get('batch_size') or 1)))",
            "        base_seed = int(body.get('seed') if body.get('seed') is not None else 42)",
            "        t_total = time.monotonic()",
            "        with _gen_lock:",
            "            comfy_in_copy = None",
            "            uploaded_ref = None",
            "            comfy_out_files = []",
            "            try:",
            "                dl_ms = _ensure_preset_weights(preset_id)",
            "                input_name = None",
            "                in_path_raw = body.get('input_image_path')",
            "                if in_path_raw:",
            "                    src = Path(str(in_path_raw)).resolve()",
            "                    if not src.is_relative_to(IN_DIR.resolve()) or not src.exists():",
            "                        self._send_json(400, {'error': 'MISSING_INPUT_IMAGE'})",
            "                        return",
            "                    uploaded_ref = src",
            "                    in_dir = COMFY_DIR / 'input'",
            "                    in_dir.mkdir(parents=True, exist_ok=True)",
            "                    input_name = f'gb_in_{gen_id}{src.suffix or \".png\"}'",
            "                    comfy_in_copy = in_dir / input_name",
            "                    shutil.copy2(src, comfy_in_copy)",
            "                t_samp = time.monotonic()",
            "                final_paths = []",
            "                seeds = []",
            "                # Run each requested batch item with its own explicit seed so every",
            "                # image is 100% reproducible when replayed individually.",
            "                for idx in range(batch):",
            "                    cur_seed = base_seed + idx",
            "                    graph = _build_graph(",
            "                        preset, body, input_name, f'gb_{gen_id}_{idx}',",
            "                        seed_override=cur_seed,",
            "                    )",
            "                    out_files = _run_comfy_prompt(graph)",
            "                    comfy_out_files.extend(out_files)",
            "                    dst = OUT_DIR / f'{gen_id}_{idx}.png'",
            "                    shutil.copy2(out_files[0], dst)",
            "                    final_paths.append(str(dst))",
            "                    seeds.append(cur_seed)",
            "                samp_ms = int((time.monotonic() - t_samp) * 1000)",
            "                self._send_json(200, {",
            "                    'generation_id': gen_id,",
            "                    'output_paths': final_paths,",
            "                    'resolved_seeds': seeds,",
            "                    'timings_ms': {",
            "                        'download_ms': dl_ms,",
            "                        'sample_ms': samp_ms,",
            "                        'total_ms': int((time.monotonic() - t_total) * 1000),",
            "                    },",
            "                })",
            "            except OSError as exc:",
            "                code = 507 if 'INSUFFICIENT_REMOTE_DISK' in str(exc) else 500",
            "                self._send_json(code, {'error': str(exc)[:300]})",
            "            except TimeoutError as exc:",
            "                self._send_json(504, {'error': str(exc)[:300]})",
            "            except Exception as exc:",
            "                err_name = type(exc).__name__",
            "                self._send_json(500, {'error': f'WORKER_ERROR: {err_name}'})",
            "            finally:",
            "                _safe_unlink(comfy_in_copy)",
            "                _safe_unlink(uploaded_ref)",
            "                for f in comfy_out_files:",
            "                    _safe_unlink(f)",
            "                alive = _comfy_proc is not None and _comfy_proc.poll() is None",
            "                _phase = 'ready' if alive else 'error'",
            "",
            "try:",
            "    _ensure_comfyui()",
            "    _srv = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)",
            "    _srv.serve_forever()",
            "finally:",
            "    _stop_comfy()",
        ]
    )


def _resolve_endpoint_engine(ep: ModelEndpointRecord) -> str:
    if ep.engine != "auto":
        return ep.engine
    if ep.capability == "image":
        return "comfyui"
    if ep.model_file and ep.model_file.lower().endswith(".gguf"):
        return "llamacpp"
    low = ep.model_name.lower()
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


def _build_remote_worker_script(ep: ModelEndpointRecord) -> str:
    """Generate a loopback-only (127.0.0.1) model worker script for Managed Runtime."""
    resolved_engine = _resolve_endpoint_engine(ep)
    if ep.capability == "image" or resolved_engine == "comfyui":
        return _build_comfyui_worker_script(ep)
    worker_cfg = {
        "capability": ep.capability,
        "engine": resolved_engine,
        "model_name": ep.model_name,
        "model_revision": ep.model_revision,
        "model_file": ep.model_file,
        "quantization": ep.quantization,
        "port": ep.worker_port,
        "max_model_len": ep.max_model_len,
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
        "def _cleanup_engine():",
        "    global _engine_proc",
        "    proc = _engine_proc",
        "    if proc is None:",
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
        "            proc.wait(timeout=5)",
        "        except Exception:",
        "            try:",
        "                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)",
        "            except Exception:",
        "                try:",
        "                    proc.kill()",
        "                except Exception:",
        "                    pass",
        "            try:",
        "                proc.wait(timeout=3)",
        "            except Exception:",
        "                pass",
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
        "        _engine_proc = subprocess.Popen(",
        "            cmd,",
        "            stdout=subprocess.PIPE,",
        "            stderr=subprocess.STDOUT,",
        "            start_new_session=True,",
        "            env=_llama_env(lib_dirs),",
        "        )",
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
        "            self._send(200, {",
        "                'status': 'ok', 'model': MODEL_NAME,",
        "                'engine': ENGINE, 'model_file': MODEL_FILE,",
        "                'timings': _startup_timings, 'gpu_vram': _query_gpu_vram_mb(),",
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
        "                    not isinstance(x, dict) or not isinstance(x.get('content'), str)",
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
        "                for opt_k in ('top_p', 'stop', 'frequency_penalty', 'presence_penalty'):",
        "                    if body.get(opt_k) is not None:",
        "                        chat_payload[opt_k] = body[opt_k]",
        "                if body.get('enable_thinking') is not None:",
        "                    chat_payload['chat_template_kwargs'] = {",
        "                        'enable_thinking': bool(body['enable_thinking'])}",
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
        on_state_change: Callable[[ModelEndpointRecord], None] | None = None,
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
        self._on_state_change = on_state_change
        self._locks: dict[str, asyncio.Lock] = {}
        self._worker_tokens: dict[str, str] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._drain_tasks: dict[str, asyncio.Task[Any]] = {}
        self._self_heal_tasks: dict[str, asyncio.Task[Any]] = {}
        self._hunting_tasks: dict[str, asyncio.Task[Any]] = {}
        self._hunting_cancel: dict[str, asyncio.Event] = {}
        self._unverified_startup_endpoints: set[str] = set()
        self._inflight: dict[str, int] = {}
        self._inflight_zero: dict[str, asyncio.Event] = {}
        self._inflight_tasks: dict[str, set[asyncio.Task[Any]]] = {}
        self._cleanup_tasks: set[asyncio.Task[Any]] = set()
        self._concurrency_counts: dict[str, int] = {}
        self._concurrency_events: dict[str, asyncio.Event] = {}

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
        if self.vault is None or not ep.provider_runtime_id or ep.lifecycle_mode != "always_on":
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
        if self.vault is not None:
            try:
                await asyncio.to_thread(
                    self.vault.delete_account_secret_json,
                    endpoint_id,
                    ENDPOINT_TOKEN_VAULT_NAMESPACE,
                )
            except Exception:
                logger.debug("Ignoring vault token cleanup error for endpoint %s", endpoint_id)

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
                "print('OK')\n",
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
            return "ok" if res.returncode == 0 else "failed"

    async def shutdown(self, *, timeout_seconds: float = 30.0) -> None:
        """Cancel and drain ALL background, in-flight, and cleanup tasks within a bounded cap."""
        deadline = time.monotonic() + max(1.0, timeout_seconds)
        for _ in range(10):
            bg_tasks = [t for t in list(self._bg_tasks) if not t.done()]
            inflight_tasks = [
                t
                for task_set in list(self._inflight_tasks.values())
                for t in list(task_set)
                if not t.done() and t is not asyncio.current_task()
            ]
            cleanup_tasks = [t for t in list(self._cleanup_tasks) if not t.done()]
            if not bg_tasks and not inflight_tasks and not cleanup_tasks:
                break
            for task in [*bg_tasks, *inflight_tasks]:
                task.cancel()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                for task in cleanup_tasks:
                    task.cancel()
                logger.warning(
                    "EndpointManager shutdown timed out after %.1fs with %d pending task(s)",
                    timeout_seconds,
                    len(bg_tasks) + len(inflight_tasks) + len(cleanup_tasks),
                )
                break
            try:
                await asyncio.wait_for(
                    asyncio.gather(
                        *bg_tasks, *inflight_tasks, *cleanup_tasks, return_exceptions=True
                    ),
                    timeout=remaining,
                )
            except TimeoutError:
                for task in [*bg_tasks, *inflight_tasks, *cleanup_tasks]:
                    if not task.done():
                        task.cancel()
                logger.warning(
                    "EndpointManager shutdown exceeded %.1fs deadline; cancelled remaining tasks",
                    timeout_seconds,
                )
                break
        self._bg_tasks.clear()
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
        self, generation_id: str, index: int, *, ttl_seconds: int = 3600
    ) -> str:
        """Create a short-lived HMAC-signed absolute URL for a single generated image."""
        exp = int(time.time()) + max(60, int(ttl_seconds))
        msg = f"{generation_id}:{index}:{exp}".encode()
        sig = hmac.new(self._image_signing_key(), msg, hashlib.sha256).hexdigest()
        rel = f"/api/v1/image-studio/generations/{generation_id}/images/{index}?exp={exp}&sig={sig}"
        origin = (self.settings.public_origin or "").strip().rstrip("/")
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
                        wait_s = min(default_wait_s, persisted_wait_s)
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
                            ):
                                reason_map: dict[str, EndpointPauseReason] = {
                                    "BUDGET_EXCEEDED": "daily_budget",
                                    "MONTHLY_BUDGET_EXCEEDED": "monthly_budget",
                                    "GPU_KILL_SWITCH_ACTIVE": "kill_switch",
                                    "ACCOUNT_NOT_ACTIVE": "account_inactive",
                                }
                                p_reason = reason_map[exc.error_code]
                                await self.storage.update_endpoint_always_on_state(
                                    endpoint_id,
                                    keep_warm_active=False,
                                    pause_reason=p_reason,
                                    rewake_attempts=0,
                                    clear_next_rewake_at=True,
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

    async def _wake_unlocked(
        self,
        ep: ModelEndpointRecord,
        *,
        from_hunting: bool = False,
        hunting_started_ms: int | None = None,
        hunting_deadline_ms: int | None = None,
        round_num: int = 1,
        cancel_event: asyncio.Event | None = None,
    ) -> ModelEndpointRecord:
        """Internal wake helper — caller MUST hold self._lock_for(ep.id)."""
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
                return ep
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
            return reserved_ep
        if status == "hunting" and reserved_ep is not None:
            return reserved_ep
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

        self._emit_state_change(reserved_ep)
        provider_rt_id: str | None = None
        acquired_tier: AcceleratorTierSpec | None = None
        rate = self._billing_rate_for_endpoint(ep, ladder[0].accelerator)
        tier_alloc_started_ms: int | None = None
        hunt_cfg = ep.hunting_config
        use_fast_fail = len(ladder) > 1 or bool(ep.accelerator_fallback) or hunt_cfg.enabled
        last_tier_exc: Exception | None = None
        non_transient_hit = False
        non_transient_reason: EndpointPauseReason | None = None
        all_tiers_confirmed_capacity_miss = True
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

                tried_any_tier = True
                tier_session_name = candidate_session
                session_name = candidate_session
                active_tier_min_cu = tier_min_cu
                rate = tier_rate
                attempted_session_names.append(tier_session_name)
                tier_alloc_started_ms = now_ms()
                try:
                    provider_rt_id = await _call_create_runtime(
                        provider,
                        ep.account_id,
                        tier_session_name,
                        tier.accelerator,
                        job_id=req_job_id,
                        cancel_event=cancel_event,
                        high_mem=bool(tier.high_mem and caps.supports_high_mem),
                        fast_fail=use_fast_fail,
                    )
                    acquired_tier = tier
                    break
                except Exception as tier_exc:
                    last_tier_exc = tier_exc
                    is_nt, nt_reason = _is_non_transient_hunt_error(tier_exc)
                    if is_nt:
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
                    hunt_cfg.enabled
                    and all_tiers_confirmed_capacity_miss
                    and not non_transient_hit
                    and not (cancel_event is not None and cancel_event.is_set())
                    and last_tier_exc is not None
                    and _is_transient_capacity_miss(last_tier_exc)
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
                            elif sess.local_name is None:
                                raise RuntimeError(
                                    "Untracked unnamed remote session present during hunting check"
                                )
                    now_h = now_ms()
                    started_h = hunting_started_ms or ep.hunting_started_at or now_h
                    b_idx = min(max(0, round_num - 1), len(hunt_cfg.round_backoff_seconds) - 1)
                    next_backoff_s = hunt_cfg.round_backoff_seconds[b_idx]
                    next_hunt_ts = now_h + int(next_backoff_s * 1000 * self._hunting_sleep_scale)
                    ladder_desc = " -> ".join(
                        f"{t.accelerator}{'(HM)' if t.high_mem else ''}" for t in ladder
                    )
                    detail = (
                        f"Round {round_num} missed ({ladder_desc}); "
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
            if ep.lifecycle_mode == "always_on":
                await self._save_worker_token(
                    ep.id,
                    worker_token,
                    lease_epoch=reserved_ep.lease_epoch,
                    provider_runtime_id=provider_rt_id,
                )
            else:
                self._worker_tokens[ep.id] = worker_token

            if caps.name != "mock":
                await self._bootstrap_remote_worker(
                    provider, ep, session_name, worker_token, req_job_id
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
                self._emit_state_change(updated)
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
                    err_ep = await self.storage.atomic_settle_endpoint_lifecycle(
                        ep.id,
                        lease_epoch=reserved_ep.lease_epoch,
                        rate_per_hr=0.0,
                        min_cu=0.0,
                        target_state="error",
                        clear_runtime=True,
                        last_error=_sanitize_error_text(repr(exc)),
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

    async def wake(self, endpoint_id: str) -> ModelEndpointRecord:
        """Ensure endpoint runtime is warm (single-flight + atomic capacity reservation)."""
        async with self._lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            woken = await self._wake_unlocked(ep)
            if woken.lifecycle_mode == "always_on" and woken.state == "warm":
                resumed = await self.storage.update_endpoint_always_on_state(
                    woken.id,
                    keep_warm_active=True,
                    clear_pause_reason=True,
                    rewake_attempts=0,
                    clear_next_rewake_at=True,
                )
                if resumed is not None:
                    woken = resumed
                    self._emit_state_change(woken)
            return woken

    async def _bootstrap_remote_worker(
        self,
        provider: ComputeProvider,
        ep: ModelEndpointRecord,
        session_name: str,
        worker_token: str,
        job_id: str,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="boats-ep-") as tmp:
            tmp_dir = Path(tmp)
            tok_file = tmp_dir / "token"
            tok_file.write_text(worker_token, encoding="utf-8")
            os.chmod(tok_file, 0o600)
            up_tok = await provider.upload(
                ep.account_id,
                session_name,
                tok_file,
                f"{_REMOTE_CONTENT_DIR}/.gpuboats_ep_token",
                job_id=job_id,
            )
            if up_tok.returncode != 0:
                raise RuntimeError(f"Failed to upload worker token (rc={up_tok.returncode})")
            worker_file = tmp_dir / "worker.py"
            worker_file.write_text(_build_remote_worker_script(ep), encoding="utf-8")
            up_worker = await provider.upload(
                ep.account_id,
                session_name,
                worker_file,
                f"{_REMOTE_CONTENT_DIR}/gpuboats_ep_worker.py",
                job_id=job_id,
            )
            if up_worker.returncode != 0:
                raise RuntimeError(f"Failed to upload worker script (rc={up_worker.returncode})")
            resolved_eng = _resolve_endpoint_engine(ep)
            is_llama = resolved_eng == "llamacpp"
            is_comfy = resolved_eng == "comfyui"
            boot_deadline_s = 1080 if is_llama else (900 if is_comfy else 660)
            exec_timeout_s = 1140 if is_llama else (960 if is_comfy else 720)
            launcher = tmp_dir / "start.py"
            launcher.write_text(
                "import os, pathlib, signal, subprocess, sys, time, urllib.request\n"
                "base = pathlib.Path(\n"
                f"    os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r}\n"
                ")\n"
                "tok_file = base / '.gpuboats_ep_token'\n"
                "os.chmod(tok_file, 0o600)\n"
                "worker_tok = tok_file.read_text(encoding='utf-8').strip()\n"
                "log_path = base / 'gpuboats_ep_worker.log'\n"
                "logf = open(str(log_path), 'ab')\n"
                "worker_py = str(base / 'gpuboats_ep_worker.py')\n"
                "env = dict(os.environ)\n"
                "env['PYTHONSAFEPATH'] = '1'\n"
                "proc = subprocess.Popen([sys.executable, '-u', worker_py], "
                "stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, "
                "cwd=str(base), env=env)\n"
                "def _dump_log():\n"
                "    try:\n"
                "        logf.flush()\n"
                "        txt = log_path.read_text("
                "encoding='utf-8', errors='replace')[-2000:]\n"
                "        if txt.strip():\n"
                "            print(txt, file=sys.stderr)\n"
                "    except Exception:\n"
                "        pass\n"
                "t0 = time.monotonic()\n"
                "last_beat = t0\n"
                f"deadline = t0 + {boot_deadline_s}\n"
                "while time.monotonic() < deadline:\n"
                "    rc = proc.poll()\n"
                "    if rc is not None:\n"
                "        print(f'WORKER_EXITED:{rc}', file=sys.stderr)\n"
                "        _dump_log()\n"
                "        raise SystemExit(rc or 1)\n"
                "    now_m = time.monotonic()\n"
                "    if now_m - last_beat >= 15:\n"
                "        print(f'WAITING:{int(now_m - t0)}s', flush=True)\n"
                "        last_beat = now_m\n"
                "    try:\n"
                f"        req = urllib.request.Request('http://127.0.0.1:{ep.worker_port}/healthz',"
                " headers={'X-Worker-Token': worker_tok})\n"
                "        with urllib.request.urlopen(req, timeout=2) as r:\n"
                "            if r.status == 200:\n"
                "                body_txt = r.read().decode('utf-8', errors='replace')[:500]\n"
                "                print('WORKER_READY:' + body_txt, flush=True)\n"
                "                raise SystemExit(0)\n"
                "    except Exception:\n"
                "        time.sleep(1)\n"
                "try:\n"
                "    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)\n"
                "except Exception:\n"
                "    proc.terminate()\n"
                f"print('WORKER_TIMEOUT:{boot_deadline_s}s', file=sys.stderr)\n"
                "_dump_log()\n"
                "raise SystemExit(1)\n",
                encoding="utf-8",
            )
            res = await provider.execute_script(
                ep.account_id,
                session_name,
                launcher,
                job_id=job_id,
                timeout_seconds=exec_timeout_s,
            )
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or "").strip()[-2000:]
                suffix = f": {detail}" if detail else ""
                raise RuntimeError(f"Remote worker bootstrap exited {res.returncode}{suffix}")

    async def _sleep_unlocked(
        self,
        ep: ModelEndpointRecord,
        *,
        now_ts: int | None = None,
        force_drain: bool = False,
        pause_reason: EndpointPauseReason | None = None,
        allow_reclaimed_absence: bool = False,
    ) -> ModelEndpointRecord:
        """Internal fail-closed stop executed while caller holds `_lock_for(ep.id)`."""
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
        await self._cancel_hunting_task(ep.id)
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
            if ep.provider_runtime_id is None:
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
        updated = await self.storage.update_endpoint_state(
            ep.id,
            state="sleeping",
            clear_runtime=True,
            clear_error=True,
        )
        if updated is None:
            raise RuntimeError("Endpoint disappeared during sleep")
        if pause_reason is not None and updated.lifecycle_mode == "always_on":
            paused = await self.storage.update_endpoint_always_on_state(
                updated.id,
                keep_warm_active=False,
                pause_reason=pause_reason,
                rewake_attempts=0,
                clear_next_rewake_at=True,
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
            await self._delete_worker_token(ep.id)
            updated = await self.storage.update_endpoint_state(
                ep.id,
                state="sleeping",
                clear_runtime=True,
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

    async def sleep(self, endpoint_id: str) -> ModelEndpointRecord:
        """Fail-closed stop of remote runtime; pauses always-on auto-keep-warm."""
        orig_epoch: int | None = None
        orig_rt_id: str | None = None
        # Signal any active hunting loop immediately so sleep doesn't wait behind a probe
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
                return await self._sleep_unlocked(ep, pause_reason="manual")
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
                ep.id, expected_epoch=orig_epoch, expected_rt_id=orig_rt_id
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
            return await self._sleep_unlocked(ep, pause_reason="manual")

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
        # Signal any active hunting loop immediately so sleep doesn't wait behind a probe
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
            await self._delete_worker_token(ep.id)
            self._inflight.pop(endpoint_id, None)
            self._inflight_zero.pop(endpoint_id, None)
        if self._locks.get(endpoint_id) is lock_obj and not lock_obj.locked():
            self._locks.pop(endpoint_id, None)

    async def _record_worker_failure(self, ep: ModelEndpointRecord, err_code: str) -> None:
        """Atomically increment health_failures under CAS; trip circuit breaker at threshold."""
        updated, tripped = await self.storage.atomic_record_endpoint_worker_failure(
            ep.id,
            expected_epoch=ep.lease_epoch,
            threshold=_MAX_HEALTH_FAILURES,
            err_code=err_code,
        )
        if tripped and updated is not None:
            self._emit_state_change(updated)
            self._schedule_drain_sleep(
                ep.id,
                expected_epoch=updated.lease_epoch,
                expected_rt_id=updated.provider_runtime_id,
                allow_reclaimed_absence=True,
            )

    async def _record_worker_success(self, ep: ModelEndpointRecord) -> None:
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
                    "import base64, json, os, pathlib, sys, urllib.error, urllib.request\n"
                    "base = pathlib.Path(\n"
                    f"    os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r}\n"
                    ")\n"
                    "tok = (base / '.gpuboats_ep_token').read_text(encoding='utf-8').strip()\n"
                    f"data = base64.b64decode({b64_payload!r})\n"
                    "hdrs = {'Content-Type': 'application/json', 'X-Worker-Token': tok, "
                    f"'X-Request-Id': {req_id!r}}}\n"
                    f"url = 'http://127.0.0.1:{ep.worker_port}{path}'\n"
                    "req = urllib.request.Request(url, data=data, headers=hdrs, method='POST')\n"
                    "try:\n"
                    "    with urllib.request.urlopen(req, timeout=150) as r:\n"
                    f"        raw_out = r.read({MAX_RESPONSE_BYTES} + 1)\n"
                    f"        if len(raw_out) > {MAX_RESPONSE_BYTES}:\n"
                    "            sys.stderr.write('RESPONSE_TOO_LARGE\\n')\n"
                    "            sys.exit(2)\n"
                    "        enc = base64.b64encode(raw_out).decode('ascii')\n"
                    "        print('GPUBOATS_JSON_B64:' + enc, flush=True)\n"
                    "except urllib.error.HTTPError as he:\n"
                    "    if he.code in (400, 422):\n"
                    "        err_txt = he.read(4096).decode('utf-8', errors='replace')\n"
                    "        err_b = json.dumps({'__gpuboats_client_error__': he.code, "
                    "'message': err_txt}).encode('utf-8')\n"
                    "        print('GPUBOATS_JSON_B64:' + base64.b64encode(err_b).decode('ascii'), "
                    "flush=True)\n"
                    "    else:\n"
                    "        raise\n",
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
                    await self._record_worker_failure(ep, "ENDPOINT_INVOKE_FAILED")
                    raise EndpointError(
                        "ENDPOINT_INVOKE_FAILED",
                        f"Remote worker call failed (rc={res.returncode})",
                        status_code=502,
                    )
                if not resp_b64_chunks:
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
                    await self._record_worker_failure(ep, "ENDPOINT_UPLOAD_FAILED")
                    raise EndpointError(
                        "ENDPOINT_UPLOAD_FAILED",
                        f"Failed to upload inference payload (rc={up_req.returncode})",
                        status_code=502,
                    )

                req_timeout = max(30, int(request_timeout_seconds))
                caller = tmp_dir / "call.py"
                caller.write_text(
                    "import json, os, pathlib, sys, threading, time, urllib.error, urllib.request\n"
                    "base = pathlib.Path(\n"
                    f"    os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r}\n"
                    ")\n"
                    "tok = (base / '.gpuboats_ep_token').read_text(encoding='utf-8').strip()\n"
                    f"req_p = base / {req_name!r}\n"
                    f"resp_p = base / {resp_name!r}\n"
                    f"max_b = {MAX_RESPONSE_BYTES}\n"
                    f"req_timeout = {req_timeout}\n"
                    "done_ev = threading.Event()\n"
                    "def _hb():\n"
                    "    t0 = time.monotonic()\n"
                    "    while not done_ev.wait(30.0):\n"
                    "        print(f'INVOKE_WAIT:{int(time.monotonic() - t0)}s', flush=True)\n"
                    "if req_timeout > 120:\n"
                    "    threading.Thread(target=_hb, daemon=True).start()\n"
                    "try:\n"
                    "    data = req_p.read_bytes()\n"
                    "    hdrs = {'Content-Type': 'application/json', 'X-Worker-Token': tok}\n"
                    f"    url = 'http://127.0.0.1:{ep.worker_port}{path}'\n"
                    "    req = urllib.request.Request(\n"
                    "        url, data=data, headers=hdrs, method='POST'\n"
                    "    )\n"
                    "    try:\n"
                    "        with urllib.request.urlopen(req, timeout=req_timeout) as r:\n"
                    "            raw_out = r.read(max_b + 1)\n"
                    "            if len(raw_out) > max_b:\n"
                    "                sys.stderr.write('RESPONSE_TOO_LARGE\\n')\n"
                    "                sys.exit(2)\n"
                    "            resp_p.write_bytes(raw_out)\n"
                    "    except urllib.error.HTTPError as he:\n"
                    "        if he.code in (400, 422):\n"
                    "            err_txt = he.read(4096).decode('utf-8', errors='replace')\n"
                    "            resp_p.write_text(json.dumps({\n"
                    "                '__gpuboats_client_error__': he.code,\n"
                    "                'message': err_txt,\n"
                    "            }), encoding='utf-8')\n"
                    "        else:\n"
                    "            raise\n"
                    "finally:\n"
                    "    done_ev.set()\n"
                    "    req_p.unlink(missing_ok=True)\n"
                    "    now_s = time.time()\n"
                    "    for stale in base.glob('gpuboats_ep_*_*.json'):\n"
                    "        try:\n"
                    "            age_s = now_s - stale.stat().st_mtime\n"
                    "            if stale.name != resp_p.name and age_s > 300:\n"
                    "                stale.unlink(missing_ok=True)\n"
                    "        except OSError:\n"
                    "            pass\n",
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
                            f"Inference response exceeds {MAX_RESPONSE_BYTES} byte limit",
                            status_code=502,
                        )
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
                    max_bytes=MAX_RESPONSE_BYTES,
                )
                if dl.returncode != 0 or not local_resp.exists():
                    if "ARTIFACT_TOO_LARGE" in (dl.stderr or ""):
                        raise EndpointError(
                            "RESPONSE_TOO_LARGE",
                            f"Inference response exceeds {MAX_RESPONSE_BYTES} byte limit",
                            status_code=502,
                        )
                    await self._record_worker_failure(ep, "ENDPOINT_RESPONSE_MISSING")
                    raise EndpointError(
                        "ENDPOINT_RESPONSE_MISSING",
                        "Failed to download inference response from runtime",
                        status_code=502,
                    )
                if local_resp.stat().st_size > MAX_RESPONSE_BYTES:
                    local_resp.unlink(missing_ok=True)
                    raise EndpointError(
                        "RESPONSE_TOO_LARGE",
                        f"Inference response exceeds {MAX_RESPONSE_BYTES} byte limit",
                        status_code=502,
                    )
                try:
                    raw_obj = json.loads(local_resp.read_text(encoding="utf-8"))
                    if not isinstance(raw_obj, dict):
                        raise TypeError("Remote worker JSON root must be an object")
                    parsed = dict(raw_obj)
                except (ValueError, TypeError, OSError) as exc:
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
    ) -> None:
        existing = self._drain_tasks.get(endpoint_id)
        if existing is not None and not existing.done():
            return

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
                    reclaimed_ok = allow_reclaimed_absence or (
                        ep.health_failures >= _MAX_HEALTH_FAILURES
                    )
                    slept = await self._sleep_unlocked(
                        ep,
                        force_drain=force_stop,
                        allow_reclaimed_absence=reclaimed_ok,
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
        if (
            snap.lifecycle_mode == "always_on"
            and snap.pause_reason is not None
            and snap.state != "warm"
        ):
            raise EndpointError(
                "ENDPOINT_PAUSED",
                f"Always-on endpoint '{snap.id}' is paused ({snap.pause_reason}); "
                "resume it explicitly via POST /wake before invoking.",
                status_code=503,
            )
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
            if (
                ep.lifecycle_mode == "always_on"
                and ep.pause_reason is not None
                and ep.state != "warm"
            ):
                raise EndpointError(
                    "ENDPOINT_PAUSED",
                    f"Always-on endpoint '{ep.id}' is paused ({ep.pause_reason}); "
                    "resume it explicitly via POST /wake before invoking.",
                    status_code=503,
                )
            if ep.state != "warm" or not ep.provider_runtime_id or needs_token_recycle:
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
        norm_messages = [
            {
                "role": "system" if m.role == "developer" else m.role,
                "content": m.content,
            }
            for m in req.messages
        ]
        chat_payload: dict[str, Any] = {
            "messages": norm_messages,
            "max_tokens": req.resolved_max_tokens(),
            "temperature": req.resolved_temperature(),
            "stream": stream,
        }
        if req.top_p is not None:
            chat_payload["top_p"] = req.top_p
        if req.stop is not None:
            chat_payload["stop"] = req.stop
        if req.frequency_penalty is not None:
            chat_payload["frequency_penalty"] = req.frequency_penalty
        if req.presence_penalty is not None:
            chat_payload["presence_penalty"] = req.presence_penalty
        if req.enable_thinking is not None:
            chat_payload["enable_thinking"] = req.enable_thinking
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
                                message=ChatMessage(role="assistant", content=reply),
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
                finish_reason = choice0.finish_reason if choice0 is not None else "stop"
                c1 = {
                    "id": res.id,
                    "object": "chat.completion.chunk",
                    "created": res.created,
                    "model": res.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": content},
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
        # Bounded queue propagates backpressure from slow HTTP clients
        queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue(maxsize=64)
        uploaded_attempted = False
        task: asyncio.Task[None] | None = None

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
                    data_loader = f"    data = base64.b64decode({b64_payload!r})\n"
                    cleanup_line = "    pass\n"
                else:
                    data_loader = "    data = req_p.read_bytes()\n"
                    cleanup_line = "    req_p.unlink(missing_ok=True)\n"
                caller.write_text(
                    "import base64, json, os, pathlib, sys, urllib.error, urllib.request\n"
                    "base = pathlib.Path(\n"
                    f"    os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r}\n"
                    ")\n"
                    "tok = (base / '.gpuboats_ep_token').read_text(encoding='utf-8').strip()\n"
                    f"req_p = base / {req_name!r}\n"
                    "try:\n"
                    f"{data_loader}"
                    "    hdrs = {'Content-Type': 'application/json', 'X-Worker-Token': tok, "
                    f"'X-Request-Id': {req_id!r}}}\n"
                    f"    url = 'http://127.0.0.1:{ep.worker_port}{path}'\n"
                    "    req = urllib.request.Request(\n"
                    "        url, data=data, headers=hdrs, method='POST'\n"
                    "    )\n"
                    "    try:\n"
                    "        with urllib.request.urlopen(req, timeout=240) as r:\n"
                    "            for raw in r:\n"
                    "                line = raw.decode('utf-8', errors='replace').strip()\n"
                    "                if not line:\n"
                    "                    continue\n"
                    "                if line.startswith('data:'):\n"
                    "                    val = line[5:].strip()\n"
                    "                    if val == '[DONE]':\n"
                    "                        print('GPUBOATS_DONE', flush=True)\n"
                    "                        break\n"
                    "                    print('GPUBOATS_SSE:' + val, flush=True)\n"
                    "    except urllib.error.HTTPError as he:\n"
                    "        err_txt = he.read(2048).decode('utf-8', errors='replace')\n"
                    "        err_obj = {'status': he.code, 'message': err_txt}\n"
                    "        print('GPUBOATS_ERR:' + json.dumps(err_obj), flush=True)\n"
                    "        if he.code >= 500:\n"
                    "            sys.exit(1)\n"
                    "finally:\n"
                    f"{cleanup_line}",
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
                            cancel_event=local_cancel,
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

                task = asyncio.create_task(_runner())
                saw_done = False
                saw_err = False
                saw_client_err = False
                outcome_recorded = False
                while True:
                    kind, data_str = await queue.get()
                    if kind == "sse":
                        yield f"data: {data_str}\n\n"
                    elif kind == "done":
                        saw_done = True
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
            if task is not None and not task.done():
                local_cancel.set()
                try:
                    await asyncio.wait_for(task, timeout=5.0)
                except TimeoutError:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
            if local_cancel.is_set():
                abort_task = asyncio.create_task(
                    self._send_remote_cancel(provider, ep, session, req_id)
                )
                self._cleanup_tasks.add(abort_task)
                abort_task.add_done_callback(self._cleanup_tasks.discard)
            if uploaded_attempted:
                clean_task = asyncio.create_task(
                    self._cleanup_remote_json_files(
                        provider, ep.account_id, session, job_id, req_name, f"unused_{req_id}.json"
                    )
                )
                self._cleanup_tasks.add(clean_task)
                clean_task.add_done_callback(self._cleanup_tasks.discard)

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
            # If a live wake is actively holding this endpoint's lock, do not block the reaper.
            if cand.state == "warming" and not include_warming and self._lock_for(cand.id).locked():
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
                                    should_sleep = True
                                else:
                                    probe = await self._probe_remote_healthz(provider, ep, tok)
                                    if probe == "ok":
                                        self._worker_tokens[ep.id] = tok
                                        self._unverified_startup_endpoints.discard(ep.id)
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
                                    else:
                                        self._unverified_startup_endpoints.discard(ep.id)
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

                            should_sleep = (
                                ep.state == "draining"
                                or exhausted
                                or max_sess_expired
                                or idle_expired
                                or kill_switch_hit
                            )

                            # Periodic lightweight /healthz keep-alive probe for idle active
                            # always-on endpoints (never writes last_health_at CU watermark).
                            if (
                                not should_sleep
                                and not startup_probed_ok
                                and active_always_on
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

                    elif ep.state in ("warming", "stopping", "error") and (
                        ep.provider_runtime_id or ep.session_name
                    ):
                        if self._inflight.get(cand.id, 0) > 0:
                            continue
                        should_sleep = True
                        allow_reclaimed = ep.state in ("stopping", "error")

                    if should_sleep:
                        ep = await self._sleep_unlocked(
                            ep,
                            now_ts=ep_ts,
                            pause_reason=sleep_pause_reason,
                            allow_reclaimed_absence=allow_reclaimed,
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

    async def invoke_image_generation(
        self,
        endpoint_id: str,
        req: EndpointImageGenerationRequest,
        *,
        owner_id: str | None = None,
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
            response_format=req.response_format,
            wait=req.wait,
            reference_bytes=None,
            owner_id=owner_id,
        )

    async def invoke_image_edit(
        self,
        endpoint_id: str,
        *,
        reference_bytes: bytes,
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
        response_format: str = "url",
        wait: bool = True,
        owner_id: str | None = None,
    ) -> EndpointImageGenerationResponse:
        """OpenAI-compatible img2img / instruction-edit generation with strict upload checks."""
        if mode not in ("img2img", "edit"):
            raise EndpointError(
                "UNSUPPORTED_IMAGE_MODE",
                f"Edit endpoint requires mode 'img2img' or 'edit' (got '{mode}')",
                status_code=422,
            )
        if len(reference_bytes) > MAX_UPLOAD_IMAGE_BYTES:
            raise EndpointError(
                "IMAGE_TOO_LARGE",
                f"Uploaded image exceeds maximum size ({MAX_UPLOAD_IMAGE_BYTES} bytes)",
                status_code=413,
            )
        try:
            await asyncio.to_thread(validate_and_inspect_image_bytes, reference_bytes)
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
            response_format=response_format,
            wait=wait,
            reference_bytes=reference_bytes,
            owner_id=owner_id,
        )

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
        response_format: str,
        wait: bool,
        reference_bytes: bytes | None,
        owner_id: str | None,
    ) -> EndpointImageGenerationResponse:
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
        batch_size = max(1, min(4, int(n)))
        resp_fmt: str = response_format

        # Pre-check preset and mode BEFORE acquiring GPU lease (fail fast on 422)
        ep_snap = await self.storage.get_endpoint(endpoint_id)
        if ep_snap is None:
            raise EndpointError("NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404)
        preset_key = (model_or_preset or ep_snap.model_name).strip()
        preset = get_image_preset(preset_key)
        if preset is None:
            raise EndpointError(
                "UNKNOWN_PRESET",
                f"Unsupported image preset '{preset_key}'. Choose one of: "
                + ", ".join(p.id for p in list_image_presets()),
                status_code=422,
            )
        if mode not in preset.supported_modes:
            raise EndpointError(
                "UNSUPPORTED_IMAGE_MODE",
                f"Preset '{preset.id}' does not support mode '{mode}' "
                f"(supported: {', '.join(preset.supported_modes)})",
                status_code=422,
            )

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
                response_format="b64_json" if resp_fmt == "b64_json" else "url",
                wait=wait,
            )
            res_w, res_h = dim_req.resolved_dimensions(preset.default_width, preset.default_height)
        except ValueError as exc:
            raise EndpointError("INVALID_REQUEST", str(exc), status_code=422) from exc

        eff_steps = steps if steps is not None else preset.default_steps
        eff_cfg = cfg if cfg is not None else preset.default_cfg
        eff_neg = preset.default_negative_prompt if negative_prompt is None else negative_prompt
        base_seed = seed if seed is not None else secrets.randbelow(2**31 - 1)
        eff_denoise = 1.0 if mode == "txt2img" else max(0.1, min(1.0, float(denoise)))
        ref_sha: str | None = None
        ref_ext = "png"
        if reference_bytes is not None:
            ref_ext, _, _ = await asyncio.to_thread(
                validate_and_inspect_image_bytes, reference_bytes
            )
            ref_sha = await asyncio.to_thread(
                lambda b: hashlib.sha256(b).hexdigest(), reference_bytes
            )

        gen_id = f"gen-{secrets.token_hex(8)}"
        created_ms = now_ms()

        async with self._acquire_invoke_lease(endpoint_id, expected_cap="image", wait=wait) as ep:
            eff_acc = _effective_accelerator(ep)
            if eff_acc == "T4":
                res_w = min(res_w, 1280)
                res_h = min(res_h, 1280)
            provider = await self._provider_for_endpoint(ep)
            caps = provider.capabilities()

            # (seed, raw_png_bytes, actual_w, actual_h)
            png_payloads: list[tuple[int, bytes, int, int]] = []
            timings_ms: dict[str, int] = {}

            if caps.name == "mock":
                t0 = time.monotonic()
                for idx in range(batch_size):
                    cur_seed = base_seed + idx
                    raw_png = await asyncio.to_thread(
                        synthesize_deterministic_png,
                        res_w,
                        res_h,
                        prompt=f"{preset.id}:{mode}:{cleaned_prompt}:{ref_sha or ''}",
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
                remote_in_path: str | None = None
                try:
                    if reference_bytes is not None:
                        remote_in_path = f"{_REMOTE_CONTENT_DIR}/gpuboats_in/{gen_id}.{ref_ext}"
                        with tempfile.TemporaryDirectory(prefix="boats-img-in-") as tmp_in:
                            local_in = Path(tmp_in) / f"ref.{ref_ext}"
                            local_in.write_bytes(reference_bytes)
                            up_res = await provider.upload(
                                ep.account_id,
                                session,
                                local_in,
                                remote_in_path,
                                job_id=f"ep-{ep.id}-{gen_id}",
                            )
                            if up_res.returncode != 0:
                                raise EndpointError(
                                    "IMAGE_UPLOAD_FAILED",
                                    f"Failed to upload reference image (rc={up_res.returncode})",
                                    status_code=502,
                                )

                    worker_payload: dict[str, Any] = {
                        "generation_id": gen_id,
                        "preset_id": preset.id,
                        "mode": mode,
                        "prompt": cleaned_prompt,
                        "negative_prompt": eff_neg,
                        "width": res_w,
                        "height": res_h,
                        "steps": eff_steps,
                        "cfg": eff_cfg,
                        "seed": base_seed,
                        "batch_size": batch_size,
                        "denoise": eff_denoise,
                        "input_image_path": remote_in_path,
                    }
                    remote_resp = await self._invoke_remote_json(
                        ep,
                        "/v1/image/generate",
                        worker_payload,
                        request_timeout_seconds=540,
                    )
                    out_paths = remote_resp.get("output_paths") or []
                    resolved_seeds = remote_resp.get("resolved_seeds") or []
                    raw_timings = remote_resp.get("timings_ms") or {}
                    timings_ms = {
                        str(k): int(v)
                        for k, v in raw_timings.items()
                        if isinstance(v, (int, float))
                    }
                    if not isinstance(out_paths, list) or len(out_paths) != batch_size:
                        got_cnt = len(out_paths) if isinstance(out_paths, list) else 0
                        raise EndpointError(
                            "IMAGE_GENERATION_FAILED",
                            f"Remote image worker returned {got_cnt} "
                            f"outputs (expected {batch_size})",
                            status_code=502,
                        )
                    expected_prefix = f"{_REMOTE_CONTENT_DIR}/gpuboats_out/{gen_id}_"
                    max_single_bytes = 32 * 1024 * 1024
                    max_total_bytes = batch_size * max_single_bytes
                    total_downloaded = 0
                    with tempfile.TemporaryDirectory(prefix="boats-img-out-") as tmp_out:
                        for idx, rpath in enumerate(out_paths):
                            expected_path = f"{expected_prefix}{idx}.png"
                            if str(rpath) != expected_path:
                                raise EndpointError(
                                    "IMAGE_OUTPUT_PATH_INVALID",
                                    f"Remote worker returned unexpected output path at index {idx}",
                                    status_code=502,
                                )
                            local_out = Path(tmp_out) / f"{idx}.png"
                            dl_res = await provider.download(
                                ep.account_id,
                                session,
                                expected_path,
                                local_out,
                                job_id=f"ep-{ep.id}-{gen_id}",
                                max_bytes=max_single_bytes,
                            )
                            if dl_res.returncode != 0 or not local_out.exists():
                                raise EndpointError(
                                    "IMAGE_DOWNLOAD_FAILED",
                                    f"Failed to download output image {idx} "
                                    f"(rc={dl_res.returncode})",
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
                                )
                            except ValueError as exc:
                                raise EndpointError(
                                    "IMAGE_OUTPUT_INVALID",
                                    f"Remote output {idx} is not a valid PNG: {exc}",
                                    status_code=502,
                                ) from exc
                            if fmt != "png":
                                raise EndpointError(
                                    "IMAGE_OUTPUT_INVALID",
                                    f"Remote output {idx} must be PNG (got {fmt})",
                                    status_code=502,
                                )
                            cur_seed = (
                                int(resolved_seeds[idx])
                                if idx < len(resolved_seeds)
                                else base_seed + idx
                            )
                            png_payloads.append((cur_seed, raw_bytes, actual_w, actual_h))
                finally:
                    with contextlib.suppress(Exception):
                        await self._invoke_remote_json(
                            ep, "/v1/image/cleanup", {"generation_id": gen_id}
                        )

            # Persist generated PNGs atomically with compensating cleanup on any failure/cancel
            assets: list[ImageGenerationAssetRecord] = []
            data_items: list[EndpointImageDataItem] = []
            seeds_out: list[int] = []
            uploaded_keys: list[str] = []
            recorded_w = png_payloads[0][2] if png_payloads else res_w
            recorded_h = png_payloads[0][3] if png_payloads else res_h
            try:
                for idx, (cur_seed, raw_png, actual_w, actual_h) in enumerate(png_payloads):
                    obj_key = f"image-studio/{ep.id}/{gen_id}/{idx}.png"
                    sha = await asyncio.to_thread(
                        lambda b: hashlib.sha256(b).hexdigest(), raw_png
                    )
                    await self.artifact_store.put_bytes(obj_key, raw_png)
                    uploaded_keys.append(obj_key)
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
                        signed_url = self.sign_image_asset_url(gen_id, idx)
                        data_items.append(EndpointImageDataItem(url=signed_url, seed=cur_seed))

                record = ImageGenerationRecord(
                    id=gen_id,
                    endpoint_id=ep.id,
                    owner_id=owner_id,
                    preset_id=preset.id,
                    mode=mode,
                    prompt=cleaned_prompt,
                    negative_prompt=eff_neg,
                    width=recorded_w,
                    height=recorded_h,
                    steps=eff_steps,
                    cfg=eff_cfg,
                    denoise=eff_denoise,
                    batch_size=len(assets),
                    active_accelerator=eff_acc,
                    reference_sha256=ref_sha,
                    images=assets,
                    timings_ms=timings_ms,
                    created_at=created_ms,
                )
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
                mode=mode,
                seeds=seeds_out,
                data=data_items,
            )

"""Declarative template registry, SHA256 integrity, JSON Schema validation, and CU preflight."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from gpu_boats.estimator import get_cu_rate_per_hour
from gpu_boats.models import TemplateInfo

MAX_MANIFEST_BYTES = 65_536


class TemplateValidationError(ValueError):
    """Raised when a template manifest or user parameter payload is invalid."""


class TemplateBudgetError(ValueError):
    """Raised when estimated CU exceeds max_cu_budget."""


def _assert_finite_values(obj: Any, path: str = "params") -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise TemplateValidationError(
            f"Non-finite floating-point value (NaN/Infinity) is not allowed at '{path}'"
        )
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_values(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_finite_values(item, f"{path}[{idx}]")


_OMNI_EXTERNAL_RUNTIME_MODELS: dict[str, str] = {
    "openbmb/minicpm-o-4_5": (
        "openbmb/MiniCPM-o-4_5 requires llama.cpp-omni (GGUF) or custom transformers code "
        "(trust_remote_code=True), which is blocked by GPU.Boats default security policy."
    ),
    "openmoss-team/moss-vl-realtime": (
        "OpenMOSS-Team/MOSS-VL-Realtime requires the dedicated SGLang-Omni server and the "
        "converted OpenMOSS-Team/MOSS-VL-Realtime-SGLANG checkpoint."
    ),
    "inclusionai/realtime-venus": (
        "inclusionAI/Realtime-Venus requires its dedicated full-duplex Harness runtime "
        "(SigLIP2 + Whisper-Medium + streaming S3 speech decoder) rather than batch vLLM."
    ),
    "gander-omni/gander": (
        "Gander-Omni/Gander requires the Omni-Interaction-Agent dual-model Thinker/Talker/ASR "
        "runtime paired with openbmb/MiniCPM-o-4_5 and faster-whisper-large-v3."
    ),
}


@dataclass(frozen=True, slots=True)
class LoadedTemplate:
    info: TemplateInfo
    script_path: Path
    script_content: str

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        _assert_finite_values(params)
        if params.get("trust_remote_code") is True:
            raise TemplateValidationError(
                "trust_remote_code=True is prohibited by default security policy"
            )
        try:
            jsonschema.validate(instance=params, schema=self.info.parameters_schema)
        except jsonschema.ValidationError as exc:
            # Never echo raw user parameter values from exc.message (P2-05)
            path_str = ".".join(str(p) for p in exc.absolute_path) or "params"
            rule = str(exc.validator or "schema")
            raise TemplateValidationError(
                f"Invalid template parameter at '{path_str}' ({rule})"
            ) from exc
        if self.info.name == "omni-realtime-eval":
            model_name = str(params.get("model_name", "")).strip()
            low = model_name.lower()
            if low in _OMNI_EXTERNAL_RUNTIME_MODELS:
                raise TemplateValidationError(
                    f"Model '{model_name}' cannot run in omni-realtime-eval (vLLM batch): "
                    f"{_OMNI_EXTERNAL_RUNTIME_MODELS[low]}"
                )
            quant = str(params.get("quantization", "auto")).strip().lower()
            if quant == "awq" and "awq" not in low:
                raise TemplateValidationError(
                    "quantization='awq' requires an AWQ-quantized checkpoint repo; "
                    "choose 'fp8', 'auto', or 'none' for unquantized checkpoints."
                )
        return params

    def estimate_cu(self, accelerator: str, timeout_seconds: int, max_cu_budget: float) -> float:
        if timeout_seconds > self.info.max_timeout_seconds:
            raise TemplateValidationError(
                f"timeout_seconds={timeout_seconds} exceeds template max "
                f"({self.info.max_timeout_seconds}s)"
            )
        acc = accelerator.upper()
        if acc not in self.info.estimated_cu_per_hour:
            raise TemplateValidationError(
                f"Accelerator '{acc}' is not configured with a CU rate in template "
                f"'{self.info.name}'"
            )
        try:
            rate = get_cu_rate_per_hour(acc)
        except ValueError as exc:
            raise TemplateValidationError(str(exc)) from exc
        raw_estimated = rate * (timeout_seconds / 3600.0)
        if raw_estimated > max_cu_budget:
            raise TemplateBudgetError(
                f"Estimated CU ({raw_estimated:.4f}) exceeds max_cu_budget ({max_cu_budget})"
            )
        return round(raw_estimated, 4)

    def render_env_vars(self, params: dict[str, Any], timeout_seconds: int) -> dict[str, str]:
        env: dict[str, str] = {"GPUBOATS_TIMEOUT_SECONDS": str(timeout_seconds)}
        reserved_keys = {"GPUBOATS_TIMEOUT_SECONDS", "GPUBOATS_WORKDIR"}
        for k, v in params.items():
            key = f"GPUBOATS_{k.upper()}"
            if key in reserved_keys or k.upper().startswith("PYTHON"):
                raise TemplateValidationError(
                    f"Template parameter '{k}' maps to reserved environment key '{key}'"
                )
            if isinstance(v, bool):
                env[key] = "true" if v else "false"
            elif v is not None:
                env[key] = str(v)
        return env


class TemplateRegistry:
    """Loads and caches declarative templates from a trusted directory."""

    def __init__(self, templates_dir: Path) -> None:
        self.templates_dir = templates_dir
        self._templates: dict[str, LoadedTemplate] = {}

    def reload(self) -> int:
        loaded: dict[str, LoadedTemplate] = {}
        if not self.templates_dir.exists():
            self._templates = {}
            return 0

        for child in sorted(self.templates_dir.iterdir()):
            if not child.is_dir():
                continue
            manifest_path = child / "template.yaml"
            if not manifest_path.exists():
                continue
            tpl = self._load_one(manifest_path)
            if tpl.info.name in loaded:
                raise TemplateValidationError(
                    f"Duplicate template name '{tpl.info.name}' found in {manifest_path}"
                )
            loaded[tpl.info.name] = tpl
        self._templates = loaded
        return len(loaded)

    def list_templates(self) -> list[TemplateInfo]:
        return [t.info for t in self._templates.values()]

    def get(self, name: str) -> LoadedTemplate | None:
        return self._templates.get(name)

    @staticmethod
    def _load_one(manifest_path: Path) -> LoadedTemplate:
        raw_bytes = manifest_path.read_bytes()
        if len(raw_bytes) > MAX_MANIFEST_BYTES:
            raise TemplateValidationError(
                f"Manifest {manifest_path} exceeds {MAX_MANIFEST_BYTES} bytes"
            )
        raw = yaml.safe_load(raw_bytes.decode("utf-8"))
        if not isinstance(raw, dict):
            raise TemplateValidationError(f"Manifest {manifest_path} must be a YAML mapping")

        script_path = (manifest_path.parent / str(raw["entrypoint"])).resolve()
        if manifest_path.parent.resolve() not in script_path.parents or not script_path.exists():
            raise TemplateValidationError(f"Invalid template entrypoint in {manifest_path}")

        script_bytes = script_path.read_bytes()
        digest = hashlib.sha256(raw_bytes + b"\n---\n" + script_bytes).hexdigest()

        raw_rates = dict(raw["estimated_cu_per_hour"])
        canonical_rates: dict[str, float] = {}
        for k in raw_rates:
            acc = str(k).upper()
            try:
                canonical_rates[acc] = get_cu_rate_per_hour(acc)
            except ValueError as exc:
                raise TemplateValidationError(
                    f"Unknown accelerator '{acc}' in template manifest {manifest_path}"
                ) from exc

        info = TemplateInfo(
            name=str(raw["name"]),
            version=str(raw["version"]),
            description=str(raw["description"]),
            recommended_accelerators=[str(a).upper() for a in raw["recommended_accelerators"]],
            default_timeout_seconds=int(raw["default_timeout_seconds"]),
            max_timeout_seconds=int(raw["max_timeout_seconds"]),
            estimated_cu_per_hour=canonical_rates,
            parameters_schema=dict(raw["parameters"]),
            expected_inputs=[dict(i) for i in raw.get("inputs", [])],
            expected_outputs=[dict(o) for o in raw.get("outputs", [])],
            content_sha256=digest,
        )
        return LoadedTemplate(
            info=info,
            script_path=script_path,
            script_content=script_bytes.decode("utf-8"),
        )

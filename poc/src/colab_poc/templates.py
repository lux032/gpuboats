"""Declarative template loader, JSON Schema validator, and CU budget guard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema
import yaml


class BudgetExceededError(Exception):
    """Raised when estimated CU cost exceeds job max_cu_budget."""


@dataclass(slots=True)
class TemplateSpec:
    name: str
    version: str
    description: str
    recommended_accelerators: list[str]
    default_timeout_seconds: int
    max_timeout_seconds: int
    estimated_cu_per_hour: dict[str, float]
    parameters_schema: dict[str, Any]
    script_path: Path

    def validate_params(self, params: dict[str, Any]) -> None:
        jsonschema.validate(instance=params, schema=self.parameters_schema)

    def check_budget(
        self, accelerator: str, timeout_seconds: int, max_cu_budget: float
    ) -> float:
        if timeout_seconds > self.max_timeout_seconds:
            raise ValueError(
                f"timeout_seconds={timeout_seconds} exceeds max={self.max_timeout_seconds}"
            )
        rate = self.estimated_cu_per_hour.get(accelerator.upper(), 2.0)
        estimated = round(rate * (timeout_seconds / 3600.0), 4)
        if estimated > max_cu_budget:
            raise BudgetExceededError(
                f"Estimated CU ({estimated}) exceeds max_cu_budget ({max_cu_budget})"
            )
        return estimated


def load_template(template_dir: Path) -> TemplateSpec:
    manifest_path = template_dir / "template.yaml"
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    script_path = template_dir / str(raw["entrypoint"])
    if not script_path.exists():
        raise FileNotFoundError(f"Template script missing: {script_path}")
    return TemplateSpec(
        name=str(raw["name"]),
        version=str(raw["version"]),
        description=str(raw["description"]),
        recommended_accelerators=[str(a) for a in raw["recommended_accelerators"]],
        default_timeout_seconds=int(raw["default_timeout_seconds"]),
        max_timeout_seconds=int(raw["max_timeout_seconds"]),
        estimated_cu_per_hour={
            str(k).upper(): float(v) for k, v in raw["estimated_cu_per_hour"].items()
        },
        parameters_schema=dict(raw["parameters"]),
        script_path=script_path,
    )

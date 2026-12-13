"""Unit tests for template schema validation and CU budget guardrails."""

from __future__ import annotations

from pathlib import Path

import jsonschema
import pytest

from colab_poc.templates import BudgetExceededError, load_template

TEMPLATES_ROOT = Path(__file__).resolve().parent.parent / "templates"


def test_gpu_smoke_template_validation_and_budget() -> None:
    spec = load_template(TEMPLATES_ROOT / "gpu-smoke-test")
    spec.validate_params({"timeout_seconds": 180})
    est = spec.check_budget("T4", 180, max_cu_budget=1.0)
    assert est < 1.0

    with pytest.raises(BudgetExceededError):
        spec.check_budget("L4", 600, max_cu_budget=0.1)


def test_embedding_batch_template_validation() -> None:
    spec = load_template(TEMPLATES_ROOT / "embedding-batch")
    spec.validate_params({"model_name": "BAAI/bge-small-zh-v1.5", "batch_size": 16})

    with pytest.raises(jsonschema.ValidationError):
        spec.validate_params({"batch_size": 16})  # missing required model_name

    with pytest.raises(jsonschema.ValidationError):
        spec.validate_params({"model_name": "ok-model", "unknown_field": 123})

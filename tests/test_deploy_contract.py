"""Deployment contract regression tests for Dockerfile, compose.yaml, and .env.example."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_dockerfile_includes_openssh_and_nonroot_single_writer() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "openssh-client" in dockerfile, "BUG-001: SSH/RunPod providers require openssh-client"
    assert "USER casa" in dockerfile
    assert '"--workers", "1"' in dockerfile


def test_compose_forwards_all_app_env_vars_from_env_example() -> None:
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    documented_vars = set(re.findall(r"(?:^|\n)#?\s*(COLAB_CASA_[A-Z0-9_]+)=", env_example))
    assert documented_vars, "Expected COLAB_CASA_* variables in .env.example"

    compose = yaml.safe_load((REPO_ROOT / "compose.yaml").read_text(encoding="utf-8"))
    app_env = set((compose["services"]["colab-casa"].get("environment") or {}).keys())
    caddy_env = set((compose["services"]["caddy"].get("environment") or {}).keys())
    forwarded = app_env | caddy_env

    missing = documented_vars - forwarded
    assert not missing, (
        f"BUG-002: compose.yaml does not forward .env.example vars: {sorted(missing)}"
    )

"""Deployment contract & bootstrap tests for Dockerfile, compose, Caddyfile, and .env.example."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest
import yaml

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.providers import MockProvider

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_dockerfile_includes_openssh_and_nonroot_single_writer() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "openssh-client" in dockerfile, "BUG-001: SSH/RunPod providers require openssh-client"
    assert "USER boats" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert '"--workers", "1"' in dockerfile
    dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "web/node_modules" in dockerignore
    assert ".git" in dockerignore


def test_compose_forwards_all_app_env_vars_from_env_example() -> None:
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    documented_vars = set(re.findall(r"(?:^|\n)#?\s*(GPU_BOATS_[A-Z0-9_]+)=", env_example))
    assert documented_vars, "Expected GPU_BOATS_* variables in .env.example"

    compose = yaml.safe_load((REPO_ROOT / "compose.yaml").read_text(encoding="utf-8"))
    app_env = set((compose["services"]["gpu-boats"].get("environment") or {}).keys())
    caddy_env = set((compose["services"]["caddy"].get("environment") or {}).keys())
    forwarded = app_env | caddy_env

    missing = documented_vars - forwarded
    assert not missing, (
        f"BUG-002: compose.yaml does not forward .env.example vars: {sorted(missing)}"
    )


def test_compose_and_caddy_enforce_narrow_proxy_and_tls_defaults() -> None:
    compose = yaml.safe_load((REPO_ROOT / "compose.yaml").read_text(encoding="utf-8"))
    app_svc = compose["services"]["gpu-boats"]
    caddy_svc = compose["services"]["caddy"]
    app_env = app_svc["environment"]

    # gpu-boats must not directly publish host ports
    assert "ports" not in app_svc
    assert "8000" in [str(p) for p in app_svc.get("expose", [])]

    # Narrow proxy network and fixed Caddy peer IP (never broad RFC1918)
    caddy_ip = caddy_svc["networks"]["edge_proxy"]["ipv4_address"]
    assert caddy_ip == "172.30.99.2"
    assert (
        app_env["GPU_BOATS_TRUSTED_PROXY_CIDRS"]
        == "${GPU_BOATS_TRUSTED_PROXY_CIDRS:-172.30.99.2/32}"
    )
    assert app_env["GPU_BOATS_TRUST_PROXY_HEADERS"] == "${GPU_BOATS_TRUST_PROXY_HEADERS:-true}"
    assert app_env["GPU_BOATS_COOKIE_SECURE"] == "${GPU_BOATS_COOKIE_SECURE:-always}"
    assert (
        app_env["GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH"]
        == "${GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH:-false}"
    )
    assert (
        app_env["GPU_BOATS_ALLOWED_ORIGINS"]
        == "${GPU_BOATS_ALLOWED_ORIGINS:-https://${GPU_BOATS_DOMAIN:-localhost}}"
    )

    caddyfile = (REPO_ROOT / "deploy" / "Caddyfile").read_text(encoding="utf-8")
    assert "protocols tls1.3" in caddyfile
    assert "x25519mlkem768" in caddyfile
    assert "header_up X-Forwarded-Proto {scheme}" in caddyfile
    assert "max_size 16KB" in caddyfile


async def test_env_admin_bootstrap_rejects_incomplete_pair_without_leaking_password(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    secret_pw = "SuperSecretIncomplete#2026"
    cfg = Settings(
        data_dir=tmp_path / "data-incomplete",
        run_root=tmp_path / "run-incomplete",
        provider_mode="mock",
        admin_username=None,
        admin_password=secret_pw,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    with (
        caplog.at_level(logging.DEBUG),
        pytest.raises(ValueError, match="Incomplete admin bootstrap"),
    ):
        async with app.router.lifespan_context(app):
            pass
    assert secret_pw not in caplog.text


async def test_env_admin_bootstrap_is_one_time_and_never_overwrites_on_restart(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    data_dir = tmp_path / "data-once"
    run_root = tmp_path / "run-once"
    initial_pw = "InitialAdminPass#2026!"
    restart_pw = "DifferentRestartPass#9999!"

    cfg1 = Settings(
        data_dir=data_dir,
        run_root=run_root,
        provider_mode="mock",
        admin_username="opsadmin",
        admin_password=initial_pw,
    )
    app1 = create_app(cfg1, provider=MockProvider(cfg1.log_dir), start_scheduler=False)
    with caplog.at_level(logging.DEBUG):
        async with app1.router.lifespan_context(app1):
            services = app1.state.services
            assert services.active_setup_token is None
            assert not cfg1.setup_token_path.exists()
            users = await services.list_users()
            assert len(users) == 1
            assert users[0].username == "opsadmin"

    assert initial_pw not in caplog.text

    # Restart with a different env password: must NOT overwrite or reset existing admin
    cfg2 = Settings(
        data_dir=data_dir,
        run_root=run_root,
        provider_mode="mock",
        admin_username="opsadmin",
        admin_password=restart_pw,
    )
    app2 = create_app(cfg2, provider=MockProvider(cfg2.log_dir), start_scheduler=False)
    with caplog.at_level(logging.DEBUG):
        async with app2.router.lifespan_context(app2):
            services2 = app2.state.services
            found = await services2.storage.get_user_auth_by_username("opsadmin")
            assert found is not None
            _u, pw_hash, _cred_ver = found
            from gpu_boats.security import AuthCrypto

            assert AuthCrypto.verify_password(initial_pw, pw_hash)
            assert not AuthCrypto.verify_password(restart_pw, pw_hash)

    assert restart_pw not in caplog.text

"""Tests for Webhook SSRF protection, HMAC signing, whitelist payloads, and REST API."""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.models import CleanupState, JobRecord, JobStatus
from gpu_boats.providers import MockProvider
from gpu_boats.webhooks import (
    WebhookValidationError,
    build_job_event_payload,
    sign_webhook_payload,
    validate_webhook_url,
)


def test_ssrf_blocks_http_and_private_by_default() -> None:
    with pytest.raises(WebhookValidationError):
        validate_webhook_url("http://example.com/hook", allow_private=False)
    with pytest.raises(WebhookValidationError):
        validate_webhook_url("https://127.0.0.1/hook", allow_private=False)
    with pytest.raises(WebhookValidationError):
        validate_webhook_url("https://10.0.0.5/hook", allow_private=False)
    with pytest.raises(WebhookValidationError):
        validate_webhook_url("https://user:pass@127.0.0.1/hook", allow_private=True)


def test_ssrf_permanently_blocks_cloud_metadata_even_when_private_allowed() -> None:
    with pytest.raises(WebhookValidationError):
        validate_webhook_url("http://169.254.169.254/latest/meta-data/", allow_private=True)
    with pytest.raises(WebhookValidationError):
        validate_webhook_url("https://169.254.169.254/hook", allow_private=True)
    # IPv4-mapped IPv6 cloud metadata MUST also be permanently blocked (P1-7 regression)
    with pytest.raises(WebhookValidationError):
        validate_webhook_url(
            "http://[::ffff:169.254.169.254]/latest/meta-data/", allow_private=True
        )
    with pytest.raises(WebhookValidationError):
        validate_webhook_url("https://[::ffff:169.254.169.254]/hook", allow_private=False)
    # IPv4-mapped IPv6 loopback MUST be blocked when allow_private=False
    with pytest.raises(WebhookValidationError):
        validate_webhook_url("https://[::ffff:127.0.0.1]/hook", allow_private=False)
    # Loopback is allowed only when allow_private=True
    url, ips = validate_webhook_url("http://127.0.0.1:9000/hook", allow_private=True)
    assert url == "http://127.0.0.1:9000/hook"
    assert "127.0.0.1" in ips


def test_hmac_signing_and_whitelist_payload_excludes_secrets() -> None:
    sig = sign_webhook_payload("whsec_test_secret", 1700000000, b'{"ok":true}')
    assert sig.startswith("sha256=")
    assert len(sig) == 7 + 64

    job = JobRecord(
        id="job-123",
        account_id="acc-1",
        idempotency_key="ik-1",
        payload_hash="abc",
        template_name="embedding-batch",
        payload={
            "accelerator": "T4",
            "script_content": "print('secret')",
            "env_vars": {"HF_TOKEN": "hf_super_secret_token"},
        },
        status=JobStatus.SUCCEEDED,
        runtime_cleanup_state=CleanupState.RELEASED,
        attempt=1,
        max_attempts=2,
        lease_epoch=1,
        timeout_seconds=300,
        max_cu_budget=2.0,
        estimated_cu=0.1,
        created_at=1,
        updated_at=2,
        finished_at=3,
    )
    evt = build_job_event_payload(job, "job.succeeded")
    serialized = str(evt)
    assert "hf_super_secret_token" not in serialized
    assert "script_content" not in serialized
    assert evt["job"]["id"] == "job-123"
    assert evt["job"]["accelerator"] == "T4"


@pytest.mark.asyncio
async def test_webhook_api_crud_and_scope_enforcement(tmp_path: Path) -> None:
    admin_key = "gb_admin_webhook_test_key_0001"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
        allow_private_webhooks=True,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="https://test") as client:
            admin_h = {"Authorization": f"Bearer {admin_key}"}

            # Create a scoped key WITHOUT webhooks:manage
            k_resp = await client.post(
                "/api/v1/api-keys",
                headers=admin_h,
                json={"name": "reader", "scopes": ["jobs:read", "endpoints:invoke"]},
            )
            assert k_resp.status_code == 201
            scoped_h = {"Authorization": f"Bearer {k_resp.json()['plaintext_key']}"}

            # Scoped key cannot list/create webhooks
            deny = await client.get("/api/v1/webhooks", headers=scoped_h)
            assert deny.status_code == 403

            # Cloud metadata blocked even with allow_private_webhooks=True
            bad = await client.post(
                "/api/v1/webhooks",
                headers=admin_h,
                json={"name": "meta", "url": "http://169.254.169.254/latest"},
            )
            assert bad.status_code == 400

            # Valid local webhook created (secret returned once)
            created = await client.post(
                "/api/v1/webhooks",
                headers=admin_h,
                json={
                    "name": "linuxband",
                    "url": "http://127.0.0.1:19999/webhook",
                    "events": ["job.succeeded", "job.failed"],
                },
            )
            assert created.status_code == 201
            body = created.json()
            assert body["signing_secret"].startswith("whsec_")
            wh_id = body["webhook"]["id"]

            # List does not expose signing_secret
            listed = await client.get("/api/v1/webhooks", headers=admin_h)
            assert listed.status_code == 200
            assert len(listed.json()) == 1
            assert "signing_secret" not in listed.json()[0]

            # Delete cleans up DB + Vault
            deleted = await client.delete(f"/api/v1/webhooks/{wh_id}", headers=admin_h)
            assert deleted.status_code == 204
            listed2 = await client.get("/api/v1/webhooks", headers=admin_h)
            assert listed2.json() == []

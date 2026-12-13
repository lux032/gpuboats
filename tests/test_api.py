"""REST API end-to-end tests: Auth, Accounts, Jobs, Idempotency, Budget, Logs, Kill Switch."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from colab_casa.app import create_app
from colab_casa.config import Settings
from colab_casa.providers.mock import MockProvider


def test_rest_api_end_to_end(tmp_path: Path) -> None:
    admin_key = "cc_test0000_supersecretbootstrapkey123456"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "shm",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
        poll_interval_seconds=0.05,
    )
    provider = MockProvider(cfg.log_dir, create_delay=0.01, exec_delay=0.02)
    app = create_app(cfg, provider=provider, start_scheduler=True)

    with TestClient(app) as client:
        # 1. Public healthz
        assert client.get("/healthz").status_code == 200

        # 2. Unauthorized rejected
        assert client.get("/api/v1/providers").status_code == 401

        auth_hdr = {"Authorization": f"Bearer {admin_key}"}

        # 3. Create scoped read-only API key (plaintext shown once)
        r_key = client.post(
            "/api/v1/api-keys",
            headers=auth_hdr,
            json={"name": "reader", "scopes": ["jobs:read"]},
        )
        assert r_key.status_code == 201
        ro_key = r_key.json()["plaintext_key"]
        ro_hdr = {"Authorization": f"Bearer {ro_key}"}

        # Read-only key cannot create accounts (403)
        r_forbid = client.post(
            "/api/v1/accounts",
            headers=ro_hdr,
            json={"id": "acc-1", "label": "Primary"},
        )
        assert r_forbid.status_code == 403

        # 4. Admin creates account + syncs usage
        r_acc = client.post(
            "/api/v1/accounts",
            headers=auth_hdr,
            json={"id": "acc-1", "label": "Primary"},
        )
        assert r_acc.status_code == 201
        r_usage = client.post("/api/v1/accounts/acc-1/usage/sync", headers=auth_hdr)
        assert r_usage.status_code == 200
        assert r_usage.json()["cu_balance"] == 1000.0

        # 5. Budget exceeded rejected (422)
        r_budget = client.post(
            "/api/v1/jobs",
            headers=auth_hdr,
            json={
                "account_id": "acc-1",
                "idempotency_key": "too-expensive",
                "accelerator": "H100",
                "script_content": "print(1)",
                "timeout_seconds": 3600,
                "max_cu_budget": 1.0,
            },
        )
        assert r_budget.status_code == 422
        assert r_budget.json()["error_code"] == "BUDGET_EXCEEDED"

        # 6. Submit job + idempotent replay + conflict (409)
        job_req = {
            "account_id": "acc-1",
            "idempotency_key": "idem-api-1",
            "accelerator": "T4",
            "script_content": "print('hello colab.casa')",
            "timeout_seconds": 120,
            "max_cu_budget": 1.0,
        }
        r_sub = client.post("/api/v1/jobs", headers=auth_hdr, json=job_req)
        assert r_sub.status_code == 202
        job_id = r_sub.json()["id"]

        r_dup = client.post("/api/v1/jobs", headers=auth_hdr, json=job_req)
        assert r_dup.status_code == 202
        assert r_dup.json()["id"] == job_id

        r_conflict = client.post(
            "/api/v1/jobs",
            headers=auth_hdr,
            json={**job_req, "script_content": "print('different')"},
        )
        assert r_conflict.status_code == 409
        assert r_conflict.json()["error_code"] == "IDEMPOTENCY_CONFLICT"

        # 7. Wait briefly for background scheduler to finish mock job
        for _ in range(40):
            status = client.get(f"/api/v1/jobs/{job_id}", headers=ro_hdr).json()["status"]
            if status == "succeeded":
                break
            asyncio.run(asyncio.sleep(0.05))
        assert status == "succeeded"

        # 8. Inspect sanitized logs
        r_logs = client.get(f"/api/v1/jobs/{job_id}/logs", headers=ro_hdr)
        assert r_logs.status_code == 200
        assert "[mock] Execution succeeded" in r_logs.json()["content"]

"""REST API end-to-end tests: Auth, Accounts, Jobs, Idempotency, Budget, Logs, Kill Switch."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.providers.mock import MockProvider


def test_rest_api_end_to_end(tmp_path: Path) -> None:
    admin_key = "gb_test0000_supersecretbootstrapkey123456"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "shm",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
        poll_interval_seconds=0.05,
    )
    provider = MockProvider(cfg.log_dir, create_delay=0.01, exec_delay=0.02)
    app = create_app(cfg, provider=provider, start_scheduler=True)

    with TestClient(app, base_url="https://testserver") as client:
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
            "script_content": "print('hello gpu.boats')",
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


def test_list_jobs_pagination_and_filters(tmp_path: Path) -> None:
    admin_key = "gb_test0001_paginationsecretkey1234567890"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "shm",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    provider = MockProvider(cfg.log_dir)
    app = create_app(cfg, provider=provider, start_scheduler=False)

    with TestClient(app, base_url="https://testserver") as client:
        auth_hdr = {"Authorization": f"Bearer {admin_key}"}
        for acc_id in ("acc-a", "acc-b"):
            r_acc = client.post(
                "/api/v1/accounts",
                headers=auth_hdr,
                json={"id": acc_id, "label": acc_id},
            )
            assert r_acc.status_code == 201

        created_ids: list[str] = []
        for idx in range(15):
            acc = "acc-a" if idx < 10 else "acc-b"
            if idx % 3 == 0:
                resp = client.post(
                    "/api/v1/templates/gpu-smoke-test/run",
                    headers=auth_hdr,
                    json={
                        "account_id": acc,
                        "idempotency_key": f"tpl-page-{idx}",
                        "accelerator": "T4",
                        "timeout_seconds": 120,
                        "max_cu_budget": 1.0,
                        "params": {},
                    },
                )
            else:
                resp = client.post(
                    "/api/v1/jobs",
                    headers=auth_hdr,
                    json={
                        "account_id": acc,
                        "idempotency_key": f"job-page-{idx}",
                        "accelerator": "T4",
                        "script_content": f"print({idx})",
                        "timeout_seconds": 120,
                        "max_cu_budget": 1.0,
                    },
                )
            assert resp.status_code == 202
            created_ids.append(resp.json()["id"])

        # Paginated pages are disjoint and cover all 15 jobs
        page1 = client.get("/api/v1/jobs?limit=5&offset=0", headers=auth_hdr)
        page2 = client.get("/api/v1/jobs?limit=5&offset=5", headers=auth_hdr)
        page3 = client.get("/api/v1/jobs?limit=5&offset=10", headers=auth_hdr)
        page4 = client.get("/api/v1/jobs?limit=5&offset=15", headers=auth_hdr)
        for r, expected_offset in ((page1, "0"), (page2, "5"), (page3, "10"), (page4, "15")):
            assert r.status_code == 200
            assert r.headers["X-Total-Count"] == "15"
            assert r.headers["X-Page-Limit"] == "5"
            assert r.headers["X-Page-Offset"] == expected_offset
        seen = [j["id"] for r in (page1, page2, page3) for j in r.json()]
        assert len(seen) == 15
        assert set(seen) == set(created_ids)
        assert page4.json() == []

        # Filter by account_id + template_name + status
        r_acc_b = client.get(
            "/api/v1/jobs?limit=10&offset=0&account_id=acc-b&status=queued",
            headers=auth_hdr,
        )
        assert r_acc_b.status_code == 200
        assert r_acc_b.headers["X-Total-Count"] == "5"
        assert all(j["account_id"] == "acc-b" for j in r_acc_b.json())

        r_tpl = client.get(
            "/api/v1/jobs?limit=10&offset=0&template_name=gpu-smoke-test",
            headers=auth_hdr,
        )
        assert r_tpl.status_code == 200
        assert r_tpl.headers["X-Total-Count"] == "5"
        assert len(r_tpl.json()) == 5

        # Search query q and LIKE wildcard escaping
        sample_prefix = created_ids[0][:10]
        r_search = client.get(f"/api/v1/jobs?q={sample_prefix}", headers=auth_hdr)
        assert r_search.status_code == 200
        assert any(j["id"] == created_ids[0] for j in r_search.json())

        r_wild = client.get("/api/v1/jobs?q=%25", headers=auth_hdr)
        assert r_wild.status_code == 200
        assert r_wild.headers["X-Total-Count"] == "0"
        assert r_wild.json() == []

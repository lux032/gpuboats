"""v0.2.1 security & reliability hardening tests (P1-1..8, P2-9..17)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.models import AccountStatus, CleanupState
from gpu_boats.providers.mock import MockProvider
from gpu_boats.scheduler import Scheduler
from gpu_boats.security import LogSanitizer
from gpu_boats.storage import LeaseLostError, Storage

REPO_TEMPLATES = Path(__file__).resolve().parent.parent / "templates"


def test_stateful_multiline_pem_log_sanitizer() -> None:
    san = LogSanitizer()
    lines = [
        "normal line\n",
        "-----BEGIN OPENSSH PRIVATE KEY-----\n",
        "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZW\n",
        "QyNTUxOQAAACBfakekeymaterialshouldneverbedumpedtodisk1234567890\n",
        "-----END OPENSSH PRIVATE KEY-----\n",
        "after key line\n",
    ]
    cleaned = [san.sanitize_line(line) for line in lines]
    joined = "".join(cleaned)
    assert "normal line" in joined
    assert "after key line" in joined
    assert "b3BlbnNzaC1rZXktdjE" not in joined
    assert "fakekeymaterial" not in joined


def test_all_templates_use_gpuboats_workdir_contract() -> None:
    for run_py in sorted(REPO_TEMPLATES.glob("*/run.py")):
        src = run_py.read_text(encoding="utf-8")
        assert 'os.environ.get("GPUBOATS_WORKDIR"' in src, f"{run_py} must use GPUBOATS_WORKDIR"
        assert 'Path("/content/' not in src, f"{run_py} must not hardcode Path('/content/...')"


def test_env_redaction_api_key_revoke_monthly_budget_and_staged_upload(tmp_path: Path) -> None:
    admin_key = "gb_h021adm_supersecretbootstrapkey021021"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "shm",
        provider_mode="mock",
        templates_dir=REPO_TEMPLATES,
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)

    with TestClient(app, base_url="https://testserver") as client:
        hdr = {"Authorization": f"Bearer {admin_key}"}

        # 1. API Key list & revoke
        r_keys = client.get("/api/v1/api-keys", headers=hdr)
        assert r_keys.status_code == 200
        boot_id = r_keys.json()[0]["id"]

        r_ro = client.post(
            "/api/v1/api-keys",
            headers=hdr,
            json={"name": "reader", "scopes": ["jobs:read"]},
        )
        assert r_ro.status_code == 201
        ro_id = r_ro.json()["api_key"]["id"]
        ro_hdr = {"Authorization": f"Bearer {r_ro.json()['plaintext_key']}"}

        # 2. Account with strict monthly CU budget (0.5 CU)
        assert (
            client.post(
                "/api/v1/accounts",
                headers=hdr,
                json={"id": "acc-cap", "label": "Capped", "max_monthly_cu": 0.5},
            ).status_code
            == 201
        )

        # 3. Job env_vars must be redacted from API responses (including jobs:read)
        r_j1 = client.post(
            "/api/v1/jobs",
            headers=hdr,
            json={
                "account_id": "acc-cap",
                "idempotency_key": "sec-env-1",
                "accelerator": "T4",
                "script_content": "print('ok')",
                "env_vars": {"HF_TOKEN": "hf_supersecret_token_value"},
                "timeout_seconds": 600,
                "max_cu_budget": 1.0,
            },
        )
        assert r_j1.status_code == 202
        assert "hf_supersecret_token_value" not in r_j1.text
        assert r_j1.json()["payload"]["env_vars"]["HF_TOKEN"] == "[REDACTED]"

        r_get = client.get(f"/api/v1/jobs/{r_j1.json()['id']}", headers=ro_hdr)
        assert r_get.status_code == 200
        assert "hf_supersecret_token_value" not in r_get.text

        # 4. Monthly budget enforcement blocks second job pushing over 0.5 CU
        r_j2 = client.post(
            "/api/v1/jobs",
            headers=hdr,
            json={
                "account_id": "acc-cap",
                "idempotency_key": "sec-env-2",
                "accelerator": "T4",
                "script_content": "print('over')",
                "timeout_seconds": 600,
                "max_cu_budget": 1.0,
            },
        )
        assert r_j2.status_code == 422
        assert r_j2.json()["error_code"] == "MONTHLY_BUDGET_EXCEEDED"

        # 5. Template missing required input rejected with 422; staged upload succeeds
        r_missing = client.post(
            "/api/v1/templates/llm-batch-inference/run",
            headers=hdr,
            json={
                "account_id": "acc-cap",
                "idempotency_key": "tpl-miss-1",
                "accelerator": "T4",
                "params": {"model_name": "Qwen/Qwen3-8B-AWQ"},
                "timeout_seconds": 60,
                "max_cu_budget": 1.0,
            },
        )
        assert r_missing.status_code == 422
        assert r_missing.json()["error_code"] == "MISSING_REQUIRED_INPUT"

        r_up = client.post(
            "/api/v1/uploads",
            headers=hdr,
            files={"file": ("prompts.jsonl", b'{"id":"1","prompt":"hi"}\n', "application/jsonl")},
        )
        assert r_up.status_code == 201
        up_id = r_up.json()["id"]

        # 6. Tampering with staged file on disk triggers SHA256 integrity error (500) on download
        staged_file = next((cfg.artifact_dir / "_staged").iterdir())
        staged_file.write_bytes(b"tampered!")
        assert client.get(f"/api/v1/artifacts/{up_id}/download", headers=hdr).status_code == 500

        # 7. Revoking RO key immediately blocks access (401); revoking bootstrap prevents restart
        assert client.post(f"/api/v1/api-keys/{ro_id}/revoke", headers=hdr).status_code == 200
        assert client.get("/api/v1/jobs", headers=ro_hdr).status_code == 401
        assert client.post(f"/api/v1/api-keys/{boot_id}/revoke", headers=hdr).status_code == 200

    # Restart app with same bootstrap_api_key -> must NOT resurrect revoked key
    app2 = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    with TestClient(app2, base_url="https://testserver") as client2:
        r_revoked = client2.get("/api/v1/jobs", headers={"Authorization": f"Bearer {admin_key}"})
        assert r_revoked.status_code == 401


@pytest.mark.asyncio
async def test_creating_lease_expiry_freezes_account_and_fences_bind(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", run_root=tmp_path / "shm", provider_mode="mock")
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        await storage.create_account(account_id="acc-fence", provider="colab", label="Fence")
        job, _ = await storage.submit_job(
            account_id="acc-fence",
            idempotency_key="fence-1",
            payload={"accelerator": "T4", "script_content": "print(1)"},
            template_name=None,
            timeout_seconds=60,
            max_cu_budget=1.0,
            estimated_cu=0.1,
            provider_mode="mock",
        )
        claimed = await storage.claim_next_job("w1", lease_ttl_ms=60_000)
        assert claimed is not None
        rt = await storage.write_ahead_runtime(
            account_id="acc-fence",
            job_id=job.id,
            attempt_token="casa-fence-01",
            worker_id="w1",
            lease_epoch=claimed.lease_epoch,
            accelerator="T4",
        )

        # Force lease expiry and run reconciler while runtime is still in 'creating'
        conn = storage._require_conn()
        await conn.execute("UPDATE jobs SET lease_expires_at = 1 WHERE id = ?", (job.id,))
        await conn.commit()

        sched = Scheduler(cfg, storage, MockProvider(cfg.log_dir))
        reconciled = await sched.reconcile_once()
        assert job.id in reconciled

        acc_after = await storage.get_account("acc-fence")
        assert acc_after is not None and acc_after.status == AccountStatus.FROZEN
        job_after = await storage.get_job(job.id)
        assert job_after is not None
        assert job_after.runtime_cleanup_state == CleanupState.CLEANUP_UNKNOWN

        # Stale worker returning late from create_runtime must be fenced out
        with pytest.raises(LeaseLostError):
            await storage.bind_provider_runtime_id(
                rt.id,
                "m-s-late-orphan",
                worker_id="w1",
                lease_epoch=claimed.lease_epoch,
            )
    finally:
        await storage.close()

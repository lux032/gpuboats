"""Phase 5 tests: new compute templates, Local/S3(R2) ArtifactObjectStore, and Checkpoints."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.object_store import LocalArtifactStore, S3ArtifactStore, build_artifact_store
from gpu_boats.providers.mock import MockProvider
from gpu_boats.templates import (
    TemplateBudgetError,
    TemplateRegistry,
    TemplateValidationError,
)

REPO_TEMPLATES = Path(__file__).resolve().parent.parent / "templates"


class _FakeS3Client:
    """In-memory boto3 S3 client double for zero-network S3/R2 tests."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], tuple[bytes, dict[str, str]]] = {}

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        Metadata: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = (bytes(Body), dict(Metadata or {}))
        return {"ETag": '"fake-etag"'}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey", "Message": "The specified key does not exist."}},
                "GetObject",
            )
        data, meta = self.objects[(Bucket, Key)]
        return {"Body": io.BytesIO(data), "Metadata": meta}

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.objects.pop((Bucket, Key), None)
        return {}


def test_phase5_templates_schema_and_guardrails() -> None:
    reg = TemplateRegistry(REPO_TEMPLATES)
    assert reg.reload() == 14

    whisper = reg.get("whisper-transcription")
    assert whisper is not None
    w_params = whisper.validate_params({"model_size": "large-v3", "language": "zh", "beam_size": 5})
    assert w_params["model_size"] == "large-v3"
    with pytest.raises(TemplateValidationError):
        whisper.validate_params({"model_size": "nonexistent-model"})
    with pytest.raises(TemplateBudgetError):
        whisper.estimate_cu("A100", 3600, max_cu_budget=1.0)

    ocr = reg.get("ocr-pdf-parsing")
    assert ocr is not None
    o_params = ocr.validate_params({"dpi": 200, "max_pages": 50})
    assert o_params["dpi"] == 200
    with pytest.raises(TemplateValidationError):
        ocr.validate_params({"dpi": 10})

    bench = reg.get("embedding-benchmark")
    assert bench is not None
    b_params = bench.validate_params({"model_name": "BAAI/bge-m3", "sample_count": 128})
    assert b_params["sample_count"] == 128
    with pytest.raises(TemplateValidationError):
        bench.validate_params({"model_name": "BAAI/bge-m3", "trust_remote_code": True})


@pytest.mark.asyncio
async def test_local_and_s3_artifact_object_stores(tmp_path: Path) -> None:
    local_store = LocalArtifactStore(tmp_path / "artifacts")
    payload = b'{"step": 1, "loss": 0.42}\n'
    size, sha = await local_store.put_bytes("job-1/checkpoints/step_1.json", payload)
    assert size == len(payload)
    assert sha == hashlib.sha256(payload).hexdigest()
    assert await local_store.get_bytes("job-1/checkpoints/step_1.json", max_bytes=1024) == payload

    with pytest.raises(ValueError):
        await local_store.get_bytes("job-1/checkpoints/step_1.json", max_bytes=4)
    with pytest.raises(ValueError):
        await local_store.put_bytes("../escape.txt", b"bad")

    await local_store.delete("job-1/checkpoints/step_1.json")
    with pytest.raises(FileNotFoundError):
        await local_store.get_bytes("job-1/checkpoints/step_1.json", max_bytes=1024)

    fake_s3 = _FakeS3Client()
    s3_store = S3ArtifactStore(
        bucket="gpu-boats-r2",
        prefix="prod",
        client=fake_s3,
    )
    s3_size, s3_sha = await s3_store.put_bytes("job-2/outputs/result.jsonl", payload)
    assert s3_size == len(payload)
    assert s3_sha == sha
    assert ("gpu-boats-r2", "prod/job-2/outputs/result.jsonl") in fake_s3.objects
    assert await s3_store.get_bytes("job-2/outputs/result.jsonl", max_bytes=1024) == payload

    with pytest.raises(ValueError):
        await s3_store.get_bytes("job-2/outputs/result.jsonl", max_bytes=4)
    with pytest.raises(ValueError):
        await s3_store.put_bytes("/absolute/bad.bin", b"bad")

    await s3_store.delete("job-2/outputs/result.jsonl")
    assert ("gpu-boats-r2", "prod/job-2/outputs/result.jsonl") not in fake_s3.objects
    with pytest.raises(FileNotFoundError):
        await s3_store.get_bytes("job-2/outputs/result.jsonl", max_bytes=1024)

    # Empty/whitespace endpoint_url (e.g. from compose.yaml default) normalizes to None for AWS S3
    s3_empty_ep = S3ArtifactStore(
        bucket="gpu-boats-aws",
        endpoint_url="   ",
        client=fake_s3,
    )
    assert s3_empty_ep.bucket == "gpu-boats-aws"

    with pytest.raises(ValueError, match="https://"):
        S3ArtifactStore(
            bucket="gpu-boats-r2",
            endpoint_url="http://insecure.example.com",
            client=fake_s3,
        )


def test_build_artifact_store_validates_s3_bucket(tmp_path: Path) -> None:
    cfg_local = Settings(data_dir=tmp_path / "d1", run_root=tmp_path / "s1")
    assert isinstance(build_artifact_store(cfg_local), LocalArtifactStore)

    cfg_bad_s3 = Settings(
        data_dir=tmp_path / "d2",
        run_root=tmp_path / "s2",
        artifact_backend="s3",
        s3_bucket=None,
    )
    with pytest.raises(ValueError, match="GPU_BOATS_S3_BUCKET"):
        build_artifact_store(cfg_bad_s3)


def test_checkpoint_upload_and_list_api(tmp_path: Path) -> None:
    admin_key = "gb_p5admin0_supersecretbootstrapkey555555"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "shm",
        provider_mode="mock",
        templates_dir=REPO_TEMPLATES,
        bootstrap_api_key=admin_key,
        max_artifact_bytes=2048,
    )
    provider = MockProvider(cfg.log_dir, create_delay=0.01, exec_delay=0.01)
    app = create_app(cfg, provider=provider, start_scheduler=False)

    with TestClient(app) as client:
        hdr = {"Authorization": f"Bearer {admin_key}"}
        assert (
            client.post(
                "/api/v1/accounts",
                headers=hdr,
                json={"id": "acc-p5", "label": "Phase5"},
            ).status_code
            == 201
        )
        r_job = client.post(
            "/api/v1/jobs",
            headers=hdr,
            json={
                "account_id": "acc-p5",
                "idempotency_key": "p5-ckpt-job-1",
                "accelerator": "T4",
                "script_content": "print('checkpoint test')",
                "timeout_seconds": 300,
                "max_cu_budget": 1.0,
            },
        )
        assert r_job.status_code == 202
        job_id = r_job.json()["id"]

        ckpt_bytes = b'{"processed_rows": 500, "cursor": "row_500"}\n'
        r_up = client.post(
            f"/api/v1/jobs/{job_id}/checkpoints?step=500",
            headers=hdr,
            files={"file": ("检查点_500.json", ckpt_bytes, "application/json")},
        )
        assert r_up.status_code == 201
        ckpt = r_up.json()
        assert ckpt["job_id"] == job_id
        assert ckpt["step"] == 500
        assert ckpt["metadata"]["size_bytes"] == len(ckpt_bytes)
        assert ckpt["metadata"]["filename"] == "检查点_500.json"
        assert ckpt["sha256"] == hashlib.sha256(ckpt_bytes).hexdigest()

        r_list = client.get(f"/api/v1/jobs/{job_id}/checkpoints", headers=hdr)
        assert r_list.status_code == 200
        items = r_list.json()
        assert len(items) == 1
        assert items[0]["id"] == ckpt["id"]

        r_dl = client.get(f"/api/v1/checkpoints/{ckpt['id']}/download", headers=hdr)
        assert r_dl.status_code == 200
        assert r_dl.content == ckpt_bytes
        assert "filename*=UTF-8''" in r_dl.headers["content-disposition"]

        r_overflow = client.post(
            f"/api/v1/jobs/{job_id}/checkpoints?step=9223372036854775808",
            headers=hdr,
            files={"file": ("bad.json", ckpt_bytes, "application/json")},
        )
        assert r_overflow.status_code == 422

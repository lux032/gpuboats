"""Phase 6 tests: ProviderRegistry, SSHProvider, RunPodProvider, and encrypted vault credentials."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from colab_casa.app import create_app
from colab_casa.config import Settings
from colab_casa.providers import (
    MockProvider,
    ProviderRegistry,
    RunPodProvider,
    SSHProvider,
    validate_runpod_credentials,
    validate_ssh_credentials,
)
from colab_casa.security import CredentialVault, LogSanitizer

FAKE_PEM = (
    "-----BEGIN OPENSSH PRIVATE KEY-----\n"
    "FAKEKEYDATA1234567890\n"
    "-----END OPENSSH PRIVATE KEY-----\n"
)


def test_vault_secret_json_and_credential_validators(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "shm")
    blob = vault.save_account_secret_json("acc-rp", "runpod", {"api_key": "rpa_secret1234567890"})
    assert blob.exists()
    assert b"rpa_secret1234567890" not in blob.read_bytes()
    assert vault.load_account_secret_json("acc-rp", "runpod") == {
        "api_key": "rpa_secret1234567890"
    }

    # LogSanitizer redacts RunPod API key and line-by-line PEM key body
    san = LogSanitizer([FAKE_PEM])
    assert "rpa_secret1234567890" not in san.sanitize_line("token=rpa_secret1234567890 failed")
    for line in FAKE_PEM.splitlines():
        assert "FAKEKEYDATA1234567890" not in san.sanitize_line(line)

    # RunPod validator enforces allowlisted https://api.runpod.io host
    with pytest.raises(ValueError, match=r"api\.runpod\.io"):
        validate_runpod_credentials(
            {"api_key": "rpa_1234567890abcdef", "endpoint_url": "https://evil.example.com/graphql"}
        )

    # SSH validator blocks host option injection and missing known_hosts
    with pytest.raises(ValueError, match="host"):
        validate_ssh_credentials(
            {
                "host": "-oProxyCommand=id",
                "user": "dev",
                "private_key_pem": FAKE_PEM,
                "known_hosts": "gpu.example.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA",
            }
        )
    with pytest.raises(ValueError, match="known_hosts"):
        validate_ssh_credentials(
            {"host": "gpu.example.com", "user": "dev", "private_key_pem": FAKE_PEM}
        )

    # RunPod validator enforces https://
    with pytest.raises(ValueError, match="https://"):
        validate_runpod_credentials(
            {"api_key": "rpa_1234567890abcdef", "endpoint_url": "http://api.runpod.io/graphql"}
        )


@pytest.mark.asyncio
async def test_runpod_provider_end_to_end_mock_transport(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "shm")
    vault.save_account_secret_json(
        "acc-rp-1",
        "runpod",
        {"api_key": "rpa_testkey9876543210", "cloud_type": "SECURE"},
    )
    pods: dict[str, dict[str, object]] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer rpa_testkey9876543210"
        body = json.loads(request.content.decode("utf-8"))
        q = str(body.get("query", ""))
        variables = body.get("variables") or {}
        if "podFindAndDeployOnDemand" in q:
            inp = variables["input"]
            pid = "pod-abc123"
            pods[pid] = {
                "id": pid,
                "name": inp["name"],
                "desiredStatus": "RUNNING",
                "machine": {"gpuDisplayName": inp["gpuTypeId"]},
            }
            return httpx.Response(200, json={"data": {"podFindAndDeployOnDemand": pods[pid]}})
        if "podTerminate" in q:
            pid = variables["input"]["podId"]
            pods.pop(pid, None)
            return httpx.Response(200, json={"data": {"podTerminate": None}})
        if "pod(input:" in q:
            pid = variables["id"]
            return httpx.Response(200, json={"data": {"pod": pods.get(pid)}})
        if "clientBalance" in q:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "myself": {
                            "clientBalance": 42.5,
                            "currentSpendPerHr": 0.44,
                            "pods": list(pods.values()),
                        }
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "data": {
                    "myself": {
                        "id": "usr-1",
                        "email": "ops@example.com",
                        "pods": list(pods.values()),
                    }
                }
            },
        )

    rp = RunPodProvider(
        vault, tmp_path / "logs", transport=httpx.MockTransport(_handler)
    )
    who = await rp.whoami("acc-rp-1")
    assert who.provider == "runpod"
    assert who.email == "ops@example.com"

    pod_id = await rp.create_runtime("acc-rp-1", "casa-rp-01", "L4", job_id="job-rp-1")
    assert pod_id == "pod-abc123"

    sessions = await rp.list_sessions("acc-rp-1")
    assert len(sessions) == 1
    assert sessions[0].endpoint_id == "pod-abc123"

    usage = await rp.get_usage("acc-rp-1")
    assert usage.cu_balance == 42.5
    assert usage.active_assignments == 1

    script = tmp_path / "job.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    # RunPod direct GraphQL execution must fail closed (never fake success)
    ex = await rp.execute_script("acc-rp-1", "casa-rp-01", script, job_id="job-rp-1")
    assert ex.returncode == 1
    assert "RUNPOD_EXEC_UNCONFIGURED" in ex.stderr

    stop = await rp.stop_runtime("acc-rp-1", "casa-rp-01", job_id="job-rp-1")
    assert stop.returncode == 0
    assert await rp.list_sessions("acc-rp-1") == []


@pytest.mark.asyncio
async def test_ssh_provider_strict_flags_and_tmpfs_cleanup(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "shm")
    vault.save_account_secret_json(
        "acc-ssh-1",
        "ssh",
        {
            "host": "gpu.example.com",
            "user": "worker",
            "port": 2222,
            "private_key_pem": FAKE_PEM,
            "known_hosts": "gpu.example.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA",
            "remote_root": "/srv/casa-test",
        },
    )
    args_log = tmp_path / "ssh_args.log"
    fake_ssh = tmp_path / "fake_ssh.sh"
    fake_ssh.write_text(
        f"#!/bin/sh\necho \"$@\" >> {args_log}\n"
        "case \"$*\" in\n"
        "  *\"ls -1\"*) echo \"casa-ssh-01\" ;;\n"
        "  *) echo \"ssh-ok\" ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    fake_scp = tmp_path / "fake_scp.sh"
    fake_scp.write_text(f"#!/bin/sh\necho \"SCP $@\" >> {args_log}\n", encoding="utf-8")
    os.chmod(fake_ssh, stat.S_IRWXU)
    os.chmod(fake_scp, stat.S_IRWXU)

    ssh_prov = SSHProvider(
        vault, tmp_path / "logs", ssh_bin=str(fake_ssh), scp_bin=str(fake_scp)
    )
    ep = await ssh_prov.create_runtime("acc-ssh-1", "casa-ssh-01", "RTX4090", job_id="job-ssh-1")
    assert ep == "ssh:gpu.example.com:casa-ssh-01"

    script = tmp_path / "run.py"
    script.write_text("print('hello ssh')\n", encoding="utf-8")
    res = await ssh_prov.execute_script(
        "acc-ssh-1", "casa-ssh-01", script, job_id="job-ssh-1", env_vars={"CASA_MODE": "fast"}
    )
    assert res.returncode == 0

    sessions = await ssh_prov.list_sessions("acc-ssh-1")
    assert len(sessions) == 1
    assert sessions[0].endpoint_id == "ssh:gpu.example.com:casa-ssh-01"

    stop_res = await ssh_prov.stop_runtime("acc-ssh-1", ep, job_id="job-ssh-1")
    assert stop_res.returncode == 0

    recorded = args_log.read_text(encoding="utf-8")
    assert "BatchMode=yes" in recorded
    assert "StrictHostKeyChecking=yes" in recorded
    assert "IdentitiesOnly=yes" in recorded
    assert "UserKnownHostsFile=" in recorded
    # tmpfs run directories must be zero-wiped and removed after every call
    assert list((tmp_path / "shm").iterdir()) == []


def test_multi_provider_rest_routing_and_vault_encryption(tmp_path: Path) -> None:
    admin_key = "cc_p6admin0_supersecretbootstrapkey666666"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "shm",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    registry = ProviderRegistry()
    mock_prov = MockProvider(cfg.log_dir, create_delay=0.01, exec_delay=0.01)
    vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)
    registry.register("mock", mock_prov)
    registry.register("colab", mock_prov)
    registry.register("ssh", SSHProvider(vault, cfg.log_dir))
    registry.register("runpod", RunPodProvider(vault, cfg.log_dir))

    app = create_app(cfg, providers=registry, start_scheduler=False)
    with TestClient(app) as client:
        hdr = {"Authorization": f"Bearer {admin_key}"}
        r_prov = client.get("/api/v1/providers", headers=hdr)
        assert r_prov.status_code == 200
        names = {p["name"] for p in r_prov.json()}
        assert {"mock", "ssh", "runpod"}.issubset(names)

        # Register RunPod account with encrypted credentials (must NOT leak in response)
        r_rp = client.post(
            "/api/v1/accounts",
            headers=hdr,
            json={
                "id": "acc-runpod",
                "provider": "runpod",
                "label": "RunPod Backup",
                "credentials": {"api_key": "rpa_secret_never_return_me_999"},
            },
        )
        assert r_rp.status_code == 201
        assert "rpa_secret" not in r_rp.text
        assert r_rp.json()["provider"] == "runpod"
        assert (cfg.vault_dir / "acc-runpod.runpod.enc").exists()

        # Unsupported accelerator for RunPod (CPU) must fail closed with 422
        r_bad_acc = client.post(
            "/api/v1/jobs",
            headers=hdr,
            json={
                "account_id": "acc-runpod",
                "idempotency_key": "rp-bad-cpu",
                "accelerator": "CPU",
                "script_content": "print(1)",
                "timeout_seconds": 60,
                "max_cu_budget": 1.0,
            },
        )
        assert r_bad_acc.status_code == 422
        assert r_bad_acc.json()["error_code"] == "UNSUPPORTED_ACCELERATOR"

        # Template submission must enforce the same provider accelerator check
        r_bad_tpl = client.post(
            "/api/v1/templates/gpu-smoke-test/run",
            headers=hdr,
            json={
                "account_id": "acc-runpod",
                "idempotency_key": "rp-bad-tpl-cpu",
                "accelerator": "CPU",
                "params": {},
                "timeout_seconds": 60,
                "max_cu_budget": 1.0,
            },
        )
        assert r_bad_tpl.status_code == 422
        assert r_bad_tpl.json()["error_code"] == "UNSUPPORTED_ACCELERATOR"

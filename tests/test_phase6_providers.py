"""Phase 6 tests: ProviderRegistry, SSHProvider, RunPodProvider, and encrypted vault credentials."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.providers import (
    MockProvider,
    ProviderRegistry,
    RunPodProvider,
    SSHProvider,
    ensure_runpod_ssh_keypair,
    validate_runpod_credentials,
    validate_ssh_credentials,
)
from gpu_boats.security import CredentialVault, LogSanitizer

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

    # RunPod validator enforces allowlisted https://api.runpod.io host & rejects blank known_hosts
    with pytest.raises(ValueError, match=r"api\.runpod\.io"):
        validate_runpod_credentials(
            {"api_key": "rpa_1234567890abcdef", "endpoint_url": "https://evil.example.com/graphql"}
        )
    with pytest.raises(ValueError, match="ssh_known_hosts"):
        validate_runpod_credentials(
            {"api_key": "rpa_1234567890abcdef", "ssh_known_hosts": "   "}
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

    # P1-16: creating a billed Pod without an SSH keypair MUST fail closed before allocation!
    with pytest.raises(RuntimeError, match="RUNPOD_EXEC_UNCONFIGURED"):
        await rp.create_runtime("acc-rp-1", "casa-rp-01", "L4", job_id="job-rp-1")
    assert pods == {}

    # Provision auto-generated ed25519 keypair into vault -> create_runtime now succeeds
    full_creds = ensure_runpod_ssh_keypair(
        {"api_key": "rpa_testkey9876543210", "cloud_type": "SECURE"}
    )
    assert "PRIVATE KEY-----" in full_creds["ssh_private_key_pem"]
    assert full_creds["ssh_public_key"].startswith("ssh-ed25519 ")
    vault.save_account_secret_json("acc-rp-1", "runpod", full_creds, overwrite=True)

    pod_id = await rp.create_runtime("acc-rp-1", "casa-rp-01", "L4", job_id="job-rp-1")
    assert pod_id == "pod-abc123"

    sessions = await rp.list_sessions("acc-rp-1")
    assert len(sessions) == 1
    assert sessions[0].endpoint_id == "pod-abc123"

    usage = await rp.get_usage("acc-rp-1")
    assert usage.cu_balance == 42.5
    assert usage.active_assignments == 1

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
        "acc-ssh-1", "casa-ssh-01", script, job_id="job-ssh-1", env_vars={"GPUBOATS_MODE": "fast"}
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
    admin_key = "gb_p6admin0_supersecretbootstrapkey666666"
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
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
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


@pytest.mark.asyncio
async def test_runpod_pod_ssh_execution_tofu_and_cleanup(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "shm")
    pub_key = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestRunPodKey user@host"
    vault.save_account_secret_json(
        "acc-rp-ssh",
        "runpod",
        {
            "api_key": "rpa_runpodsshsecret99999",
            "cloud_type": "COMMUNITY",
            "ssh_private_key_pem": FAKE_PEM,
            "ssh_public_key": pub_key,
        },
    )
    pods: dict[str, dict[str, object]] = {}
    poll_count = 0
    captured_env: list[dict[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        body = json.loads(request.content.decode("utf-8"))
        q = str(body.get("query", ""))
        variables = body.get("variables") or {}
        if "podFindAndDeployOnDemand" in q:
            inp = variables["input"]
            captured_env.extend(inp.get("env") or [])
            pid = "pod-ssh-777"
            pods[pid] = {"id": pid, "name": inp["name"], "desiredStatus": "RUNNING"}
            return httpx.Response(200, json={"data": {"podFindAndDeployOnDemand": pods[pid]}})
        if "podTerminate" in q:
            pods.pop(variables["input"]["podId"], None)
            return httpx.Response(200, json={"data": {"podTerminate": None}})
        if "pod(input:" in q:
            poll_count += 1
            ports = (
                []
                if poll_count == 1
                else [
                    {
                        "ip": "93.184.216.34",
                        "isIpPublic": True,
                        "privatePort": 22,
                        "publicPort": 31222,
                        "type": "tcp",
                    }
                ]
            )
            return httpx.Response(
                200,
                json={
                    "data": {
                        "pod": {
                            "id": "pod-ssh-777",
                            "desiredStatus": "RUNNING",
                            "runtime": {"uptimeInSeconds": 12, "ports": ports},
                        }
                    }
                },
            )
        return httpx.Response(200, json={"data": {"myself": {"pods": list(pods.values())}}})

    args_log = tmp_path / "rp_ssh_args.log"
    fake_ssh = tmp_path / "fake_rp_ssh.sh"
    fake_ssh.write_text(
        f"#!/bin/sh\necho \"$@\" >> {args_log}\n"
        "echo \"ran ok leak=rpa_runpodsshsecret99999 FAKEKEYDATA1234567890\"\n",
        encoding="utf-8",
    )
    fake_scp = tmp_path / "fake_rp_scp.sh"
    fake_scp.write_text(f"#!/bin/sh\necho \"SCP $@\" >> {args_log}\n", encoding="utf-8")
    os.chmod(fake_ssh, stat.S_IRWXU)
    os.chmod(fake_scp, stat.S_IRWXU)

    rp = RunPodProvider(
        vault,
        tmp_path / "logs",
        transport=httpx.MockTransport(_handler),
        ssh_bin=str(fake_ssh),
        scp_bin=str(fake_scp),
        ready_timeout_seconds=10,
        poll_interval_seconds=0.01,
    )
    pod_id = await rp.create_runtime("acc-rp-ssh", "casa-rp-run1", "L4", job_id="job-rp-ssh")
    assert pod_id == "pod-ssh-777"
    assert {"key": "PUBLIC_KEY", "value": pub_key} in captured_env

    in_file = tmp_path / "input.jsonl"
    in_file.write_text('{"id":1}\n', encoding="utf-8")
    up_res = await rp.upload(
        "acc-rp-ssh", "casa-rp-run1", in_file, "/content/input.jsonl", job_id="job-rp-ssh"
    )
    assert up_res.returncode == 0
    assert poll_count == 2

    script = tmp_path / "run.py"
    script.write_text("print('gpu ok')\n", encoding="utf-8")
    ex_res = await rp.execute_script(
        "acc-rp-ssh",
        "casa-rp-run1",
        script,
        job_id="job-rp-ssh",
        env_vars={"GPUBOATS_BATCH_SIZE": "32"},
    )
    assert ex_res.returncode == 0

    out_file = tmp_path / "out.json"
    dl_res = await rp.download(
        "acc-rp-ssh", "casa-rp-run1", "/content/manifest.json", out_file, job_id="job-rp-ssh"
    )
    assert dl_res.returncode == 0

    # Verify strict TOFU host key checking, GlobalKnownHostsFile isolation, public IP/port
    recorded = args_log.read_text(encoding="utf-8")
    assert "GlobalKnownHostsFile=/dev/null" in recorded
    assert "StrictHostKeyChecking=accept-new" in recorded
    assert "root@93.184.216.34" in recorded
    assert "31222" in recorded
    assert "runpod-kh-pod-ssh-777.known_hosts" in recorded
    assert (tmp_path / "vault" / "runpod-kh-pod-ssh-777.known_hosts").exists()

    disk_log = (tmp_path / "logs" / "job-rp-ssh.log").read_text(encoding="utf-8")
    assert "rpa_runpodsshsecret99999" not in disk_log
    assert "FAKEKEYDATA1234567890" not in disk_log

    # Stop by endpoint_id must also clear session mapping & wipe TOFU known_hosts + tmpfs dirs
    stop_res = await rp.stop_runtime("acc-rp-ssh", pod_id, job_id="job-rp-ssh")
    assert stop_res.returncode == 0
    assert ("acc-rp-ssh", "casa-rp-run1") not in rp._session_pod_ids
    assert not (tmp_path / "vault" / "runpod-kh-pod-ssh-777.known_hosts").exists()
    assert list((tmp_path / "shm").iterdir()) == []


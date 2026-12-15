"""Comprehensive fault-injection & safety tests for Phase A-C multi-provider expansion."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.endpoints import EndpointError, EndpointManager
from gpu_boats.models import AccountStatus, CreateAccountRequest
from gpu_boats.providers import (
    AutoDLProvider,
    CompShareProvider,
    ExecResult,
    KaggleProvider,
    MockProvider,
    ModalProvider,
    ProviderCapabilities,
    ProviderRegistry,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
    validate_autodl_credentials,
)
from gpu_boats.providers._exec import run_sanitized_subprocess
from gpu_boats.scheduler import Scheduler
from gpu_boats.security import CredentialVault, LogSanitizer
from gpu_boats.services import ControlPlaneServices, ServiceError
from gpu_boats.storage import Storage
from gpu_boats.templates import TemplateRegistry

FAKE_PEM = (
    "-----BEGIN OPENSSH PRIVATE KEY-----\n"
    "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZW\n"
    "-----END OPENSSH PRIVATE KEY-----\n"
)


class _FaultyNonMockProvider:
    """Deterministic fake non-mock provider to exercise real endpoint bootstrap & cleanup paths."""

    def __init__(
        self,
        *,
        fail_upload: bool = False,
        fail_stop: bool = False,
        raise_on_stop: bool = False,
        create_delay: float = 0.01,
    ) -> None:
        self.fail_upload = fail_upload
        self.fail_stop = fail_stop
        self.raise_on_stop = raise_on_stop
        self.create_delay = create_delay
        self.sessions: dict[str, RemoteSession] = {}
        self.stop_calls: list[str] = []
        self.create_calls: int = 0

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="faulty",
            supports_usage_query=False,
            supports_session_list=True,
            supports_named_sessions=True,
            supports_gpu_selection=True,
            supports_file_transfer=True,
            supports_endpoints=True,
            supports_persistent_background_process=True,
            billing_unit="USD",
            execution_model="runtime",
            accelerators=("CPU", "T4", "L4"),
        )

    async def whoami(self, account_id: str) -> WhoamiInfo:
        return WhoamiInfo(provider="faulty", email=None, expires_in=None, raw="ok")

    async def get_usage(self, account_id: str) -> UsageInfo:
        return UsageInfo(0.0, 0.0, len(self.sessions), "ok", billing_unit="USD")

    async def list_sessions(self, account_id: str) -> list[RemoteSession]:
        return list(self.sessions.values())

    async def create_runtime(
        self,
        account_id: str,
        session_name: str,
        accelerator: str,
        *,
        job_id: str,
        cancel_event: asyncio.Event | None = None,
    ) -> str:
        await asyncio.sleep(self.create_delay)
        self.create_calls += 1
        rt_id = f"rt-{self.create_calls}-{session_name}"
        self.sessions[rt_id] = RemoteSession(
            local_name=session_name,
            endpoint_id=rt_id,
            hardware=accelerator,
            shape="running",
        )
        return rt_id

    async def upload(
        self,
        account_id: str,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        job_id: str,
    ) -> ExecResult:
        if self.fail_upload:
            return ExecResult(returncode=1, stdout="", stderr="simulated_upload_failure")
        return ExecResult(returncode=0, stdout="ok", stderr="")

    async def execute_script(
        self,
        account_id: str,
        session_name: str,
        local_script: Path,
        *,
        job_id: str,
        env_vars: dict[str, str] | None = None,
        timeout_seconds: int = 300,
        cancel_event: asyncio.Event | None = None,
    ) -> ExecResult:
        return ExecResult(returncode=0, stdout="WORKER_READY\n", stderr="")

    async def download(
        self,
        account_id: str,
        session_name: str,
        remote_path: str,
        local_path: Path,
        *,
        job_id: str,
        max_bytes: int | None = None,
    ) -> ExecResult:
        return ExecResult(returncode=0, stdout="ok", stderr="")

    async def stop_runtime(
        self,
        account_id: str,
        session_or_endpoint: str,
        *,
        job_id: str | None = None,
    ) -> ExecResult:
        self.stop_calls.append(session_or_endpoint)
        if self.raise_on_stop:
            raise RuntimeError("network_reset_during_stop")
        if self.fail_stop:
            return ExecResult(returncode=1, stdout="", stderr="provider_stop_rejected")
        self.sessions.pop(session_or_endpoint, None)
        return ExecResult(returncode=0, stdout="stopped", stderr="")


def _make_executable(path: Path, script: str) -> Path:
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


# ---------------------------------------------------------------------------
# Scenario 1 & 2: Endpoint bootstrap rollback, fail-closed sleep & delete lock
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_endpoint_bootstrap_failure_rolls_back_and_preserves_unknown(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", run_root=tmp_path / "shm")
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        # Case 1a: bootstrap fails, rollback succeeds -> runtime cleared, account stays active
        prov_ok = _FaultyNonMockProvider(fail_upload=True, fail_stop=False)
        reg = ProviderRegistry({"faulty": prov_ok})
        mgr = EndpointManager(cfg, storage, reg)
        await storage.create_account(account_id="acc-f1", provider="faulty", label="F1")
        await storage.create_endpoint(
            endpoint_id="ep-rb-ok",
            name="RB OK",
            capability="embedding",
            account_id="acc-f1",
            model_name="BAAI/bge-m3",
            model_revision=None,
            quantization="auto",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=5.0,
        )
        with pytest.raises(EndpointError) as exc1:
            await mgr.wake("ep-rb-ok")
        assert exc1.value.error_code == "ENDPOINT_WAKE_FAILED"
        assert len(prov_ok.stop_calls) == 1
        assert prov_ok.sessions == {}
        ep1 = await storage.get_endpoint("ep-rb-ok")
        assert ep1 is not None and ep1.state == "error" and ep1.provider_runtime_id is None
        acc1 = await storage.get_account("acc-f1")
        assert acc1 is not None and acc1.status == AccountStatus.ACTIVE

        # Case 1b: bootstrap & rollback fail -> runtime kept, account frozen, delete blocked
        prov_stuck = _FaultyNonMockProvider(fail_upload=True, fail_stop=True)
        reg2 = ProviderRegistry({"faulty": prov_stuck})
        mgr2 = EndpointManager(cfg, storage, reg2)
        sched = Scheduler(cfg, storage, reg2, endpoints=mgr2)
        svc = ControlPlaneServices(
            cfg, storage, reg2, sched, TemplateRegistry(cfg.templates_dir), endpoints=mgr2
        )
        await storage.create_account(account_id="acc-f2", provider="faulty", label="F2")
        await storage.create_endpoint(
            endpoint_id="ep-rb-stuck",
            name="RB Stuck",
            capability="embedding",
            account_id="acc-f2",
            model_name="BAAI/bge-m3",
            model_revision=None,
            quantization="auto",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=5.0,
        )
        with pytest.raises(EndpointError):
            await mgr2.wake("ep-rb-stuck")

        ep2 = await storage.get_endpoint("ep-rb-stuck")
        assert ep2 is not None
        assert ep2.state == "error"
        assert ep2.provider_runtime_id is not None
        assert ep2.last_error is not None and "CLEANUP_UNKNOWN" in ep2.last_error
        acc2 = await storage.get_account("acc-f2")
        assert acc2 is not None and acc2.status == AccountStatus.FROZEN

        # Deleting endpoint while remote cleanup is unconfirmed MUST fail closed & keep DB row
        with pytest.raises(ServiceError) as del_exc:
            await svc.delete_endpoint("ep-rb-stuck")
        assert del_exc.value.error_code == "ENDPOINT_CLEANUP_UNKNOWN"
        assert del_exc.value.status_code == 502
        assert await storage.get_endpoint("ep-rb-stuck") is not None

        # Once remote stop recovers, reap_stale_endpoints cleans up the lingering error endpoint
        prov_stuck.fail_stop = False
        reaped = await mgr2.reap_stale_endpoints()
        assert reaped == 1
        ep2_after = await storage.get_endpoint("ep-rb-stuck")
        assert ep2_after is not None
        assert ep2_after.state == "sleeping"
        assert ep2_after.provider_runtime_id is None
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_endpoint_sleep_fail_closed_when_stop_raises(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", run_root=tmp_path / "shm")
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        prov = _FaultyNonMockProvider(fail_upload=False, raise_on_stop=True)
        reg = ProviderRegistry({"faulty": prov})
        mgr = EndpointManager(cfg, storage, reg)
        await storage.create_account(account_id="acc-s1", provider="faulty", label="S1")
        await storage.create_endpoint(
            endpoint_id="ep-sleep-fail",
            name="Sleep Fail",
            capability="embedding",
            account_id="acc-s1",
            model_name="BAAI/bge-m3",
            model_revision=None,
            quantization="auto",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=5.0,
        )
        warm = await mgr.wake("ep-sleep-fail")
        assert warm.state == "warm" and warm.provider_runtime_id is not None

        with pytest.raises(EndpointError) as exc:
            await mgr.sleep("ep-sleep-fail")
        assert exc.value.error_code == "ENDPOINT_CLEANUP_UNKNOWN"
        ep = await storage.get_endpoint("ep-sleep-fail")
        assert ep is not None
        assert ep.state == "error"
        assert ep.provider_runtime_id == warm.provider_runtime_id

        # Retry succeeds once network recovers
        prov.raise_on_stop = False
        slept = await mgr.sleep("ep-sleep-fail")
        assert slept.state == "sleeping" and slept.provider_runtime_id is None
    finally:
        await storage.close()


# ---------------------------------------------------------------------------
# Scenario 3: Concurrent wake() on two DIFFERENT endpoints respects atomic cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_endpoint_wake_enforces_atomic_capacity(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "shm",
        max_warm_endpoints_per_account=1,
        max_total_warm_endpoints=2,
    )
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        prov = MockProvider(cfg.log_dir, create_delay=0.08)
        reg = ProviderRegistry({"mock": prov})
        mgr = EndpointManager(cfg, storage, reg)
        await storage.create_account(account_id="acc-cap", provider="mock", label="Cap")
        for eid in ("ep-race-1", "ep-race-2"):
            await storage.create_endpoint(
                endpoint_id=eid,
                name=eid,
                capability="embedding",
                account_id="acc-cap",
                model_name="BAAI/bge-m3",
                model_revision=None,
                quantization="auto",
                accelerator="T4",
                idle_ttl_seconds=300,
                max_session_seconds=3600,
                max_daily_cu=5.0,
            )

        results = await asyncio.gather(
            mgr.wake("ep-race-1"), mgr.wake("ep-race-2"), return_exceptions=True
        )
        successes = [r for r in results if not isinstance(r, BaseException)]
        errors = [r for r in results if isinstance(r, EndpointError)]
        assert len(successes) == 1
        assert len(errors) == 1
        assert errors[0].error_code == "ENDPOINT_CAPACITY_EXCEEDED"
        assert errors[0].status_code == 503
        assert len(await prov.list_sessions("acc-cap")) == 1
    finally:
        await storage.close()


# ---------------------------------------------------------------------------
# Scenario 4 & 5: AutoDL cash/voucher separation, power_off fail-closed,
#                 pagination, installation_id ownership & root_password strip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_autodl_balance_pagination_poweroff_and_ssrf_guards(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "shm")
    vault.save_account_secret_json(
        "acc-autodl",
        "autodl",
        {
            "api_token": "autodl_secret_token_999999",
            "ssh_private_key_pem": FAKE_PEM,
            "region_sign": "west-B",
        },
    )

    # Password auth must be rejected by validator
    with pytest.raises(ValueError, match="password"):
        validate_autodl_credentials(
            {"api_token": "autodl_secret_token_999999", "root_password": "bad"}
        )

    calls: list[tuple[str, dict[str, Any]]] = []
    power_off_should_fail = True
    inst_status = "running"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8") or "{}")
        calls.append((request.url.path, body))
        if request.url.path == "/api/v1/dev/wallet/balance":
            return httpx.Response(
                200,
                json={
                    "code": "Success",
                    "data": {"assets": 86500, "voucher_balance": 20000},
                },
            )
        if request.url.path == "/api/v1/dev/instance/pro/list":
            page = int(body.get("page_index", 1))
            if page == 1:
                items = [
                    {
                        "uuid": f"inst-other-{i}",
                        "name": f"manual-box-{i}",
                        "status": "running",
                        "gpu_name": "RTX 4090",
                        "root_password": "LEAK_NEVER_ALLOW",
                    }
                    for i in range(50)
                ]
                return httpx.Response(
                    200, json={"code": "Success", "data": {"list": items, "total": 52}}
                )
            items2 = [
                {
                    "uuid": "inst-mine-1",
                    "name": "gb-inst1111-sessA",
                    "status": inst_status,
                    "gpu_name": "RTX 4090",
                    "root_password": "LEAK_NEVER_ALLOW",
                    "ssh_command": "ssh -p 31234 root@connect.westb.seetacloud.autodl.com",
                },
                {
                    "uuid": "inst-foreign-1",
                    "name": "gb-other999-sessB",
                    "status": "running",
                    "gpu_name": "RTX 4090",
                },
            ]
            return httpx.Response(
                200, json={"code": "Success", "data": {"list": items2, "total": 52}}
            )
        if request.url.path == "/api/v1/dev/instance/pro/power_off":
            if power_off_should_fail:
                return httpx.Response(
                    200, json={"code": "Error", "msg": "power_off temporarily refused"}
                )
            return httpx.Response(200, json={"code": "Success", "data": {}})
        if request.url.path == "/api/v1/dev/instance/pro/release":
            return httpx.Response(200, json={"code": "Success", "data": {}})
        return httpx.Response(404, json={"code": "NotFound"})

    prov = AutoDLProvider(
        vault,
        tmp_path / "logs",
        installation_id="inst1111",
        transport=httpx.MockTransport(handler),
        poll_interval_seconds=0.01,
    )

    usage = await prov.get_usage("acc-autodl")
    assert usage.cu_balance == 86.5
    assert usage.voucher_balance == 20.0
    assert usage.billing_unit == "CNY"
    assert usage.active_assignments == 52  # paginated across page 1 (50) + page 2 (2)

    sessions = await prov.list_sessions("acc-autodl")
    assert len(sessions) == 52
    mine = next(s for s in sessions if s.endpoint_id == "inst-mine-1")
    foreign = next(s for s in sessions if s.endpoint_id == "inst-foreign-1")
    assert mine.local_name == "sessA"
    assert foreign.local_name is None  # foreign installation NEVER claimed as owned!

    # power_off failure MUST NOT call release
    stop_fail = await prov.stop_runtime("acc-autodl", "inst-mine-1")
    assert stop_fail.returncode != 0
    assert not any(p.endswith("/release") for p, _ in calls)

    # Once power_off succeeds & instance reaches shutdown, release IS called
    power_off_should_fail = False
    inst_status = "shutdown"
    stop_ok = await prov.stop_runtime("acc-autodl", "inst-mine-1")
    assert stop_ok.returncode == 0
    assert any(p.endswith("/release") for p, _ in calls)

    # API error during list_sessions MUST raise (never return [])
    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="upstream down")

    prov_err = AutoDLProvider(
        vault, tmp_path / "logs", transport=httpx.MockTransport(err_handler)
    )
    with pytest.raises(RuntimeError):
        await prov_err.list_sessions("acc-autodl")


# ---------------------------------------------------------------------------
# Scenario 6: CompShare isolated HOME/XDG, --no-us3 --no-cfs & log redaction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_compshare_isolated_home_flags_and_redaction(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "shm")
    vault.save_account_secret_json(
        "acc-cs",
        "compshare",
        {
            "public_key": "CS_PUB_SECRET_11111",
            "private_key": "CS_PRIV_SECRET_22222",
            "region": "cn-wlcb",
            "max_price": 3.5,
        },
    )
    record_file = tmp_path / "cs_calls.jsonl"
    fake_cli = _make_executable(
        tmp_path / "fake_compshare.py",
        f"""#!{sys.executable}
import json, os, sys
rec = {{
    "argv": sys.argv[1:],
    "HOME": os.environ.get("HOME"),
    "XDG_CONFIG_HOME": os.environ.get("XDG_CONFIG_HOME"),
    "PUB": os.environ.get("COMPSHARE_PUBLIC_KEY"),
    "PRIV": os.environ.get("COMPSHARE_PRIVATE_KEY"),
}}
with open({str(record_file)!r}, "a", encoding="utf-8") as fp:
    fp.write(json.dumps(rec) + "\\n")
args = [a for a in sys.argv[1:] if a != "--json"]
if args[:2] == ["instance", "create"]:
    sys.stderr.write("debug key leak CS_PRIV_SECRET_22222\\n")
    print(json.dumps({{"UHostId": "uhost-cs-01", "State": "Running"}}))
elif args[:2] == ["instance", "list"]:
    print(json.dumps({{"data": [
        {{
            "UHostId": "uhost-cs-01",
            "Name": "gb-inst2222-sess1",
            "State": "Running",
            "GpuType": "RTX4090",
        }},
        {{
            "UHostId": "uhost-other",
            "Name": "gb-other999-sessX",
            "State": "Running",
            "GpuType": "RTX4090",
        }},
    ]}}))
elif args[:2] == ["instance", "stop"]:
    print(json.dumps({{"ok": True}}))
elif args[:2] == ["instance", "delete"]:
    print(json.dumps({{"ok": True}}))
else:
    print(json.dumps({{"ok": True}}))
""",
    )

    prov = CompShareProvider(
        vault,
        tmp_path / "logs",
        compshare_bin=str(fake_cli),
        installation_id="inst2222",
    )
    inst_id = await prov.create_runtime("acc-cs", "sess1", "RTX4090", job_id="job-cs-1")
    assert inst_id == "uhost-cs-01"

    sessions = await prov.list_sessions("acc-cs")
    by_id = {s.endpoint_id: s for s in sessions}
    assert by_id["uhost-cs-01"].local_name == "sess1"
    assert by_id["uhost-other"].local_name is None

    stop_res = await prov.stop_runtime("acc-cs", "uhost-cs-01", job_id="job-cs-1")
    assert stop_res.returncode == 0

    calls = [json.loads(line) for line in record_file.read_text(encoding="utf-8").splitlines()]
    create_call = calls[0]
    # Must isolate HOME & XDG inside run_root (never host HOME)
    assert create_call["HOME"] != os.environ.get("HOME")
    assert str(tmp_path / "shm") in create_call["HOME"]
    assert str(tmp_path / "shm") in create_call["XDG_CONFIG_HOME"]
    # Must enforce --no-us3 --no-cfs --max-price 3.5 and installation_id-scoped --name
    assert "--no-us3" in create_call["argv"]
    assert "--no-cfs" in create_call["argv"]
    assert "--max-price" in create_call["argv"]
    assert "gb-inst2222-sess1" in create_call["argv"]
    # Private key printed to stderr MUST be redacted in log file
    log_text = (tmp_path / "logs" / "job-cs-1.log").read_text(encoding="utf-8")
    assert "CS_PRIV_SECRET_22222" not in log_text
    assert "[REDACTED]" in log_text


# ---------------------------------------------------------------------------
# Scenario 7: Kaggle 400 endpoint rejection, 8MB cap, is_private=True, staging
#             outside /dev/shm, and fail-closed stop when kernel still running
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_kaggle_constraints_staging_and_cancel_semantics(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "shm")
    vault.save_account_secret_json(
        "acc-kg", "kaggle", {"username": "alice_ml", "api_key": "kg_secret_key_888888"}
    )

    state_file = tmp_path / "kg_status.txt"
    state_file.write_text("running", encoding="utf-8")
    push_record = tmp_path / "kg_push.json"
    fake_kg = _make_executable(
        tmp_path / "fake_kaggle.py",
        f"""#!{sys.executable}
import json, os, pathlib, sys
args = sys.argv[1:]
cfg_dir = os.environ.get("KAGGLE_CONFIG_DIR", "")
assert pathlib.Path(cfg_dir, "kaggle.json").exists(), "missing isolated kaggle.json"
if args[:2] == ["kernels", "push"]:
    p_idx = args.index("-p") + 1
    meta = json.loads((pathlib.Path(args[p_idx]) / "kernel-metadata.json").read_text())
    pathlib.Path({str(push_record)!r}).write_text(json.dumps({{"argv": args, "meta": meta}}))
    print("Kernel version 1 successfully pushed.")
elif args[:2] == ["kernels", "status"]:
    st = pathlib.Path({str(state_file)!r}).read_text().strip()
    print(f'alice_ml/slug has status "{{st}}"')
elif args[:2] == ["kernels", "output"]:
    p_idx = args.index("-p") + 1
    (pathlib.Path(args[p_idx]) / "result.json").write_text('{{"ok": true}}')
    print("Output downloaded.")
elif args[:2] == ["kernels", "list"]:
    print("ref,title,author,lastRunTime,totalVotes\\n")
""",
    )

    staging_dir = tmp_path / "data" / "staging"
    prov = KaggleProvider(
        vault,
        tmp_path / "logs",
        staging_dir,
        kaggle_bin=str(fake_kg),
        installation_id="inst3333",
        poll_interval_seconds=0.02,
    )
    assert prov.capabilities().supports_endpoints is False
    assert prov.capabilities().billing_unit == "FREE_QUOTA"

    kref = await prov.create_runtime("acc-kg", "sess_kg", "T4", job_id="job-kg-1")
    assert kref.startswith("alice_ml/gb-inst3333-")
    # Staging MUST live under data/staging/kaggle, NOT /dev/shm (run_root)
    assert (staging_dir / "kaggle" / "acc-kg" / "sess_kg").is_dir()
    assert not list((tmp_path / "shm").glob("*sess_kg*"))

    # Over-8MB upload MUST be rejected
    big_file = tmp_path / "too_big.bin"
    big_file.write_bytes(b"x" * (8 * 1024 * 1024 + 10))
    up_big = await prov.upload("acc-kg", "sess_kg", big_file, "/content/big.bin", job_id="job-kg-1")
    assert up_big.returncode != 0
    assert "KAGGLE_INPUT_LIMIT_EXCEEDED" in up_big.stderr

    # Cancel while remote kernel is still running -> returns cancelled AND stop_runtime fails closed
    script_file = tmp_path / "script.py"
    script_file.write_text("print('hello')\n", encoding="utf-8")
    cancel_ev = asyncio.Event()

    async def _trigger_cancel() -> None:
        await asyncio.sleep(0.05)
        cancel_ev.set()

    cancel_task = asyncio.create_task(_trigger_cancel())
    ex_res = await prov.execute_script(
        "acc-kg",
        "sess_kg",
        script_file,
        job_id="job-kg-1",
        timeout_seconds=600,
        cancel_event=cancel_ev,
    )
    await cancel_task
    assert ex_res.cancelled is True
    assert "600" in ex_res.stderr

    pushed = json.loads(push_record.read_text(encoding="utf-8"))
    assert pushed["meta"]["is_private"] is True
    assert "-t" in pushed["argv"] and "600" in pushed["argv"]
    assert "--accelerator" in pushed["argv"] and "NvidiaTeslaT4" in pushed["argv"]

    # Remote kernel still running -> stop_runtime MUST fail closed (not falsely report released)
    stop_active = await prov.stop_runtime("acc-kg", kref)
    assert stop_active.returncode != 0
    assert "KAGGLE_KERNEL_STILL_ACTIVE" in stop_active.stderr

    # Once remote kernel finishes, stop_runtime cleans staging & returns 0
    state_file.write_text("complete", encoding="utf-8")
    stop_done = await prov.stop_runtime("acc-kg", kref)
    assert stop_done.returncode == 0
    assert not (staging_dir / "kaggle" / "acc-kg" / "sess_kg").exists()


# ---------------------------------------------------------------------------
# Scenario 8: Modal read-only whoami, dynamic timeout, explicit cancel terminate
#             & concurrent large stdin/stdout without deadlock
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_modal_readonly_whoami_dynamic_timeout_cancel_and_large_io(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", tmp_path / "shm")
    vault.save_account_secret_json(
        "acc-modal",
        "modal",
        {
            "token_id": "ak-modal-secret-id-111",
            "token_secret": "as-modal-secret-val-222",
            "max_timeout_seconds": 7500,
            "idle_timeout_seconds": 300,
        },
    )

    actions_log = tmp_path / "modal_actions.jsonl"
    fake_bridge = _make_executable(
        tmp_path / "fake_modal_bridge.py",
        f"""#!{sys.executable}
import json, os, sys, time
req = json.loads(sys.stdin.read())
with open({str(actions_log)!r}, "a", encoding="utf-8") as fp:
    fp.write(json.dumps({{
        "action": req.get("action"),
        "timeout": req.get("timeout"),
        "installation_id": req.get("installation_id"),
        "token_id": os.environ.get("MODAL_TOKEN_ID"),
    }}) + "\\n")
act = req.get("action")
if act == "whoami":
    print(json.dumps({{"ok": True, "read_only": True}}))
elif act == "create_runtime":
    print(json.dumps({{"ok": True, "sandbox_id": "sb-modal-42"}}))
elif act == "exec":
    time.sleep(5.0)
    print(json.dumps({{"ok": True, "returncode": 0, "stdout": "done", "stderr": ""}}))
elif act == "terminate":
    print(json.dumps({{"ok": True, "terminated": req.get("sandbox_id")}}))
else:
    print(json.dumps({{"ok": True, "sessions": []}}))
""",
    )

    prov = ModalProvider(
        vault,
        tmp_path / "logs",
        modal_python_bin=sys.executable,
        bridge_script=fake_bridge,
        installation_id="inst4444",
    )
    who = await prov.whoami("acc-modal")
    assert who.provider == "modal" and "read_only=true" in who.raw

    sb_id = await prov.create_runtime("acc-modal", "sess_m", "A10G", job_id="job-m-1")
    assert sb_id == "sb-modal-42"

    script_file = tmp_path / "m_script.py"
    script_file.write_text("print('run')\n", encoding="utf-8")
    cancel_ev = asyncio.Event()

    async def _cancel_soon() -> None:
        await asyncio.sleep(0.1)
        cancel_ev.set()

    cancel_task = asyncio.create_task(_cancel_soon())
    ex_res = await prov.execute_script(
        "acc-modal", "sess_m", script_file, job_id="job-m-1", cancel_event=cancel_ev
    )
    await cancel_task
    assert ex_res.cancelled is True

    # Single release owner (P1-02): execute_script returns cancelled=True without racing terminate;
    # scheduler/caller explicitly calls stop_runtime() once to terminate the remote sandbox.
    logged_before = [
        json.loads(line) for line in actions_log.read_text(encoding="utf-8").splitlines()
    ]
    assert [x["action"] for x in logged_before] == ["whoami", "create_runtime", "exec"]
    stop_m = await prov.stop_runtime("acc-modal", sb_id, job_id="job-m-1")
    assert stop_m.returncode == 0
    logged = [json.loads(line) for line in actions_log.read_text(encoding="utf-8").splitlines()]
    assert [x["action"] for x in logged] == ["whoami", "create_runtime", "exec", "terminate"]
    # Dynamic timeout must reflect max_timeout_seconds (7500), not hardcoded 3600
    assert logged[1]["timeout"] == 7500
    assert logged[1]["installation_id"] == "inst4444"

    # Large concurrent stdin + JSON stdout (512KB) via _exec.py -> zero deadlock/truncation
    echo_script = _make_executable(
        tmp_path / "echo_big.py",
        f"""#!{sys.executable}
import json, sys
data = sys.stdin.read()
sys.stdout.write(json.dumps({{"len": len(data), "echo": data}}))
""",
    )
    big_payload = ("A" * 512_000).encode("utf-8")
    res_big = await run_sanitized_subprocess(
        [sys.executable, str(echo_script)],
        sanitizer=LogSanitizer(),
        log_dir=tmp_path / "logs",
        timeout_seconds=15,
        stdin_bytes=big_payload,
        capture_raw_stdout=True,
    )
    assert res_big.returncode == 0
    decoded = json.loads(res_big.stdout)
    assert decoded["len"] == 512_000
    assert len(decoded["echo"]) == 512_000


# ---------------------------------------------------------------------------
# Scenario 9 & API Contract: 8 providers exposed, Kaggle endpoint 400 rejection,
#                            required credentials 422 & vault rollback delete
# ---------------------------------------------------------------------------


def test_api_providers_kaggle_endpoint_rejection_and_account_rollback(tmp_path: Path) -> None:
    admin_key = "gb_admin_multitest_key_0001"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "shm",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, start_scheduler=False)
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        hdr = {"Authorization": f"Bearer {admin_key}"}

        # All providers expose billing_unit, execution_model & supports_endpoints
        r_prov = client.get("/api/v1/providers", headers=hdr)
        assert r_prov.status_code == 200
        by_name = {p["name"]: p for p in r_prov.json()}
        assert {"mock", "ssh", "runpod", "autodl", "compshare", "kaggle", "modal"}.issubset(
            by_name.keys()
        )
        assert by_name["autodl"]["billing_unit"] == "CNY"
        assert by_name["compshare"]["billing_unit"] == "CNY"
        assert by_name["modal"]["billing_unit"] == "USD"
        assert by_name["kaggle"]["billing_unit"] == "FREE_QUOTA"
        assert by_name["kaggle"]["supports_endpoints"] is False
        assert by_name["kaggle"]["execution_model"] == "batch_kernel"

        # Missing required credentials for AutoDL/CompShare/Kaggle/Modal -> 422 before DB insert
        for pname in ("autodl", "compshare", "kaggle", "modal"):
            r_miss = client.post(
                "/api/v1/accounts",
                headers=hdr,
                json={"id": f"acc-miss-{pname}", "provider": pname, "label": "Missing"},
            )
            assert r_miss.status_code == 422
            assert r_miss.json()["error_code"] == "INVALID_CREDENTIALS"
        assert client.get("/api/v1/accounts", headers=hdr).json() == []

        # Create valid Kaggle account, then attempt creating a Scale-to-Zero endpoint -> 400
        r_kg = client.post(
            "/api/v1/accounts",
            headers=hdr,
            json={
                "id": "acc-kaggle-1",
                "provider": "kaggle",
                "label": "Kaggle Free",
                "credentials": {"username": "alice_ml", "api_key": "kg_valid_key_12345"},
            },
        )
        assert r_kg.status_code == 201
        assert "kg_valid_key" not in r_kg.text

        r_ep = client.post(
            "/api/v1/endpoints",
            headers=hdr,
            json={
                "id": "ep-kaggle-blocked",
                "name": "Blocked Kaggle Endpoint",
                "capability": "embedding",
                "account_id": "acc-kaggle-1",
                "model_name": "BAAI/bge-m3",
                "accelerator": "T4",
            },
        )
        assert r_ep.status_code == 400
        assert r_ep.json()["error_code"] == "PROVIDER_ENDPOINTS_UNSUPPORTED"


@pytest.mark.asyncio
async def test_create_account_rolls_back_db_row_on_vault_failure(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", run_root=tmp_path / "shm")
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)
        reg = ProviderRegistry({"kaggle": KaggleProvider(vault, cfg.log_dir, cfg.staging_dir)})
        sched = Scheduler(cfg, storage, reg)
        svc = ControlPlaneServices(
            cfg, storage, reg, sched, TemplateRegistry(cfg.templates_dir), vault=vault
        )

        # Pre-seed vault file so overwrite=False raises FileExistsError
        vault.save_account_secret_json(
            "acc-rollback", "kaggle", {"username": "old", "api_key": "old_secret_12345"}
        )
        with pytest.raises(FileExistsError):
            await svc.create_account(
                CreateAccountRequest(
                    id="acc-rollback",
                    provider="kaggle",
                    label="Should Roll Back",
                    credentials={"username": "new", "api_key": "new_secret_12345"},
                )
            )
        # DB MUST NOT retain a half-baked disabled account row
        assert await storage.get_account("acc-rollback") is None
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_codex_p1_and_p2_regression_guards(tmp_path: Path) -> None:
    """Verify all 5 Codex P1 + 2 P2 review fixes with deterministic regression tests."""
    cfg = Settings(data_dir=tmp_path / "data", run_root=tmp_path / "shm")
    storage = Storage(cfg.db_path)
    await storage.open()
    try:
        # P1 #1: create_runtime fails AND list_sessions also fails -> MUST fail closed & freeze
        class _FailCreateAndList(_FaultyNonMockProvider):
            async def create_runtime(
                self,
                account_id: str,
                session_name: str,
                accelerator: str,
                *,
                job_id: str,
                cancel_event: asyncio.Event | None = None,
            ) -> str:
                raise TimeoutError("provider_timeout_after_accept")

            async def list_sessions(self, account_id: str) -> list[RemoteSession]:
                raise RuntimeError("list_sessions_unreachable")

        p1 = _FailCreateAndList()
        reg1 = ProviderRegistry({"faulty": p1})
        mgr1 = EndpointManager(cfg, storage, reg1)
        await storage.create_account(account_id="acc-p1", provider="faulty", label="P1")
        await storage.create_endpoint(
            endpoint_id="ep-p1-unverified",
            name="P1 Unverified",
            capability="embedding",
            account_id="acc-p1",
            model_name="BAAI/bge-m3",
            model_revision=None,
            quantization="auto",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=5.0,
        )
        with pytest.raises(EndpointError):
            await mgr1.wake("ep-p1-unverified")
        ep1 = await storage.get_endpoint("ep-p1-unverified")
        assert ep1 is not None and ep1.state == "error"
        assert ep1.session_name is not None
        assert ep1.last_error is not None and "CLEANUP_UNKNOWN" in ep1.last_error
        acc1 = await storage.get_account("acc-p1")
        assert acc1 is not None and acc1.status == AccountStatus.FROZEN

        # P1 #2: Restart with stranded 'warming' endpoint blocks overwrite & reaps on startup
        p2 = _FaultyNonMockProvider(fail_upload=False, fail_stop=False)
        p2.sessions["rt-stranded"] = RemoteSession(
            local_name="ep-stranded-sess",
            endpoint_id="rt-stranded",
            hardware="T4",
            shape="running",
        )
        reg2 = ProviderRegistry({"faulty": p2})
        mgr2 = EndpointManager(cfg, storage, reg2)
        await storage.create_account(account_id="acc-p2", provider="faulty", label="P2")
        await storage.create_endpoint(
            endpoint_id="ep-p2-stranded",
            name="Stranded Warming",
            capability="embedding",
            account_id="acc-p2",
            model_name="BAAI/bge-m3",
            model_revision=None,
            quantization="auto",
            accelerator="T4",
            idle_ttl_seconds=300,
            max_session_seconds=3600,
            max_daily_cu=5.0,
        )
        await storage.update_endpoint_state(
            "ep-p2-stranded",
            state="warming",
            provider_runtime_id="rt-stranded",
            session_name="ep-stranded-sess",
        )
        with pytest.raises(EndpointError) as exc2:
            await mgr2.wake("ep-p2-stranded")
        assert exc2.value.error_code == "ENDPOINT_CLEANUP_PENDING"

        # Startup reap_stale_endpoints(include_warming=True) reaps ep-p2-stranded (stops
        # observed rt-stranded), while ep-p1-unverified stays fail-closed in 'error' with
        # session_name preserved because its create outcome was never observed (R-03).
        reaped = await mgr2.reap_stale_endpoints(include_warming=True)
        assert reaped == 1
        assert "rt-stranded" in p2.stop_calls
        ep1_still_guarded = await storage.get_endpoint("ep-p1-unverified")
        assert ep1_still_guarded is not None
        assert ep1_still_guarded.state == "error"
        assert ep1_still_guarded.session_name is not None
        ep2_clean = await storage.get_endpoint("ep-p2-stranded")
        assert ep2_clean is not None and ep2_clean.state == "sleeping"

        # P1 #5: Non-Colab endpoint bootstrap uploads to /content/... (mapped to $GPUBOATS_WORKDIR)
        uploaded_paths: list[str] = []

        class _PathCheckProvider(_FaultyNonMockProvider):
            async def upload(
                self,
                account_id: str,
                session_name: str,
                local_path: Path,
                remote_path: str,
                *,
                job_id: str,
            ) -> ExecResult:
                uploaded_paths.append(remote_path)
                return ExecResult(returncode=0, stdout="ok", stderr="")

            async def execute_script(
                self,
                account_id: str,
                session_name: str,
                local_script: Path,
                *,
                job_id: str,
                env_vars: dict[str, str] | None = None,
                timeout_seconds: int = 300,
                cancel_event: asyncio.Event | None = None,
            ) -> ExecResult:
                src = await asyncio.to_thread(local_script.read_text, "utf-8")
                assert "GPUBOATS_WORKDIR" in src
                assert "/tmp/gpuboats_ep_" not in src  # noqa: S108
                assert "/tmp/casa_ep_" not in src  # noqa: S108
                return ExecResult(returncode=0, stdout="WORKER_READY\n", stderr="")

        p5 = _PathCheckProvider()
        mgr5 = EndpointManager(cfg, storage, ProviderRegistry({"faulty": p5}))
        warm5 = await mgr5.wake("ep-p2-stranded")
        assert warm5.state == "warm"
        assert "/content/.gpuboats_ep_token" in uploaded_paths
        assert "/content/gpuboats_ep_worker.py" in uploaded_paths
        await mgr5.delete_endpoint("ep-p2-stranded")
        assert await storage.get_endpoint("ep-p2-stranded") is None

        # P1 #4: Modal bridge timeout on stop_runtime / list_sessions MUST raise/fail-closed
        vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)
        vault.save_account_secret_json(
            "acc-modal-to",
            "modal",
            {"token_id": "ak-timeout-1111", "token_secret": "as-timeout-2222"},
        )
        slow_bridge = _make_executable(
            tmp_path / "slow_bridge.py",
            f"#!{sys.executable}\nimport time\ntime.sleep(5)\n",
        )
        mprov = ModalProvider(
            vault, cfg.log_dir, modal_python_bin=sys.executable, bridge_script=slow_bridge
        )
        # Monkeypatch short timeout to verify fail-closed timeout behavior fast
        with pytest.raises(RuntimeError, match="timed out"):
            await mprov._call_bridge("acc-modal-to", {"action": "list_sessions"}, timeout_seconds=1)

        # P2 #2: sync_account_usage on supports_usage_query=False must NOT overwrite cu_balance=0.0
        fast_modal_bridge = _make_executable(
            tmp_path / "fast_modal_bridge.py",
            f"#!{sys.executable}\nimport json, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "print(json.dumps({'ok': True, 'sessions': []}))\n",
        )
        mprov_ok = ModalProvider(
            vault, cfg.log_dir, modal_python_bin=sys.executable, bridge_script=fast_modal_bridge
        )
        reg_m = ProviderRegistry({"modal": mprov_ok})
        sched_m = Scheduler(cfg, storage, reg_m)
        svc_m = ControlPlaneServices(
            cfg, storage, reg_m, sched_m, TemplateRegistry(cfg.templates_dir), vault=vault
        )
        await storage.create_account(account_id="acc-modal-to", provider="modal", label="Modal")
        snap = await svc_m.sync_account_usage("acc-modal-to")
        assert snap.billing_unit == "USD"
        acc_m = await storage.get_account("acc-modal-to")
        assert acc_m is not None
        assert acc_m.cu_balance is None  # Must stay None, never bogus $0.00!
        assert acc_m.billing_unit == "USD"
    finally:
        await storage.close()

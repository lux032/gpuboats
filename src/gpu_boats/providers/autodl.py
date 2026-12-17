"""AutoDL Elastic GPU ComputeProvider via allowlisted HTTPS OpenAPI + strict key-only SSH."""

from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from gpu_boats.providers._ssh_transport import (
    SSHTarget,
    scp_download_file,
    scp_upload_file,
    ssh_execute_script,
    ssh_probe_ready,
    validate_cloud_ssh_host,
    validate_python_bin,
    validate_remote_root,
    validate_session_name,
    validate_ssh_user,
)
from gpu_boats.providers.base import (
    CreateRolledBackError,
    ExecResult,
    PreCreateValidationError,
    ProviderCapabilities,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
)
from gpu_boats.security import CredentialVault, LogSanitizer

DEFAULT_AUTODL_BASE_URL = "https://api.autodl.com"
ALLOWED_AUTODL_HOSTS = frozenset({"api.autodl.com"})
ALLOWED_AUTODL_SSH_SUFFIXES = (".autodl.com",)
DEFAULT_AUTODL_IMAGE = "base-image-pytorch-2.4.0-cuda12.4-py312"

_SAFE_REGION_RE = re.compile(r"^[a-zA-Z0-9_-]{2,64}$")
_SAFE_IMAGE_RE = re.compile(r"^[a-zA-Z0-9._:/-]{2,128}$")
_SENSITIVE_KEY_TOKENS = ("password", "passwd", "secret", "token", "private_key")
_SSH_CMD_RE = re.compile(
    r"(?:^|\s)(?:-p\s+(?P<port>\d+))?.*?(?P<user>[a-zA-Z0-9._-]+)@(?P<host>[a-zA-Z0-9.-]+)"
)
_PORT_RE = re.compile(r"-p\s+(\d{1,5})")

AUTODL_GPU_NAMES: dict[str, list[str]] = {
    "RTX4090": ["RTX 4090"],
    "RTX3090": ["RTX 3090"],
    "L40S": ["L40S"],
    "A40": ["A40"],
    "A100": ["A100-PCIE-40GB", "A100-SXM4-80GB"],
    "H100": ["H100-SXM5-80GB", "H100"],
    "H200": ["H200"],
    "PRO6000": ["RTX PRO 6000"],
}


@dataclass(frozen=True, slots=True)
class AutoDLConfig:
    api_token: str
    ssh_private_key_pem: str
    base_url: str = DEFAULT_AUTODL_BASE_URL
    region_sign: str = "west-B"
    image_uuid: str = DEFAULT_AUTODL_IMAGE
    ssh_user: str = "root"
    ssh_known_hosts: str | None = None
    remote_root: str = "/root/autodl-tmp/gpu-boats"
    python_bin: str = "python3"
    prefer_modelscope_mirror: bool = True


def _strip_sensitive_fields(obj: Any) -> Any:
    """Recursively strip password/secret fields (e.g. AutoDL root_password) from API payloads."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if any(tok in kl for tok in _SENSITIVE_KEY_TOKENS):
                continue
            cleaned[k] = _strip_sensitive_fields(v)
        return cleaned
    if isinstance(obj, list):
        return [_strip_sensitive_fields(item) for item in obj]
    return obj


def _parse_ssh_endpoint(inst: dict[str, Any], default_user: str) -> tuple[str, int, str] | None:
    """Extract and validate (host, port, user) from an AutoDL instance object."""
    raw_host = str(inst.get("proxy_host") or inst.get("ssh_host") or "").strip()
    raw_port = inst.get("proxy_port") or inst.get("ssh_port")
    user = str(inst.get("ssh_user") or default_user).strip() or default_user

    if raw_host and raw_port is not None:
        port = int(raw_port)
        if not (1 <= port <= 65535):
            raise ValueError(f"Invalid AutoDL SSH port: {port}")
        host = validate_cloud_ssh_host(
            raw_host, allowed_domain_suffixes=ALLOWED_AUTODL_SSH_SUFFIXES
        )
        return host, port, validate_ssh_user(user)

    ssh_cmd = str(inst.get("ssh_command") or "").strip()
    if not ssh_cmd:
        return None
    m = _SSH_CMD_RE.search(ssh_cmd)
    if m is None:
        return None
    port_match = _PORT_RE.search(ssh_cmd)
    port = int(port_match.group(1)) if port_match is not None else 22
    if not (1 <= port <= 65535):
        raise ValueError(f"Invalid AutoDL SSH port in ssh_command: {port}")
    host = validate_cloud_ssh_host(
        m.group("host"), allowed_domain_suffixes=ALLOWED_AUTODL_SSH_SUFFIXES
    )
    return host, port, validate_ssh_user(m.group("user") or default_user)


def validate_autodl_credentials(
    raw: dict[str, Any], *, require_exec_params: bool = True
) -> AutoDLConfig:
    """Validate AutoDL OpenAPI credentials and enforce strict SSH key-only authentication."""
    api_token = str(raw.get("api_token", "")).strip()
    if len(api_token) < 8:
        raise ValueError("AutoDL api_token is required (min 8 characters)")

    base_url = str(raw.get("base_url", DEFAULT_AUTODL_BASE_URL)).strip().rstrip("/")
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https" or host not in ALLOWED_AUTODL_HOSTS:
        raise ValueError(
            "AutoDL base_url must use https:// on an allowlisted host (api.autodl.com)"
        )

    raw_priv = raw.get("ssh_private_key_pem")
    ssh_private_key_pem = str(raw_priv) if raw_priv is not None and str(raw_priv).strip() else ""
    if not require_exec_params:
        return AutoDLConfig(
            api_token=api_token,
            ssh_private_key_pem=ssh_private_key_pem,
            base_url=base_url,
        )

    if raw.get("root_password") or raw.get("ssh_password"):
        raise ValueError(
            "AutoDL password authentication is forbidden; configure ssh_private_key_pem"
        )

    if "PRIVATE KEY-----" not in ssh_private_key_pem:
        raise ValueError(
            "AutoDL ssh_private_key_pem (OpenSSH PEM private key) is required; "
            "password/sshpass login is disabled for security"
        )

    region_sign = str(raw.get("region_sign", "west-B")).strip()
    if not _SAFE_REGION_RE.match(region_sign):
        raise ValueError(f"Invalid AutoDL region_sign: {region_sign!r}")

    image_uuid = str(raw.get("image_uuid", DEFAULT_AUTODL_IMAGE)).strip()
    if not _SAFE_IMAGE_RE.match(image_uuid) or ".." in image_uuid:
        raise ValueError(f"Invalid AutoDL image_uuid: {image_uuid!r}")

    ssh_user = validate_ssh_user(str(raw.get("ssh_user", "root")))

    raw_kh = raw.get("ssh_known_hosts")
    if "ssh_known_hosts" in raw and raw_kh is not None:
        kh_str = str(raw_kh).strip()
        if not kh_str:
            raise ValueError("AutoDL ssh_known_hosts cannot be blank when provided")
        ssh_known_hosts: str | None = kh_str
    else:
        ssh_known_hosts = None

    remote_root = validate_remote_root(str(raw.get("remote_root", "/root/autodl-tmp/gpu-boats")))
    python_bin = validate_python_bin(str(raw.get("python_bin", "python3")))
    prefer_mirror = bool(raw.get("prefer_modelscope_mirror", True))

    return AutoDLConfig(
        api_token=api_token,
        ssh_private_key_pem=ssh_private_key_pem,
        base_url=base_url,
        region_sign=region_sign,
        image_uuid=image_uuid,
        ssh_user=ssh_user,
        ssh_known_hosts=ssh_known_hosts,
        remote_root=remote_root,
        python_bin=python_bin,
        prefer_modelscope_mirror=prefer_mirror,
    )


class AutoDLProvider:
    """ComputeProvider backed by AutoDL Elastic OpenAPI and strict key-only SSH."""

    def __init__(
        self,
        vault: CredentialVault,
        log_dir: Path,
        *,
        installation_id: str = "default",
        transport: httpx.AsyncBaseTransport | None = None,
        ssh_bin: str = "ssh",
        scp_bin: str = "scp",
        ready_timeout_seconds: int = 180,
        poll_interval_seconds: float = 2.0,
    ) -> None:
        self.vault = vault
        self.log_dir = log_dir
        self.installation_id = re.sub(r"[^a-zA-Z0-9_-]", "", installation_id)[:16] or "default"
        self._transport = transport
        self.ssh_bin = ssh_bin
        self.scp_bin = scp_bin
        self.ready_timeout_seconds = ready_timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self._session_instance_ids: dict[tuple[str, str], str] = {}
        self._instance_ssh_endpoints: dict[str, tuple[str, int, str]] = {}
        self._instance_known_hosts: dict[str, Path] = {}

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="autodl",
            supports_usage_query=True,
            supports_session_list=True,
            supports_named_sessions=True,
            supports_gpu_selection=True,
            supports_file_transfer=True,
            supports_endpoints=True,
            supports_persistent_background_process=True,
            billing_unit="CNY",
            execution_model="runtime",
            accelerators=tuple(AUTODL_GPU_NAMES.keys()),
        )

    def _name_prefix(self) -> str:
        return f"gb-{self.installation_id}-"

    def _tagged_name(self, session_name: str) -> str:
        safe = validate_session_name(session_name)
        return f"{self._name_prefix()}{safe}"

    def _extract_owned_session_name(self, raw_name: str | None) -> str | None:
        if not raw_name:
            return None
        prefix = self._name_prefix()
        if raw_name.startswith(prefix):
            return raw_name[len(prefix) :] or None
        return None

    def _load_config(
        self, account_id: str, *, require_exec_params: bool = True
    ) -> AutoDLConfig:
        raw = self.vault.load_account_secret_json(account_id, "autodl")
        return validate_autodl_credentials(raw, require_exec_params=require_exec_params)

    def _tofu_known_hosts_path(self, instance_uuid: str) -> Path:
        existing = self._instance_known_hosts.get(instance_uuid)
        if existing is not None:
            return existing
        self.vault.vault_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.vault.vault_dir, 0o700)
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", instance_uuid)
        kh_path = self.vault.vault_dir / f"autodl-kh-{safe_id}.known_hosts"
        if not kh_path.exists():
            fd = os.open(kh_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.close(fd)
        self._instance_known_hosts[instance_uuid] = kh_path
        return kh_path

    async def _post_api(
        self,
        account_id: str,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = self._load_config(account_id, require_exec_params=False)
        sanitizer = LogSanitizer([cfg.api_token, cfg.ssh_private_key_pem])
        url = f"{cfg.base_url}{path}"
        headers = {
            "Authorization": cfg.api_token,
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(
            verify=True,
            timeout=30.0,
            transport=self._transport,
        ) as client:
            resp = await client.post(url, headers=headers, json=body or {})
            if resp.is_error:
                clean = sanitizer.sanitize_line(resp.text)[:300]
                raise RuntimeError(f"AutoDL HTTP {resp.status_code} on {path}: {clean}")
            raw_payload = resp.json()
            if not isinstance(raw_payload, dict):
                raise RuntimeError(f"AutoDL non-object response on {path}")
            payload = _strip_sensitive_fields(raw_payload)
            code = str(payload.get("code") or "")
            if code != "Success":
                msg = sanitizer.sanitize_line(str(payload.get("msg") or code))[:300]
                raise RuntimeError(f"AutoDL API error ({code}) on {path}: {msg}")
            data = payload.get("data")
            return data if isinstance(data, dict) else {"value": data}

    async def _list_raw_instances(self, account_id: str) -> list[dict[str, Any]]:
        """Paginate through ALL AutoDL instances; fail closed on malformed/truncated payloads."""
        seen_by_uuid: dict[str, dict[str, Any]] = {}
        page_size = 50
        max_pages = 50
        expected_total: int | None = None
        completed = False
        for page_index in range(1, max_pages + 1):
            data = await self._post_api(
                account_id,
                "/api/v1/dev/instance/pro/list",
                {"page_index": page_index, "page_size": page_size},
            )
            if "list" in data:
                page_items = data["list"]
            elif "items" in data:
                page_items = data["items"]
            else:
                raise RuntimeError("AutoDL instance list payload missing 'list'/'items' array")
            if not isinstance(page_items, list):
                raise RuntimeError("AutoDL instance list payload 'list'/'items' is not an array")
            new_unique_on_page = 0
            for item in page_items:
                if not isinstance(item, dict):
                    raise RuntimeError("AutoDL instance list entry is not an object")
                uid = str(item.get("uuid") or item.get("instance_uuid") or "").strip()
                status = str(item.get("status") or "").lower()
                if not uid:
                    if status not in {"released", "deleted", "terminated"}:
                        raise RuntimeError(
                            f"AutoDL non-terminal instance (status={status!r}) missing uuid"
                        )
                    # Do NOT count malformed/unidentifiable terminal entries toward pagination total
                    continue
                if uid in seen_by_uuid:
                    prev_status = str(seen_by_uuid[uid].get("status") or "").lower()
                    if prev_status != status:
                        raise RuntimeError(
                            f"AutoDL duplicate instance uuid '{uid}' status conflicted across "
                            f"pages ({prev_status!r} -> {status!r})"
                        )
                    continue
                seen_by_uuid[uid] = item
                new_unique_on_page += 1
            total_raw = data.get("total")
            if total_raw is not None:
                if (
                    isinstance(total_raw, bool)
                    or not isinstance(total_raw, int)
                    or total_raw < 0
                ):
                    raise RuntimeError(
                        f"AutoDL instance list payload has invalid 'total': {total_raw!r}"
                    )
                total_count = total_raw
                if expected_total is None:
                    expected_total = total_count
                elif total_count != expected_total:
                    raise RuntimeError(
                        f"AutoDL instance list 'total' drifted across pages "
                        f"({expected_total} -> {total_count})"
                    )
            elif expected_total is not None:
                # Subsequent page dropped previously declared 'total' -> fail closed (P1-08, F-11)
                raise RuntimeError(
                    f"AutoDL instance list 'total' ({expected_total}) disappeared on page "
                    f"{page_index}"
                )

            if expected_total is not None:
                if len(seen_by_uuid) > expected_total:
                    raise RuntimeError(
                        f"AutoDL instance list unique count ({len(seen_by_uuid)}) exceeded "
                        f"declared total ({expected_total})"
                    )
                if len(seen_by_uuid) == expected_total:
                    completed = True
                    break
                if not page_items or new_unique_on_page == 0:
                    # Short/empty/duplicate-only page while total_count reports more -> fail closed
                    break
            else:
                if page_items and new_unique_on_page == 0:
                    # Stalled duplicate pagination without total -> fail closed BEFORE short-page
                    break
                if len(page_items) < page_size:
                    completed = True
                    break
        if not completed:
            raise RuntimeError(
                f"AutoDL instance list pagination truncated after {page_index} page(s) "
                f"({len(seen_by_uuid)} unique items fetched)"
            )
        return list(seen_by_uuid.values())

    async def whoami(self, account_id: str) -> WhoamiInfo:
        data = await self._post_api(account_id, "/api/v1/dev/wallet/balance", {})
        cash_cny = float(data.get("assets") or 0) / 1000.0
        return WhoamiInfo(
            provider="autodl",
            email=None,
            expires_in=None,
            raw=f"autodl_cash_cny={cash_cny:.2f}",
        )

    async def get_usage(self, account_id: str) -> UsageInfo:
        data = await self._post_api(account_id, "/api/v1/dev/wallet/balance", {})
        # AutoDL amounts are in 1/1000 CNY (厘); keep cash assets and voucher balance separate
        cash_cny = round(float(data.get("assets") or 0.0) / 1000.0, 4)
        raw_voucher = data.get("voucher_balance")
        voucher_cny = (
            round(float(raw_voucher) / 1000.0, 4) if raw_voucher is not None else 0.0
        )
        instances = await self._list_raw_instances(account_id)
        running = sum(
            1
            for inst in instances
            if str(inst.get("status") or "").lower() in {"running", "starting", "creating"}
        )
        return UsageInfo(
            cu_balance=cash_cny,
            usage_rate_per_hr=0.0,
            active_assignments=running,
            raw=f"autodl_cash_cny={cash_cny:.2f} voucher_cny={voucher_cny:.2f}",
            billing_unit="CNY",
            voucher_balance=voucher_cny,
        )

    async def list_sessions(self, account_id: str) -> list[RemoteSession]:
        instances = await self._list_raw_instances(account_id)
        sessions: list[RemoteSession] = []
        for inst in instances:
            status = str(inst.get("status") or "").lower()
            if status in {"released", "deleted", "terminated"}:
                continue
            inst_id = str(inst.get("uuid") or inst.get("instance_uuid") or "").strip()
            if not inst_id:
                raise RuntimeError(
                    f"AutoDL non-terminal instance (status={status!r}) missing uuid"
                )
            raw_name = str(inst.get("name") or inst.get("instance_name") or "").strip() or None
            owned_session = self._extract_owned_session_name(raw_name)
            gpu = str(inst.get("gpu_name") or inst.get("snapshot_gpu_alias_name") or "GPU")
            sessions.append(
                RemoteSession(
                    local_name=owned_session,
                    endpoint_id=inst_id,
                    hardware=gpu,
                    shape=status or "running",
                )
            )
        return sessions

    async def _resolve_ssh_target(
        self, account_id: str, session_name: str
    ) -> tuple[str, SSHTarget, AutoDLConfig]:
        cfg = self._load_config(account_id)
        instance_uuid = self._session_instance_ids.get((account_id, session_name), session_name)
        cached = self._instance_ssh_endpoints.get(instance_uuid)
        if cached is None:
            instances = await self._list_raw_instances(account_id)
            tagged = self._tagged_name(session_name) if _is_valid_session(session_name) else ""
            for inst in instances:
                iid = str(inst.get("uuid") or inst.get("instance_uuid") or "").strip()
                iname = str(inst.get("name") or inst.get("instance_name") or "").strip()
                if iid == instance_uuid or (tagged and iname == tagged):
                    instance_uuid = iid or instance_uuid
                    ep = _parse_ssh_endpoint(inst, cfg.ssh_user)
                    if ep is not None:
                        cached = ep
                        self._instance_ssh_endpoints[instance_uuid] = ep
                        self._session_instance_ids[(account_id, session_name)] = instance_uuid
                        break
        if cached is None:
            raise RuntimeError(
                f"AutoDL instance '{instance_uuid}' has no ready SSH endpoint"
            )
        host, port, user = cached
        target = SSHTarget(
            host=host,
            port=port,
            user=user,
            private_key_pem=cfg.ssh_private_key_pem,
            known_hosts=cfg.ssh_known_hosts,
            remote_root=cfg.remote_root,
            python_bin=cfg.python_bin,
        )
        return instance_uuid, target, cfg

    async def create_runtime(
        self,
        account_id: str,
        session_name: str,
        accelerator: str,
        *,
        job_id: str,
        cancel_event: asyncio.Event | None = None,
        high_mem: bool = False,
        fast_fail: bool = False,
    ) -> str:
        del high_mem, fast_fail
        if cancel_event is not None and cancel_event.is_set():
            raise PreCreateValidationError("Cancelled before AutoDL instance creation")
        gpu_names = AUTODL_GPU_NAMES.get(accelerator.upper())
        if gpu_names is None:
            raise PreCreateValidationError(f"Unsupported AutoDL accelerator: {accelerator}")

        try:
            cfg = self._load_config(account_id)
            safe_session = validate_session_name(session_name)
        except Exception as exc:
            raise PreCreateValidationError(str(exc)) from exc
        tagged_name = self._tagged_name(safe_session)
        create_body: dict[str, Any] = {
            "name": tagged_name,
            "charge_type": "payg",
            "region_sign": cfg.region_sign,
            "gpu_name_set": gpu_names,
            "gpu_num": 1,
            "image_uuid": cfg.image_uuid,
        }
        data = await self._post_api(account_id, "/api/v1/dev/instance/pro/create", create_body)
        instance_uuid = str(
            data.get("instance_uuid") or data.get("uuid") or data.get("value") or ""
        ).strip()
        if not instance_uuid:
            raise RuntimeError("AutoDL instance create returned empty instance_uuid")
        self._session_instance_ids[(account_id, safe_session)] = instance_uuid

        deadline = time.monotonic() + self.ready_timeout_seconds
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError(f"Cancelled while waiting for AutoDL '{instance_uuid}'")
                instances = await self._list_raw_instances(account_id)
                match = next(
                    (
                        i
                        for i in instances
                        if str(i.get("uuid") or i.get("instance_uuid") or "") == instance_uuid
                    ),
                    None,
                )
                if match is not None:
                    status = str(match.get("status") or "").lower()
                    if status in {"failed", "error", "released", "deleted", "shutdown"}:
                        raise RuntimeError(
                            f"AutoDL instance '{instance_uuid}' entered terminal status '{status}'"
                        )
                    if status == "running":
                        ep = _parse_ssh_endpoint(match, cfg.ssh_user)
                        if ep is not None:
                            self._instance_ssh_endpoints[instance_uuid] = ep
                            target = SSHTarget(
                                host=ep[0],
                                port=ep[1],
                                user=ep[2],
                                private_key_pem=cfg.ssh_private_key_pem,
                                known_hosts=cfg.ssh_known_hosts,
                                remote_root=cfg.remote_root,
                                python_bin=cfg.python_bin,
                            )
                            session_dir = f"{cfg.remote_root}/{safe_session}"
                            probe = await ssh_probe_ready(
                                self.vault,
                                self.log_dir,
                                account_id,
                                target,
                                session_dir=session_dir,
                                job_id=job_id,
                                ssh_bin=self.ssh_bin,
                                sanitizer=LogSanitizer([cfg.api_token, cfg.ssh_private_key_pem]),
                                timeout_seconds=20,
                                cancel_event=cancel_event,
                                tofu_known_hosts=(
                                    None
                                    if cfg.ssh_known_hosts
                                    else self._tofu_known_hosts_path(instance_uuid)
                                ),
                            )
                            if probe.returncode == 0:
                                return instance_uuid
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"AutoDL instance '{instance_uuid}' did not become SSH-ready "
                        f"within {self.ready_timeout_seconds}s"
                    )
                sleep_for = min(self.poll_interval_seconds, remaining)
                if cancel_event is not None:
                    try:
                        await asyncio.wait_for(cancel_event.wait(), timeout=sleep_for)
                        raise RuntimeError(f"Cancelled while waiting for AutoDL '{instance_uuid}'")
                    except TimeoutError:
                        pass
                else:
                    await asyncio.sleep(sleep_for)
        except BaseException as exc:
            # Roll back billed GPU AND verify remote absence under shield so repeated cancel
            # cannot interrupt release mid-flight (P1-03, F-04, Pi P2-4).
            rolled_back_confirmed = False

            async def _do_rollback() -> bool:
                stop_res = await self.stop_runtime(account_id, instance_uuid, job_id=job_id)
                if stop_res.returncode == 0:
                    rem = await self.list_sessions(account_id)
                    if not any(s.endpoint_id == instance_uuid for s in rem):
                        return True
                return False

            try:
                rolled_back_confirmed = await asyncio.shield(_do_rollback())
            except BaseException:
                rolled_back_confirmed = False
            if rolled_back_confirmed and isinstance(exc, Exception):
                raise CreateRolledBackError(
                    f"AutoDL provision failed and instance '{instance_uuid}' rollback confirmed: "
                    f"{exc}"
                ) from exc
            raise

    async def upload(
        self,
        account_id: str,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        job_id: str,
    ) -> ExecResult:
        safe_session = validate_session_name(session_name)
        instance_uuid, target, cfg = await self._resolve_ssh_target(account_id, safe_session)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        return await scp_upload_file(
            self.vault,
            self.log_dir,
            account_id,
            target,
            session_dir=session_dir,
            local_path=local_path,
            remote_path=remote_path,
            job_id=job_id,
            ssh_bin=self.ssh_bin,
            scp_bin=self.scp_bin,
            sanitizer=LogSanitizer([cfg.api_token, cfg.ssh_private_key_pem]),
            tofu_known_hosts=(
                None if cfg.ssh_known_hosts else self._tofu_known_hosts_path(instance_uuid)
            ),
        )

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
        safe_session = validate_session_name(session_name)
        instance_uuid, target, cfg = await self._resolve_ssh_target(account_id, safe_session)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        merged_env = dict(env_vars or {})
        if cfg.prefer_modelscope_mirror:
            merged_env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            merged_env.setdefault("MODELSCOPE_CACHE", "/root/autodl-tmp/modelscope")
        return await ssh_execute_script(
            self.vault,
            self.log_dir,
            account_id,
            target,
            session_dir=session_dir,
            local_script=local_script,
            job_id=job_id,
            env_vars=merged_env,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
            ssh_bin=self.ssh_bin,
            scp_bin=self.scp_bin,
            sanitizer=LogSanitizer([cfg.api_token, cfg.ssh_private_key_pem]),
            tofu_known_hosts=(
                None if cfg.ssh_known_hosts else self._tofu_known_hosts_path(instance_uuid)
            ),
        )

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
        safe_session = validate_session_name(session_name)
        instance_uuid, target, cfg = await self._resolve_ssh_target(account_id, safe_session)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        return await scp_download_file(
            self.vault,
            self.log_dir,
            account_id,
            target,
            session_dir=session_dir,
            remote_path=remote_path,
            local_path=local_path,
            job_id=job_id,
            ssh_bin=self.ssh_bin,
            scp_bin=self.scp_bin,
            sanitizer=LogSanitizer([cfg.api_token, cfg.ssh_private_key_pem]),
            tofu_known_hosts=(
                None if cfg.ssh_known_hosts else self._tofu_known_hosts_path(instance_uuid)
            ),
            max_bytes=max_bytes,
        )

    async def stop_runtime(
        self,
        account_id: str,
        session_or_endpoint: str,
        *,
        job_id: str | None = None,
    ) -> ExecResult:
        """Fail-closed idempotent two-phase stop: power_off -> verify shutdown -> release."""
        instance_uuid = self._session_instance_ids.get(
            (account_id, session_or_endpoint), session_or_endpoint
        )
        candidate_names = {session_or_endpoint, self._tagged_name(session_or_endpoint)}

        def _find_match(items: list[dict[str, Any]]) -> dict[str, Any] | None:
            for item in items:
                uid = str(item.get("uuid") or item.get("instance_uuid") or "").strip()
                if uid and uid == instance_uuid:
                    return item
            for item in items:
                name = str(item.get("name") or item.get("instance_name") or "").strip()
                if name and name in candidate_names:
                    return item
            return None

        terminal_statuses = {"released", "deleted", "terminated"}
        off_statuses = {"shutdown", "stopped", "power_off"}
        already_off = False

        # Phase 1: Power off GPU instance first (cannot release a running instance safely)
        try:
            await self._post_api(
                account_id,
                "/api/v1/dev/instance/pro/power_off",
                {"instance_uuid": instance_uuid},
            )
        except Exception as exc:
            # Verify via authoritative list whether instance was already stopped/released (P1-4)
            # OR if caller passed a bare session_name after process restart (Pi P2-8).
            try:
                instances = await self._list_raw_instances(account_id)
            except Exception:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=f"AUTODL_POWER_OFF_FAILED: {exc}",
                )
            match = _find_match(instances)
            if match is None:
                self._clear_local_state(account_id, instance_uuid)
                return ExecResult(
                    returncode=0, stdout=f"already_released:{instance_uuid}", stderr=""
                )
            resolved_uid = str(match.get("uuid") or match.get("instance_uuid") or "").strip()
            status = str(match.get("status") or "").lower()
            if status in terminal_statuses:
                self._clear_local_state(account_id, resolved_uid or instance_uuid)
                return ExecResult(
                    returncode=0,
                    stdout=f"already_released:{resolved_uid or instance_uuid}",
                    stderr="",
                )
            if status in off_statuses:
                if resolved_uid:
                    instance_uuid = resolved_uid
                already_off = True
            elif resolved_uid and resolved_uid != instance_uuid:
                # Resolved bare session_name -> actual AutoDL UUID; execute power_off now.
                instance_uuid = resolved_uid
                try:
                    await self._post_api(
                        account_id,
                        "/api/v1/dev/instance/pro/power_off",
                        {"instance_uuid": instance_uuid},
                    )
                except Exception as retry_exc:
                    return ExecResult(
                        returncode=1,
                        stdout="",
                        stderr=f"AUTODL_POWER_OFF_FAILED: {retry_exc}",
                    )
            else:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=f"AUTODL_POWER_OFF_FAILED: {exc}",
                )

        # Phase 1b: Confirm instance reached shutdown/stopped state before releasing
        confirmed_off = already_off
        if not confirmed_off:
            deadline = time.monotonic() + min(self.ready_timeout_seconds, 90)
            while True:
                try:
                    instances = await self._list_raw_instances(account_id)
                except Exception as exc:
                    return ExecResult(
                        returncode=1,
                        stdout="",
                        stderr=f"AUTODL_VERIFY_POWER_OFF_FAILED: {exc}",
                    )
                match = next(
                    (
                        i
                        for i in instances
                        if str(i.get("uuid") or i.get("instance_uuid") or "") == instance_uuid
                    ),
                    None,
                )
                if match is None:
                    self._clear_local_state(account_id, instance_uuid)
                    return ExecResult(
                        returncode=0, stdout=f"already_released:{instance_uuid}", stderr=""
                    )
                status = str(match.get("status") or "").lower()
                if status in terminal_statuses:
                    self._clear_local_state(account_id, instance_uuid)
                    return ExecResult(returncode=0, stdout=f"released:{instance_uuid}", stderr="")
                if status in off_statuses:
                    confirmed_off = True
                    break
                if time.monotonic() >= deadline:
                    break
                await asyncio.sleep(min(self.poll_interval_seconds, 1.0))

        if not confirmed_off:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=(
                    f"AUTODL_POWER_OFF_UNCONFIRMED: instance '{instance_uuid}' "
                    "did not reach shutdown state; skipping release to avoid inconsistent billing"
                ),
            )

        # Phase 2: Release instance completely so system disk does not keep accruing CNY charges
        try:
            await self._post_api(
                account_id,
                "/api/v1/dev/instance/pro/release",
                {"instance_uuid": instance_uuid},
            )
        except Exception as exc:
            # Verify via authoritative list whether release already completed out-of-band (P1-4)
            try:
                instances = await self._list_raw_instances(account_id)
            except Exception:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=f"AUTODL_RELEASE_FAILED: {exc}",
                )
            match = next(
                (
                    i
                    for i in instances
                    if str(i.get("uuid") or i.get("instance_uuid") or "") == instance_uuid
                ),
                None,
            )
            if (
                match is None
                or str(match.get("status") or "").lower() in terminal_statuses
            ):
                self._clear_local_state(account_id, instance_uuid)
                return ExecResult(
                    returncode=0, stdout=f"already_released:{instance_uuid}", stderr=""
                )
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=f"AUTODL_RELEASE_FAILED: {exc}",
            )

        self._clear_local_state(account_id, instance_uuid)
        return ExecResult(returncode=0, stdout=f"released:{instance_uuid}", stderr="")

    def _clear_local_state(self, account_id: str, instance_uuid: str) -> None:
        for key in [
            k
            for k, v in self._session_instance_ids.items()
            if k[0] == account_id and v == instance_uuid
        ]:
            self._session_instance_ids.pop(key, None)
        self._instance_ssh_endpoints.pop(instance_uuid, None)
        kh = self._instance_known_hosts.pop(instance_uuid, None)
        if kh is None:
            safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", instance_uuid)
            candidate = self.vault.vault_dir / f"autodl-kh-{safe_id}.known_hosts"
            if candidate.exists():
                kh = candidate
        if kh is not None:
            kh.unlink(missing_ok=True)


def _is_valid_session(name: str) -> bool:
    try:
        validate_session_name(name)
        return True
    except ValueError:
        return False

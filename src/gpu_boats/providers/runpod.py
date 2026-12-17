"""RunPod on-demand GPU ComputeProvider over strict HTTPS GraphQL API + Pod SSH."""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import secrets
import shlex
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa

from gpu_boats.providers._exec import run_sanitized_subprocess
from gpu_boats.providers._ssh_transport import (
    build_stdin_env_runner_cmd,
    enforce_local_file_max_bytes,
    parse_remote_byte_size,
    remote_file_size_check_cmd,
)
from gpu_boats.providers.base import (
    ExecResult,
    PreCreateValidationError,
    ProviderCapabilities,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
)
from gpu_boats.security import CredentialVault, LogSanitizer

DEFAULT_RUNPOD_ENDPOINT = "https://api.runpod.io/graphql"
ALLOWED_RUNPOD_HOSTS = frozenset({"api.runpod.io"})
DEFAULT_RUNPOD_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"

_SAFE_USER_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")
_SAFE_SESSION_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SAFE_ROOT_RE = re.compile(r"^/[a-zA-Z0-9._/-]{1,200}$")
_SAFE_BIN_RE = re.compile(r"^[a-zA-Z0-9._/-]{1,128}$")
_SAFE_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SSH_PUBKEY_PREFIXES = (
    "ssh-ed25519 ",
    "ssh-rsa ",
    "ecdsa-sha2-nistp256 ",
    "ecdsa-sha2-nistp384 ",
    "ecdsa-sha2-nistp521 ",
)

RUNPOD_GPU_TYPE_IDS: dict[str, str] = {
    "T4": "NVIDIA Tesla T4",
    "L4": "NVIDIA L4",
    "A40": "NVIDIA A40",
    "L40S": "NVIDIA L40S",
    "RTX3090": "NVIDIA GeForce RTX 3090",
    "RTX4090": "NVIDIA GeForce RTX 4090",
    "A100": "NVIDIA A100 80GB PCIe",
    "H100": "NVIDIA H100 80GB HBM3",
}


@dataclass(frozen=True, slots=True)
class RunPodConfig:
    api_key: str
    endpoint_url: str
    default_image: str
    cloud_type: str
    ssh_private_key_pem: str | None = None
    ssh_public_key: str | None = None
    ssh_user: str = "root"
    ssh_known_hosts: str | None = None
    remote_root: str = "/workspace/gpu-boats"
    python_bin: str = "python3"


def _derive_openssh_pubkey(priv_pem: str) -> str:
    """Parse an unencrypted OpenSSH/PEM private key and derive its canonical OpenSSH public key."""
    priv_bytes = priv_pem.encode("utf-8")
    try:
        loaded: Any = serialization.load_ssh_private_key(priv_bytes, password=None)
    except Exception:
        try:
            loaded = serialization.load_pem_private_key(priv_bytes, password=None)
        except Exception as exc:
            raise ValueError(
                "Invalid or passphrase-encrypted RunPod ssh_private_key_pem; "
                "provide an unencrypted OpenSSH/PEM ed25519, RSA, or ECDSA private key"
            ) from exc
    if not isinstance(
        loaded,
        (ed25519.Ed25519PrivateKey, rsa.RSAPrivateKey, ec.EllipticCurvePrivateKey),
    ):
        raise ValueError("Unsupported RunPod SSH private key type; use ed25519, RSA, or ECDSA")
    return (
        loaded.public_key()
        .public_bytes(
            encoding=serialization.Encoding.OpenSSH,
            format=serialization.PublicFormat.OpenSSH,
        )
        .decode("utf-8")
    )


def _verify_ssh_keypair_match(priv_pem: str, pub_key: str) -> None:
    """Cryptographically verify that ssh_public_key matches ssh_private_key_pem (R-12)."""
    derived = _derive_openssh_pubkey(priv_pem)
    derived_parts = derived.strip().split()
    provided_parts = pub_key.strip().split()
    if len(provided_parts) < 2 or provided_parts[:2] != derived_parts[:2]:
        raise ValueError("RunPod ssh_public_key does not match ssh_private_key_pem")


def ensure_runpod_ssh_keypair(raw: dict[str, Any]) -> dict[str, Any]:
    """Ensure RunPod credentials include a cryptographically matched SSH keypair (P1-16/R-12)."""
    merged = dict(raw)
    raw_priv = merged.get("ssh_private_key_pem")
    raw_pub = merged.get("ssh_public_key")
    priv_str = str(raw_priv).strip() if raw_priv is not None and str(raw_priv).strip() else None
    pub_str = str(raw_pub).strip() if raw_pub is not None and str(raw_pub).strip() else None

    if priv_str is None and pub_str is None:
        key = ed25519.Ed25519PrivateKey.generate()
        merged["ssh_private_key_pem"] = key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.OpenSSH,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode("utf-8")
        merged["ssh_public_key"] = (
            key.public_key()
            .public_bytes(
                encoding=serialization.Encoding.OpenSSH,
                format=serialization.PublicFormat.OpenSSH,
            )
            .decode("utf-8")
            + " gpu-boats-runpod"
        )
    elif priv_str is not None and pub_str is None:
        merged["ssh_public_key"] = _derive_openssh_pubkey(priv_str) + " gpu-boats-runpod"
    elif priv_str is None and pub_str is not None:
        raise ValueError("RunPod ssh_private_key_pem is required when ssh_public_key is specified")
    elif priv_str is not None and pub_str is not None:
        _verify_ssh_keypair_match(priv_str, pub_str)
    return merged


def validate_runpod_credentials(
    raw: dict[str, Any], *, require_ssh_keypair: bool = True
) -> RunPodConfig:
    """Validate RunPod credentials, enforce allowlisted HTTPS endpoint and optional SSH params."""
    api_key = str(raw.get("api_key", "")).strip()
    endpoint_url = str(raw.get("endpoint_url", DEFAULT_RUNPOD_ENDPOINT)).strip()
    default_image = str(raw.get("default_image", DEFAULT_RUNPOD_IMAGE)).strip()
    cloud_type = str(raw.get("cloud_type", "COMMUNITY")).strip().upper()

    if len(api_key) < 8:
        raise ValueError("RunPod api_key is required")
    parsed = urlparse(endpoint_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https" or host not in ALLOWED_RUNPOD_HOSTS:
        raise ValueError(
            "RunPod endpoint_url must use https:// on an allowlisted RunPod host (api.runpod.io)"
        )

    if not require_ssh_keypair:
        # Full control-plane decoupling (P2-02): GraphQL management operations (list_sessions,
        # stop_runtime, whoami, get_usage) ONLY depend on API key & endpoint and MUST NOT be
        # blocked by historical corrupted/unrelated execution fields.
        return RunPodConfig(
            api_key=api_key,
            endpoint_url=endpoint_url,
            default_image=default_image or DEFAULT_RUNPOD_IMAGE,
            cloud_type=cloud_type if cloud_type in {"COMMUNITY", "SECURE", "ALL"} else "COMMUNITY",
            ssh_private_key_pem=None,
            ssh_public_key=None,
            ssh_user="root",
            ssh_known_hosts=None,
            remote_root="/workspace/gpu-boats",
            python_bin="python3",
        )

    if cloud_type not in {"COMMUNITY", "SECURE", "ALL"}:
        raise ValueError("RunPod cloud_type must be COMMUNITY, SECURE, or ALL")
    if not default_image:
        raise ValueError("RunPod default_image cannot be empty")

    raw_priv = raw.get("ssh_private_key_pem")
    ssh_private_key_pem = str(raw_priv) if raw_priv is not None and str(raw_priv).strip() else None
    if ssh_private_key_pem is not None and "PRIVATE KEY-----" not in ssh_private_key_pem:
        raise ValueError("RunPod ssh_private_key_pem must be a PEM-encoded private key")

    raw_pub = raw.get("ssh_public_key")
    ssh_public_key = str(raw_pub).strip() if raw_pub is not None and str(raw_pub).strip() else None
    if ssh_public_key is not None and (
        "\n" in ssh_public_key
        or "\r" in ssh_public_key
        or not ssh_public_key.startswith(_SSH_PUBKEY_PREFIXES)
    ):
        raise ValueError("RunPod ssh_public_key must be a single-line OpenSSH public key")
    if ssh_private_key_pem is not None and ssh_public_key is not None:
        _verify_ssh_keypair_match(ssh_private_key_pem, ssh_public_key)
    elif ssh_private_key_pem is not None:
        _derive_openssh_pubkey(ssh_private_key_pem)

    ssh_user = str(raw.get("ssh_user", "root")).strip()
    if not _SAFE_USER_RE.match(ssh_user):
        raise ValueError("Invalid RunPod ssh_user")

    raw_kh = raw.get("ssh_known_hosts")
    if "ssh_known_hosts" in raw and raw_kh is not None:
        kh_str = str(raw_kh).strip()
        if not kh_str:
            raise ValueError("RunPod ssh_known_hosts cannot be blank when explicitly provided")
        ssh_known_hosts: str | None = kh_str
    else:
        ssh_known_hosts = None

    remote_root = str(raw.get("remote_root", "/workspace/gpu-boats")).strip()
    if not _SAFE_ROOT_RE.match(remote_root) or ".." in remote_root:
        raise ValueError("Invalid RunPod remote_root path")

    python_bin = str(raw.get("python_bin", "python3")).strip()
    if not _SAFE_BIN_RE.match(python_bin) or ".." in python_bin:
        raise ValueError("Invalid RunPod python_bin")

    return RunPodConfig(
        api_key=api_key,
        endpoint_url=endpoint_url,
        default_image=default_image,
        cloud_type=cloud_type,
        ssh_private_key_pem=ssh_private_key_pem,
        ssh_public_key=ssh_public_key,
        ssh_user=ssh_user,
        ssh_known_hosts=ssh_known_hosts,
        remote_root=remote_root.rstrip("/") or "/workspace/gpu-boats",
        python_bin=python_bin,
    )


def _validate_session_name(name: str) -> str:
    cleaned = name.strip()
    if not _SAFE_SESSION_RE.match(cleaned):
        raise ValueError(f"Invalid RunPod session name: {name!r}")
    return cleaned


_BLOCKED_EXEC_ENV_KEYS = frozenset(
    {
        "GPUBOATS_WORKDIR",
        "PYTHONSAFEPATH",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "PYTHONINSPECT",
    }
)


_SAFE_REMOTE_SEG_RE = re.compile(r"^[A-Za-z0-9._@+-]{1,255}$")


def _map_remote_path(
    session_dir: str, remote_path: str, *, allow_exec_dir: bool = False
) -> str:
    rel = remote_path.strip()
    if rel.startswith("/content/"):
        rel = rel[len("/content/") :]
    rel = rel.lstrip("/")
    parts = [p for p in rel.split("/") if p]
    if not parts or any(p in {".", ".."} for p in parts) or "\x00" in rel:
        raise ValueError(f"Invalid remote file path: {remote_path!r}")
    if any(not _SAFE_REMOTE_SEG_RE.match(p) or p.startswith("-") for p in parts):
        raise ValueError(f"Unsafe characters in remote file path: {remote_path!r}")
    if not allow_exec_dir and parts[0] in {".gb_exec", ".pgids"}:
        raise ValueError(f"Reserved internal directory in remote path: {remote_path!r}")
    return f"{session_dir}/{'/'.join(parts)}"


def _scp_host(ip: str) -> str:
    ip_obj = ipaddress.ip_address(ip)
    return f"[{ip}]" if ip_obj.version == 6 else ip


class RunPodProvider:
    """ComputeProvider backed by RunPod's HTTPS GraphQL API and ephemeral Pod SSH."""

    def __init__(
        self,
        vault: CredentialVault,
        log_dir: Path,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        ssh_bin: str = "ssh",
        scp_bin: str = "scp",
        ready_timeout_seconds: int = 180,
        poll_interval_seconds: float = 2.0,
    ) -> None:
        self.vault = vault
        self.log_dir = log_dir
        self._transport = transport
        self.ssh_bin = ssh_bin
        self.scp_bin = scp_bin
        self.ready_timeout_seconds = ready_timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self._session_pod_ids: dict[tuple[str, str], str] = {}
        self._pod_ssh_endpoints: dict[str, tuple[str, int]] = {}
        self._pod_known_hosts: dict[str, Path] = {}

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="runpod",
            supports_usage_query=True,
            supports_session_list=True,
            supports_named_sessions=True,
            supports_gpu_selection=True,
            supports_file_transfer=True,
            supports_endpoints=True,
            supports_persistent_background_process=True,
            billing_unit="USD",
            execution_model="runtime",
            accelerators=tuple(RUNPOD_GPU_TYPE_IDS.keys()),
        )

    def _load_config(
        self, account_id: str, *, require_ssh_keypair: bool = True
    ) -> RunPodConfig:
        raw = self.vault.load_account_secret_json(account_id, "runpod")
        return validate_runpod_credentials(raw, require_ssh_keypair=require_ssh_keypair)

    async def _graphql(
        self,
        account_id: str,
        query: str,
        variables: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # Management GraphQL (whoami/list_sessions/stop_runtime) must NOT fail on historical
        # mismatched SSH keypair config so billed Pods can always be inspected & stopped (N-08).
        cfg = self._load_config(account_id, require_ssh_keypair=False)
        sanitizer = LogSanitizer([cfg.api_key])
        headers = {
            "Authorization": f"Bearer {cfg.api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(
            verify=True,
            timeout=30.0,
            transport=self._transport,
        ) as client:
            resp = await client.post(
                cfg.endpoint_url,
                headers=headers,
                json={"query": query, "variables": variables or {}},
            )
            if resp.is_error:
                clean = sanitizer.sanitize_line(resp.text)[:300]
                raise RuntimeError(f"RunPod HTTP {resp.status_code}: {clean}")
            payload = resp.json()
            if payload.get("errors"):
                clean = sanitizer.sanitize_line(str(payload["errors"]))[:300]
                raise RuntimeError(f"RunPod GraphQL error: {clean}")
            data = payload.get("data")
            if not isinstance(data, dict):
                raise RuntimeError("RunPod GraphQL response missing 'data' object")
            return data

    def _pod_tofu_known_hosts(self, pod_id: str) -> Path:
        existing = self._pod_known_hosts.get(pod_id)
        if existing is not None:
            return existing
        # Persist TOFU pin in vault_dir (0600) so trust survives Control Plane restarts
        self.vault.vault_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.vault.vault_dir, 0o700)
        safe_pod = re.sub(r"[^a-zA-Z0-9_-]", "_", pod_id)
        kh_path = self.vault.vault_dir / f"runpod-kh-{safe_pod}.known_hosts"
        if not kh_path.exists():
            fd = os.open(kh_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.close(fd)
        self._pod_known_hosts[pod_id] = kh_path
        return kh_path

    async def _wait_for_pod_ssh(
        self,
        account_id: str,
        pod_id: str,
        *,
        timeout_seconds: int | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[str, int]:
        cached = self._pod_ssh_endpoints.get(pod_id)
        if cached is not None:
            return cached

        wait_cap = (
            min(self.ready_timeout_seconds, max(1, timeout_seconds))
            if timeout_seconds is not None
            else self.ready_timeout_seconds
        )
        deadline = time.monotonic() + wait_cap
        query = (
            "query($id: String!) { "
            "pod(input: { podId: $id }) { "
            "id desiredStatus runtime { uptimeInSeconds "
            "ports { ip isIpPublic privatePort publicPort type } } "
            "} }"
        )
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError(f"Cancelled while waiting for RunPod pod '{pod_id}' SSH port")
            data = await self._graphql(account_id, query, variables={"id": pod_id})
            pod = data.get("pod") or {}
            if not pod:
                raise RuntimeError(f"RunPod pod '{pod_id}' not found")
            status = str(pod.get("desiredStatus") or "").upper()
            if status in {"EXITED", "TERMINATED"}:
                raise RuntimeError(f"RunPod pod '{pod_id}' entered terminal status '{status}'")
            ports = (pod.get("runtime") or {}).get("ports") or []
            for p in ports:
                if (
                    int(p.get("privatePort") or 0) == 22
                    and p.get("isIpPublic") is True
                    and str(p.get("type") or "").lower() == "tcp"
                ):
                    raw_ip = str(p.get("ip") or "").strip()
                    pub_port = int(p.get("publicPort") or 0)
                    # Enforce globally routable IP to prevent loopback/private SSRF & injection
                    ip_obj = ipaddress.ip_address(raw_ip)
                    if not ip_obj.is_global:
                        raise ValueError(
                            f"Refusing non-public RunPod SSH IP address: {raw_ip!r}"
                        )
                    if 1 <= pub_port <= 65535:
                        self._pod_ssh_endpoints[pod_id] = (raw_ip, pub_port)
                        return raw_ip, pub_port
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"RunPod pod '{pod_id}' did not expose public SSH port within {wait_cap}s"
                )
            sleep_for = min(self.poll_interval_seconds, remaining)
            if cancel_event is not None:
                try:
                    await asyncio.wait_for(cancel_event.wait(), timeout=sleep_for)
                    raise RuntimeError(
                        f"Cancelled while waiting for RunPod pod '{pod_id}' SSH port"
                    )
                except TimeoutError:
                    pass
            else:
                await asyncio.sleep(sleep_for)

    def _ssh_host_check_args(
        self, cfg: RunPodConfig, pod_id: str, unsealed_kh: Path | None
    ) -> list[str]:
        if unsealed_kh is not None:
            return [
                "-o",
                "GlobalKnownHostsFile=/dev/null",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                f"UserKnownHostsFile={unsealed_kh}",
            ]
        tofu_kh = self._pod_tofu_known_hosts(pod_id)
        return [
            "-o",
            "GlobalKnownHostsFile=/dev/null",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"UserKnownHostsFile={tofu_kh}",
        ]

    async def _run_pod_ssh(
        self,
        account_id: str,
        pod_id: str,
        remote_cmd: str,
        *,
        job_id: str | None = None,
        timeout_seconds: int = 120,
        cancel_event: asyncio.Event | None = None,
        extra_secrets: list[str] | None = None,
        stdin_bytes: bytes | None = None,
        capture_raw_stdout: bool = False,
    ) -> ExecResult:
        cfg = self._load_config(account_id)
        if not cfg.ssh_private_key_pem:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=(
                    "RUNPOD_EXEC_UNCONFIGURED: configure ssh_private_key_pem (and ssh_public_key) "
                    "in RunPod account credentials to enable remote script execution"
                ),
            )
        deadline = time.monotonic() + max(1, timeout_seconds)
        ip, port = await self._wait_for_pod_ssh(
            account_id,
            pod_id,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
        )
        rem_timeout = max(1, int(deadline - time.monotonic()))
        secrets_list = [cfg.api_key, cfg.ssh_private_key_pem, *(extra_secrets or [])]
        sanitizer = LogSanitizer(secrets_list)
        secret_files: dict[str, bytes] = {"id_key": cfg.ssh_private_key_pem.encode("utf-8")}
        if cfg.ssh_known_hosts is not None:
            secret_files["known_hosts"] = (cfg.ssh_known_hosts + "\n").encode("utf-8")
        async with self.vault.unseal_secret_files(account_id, secret_files) as paths:
            argv = [
                self.ssh_bin,
                "-F",
                "/dev/null",
                "-o",
                "BatchMode=yes",
                "-o",
                "IdentitiesOnly=yes",
                "-o",
                "ControlMaster=no",
                "-o",
                "ControlPath=none",
                "-o",
                "PermitLocalCommand=no",
                "-o",
                "ClearAllForwardings=yes",
                "-o",
                "ConnectTimeout=15",
                *self._ssh_host_check_args(cfg, pod_id, paths.get("known_hosts")),
                "-i",
                str(paths["id_key"]),
                "-p",
                str(port),
                f"{cfg.ssh_user}@{ip}",
                remote_cmd,
            ]
            return await run_sanitized_subprocess(
                argv,
                sanitizer=sanitizer,
                log_dir=self.log_dir,
                job_id=job_id,
                timeout_seconds=rem_timeout,
                cancel_event=cancel_event,
                stdin_bytes=stdin_bytes,
                capture_raw_stdout=capture_raw_stdout,
            )

    async def whoami(self, account_id: str) -> WhoamiInfo:
        data = await self._graphql(account_id, "query { myself { id email } }")
        me = data.get("myself") or {}
        return WhoamiInfo(
            provider="runpod",
            email=me.get("email"),
            expires_in=None,
            raw=str(me.get("id") or ""),
        )

    async def get_usage(self, account_id: str) -> UsageInfo:
        data = await self._graphql(
            account_id,
            "query { myself { clientBalance currentSpendPerHr pods { id desiredStatus } } }",
        )
        me = data.get("myself") or {}
        pods = me.get("pods") or []
        active = sum(1 for p in pods if str(p.get("desiredStatus", "")).upper() == "RUNNING")
        return UsageInfo(
            cu_balance=float(me.get("clientBalance") or 0.0),
            usage_rate_per_hr=float(me.get("currentSpendPerHr") or 0.0),
            active_assignments=active,
            raw=f"runpod_balance_usd={me.get('clientBalance', 0.0)}",
            billing_unit="USD",
        )

    async def list_sessions(self, account_id: str) -> list[RemoteSession]:
        data = await self._graphql(
            account_id,
            "query { myself { pods { id name desiredStatus machine { gpuDisplayName } } } }",
        )
        myself = data.get("myself")
        if not isinstance(myself, dict) or "pods" not in myself:
            raise RuntimeError("RunPod list_sessions payload missing 'myself.pods'")
        pods = myself["pods"]
        if not isinstance(pods, list):
            raise RuntimeError("RunPod list_sessions payload 'myself.pods' is not an array")
        sessions: list[RemoteSession] = []
        for pod in pods:
            if not isinstance(pod, dict):
                raise RuntimeError("RunPod list_sessions entry is not an object")
            if str(pod.get("desiredStatus", "")).upper() == "TERMINATED":
                continue
            raw_id = pod.get("id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise RuntimeError(f"RunPod non-terminal pod missing valid string id: {raw_id!r}")
            gpu_name = str((pod.get("machine") or {}).get("gpuDisplayName") or "GPU")
            sessions.append(
                RemoteSession(
                    local_name=pod.get("name"),
                    endpoint_id=raw_id.strip(),
                    hardware=gpu_name,
                    shape=str(pod.get("desiredStatus") or "RUNNING"),
                )
            )
        return sessions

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
            raise PreCreateValidationError("Cancelled before RunPod pod creation")
        gpu_type_id = RUNPOD_GPU_TYPE_IDS.get(accelerator.upper())
        if gpu_type_id is None:
            raise PreCreateValidationError(f"Unsupported RunPod accelerator: {accelerator}")
        try:
            cfg = self._load_config(account_id)
            safe_session = _validate_session_name(session_name)
        except Exception as exc:
            raise PreCreateValidationError(str(exc)) from exc
        # Fail closed BEFORE creating any billed Pod if SSH execution keys are absent (P1-03/16)
        if not cfg.ssh_private_key_pem or not cfg.ssh_public_key:
            raise PreCreateValidationError(
                "RUNPOD_EXEC_UNCONFIGURED: RunPod account is missing ssh_private_key_pem/"
                "ssh_public_key; refusing to allocate a billed Pod that cannot execute scripts"
            )
        env_list: list[dict[str, str]] = [
            {"key": "PUBLIC_KEY", "value": cfg.ssh_public_key}
        ]

        mutation = """
        mutation($input: PodFindAndDeployOnDemandInput!) {
          podFindAndDeployOnDemand(input: $input) {
            id
            name
          }
        }
        """
        pod_input: dict[str, Any] = {
            "cloudType": cfg.cloud_type,
            "gpuCount": 1,
            "volumeInGb": 20,
            "containerDiskInGb": 20,
            "gpuTypeId": gpu_type_id,
            "name": safe_session,
            "imageName": cfg.default_image,
            "startSsh": True,
            "ports": "22/tcp",
        }
        if env_list:
            pod_input["env"] = env_list

        data = await self._graphql(account_id, mutation, variables={"input": pod_input})
        pod = data.get("podFindAndDeployOnDemand") or {}
        pod_id = str(pod.get("id") or "")
        if not pod_id:
            raise RuntimeError("RunPod podFindAndDeployOnDemand returned empty pod id")
        self._session_pod_ids[(account_id, safe_session)] = pod_id
        return pod_id

    async def upload(
        self,
        account_id: str,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        job_id: str,
        timeout_seconds: int = 180,
        cancel_event: asyncio.Event | None = None,
        _allow_exec_dir: bool = False,
    ) -> ExecResult:
        cfg = self._load_config(account_id)
        if not cfg.ssh_private_key_pem:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=(
                    "RUNPOD_EXEC_UNCONFIGURED: configure ssh_private_key_pem in RunPod "
                    "account credentials to enable file upload"
                ),
            )
        deadline = time.monotonic() + max(1, timeout_seconds)
        safe_session = _validate_session_name(session_name)
        pod_id = self._session_pod_ids.get((account_id, safe_session), safe_session)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        target_remote = _map_remote_path(
            session_dir, remote_path, allow_exec_dir=_allow_exec_dir
        )
        parent_remote = target_remote.rsplit("/", 1)[0]
        mkdir_cmd = f"mkdir -p {shlex.quote(parent_remote)}"
        if _allow_exec_dir:
            mkdir_cmd += f" && chmod 700 {shlex.quote(parent_remote)}"
        mk_res = await self._run_pod_ssh(
            account_id,
            pod_id,
            mkdir_cmd,
            job_id=job_id,
            timeout_seconds=max(1, int(deadline - time.monotonic())),
            cancel_event=cancel_event,
        )
        if mk_res.returncode != 0:
            return mk_res

        ip, port = await self._wait_for_pod_ssh(
            account_id,
            pod_id,
            timeout_seconds=max(1, int(deadline - time.monotonic())),
            cancel_event=cancel_event,
        )
        sanitizer = LogSanitizer([cfg.api_key, cfg.ssh_private_key_pem])
        secret_files: dict[str, bytes] = {"id_key": cfg.ssh_private_key_pem.encode("utf-8")}
        if cfg.ssh_known_hosts is not None:
            secret_files["known_hosts"] = (cfg.ssh_known_hosts + "\n").encode("utf-8")
        async with self.vault.unseal_secret_files(account_id, secret_files) as paths:
            argv = [
                self.scp_bin,
                "-B",
                "-F",
                "/dev/null",
                "-o",
                "IdentitiesOnly=yes",
                "-o",
                "ControlMaster=no",
                "-o",
                "ControlPath=none",
                "-o",
                "PermitLocalCommand=no",
                "-o",
                "ClearAllForwardings=yes",
                "-o",
                "ConnectTimeout=15",
                *self._ssh_host_check_args(cfg, pod_id, paths.get("known_hosts")),
                "-i",
                str(paths["id_key"]),
                "-P",
                str(port),
                "--",
                str(local_path),
                f"{cfg.ssh_user}@{_scp_host(ip)}:{target_remote}",
            ]
            return await run_sanitized_subprocess(
                argv,
                sanitizer=sanitizer,
                log_dir=self.log_dir,
                job_id=job_id,
                timeout_seconds=max(1, int(deadline - time.monotonic())),
                cancel_event=cancel_event,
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
        cfg = self._load_config(account_id)
        if not cfg.ssh_private_key_pem:
            msg = (
                "RUNPOD_EXEC_UNCONFIGURED: configure ssh_private_key_pem (and ssh_public_key) "
                "in RunPod account credentials to execute scripts on RunPod pods"
            )
            self.log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(self.log_dir, 0o700)
            fd = os.open(
                self.log_dir / f"{job_id}.log",
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                0o600,
            )
            with os.fdopen(fd, "a", encoding="utf-8") as fp:
                fp.write(f"[stderr] {msg}\n")
            return ExecResult(returncode=1, stdout="", stderr=msg)

        deadline = time.monotonic() + max(1, timeout_seconds)
        inv_id = secrets.token_hex(6)
        remote_script_rel = f".gb_exec/run-{inv_id}.py"
        up = await self.upload(
            account_id,
            session_name,
            local_script,
            remote_script_rel,
            job_id=job_id,
            timeout_seconds=max(1, int(deadline - time.monotonic())),
            cancel_event=cancel_event,
            _allow_exec_dir=True,
        )
        if up.returncode != 0:
            return up

        safe_session = _validate_session_name(session_name)
        pod_id = self._session_pod_ids.get((account_id, safe_session), safe_session)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        remote_script_abs = f"{session_dir}/{remote_script_rel}"
        remote_cmd, env_stdin, secret_vals = build_stdin_env_runner_cmd(
            session_dir=session_dir,
            remote_script_abs=remote_script_abs,
            python_bin=cfg.python_bin,
            env_vars=env_vars,
        )
        return await self._run_pod_ssh(
            account_id,
            pod_id,
            remote_cmd,
            job_id=job_id,
            timeout_seconds=max(1, int(deadline - time.monotonic())),
            cancel_event=cancel_event,
            extra_secrets=secret_vals,
            stdin_bytes=env_stdin,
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
        cfg = self._load_config(account_id)
        if not cfg.ssh_private_key_pem:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=(
                    "RUNPOD_EXEC_UNCONFIGURED: configure ssh_private_key_pem in RunPod "
                    "account credentials to enable artifact download"
                ),
            )
        safe_session = _validate_session_name(session_name)
        pod_id = self._session_pod_ids.get((account_id, safe_session), safe_session)
        session_dir = f"{cfg.remote_root}/{safe_session}"
        src_remote = _map_remote_path(session_dir, remote_path)
        if max_bytes is not None:
            sz_res = await self._run_pod_ssh(
                account_id,
                pod_id,
                remote_file_size_check_cmd(src_remote),
                job_id=job_id,
                timeout_seconds=30,
                capture_raw_stdout=True,
            )
            if sz_res.returncode != 0:
                return sz_res
            remote_size = parse_remote_byte_size(sz_res.stdout)
            if remote_size is None:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=f"REMOTE_SIZE_CHECK_FAILED: unable to parse size for {remote_path}",
                )
            if remote_size > max_bytes:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=(
                        f"ARTIFACT_TOO_LARGE: remote file ({remote_size} bytes) "
                        f"exceeds max_bytes={max_bytes}"
                    ),
                )
        local_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

        ip, port = await self._wait_for_pod_ssh(account_id, pod_id)
        sanitizer = LogSanitizer([cfg.api_key, cfg.ssh_private_key_pem])
        secret_files: dict[str, bytes] = {"id_key": cfg.ssh_private_key_pem.encode("utf-8")}
        if cfg.ssh_known_hosts is not None:
            secret_files["known_hosts"] = (cfg.ssh_known_hosts + "\n").encode("utf-8")
        async with self.vault.unseal_secret_files(account_id, secret_files) as paths:
            argv = [
                self.scp_bin,
                "-B",
                "-F",
                "/dev/null",
                "-o",
                "IdentitiesOnly=yes",
                "-o",
                "ControlMaster=no",
                "-o",
                "ControlPath=none",
                "-o",
                "PermitLocalCommand=no",
                "-o",
                "ClearAllForwardings=yes",
                "-o",
                "ConnectTimeout=15",
                *self._ssh_host_check_args(cfg, pod_id, paths.get("known_hosts")),
                "-i",
                str(paths["id_key"]),
                "-P",
                str(port),
                "--",
                f"{cfg.ssh_user}@{_scp_host(ip)}:{src_remote}",
                str(local_path),
            ]
            res = await run_sanitized_subprocess(
                argv,
                sanitizer=sanitizer,
                log_dir=self.log_dir,
                job_id=job_id,
                timeout_seconds=180,
            )
            oversized = await asyncio.to_thread(
                enforce_local_file_max_bytes, local_path, max_bytes
            )
            if oversized is not None:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=(
                        f"ARTIFACT_TOO_LARGE: downloaded file ({oversized} bytes) "
                        f"exceeds max_bytes={max_bytes}"
                    ),
                )
            return res

    async def stop_runtime(
        self,
        account_id: str,
        session_or_endpoint: str,
        *,
        job_id: str | None = None,
    ) -> ExecResult:
        pod_id = self._session_pod_ids.get(
            (account_id, session_or_endpoint), session_or_endpoint
        )
        # Terminate first; preserve TOFU host-key pin and mappings until termination succeeds
        already_gone = False
        try:
            await self._graphql(
                account_id,
                "mutation($input: PodTerminateInput!) { podTerminate(input: $input) }",
                variables={"input": {"podId": pod_id}},
            )
        except Exception:
            # Verify via authoritative list_sessions whether pod was already terminated (P1-4)
            try:
                sessions = await self.list_sessions(account_id)
            except Exception:
                sessions = None
            if sessions is not None and not any(
                s.endpoint_id == pod_id or s.local_name == session_or_endpoint
                for s in sessions
            ):
                already_gone = True
            else:
                raise
        for key in [
            k for k, v in self._session_pod_ids.items() if k[0] == account_id and v == pod_id
        ]:
            self._session_pod_ids.pop(key, None)
        self._pod_ssh_endpoints.pop(pod_id, None)
        kh = self._pod_known_hosts.pop(pod_id, None)
        if kh is None:
            safe_pod = re.sub(r"[^a-zA-Z0-9_-]", "_", pod_id)
            candidate = self.vault.vault_dir / f"runpod-kh-{safe_pod}.known_hosts"
            if candidate.exists():
                kh = candidate
        if kh is not None:
            kh.unlink(missing_ok=True)
        prefix = "already_terminated" if already_gone else "terminated"
        return ExecResult(returncode=0, stdout=f"{prefix}:{pod_id}", stderr="")

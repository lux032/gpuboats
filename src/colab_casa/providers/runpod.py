"""RunPod on-demand GPU ComputeProvider over strict HTTPS GraphQL API."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from colab_casa.providers.base import (
    ExecResult,
    ProviderCapabilities,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
)
from colab_casa.security import CredentialVault, LogSanitizer

DEFAULT_RUNPOD_ENDPOINT = "https://api.runpod.io/graphql"
ALLOWED_RUNPOD_HOSTS = frozenset({"api.runpod.io"})
DEFAULT_RUNPOD_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"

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


def validate_runpod_credentials(raw: dict[str, Any]) -> RunPodConfig:
    """Validate RunPod credentials and enforce HTTPS-only endpoint."""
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
    if cloud_type not in {"COMMUNITY", "SECURE", "ALL"}:
        raise ValueError("RunPod cloud_type must be COMMUNITY, SECURE, or ALL")
    if not default_image:
        raise ValueError("RunPod default_image cannot be empty")

    return RunPodConfig(
        api_key=api_key,
        endpoint_url=endpoint_url,
        default_image=default_image,
        cloud_type=cloud_type,
    )


class RunPodProvider:
    """ComputeProvider backed by RunPod's HTTPS GraphQL API."""

    def __init__(
        self,
        vault: CredentialVault,
        log_dir: Path,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.vault = vault
        self.log_dir = log_dir
        self._transport = transport
        self._session_pod_ids: dict[tuple[str, str], str] = {}

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="runpod",
            supports_usage_query=True,
            supports_session_list=True,
            supports_named_sessions=True,
            supports_gpu_selection=True,
            supports_file_transfer=False,
            accelerators=tuple(RUNPOD_GPU_TYPE_IDS.keys()),
        )

    def _load_config(self, account_id: str) -> RunPodConfig:
        raw = self.vault.load_account_secret_json(account_id, "runpod")
        return validate_runpod_credentials(raw)

    async def _graphql(
        self,
        account_id: str,
        query: str,
        variables: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = self._load_config(account_id)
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

    async def whoami(self, account_id: str) -> WhoamiInfo:
        data = await self._graphql(
            account_id,
            "query { myself { id email } }",
        )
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
        )

    async def list_sessions(self, account_id: str) -> list[RemoteSession]:
        data = await self._graphql(
            account_id,
            "query { myself { pods { id name desiredStatus machine { gpuDisplayName } } } }",
        )
        pods = (data.get("myself") or {}).get("pods") or []
        sessions: list[RemoteSession] = []
        for pod in pods:
            if str(pod.get("desiredStatus", "")).upper() == "TERMINATED":
                continue
            gpu_name = str((pod.get("machine") or {}).get("gpuDisplayName") or "GPU")
            sessions.append(
                RemoteSession(
                    local_name=pod.get("name"),
                    endpoint_id=str(pod["id"]),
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
    ) -> str:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Cancelled before RunPod pod creation")
        gpu_type_id = RUNPOD_GPU_TYPE_IDS.get(accelerator.upper())
        if gpu_type_id is None:
            raise ValueError(f"Unsupported RunPod accelerator: {accelerator}")
        cfg = self._load_config(account_id)
        mutation = """
        mutation($input: PodFindAndDeployOnDemandInput!) {
          podFindAndDeployOnDemand(input: $input) {
            id
            name
          }
        }
        """
        data = await self._graphql(
            account_id,
            mutation,
            variables={
                "input": {
                    "cloudType": cfg.cloud_type,
                    "gpuCount": 1,
                    "volumeInGb": 20,
                    "containerDiskInGb": 20,
                    "gpuTypeId": gpu_type_id,
                    "name": session_name,
                    "imageName": cfg.default_image,
                    "startSsh": True,
                }
            },
        )
        pod = data.get("podFindAndDeployOnDemand") or {}
        pod_id = str(pod.get("id") or "")
        if not pod_id:
            raise RuntimeError("RunPod podFindAndDeployOnDemand returned empty pod id")
        self._session_pod_ids[(account_id, session_name)] = pod_id
        return pod_id

    async def upload(
        self,
        account_id: str,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        job_id: str,
    ) -> ExecResult:
        return ExecResult(
            returncode=1,
            stdout="",
            stderr=(
                "RunPod direct file upload requires S3/R2 artifact_backend or SSH-paired pod; "
                "configure COLAB_CASA_ARTIFACT_BACKEND=s3"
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
        pod_id = self._session_pod_ids.get((account_id, session_name), session_name)
        data = await self._graphql(
            account_id,
            (
                "query($id: String!) { "
                "pod(input: { podId: $id }) { id desiredStatus runtime { uptimeInSeconds } } "
                "}"
            ),
            variables={"id": pod_id},
        )
        pod = data.get("pod") or {}
        if not pod:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=f"RunPod pod '{pod_id}' not found",
            )
        self.log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        msg = (
            f"RUNPOD_EXEC_UNCONFIGURED: pod={pod_id} (status={pod.get('desiredStatus')}) "
            "provisioned, but direct script execution over GraphQL is unsupported; "
            "configure an SSH-paired RunPod account or S3-backed container entrypoint."
        )
        with (self.log_dir / f"{job_id}.log").open("a", encoding="utf-8") as fp:
            fp.write(f"[stderr] {msg}\n")
        return ExecResult(returncode=1, stdout="", stderr=msg)

    async def download(
        self,
        account_id: str,
        session_name: str,
        remote_path: str,
        local_path: Path,
        *,
        job_id: str,
    ) -> ExecResult:
        return ExecResult(
            returncode=1,
            stdout="",
            stderr="RunPod direct artifact download is unsupported; use S3/R2 artifact_backend",
        )

    async def stop_runtime(
        self,
        account_id: str,
        session_or_endpoint: str,
        *,
        job_id: str | None = None,
    ) -> ExecResult:
        pod_id = self._session_pod_ids.pop(
            (account_id, session_or_endpoint), session_or_endpoint
        )
        await self._graphql(
            account_id,
            "mutation($input: PodTerminateInput!) { podTerminate(input: $input) }",
            variables={"input": {"podId": pod_id}},
        )
        return ExecResult(returncode=0, stdout=f"terminated:{pod_id}", stderr="")

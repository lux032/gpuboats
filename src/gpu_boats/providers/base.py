"""ComputeProvider protocol and capability descriptors."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    name: str
    supports_usage_query: bool = True
    supports_session_list: bool = True
    supports_named_sessions: bool = True
    supports_gpu_selection: bool = True
    supports_file_transfer: bool = True
    supports_endpoints: bool = False
    supports_persistent_background_process: bool = False
    supports_high_mem: bool = False
    billing_unit: str = "CU"  # CU | CNY | USD | FREE_QUOTA | SELF_HOSTED
    execution_model: str = "runtime"  # runtime | batch_kernel
    accelerators: tuple[str, ...] = ("CPU", "T4", "L4", "G4", "A100", "H100")


@dataclass(frozen=True, slots=True)
class WhoamiInfo:
    provider: str
    email: str | None
    expires_in: str | None
    raw: str


@dataclass(frozen=True, slots=True)
class UsageInfo:
    cu_balance: float
    usage_rate_per_hr: float
    active_assignments: int
    raw: str
    billing_unit: str = "CU"
    voucher_balance: float | None = None


@dataclass(frozen=True, slots=True)
class RemoteSession:
    local_name: str | None  # None when CLI prints "[?]" (unknown/untracked)
    endpoint_id: str  # e.g. "m-s-ass1a3-25ibnpif2rjfv"
    hardware: str
    shape: str


@dataclass(frozen=True, slots=True)
class ExecResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    cancelled: bool = False


class PreCreateValidationError(ValueError, RuntimeError):
    """Raised when local config/credential validation fails BEFORE any remote create call
    is dispatched (zero remote GPU created; must not permanently freeze account, P1-03)."""


class CreateRolledBackError(RuntimeError):
    """Raised when a post-create step failed AND the provider explicitly confirmed remote
    termination + absence (zero remote GPU left; safe to mark runtime stopped, P1-03)."""


class ProviderCapacityError(RuntimeError):
    """Raised ONLY when the provider explicitly denied allocation due to transient GPU
    capacity/availability or per-accelerator entitlement rejection and confirmed that no
    remote runtime was created."""

    def __init__(
        self,
        message: str,
        *,
        confirmed_no_runtime: bool = True,
        entitlement_rejected: bool = False,
    ) -> None:
        super().__init__(message)
        self.confirmed_no_runtime = confirmed_no_runtime
        self.entitlement_rejected = entitlement_rejected


class ProviderAbuseGuardError(RuntimeError):
    """Raised when the provider signals a fatal anti-abuse block, rapid-503 circuit trip,
    or HTTP 412 slot-cap rejection where retrying would risk account suspension."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "outcome_5",
        confirmed_no_runtime: bool = True,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.confirmed_no_runtime = confirmed_no_runtime


class ProviderRateLimitError(RuntimeError):
    """Raised before dispatching a remote allocation when per-account assign limits are met."""

    def __init__(
        self,
        message: str,
        *,
        account_id: str,
        reason: str = "limit_1h",
        count_1h: int = 0,
        limit_1h: int = 10,
        count_24h: int = 0,
        limit_24h: int = 40,
        next_available_at_ms: int | None = None,
        retry_after_seconds: int = 60,
        confirmed_no_runtime: bool = True,
    ) -> None:
        super().__init__(message)
        self.account_id = account_id
        self.reason = reason
        self.count_1h = count_1h
        self.limit_1h = limit_1h
        self.count_24h = count_24h
        self.limit_24h = limit_24h
        self.next_available_at_ms = next_available_at_ms
        self.retry_after_seconds = max(1, int(retry_after_seconds))
        self.confirmed_no_runtime = confirmed_no_runtime


class ComputeProvider(Protocol):
    def capabilities(self) -> ProviderCapabilities: ...

    async def whoami(self, account_id: str) -> WhoamiInfo: ...

    async def get_usage(self, account_id: str) -> UsageInfo: ...

    async def list_sessions(self, account_id: str) -> list[RemoteSession]: ...

    async def create_runtime(
        self,
        account_id: str,
        session_name: str,
        accelerator: str,
        *,
        job_id: str,
        cancel_event: asyncio.Event | None = None,
    ) -> str:
        """Provision runtime and return provider_runtime_id (e.g., m-s-...)."""
        ...

    async def upload(
        self,
        account_id: str,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        job_id: str,
    ) -> ExecResult: ...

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
    ) -> ExecResult: ...

    async def download(
        self,
        account_id: str,
        session_name: str,
        remote_path: str,
        local_path: Path,
        *,
        job_id: str,
        max_bytes: int | None = None,
    ) -> ExecResult: ...

    async def stop_runtime(
        self,
        account_id: str,
        session_or_endpoint: str,
        *,
        job_id: str | None = None,
    ) -> ExecResult: ...

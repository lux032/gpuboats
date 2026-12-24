"""ComputeProvider implementations and multi-provider registry."""

from gpu_boats.providers.autodl import AutoDLProvider, validate_autodl_credentials
from gpu_boats.providers.base import (
    ComputeProvider,
    CreateRolledBackError,
    ExecResult,
    PreCreateValidationError,
    ProviderAbuseGuardError,
    ProviderCapabilities,
    ProviderCapacityError,
    ProviderRateLimitError,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
)
from gpu_boats.providers.colab import ColabProvider
from gpu_boats.providers.compshare import CompShareProvider, validate_compshare_credentials
from gpu_boats.providers.kaggle import KaggleProvider, validate_kaggle_credentials
from gpu_boats.providers.mock import MockIsolatedProvider, MockProvider
from gpu_boats.providers.modal_provider import ModalProvider, validate_modal_credentials
from gpu_boats.providers.registry import ProviderNotFoundError, ProviderRegistry
from gpu_boats.providers.runpod import (
    RunPodProvider,
    ensure_runpod_ssh_keypair,
    validate_runpod_credentials,
)
from gpu_boats.providers.ssh import SSHProvider, validate_ssh_credentials

__all__ = [
    "AutoDLProvider",
    "ColabProvider",
    "CompShareProvider",
    "ComputeProvider",
    "CreateRolledBackError",
    "ExecResult",
    "KaggleProvider",
    "MockIsolatedProvider",
    "MockProvider",
    "ModalProvider",
    "PreCreateValidationError",
    "ProviderAbuseGuardError",
    "ProviderCapabilities",
    "ProviderCapacityError",
    "ProviderNotFoundError",
    "ProviderRateLimitError",
    "ProviderRegistry",
    "RemoteSession",
    "RunPodProvider",
    "SSHProvider",
    "UsageInfo",
    "WhoamiInfo",
    "ensure_runpod_ssh_keypair",
    "validate_autodl_credentials",
    "validate_compshare_credentials",
    "validate_kaggle_credentials",
    "validate_modal_credentials",
    "validate_runpod_credentials",
    "validate_ssh_credentials",
]

"""ComputeProvider implementations and multi-provider registry."""

from colab_casa.providers.autodl import AutoDLProvider, validate_autodl_credentials
from colab_casa.providers.base import (
    ComputeProvider,
    ExecResult,
    ProviderCapabilities,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
)
from colab_casa.providers.colab import ColabProvider
from colab_casa.providers.compshare import CompShareProvider, validate_compshare_credentials
from colab_casa.providers.kaggle import KaggleProvider, validate_kaggle_credentials
from colab_casa.providers.mock import MockProvider
from colab_casa.providers.modal_provider import ModalProvider, validate_modal_credentials
from colab_casa.providers.registry import ProviderNotFoundError, ProviderRegistry
from colab_casa.providers.runpod import RunPodProvider, validate_runpod_credentials
from colab_casa.providers.ssh import SSHProvider, validate_ssh_credentials

__all__ = [
    "AutoDLProvider",
    "ColabProvider",
    "CompShareProvider",
    "ComputeProvider",
    "ExecResult",
    "KaggleProvider",
    "MockProvider",
    "ModalProvider",
    "ProviderCapabilities",
    "ProviderNotFoundError",
    "ProviderRegistry",
    "RemoteSession",
    "RunPodProvider",
    "SSHProvider",
    "UsageInfo",
    "WhoamiInfo",
    "validate_autodl_credentials",
    "validate_compshare_credentials",
    "validate_kaggle_credentials",
    "validate_modal_credentials",
    "validate_runpod_credentials",
    "validate_ssh_credentials",
]

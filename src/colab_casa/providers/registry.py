"""Multi-provider registry routing compute operations by account.provider."""

from __future__ import annotations

from colab_casa.providers.base import ComputeProvider, ProviderCapabilities


class ProviderNotFoundError(KeyError):
    """Raised when an account references a provider that is not registered."""


class ProviderRegistry:
    """Registry of active ComputeProvider instances keyed by provider name."""

    def __init__(self, providers: dict[str, ComputeProvider] | None = None) -> None:
        self._providers: dict[str, ComputeProvider] = dict(providers or {})

    def register(self, name: str, provider: ComputeProvider) -> None:
        self._providers[name] = provider

    def get(self, name: str) -> ComputeProvider:
        provider = self._providers.get(name)
        if provider is None:
            raise ProviderNotFoundError(f"Compute provider '{name}' is not registered")
        return provider

    def has(self, name: str) -> bool:
        return name in self._providers

    def names(self) -> list[str]:
        return list(self._providers.keys())

    def list_capabilities(self) -> list[ProviderCapabilities]:
        return [p.capabilities() for p in self._providers.values()]

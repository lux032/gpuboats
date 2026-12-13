"""ASGI application factory and single-writer Control Plane lifespan."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from colab_casa.api import router, service_error_handler
from colab_casa.config import Settings
from colab_casa.endpoints import EndpointManager
from colab_casa.object_store import build_artifact_store
from colab_casa.providers import (
    ColabProvider,
    ComputeProvider,
    MockProvider,
    ProviderRegistry,
    RunPodProvider,
    SSHProvider,
)
from colab_casa.scheduler import Scheduler
from colab_casa.security import AuthCrypto, CredentialVault, SingleInstanceLock
from colab_casa.services import ControlPlaneServices, ServiceError
from colab_casa.storage import Storage
from colab_casa.templates import TemplateRegistry
from colab_casa.webhooks import WebhookDispatcher


def create_app(
    settings: Settings | None = None,
    *,
    provider: ComputeProvider | None = None,
    providers: ProviderRegistry | None = None,
    start_scheduler: bool = True,
) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncGenerator[None]:
        lock = SingleInstanceLock(cfg.lock_file_path)
        lock.acquire()

        vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)
        vault.cleanup_stale_run_dirs()

        storage = Storage(cfg.db_path)
        await storage.open()

        if cfg.bootstrap_api_key:
            key_hash = AuthCrypto.hash_api_key(cfg.bootstrap_api_key)
            # Check all keys including revoked so a revoked bootstrap key is never resurrected
            existing = await storage.find_any_api_key_by_hash(key_hash)
            if existing is None:
                await storage.create_api_key(
                    name="bootstrap-admin",
                    key_prefix=cfg.bootstrap_api_key[:11],
                    key_hash=key_hash,
                    scopes=["admin"],
                )

        registry: ProviderRegistry
        if providers is not None:
            registry = providers
        elif provider is not None:
            registry = ProviderRegistry()
            registry.register(provider.capabilities().name, provider)
            if cfg.provider_mode == "mock" and not registry.has("colab"):
                registry.register("colab", provider)
            if not registry.has("ssh"):
                registry.register("ssh", SSHProvider(vault, cfg.log_dir))
            if not registry.has("runpod"):
                registry.register("runpod", RunPodProvider(vault, cfg.log_dir))
        else:
            registry = ProviderRegistry()
            if cfg.provider_mode == "mock":
                mock_prov = MockProvider(cfg.log_dir)
                registry.register("mock", mock_prov)
                registry.register("colab", mock_prov)
            else:
                registry.register(
                    "colab", ColabProvider(vault, cfg.log_dir, colab_bin=cfg.colab_bin)
                )
            registry.register("ssh", SSHProvider(vault, cfg.log_dir))
            registry.register("runpod", RunPodProvider(vault, cfg.log_dir))

        templates = TemplateRegistry(cfg.templates_dir)
        templates.reload()

        artifact_store = build_artifact_store(cfg)
        webhooks = WebhookDispatcher(cfg, storage, vault)
        endpoints = EndpointManager(cfg, storage, registry)
        scheduler = Scheduler(
            cfg,
            storage,
            registry,
            artifact_store=artifact_store,
            webhooks=webhooks,
            endpoints=endpoints,
        )
        services = ControlPlaneServices(
            cfg,
            storage,
            registry,
            scheduler,
            templates,
            artifact_store=artifact_store,
            vault=vault,
            webhooks=webhooks,
            endpoints=endpoints,
        )

        fastapi_app.state.settings = cfg
        fastapi_app.state.storage = storage
        fastapi_app.state.scheduler = scheduler
        fastapi_app.state.services = services
        fastapi_app.state.vault = vault

        if start_scheduler:
            await scheduler.start()
        try:
            yield
        finally:
            if start_scheduler:
                await scheduler.stop()
            await storage.close()
            lock.release()

    fastapi_app = FastAPI(title="Colab.casa Control Plane", version="0.1.0", lifespan=lifespan)
    fastapi_app.add_exception_handler(ServiceError, service_error_handler)
    fastapi_app.include_router(router)

    web_dist = Path(__file__).resolve().parent.parent.parent / "web" / "dist"
    if not web_dist.is_dir():
        web_dist = Path(__file__).resolve().parent / "_bundled_web"
    if web_dist.is_dir():
        fastapi_app.mount("/", StaticFiles(directory=str(web_dist), html=True), name="web")
    return fastapi_app


app = create_app()

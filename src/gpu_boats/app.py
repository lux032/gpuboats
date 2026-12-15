"""ASGI application factory and single-writer Control Plane lifespan."""

from __future__ import annotations

import importlib.metadata
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles

from gpu_boats.api import request_validation_error_handler, router, service_error_handler
from gpu_boats.config import Settings
from gpu_boats.endpoints import EndpointManager
from gpu_boats.object_store import build_artifact_store
from gpu_boats.providers import (
    AutoDLProvider,
    ColabProvider,
    CompShareProvider,
    ComputeProvider,
    KaggleProvider,
    MockIsolatedProvider,
    MockProvider,
    ModalProvider,
    ProviderRegistry,
    RunPodProvider,
    SSHProvider,
)
from gpu_boats.scheduler import Scheduler
from gpu_boats.security import AuthCrypto, CredentialVault, SingleInstanceLock
from gpu_boats.services import ControlPlaneServices, ServiceError
from gpu_boats.storage import Storage
from gpu_boats.templates import TemplateRegistry
from gpu_boats.webhooks import WebhookDispatcher


def _app_version() -> str:
    try:
        return importlib.metadata.version("gpu-boats")
    except importlib.metadata.PackageNotFoundError:
        return "0.2.1"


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

        storage = Storage(cfg.db_path)
        services: ControlPlaneServices | None = None
        scheduler: Scheduler | None = None
        scheduler_started = False
        try:
            vault = CredentialVault(cfg.vault_dir, cfg.master_key_path, cfg.run_root)
            vault.cleanup_stale_run_dirs()

            await storage.open()
            installation_id = await storage.get_or_create_installation_id()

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

            def _register_builtin_cloud_providers(reg: ProviderRegistry) -> None:
                is_mock_mode = cfg.provider_mode == "mock"

                def _maybe_isolate(prov_obj: ComputeProvider) -> ComputeProvider:
                    return MockIsolatedProvider(prov_obj) if is_mock_mode else prov_obj

                if not reg.has("ssh"):
                    reg.register("ssh", _maybe_isolate(SSHProvider(vault, cfg.log_dir)))
                if not reg.has("runpod"):
                    reg.register("runpod", _maybe_isolate(RunPodProvider(vault, cfg.log_dir)))
                if not reg.has("autodl"):
                    reg.register(
                        "autodl",
                        _maybe_isolate(
                            AutoDLProvider(vault, cfg.log_dir, installation_id=installation_id)
                        ),
                    )
                if not reg.has("compshare"):
                    reg.register(
                        "compshare",
                        _maybe_isolate(
                            CompShareProvider(
                                vault,
                                cfg.log_dir,
                                compshare_bin=cfg.compshare_bin,
                                installation_id=installation_id,
                            )
                        ),
                    )
                if not reg.has("kaggle"):
                    kaggle_prov = KaggleProvider(
                        vault,
                        cfg.log_dir,
                        cfg.staging_dir,
                        kaggle_bin=cfg.kaggle_bin,
                        installation_id=installation_id,
                    )
                    kaggle_prov.cleanup_stale_staging_dirs()
                    reg.register("kaggle", _maybe_isolate(kaggle_prov))
                if not reg.has("modal"):
                    reg.register(
                        "modal",
                        _maybe_isolate(
                            ModalProvider(
                                vault,
                                cfg.log_dir,
                                modal_python_bin=cfg.modal_python_bin,
                                installation_id=installation_id,
                            )
                        ),
                    )

            registry: ProviderRegistry
            if providers is not None:
                registry = providers
            elif provider is not None:
                registry = ProviderRegistry()
                registry.register(provider.capabilities().name, provider)
                if cfg.provider_mode == "mock" and not registry.has("colab"):
                    registry.register("colab", provider)
                _register_builtin_cloud_providers(registry)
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
                _register_builtin_cloud_providers(registry)

            templates = TemplateRegistry(cfg.templates_dir)
            templates.reload()

            artifact_store = build_artifact_store(cfg)
            webhooks = WebhookDispatcher(cfg, storage, vault)
            endpoints = EndpointManager(
                cfg,
                storage,
                registry,
                on_state_change=lambda ep: webhooks.dispatch_endpoint_event(
                    ep, "endpoint.state_changed"
                ),
            )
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
            await services.ensure_auth_bootstrap()

            fastapi_app.state.settings = cfg
            fastapi_app.state.storage = storage
            fastapi_app.state.scheduler = scheduler
            fastapi_app.state.services = services
            fastapi_app.state.vault = vault

            if start_scheduler:
                await scheduler.start()
                scheduler_started = True
            yield
        finally:
            if scheduler_started and scheduler is not None:
                await scheduler.stop()
            if services is not None:
                services.shutdown_auth_resources()
            await storage.close()
            lock.release()

    fastapi_app = FastAPI(
        title="GPU.Boats Control Plane", version=_app_version(), lifespan=lifespan
    )
    fastapi_app.add_exception_handler(ServiceError, service_error_handler)
    fastapi_app.add_exception_handler(RequestValidationError, request_validation_error_handler)
    fastapi_app.include_router(router)

    web_dist = Path(__file__).resolve().parent.parent.parent / "web" / "dist"
    if not web_dist.is_dir():
        web_dist = Path(__file__).resolve().parent / "_bundled_web"
    if web_dist.is_dir():
        fastapi_app.mount("/", StaticFiles(directory=str(web_dist), html=True), name="web")
    return fastapi_app


app = create_app()

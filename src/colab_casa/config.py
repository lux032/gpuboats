"""Application configuration via environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_templates_dir() -> Path:
    repo_tpl = Path(__file__).resolve().parent.parent.parent / "templates"
    if repo_tpl.is_dir():
        return repo_tpl
    bundled = Path(__file__).resolve().parent / "_bundled_templates"
    return bundled if bundled.is_dir() else repo_tpl


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="COLAB_CASA_", env_file=".env", extra="ignore")

    data_dir: Path = Path.home() / ".local" / "share" / "colab-casa"
    run_root: Path = Path("/dev/shm/colab-casa-run")  # noqa: S108 - strict 0700 tmpfs subdir
    host: str = "127.0.0.1"
    port: int = 8000
    provider_mode: str = "colab"  # "colab" | "mock"
    colab_bin: str = "colab"
    compshare_bin: str = "compshare"
    kaggle_bin: str = "kaggle"
    modal_python_bin: str = "python3"
    worker_id: str = "worker-main"
    poll_interval_seconds: float = 1.0
    heartbeat_interval_seconds: float = 10.0
    lease_ttl_ms: int = 30_000
    reconcile_interval_seconds: float = 60.0
    usage_sync_interval_seconds: float = 300.0
    max_usage_staleness_seconds: int = 900
    max_artifact_bytes: int = 50 * 1024 * 1024
    artifact_backend: Literal["local", "s3"] = "local"
    s3_endpoint_url: str | None = None
    s3_bucket: str | None = None
    s3_region: str = "auto"
    s3_prefix: str = "colab-casa/"
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None
    templates_dir: Path = _default_templates_dir()
    gpu_kill_switch: bool = False
    bootstrap_api_key: str | None = None
    allow_private_webhooks: bool = False
    webhook_timeout_seconds: float = 10.0
    max_warm_endpoints_per_account: int = 1
    max_total_warm_endpoints: int = 2
    altcha_enabled: bool = True
    session_ttl_hours: int = 168
    cookie_secure: Literal["auto", "always", "never"] = "auto"
    allow_insecure_http_auth: bool = False
    trust_proxy_headers: bool = False
    trusted_proxy_cidrs: str = "127.0.0.1/32,::1/128"
    allowed_origins: str = ""
    admin_username: str | None = None
    admin_password: str | None = None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "colab_casa.db"

    @property
    def setup_token_path(self) -> Path:
        return self.data_dir / ".setup_token"

    @property
    def vault_dir(self) -> Path:
        return self.data_dir / "vault"

    @property
    def master_key_path(self) -> Path:
        return self.data_dir / "master.key"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def artifact_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def lock_file_path(self) -> Path:
        return self.data_dir / "control_plane.lock"

    @property
    def staging_dir(self) -> Path:
        return self.data_dir / "staging"

"""Artifact & Checkpoint object storage abstraction (Local FS and S3 / Cloudflare R2)."""

from __future__ import annotations

import asyncio
import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any, Protocol

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from gpu_boats.config import Settings
from gpu_boats.security import safe_resolve_under


class ArtifactObjectStore(Protocol):
    """Unified async interface for storing and retrieving artifacts/checkpoints."""

    async def put_bytes(self, rel_path: str, data: bytes) -> tuple[int, str]:
        """Store bytes at rel_path and return (size_bytes, sha256_hex)."""
        ...

    async def get_bytes(self, rel_path: str, *, max_bytes: int) -> bytes:
        """Retrieve bytes from rel_path enforcing max_bytes cap."""
        ...

    async def delete(self, rel_path: str) -> None: ...


def _validate_object_key(rel_path: str) -> str:
    cleaned = rel_path.strip()
    if not cleaned or cleaned.startswith("/") or ".." in cleaned or "\x00" in cleaned:
        raise ValueError(f"Invalid object storage relative key: {rel_path!r}")
    return cleaned


class LocalArtifactStore:
    """0600 local filesystem artifact store beneath base_dir."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir

    async def put_bytes(self, rel_path: str, data: bytes) -> tuple[int, str]:
        target = safe_resolve_under(self.base_dir, _validate_object_key(rel_path))

        def _write() -> tuple[int, str]:
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb", dir=target.parent, prefix=".tmp_", delete=False
                ) as tmp_file:
                    tmp_path = Path(tmp_file.name)
                    os.chmod(tmp_path, 0o600)
                    tmp_file.write(data)
                    tmp_file.flush()
                    os.fsync(tmp_file.fileno())
                os.replace(tmp_path, target)
                tmp_path = None
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
            return len(data), hashlib.sha256(data).hexdigest()

        return await asyncio.to_thread(_write)

    async def get_bytes(self, rel_path: str, *, max_bytes: int) -> bytes:
        target = safe_resolve_under(self.base_dir, _validate_object_key(rel_path))

        def _read() -> bytes:
            with target.open("rb") as fp:
                st_size = os.fstat(fp.fileno()).st_size
                if st_size > max_bytes:
                    raise ValueError(f"Object exceeds max_bytes ({st_size} > {max_bytes})")
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = fp.read(65_536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"Object exceeds max_bytes ({total} > {max_bytes})")
                    chunks.append(chunk)
                return b"".join(chunks)

        return await asyncio.to_thread(_read)

    async def delete(self, rel_path: str) -> None:
        target = safe_resolve_under(self.base_dir, _validate_object_key(rel_path))
        await asyncio.to_thread(target.unlink, True)


def _resolve_s3_tls_verify() -> bool | str:
    """Honor CA bundles (AWS_CA_BUNDLE / REQUESTS_CA_BUNDLE) while never disabling TLS."""
    raw = (os.environ.get("AWS_CA_BUNDLE") or os.environ.get("REQUESTS_CA_BUNDLE") or "").strip()
    if not raw:
        return True
    if raw.lower() in {"false", "0", "no", "off"}:
        raise ValueError("Disabling TLS verification via AWS_CA_BUNDLE is forbidden")
    return raw


class S3ArtifactStore:
    """S3-compatible / Cloudflare R2 artifact store with strict TLS verification."""

    def __init__(
        self,
        *,
        bucket: str,
        endpoint_url: str | None = None,
        region_name: str = "auto",
        prefix: str = "gpu-boats/",
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        normalized_endpoint = (endpoint_url or "").strip() or None
        if normalized_endpoint is not None and not normalized_endpoint.lower().startswith(
            "https://"
        ):
            raise ValueError("S3 endpoint_url must use https:// (plaintext HTTP is forbidden)")
        self.bucket = bucket
        self.prefix = prefix.lstrip("/")
        if self.prefix and not self.prefix.endswith("/"):
            self.prefix += "/"
        normalized_access_key = (access_key_id or "").strip() or None
        normalized_secret_key = (secret_access_key or "").strip() or None
        self._client = client or boto3.client(
            "s3",
            endpoint_url=normalized_endpoint,
            region_name=region_name,
            aws_access_key_id=normalized_access_key,
            aws_secret_access_key=normalized_secret_key,
            verify=_resolve_s3_tls_verify(),
            config=BotoConfig(
                signature_version="s3v4",
                retries={"max_attempts": 3, "mode": "standard"},
                # Prevent external AWS_ENDPOINT_URL / shared config from bypassing HTTPS check
                ignore_configured_endpoint_urls=True,
            ),
        )

    def full_key(self, rel_path: str) -> str:
        return f"{self.prefix}{_validate_object_key(rel_path)}"

    async def put_bytes(self, rel_path: str, data: bytes) -> tuple[int, str]:
        key = self.full_key(rel_path)
        digest = hashlib.sha256(data).hexdigest()

        def _put() -> None:
            self._client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=data,
                Metadata={"sha256": digest},
            )

        await asyncio.to_thread(_put)
        return len(data), digest

    async def get_bytes(self, rel_path: str, *, max_bytes: int) -> bytes:
        key = self.full_key(rel_path)

        def _get() -> bytes:
            try:
                resp = self._client.get_object(Bucket=self.bucket, Key=key)
            except ClientError as exc:
                code = str(exc.response.get("Error", {}).get("Code", ""))
                if code in {"NoSuchKey", "404", "NotFound"}:
                    raise FileNotFoundError(f"S3 object not found: {key}") from exc
                raise
            body = resp["Body"]
            chunks: list[bytes] = []
            total = 0
            try:
                while True:
                    chunk = body.read(65_536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"S3 object exceeds max_bytes ({max_bytes})")
                    chunks.append(chunk)
            finally:
                body.close()
            return b"".join(chunks)

        return await asyncio.to_thread(_get)

    async def delete(self, rel_path: str) -> None:
        key = self.full_key(rel_path)
        await asyncio.to_thread(self._client.delete_object, Bucket=self.bucket, Key=key)


def build_artifact_store(settings: Settings) -> ArtifactObjectStore:
    """Instantiate LocalArtifactStore or S3ArtifactStore (Cloudflare R2) from Settings."""
    if settings.artifact_backend == "s3":
        if not settings.s3_bucket:
            raise ValueError("GPU_BOATS_S3_BUCKET is required when artifact_backend='s3'")
        return S3ArtifactStore(
            bucket=settings.s3_bucket,
            endpoint_url=settings.s3_endpoint_url,
            region_name=settings.s3_region,
            prefix=settings.s3_prefix,
            access_key_id=settings.s3_access_key_id,
            secret_access_key=settings.s3_secret_access_key,
        )
    if settings.artifact_backend == "local":
        return LocalArtifactStore(settings.artifact_dir)
    raise ValueError(f"Unsupported artifact_backend: {settings.artifact_backend!r}")

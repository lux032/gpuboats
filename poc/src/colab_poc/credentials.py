"""Encrypted credential vault, tmpfs run-dir lifecycle, and streaming log sanitizer."""

from __future__ import annotations

import os
import re
import secrets
import shutil
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEYRING_BACKEND = "keyrings.alt.file.PlaintextKeyring"
DEFAULT_RUN_ROOT = Path("/dev/shm/colab-casa-run")  # noqa: S108 - strict 0700 tmpfs subdir

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"ya29\.[A-Za-z0-9\-_]+"),
    re.compile(r"1//[A-Za-z0-9\-_]{20,}"),
    re.compile(r"(?i)(refresh_token|access_token|client_secret|cookie)\s*[:=]\s*['\"]?[^\s'\",}]+"),
)


class LogSanitizer:
    """Fail-closed streaming sanitizer that redacts secrets before writing to disk."""

    def __init__(self, extra_secrets: list[str] | None = None) -> None:
        self._extra = [s for s in (extra_secrets or []) if len(s) >= 8]

    def sanitize_line(self, line: str) -> str:
        out = line
        for pat in _SECRET_PATTERNS:
            out = pat.sub("[REDACTED]", out)
        for secret in self._extra:
            if secret in out:
                out = out.replace(secret, "[REDACTED]")
        return out


class CredentialVault:
    """AES-256-GCM encrypted credential store with /dev/shm sweep on startup."""

    def __init__(
        self,
        vault_dir: Path,
        master_key_path: Path,
        run_root: Path = DEFAULT_RUN_ROOT,
    ) -> None:
        self.vault_dir = vault_dir
        self.master_key_path = master_key_path
        self.run_root = run_root

    def ensure_master_key(self) -> bytes:
        self.master_key_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not self.master_key_path.exists():
            key = AESGCM.generate_key(bit_length=256)
            fd = os.open(self.master_key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, key)
            finally:
                os.close(fd)
            return key
        os.chmod(self.master_key_path, 0o600)
        return self.master_key_path.read_bytes()

    def cleanup_stale_run_dirs(self) -> int:
        """Sweep any leftover tmpfs directories from prior SIGKILL crashes."""
        if not self.run_root.exists():
            return 0
        removed = 0
        for child in list(self.run_root.iterdir()):
            self._secure_rmtree(child)
            removed += 1
        return removed

    def encrypt_bytes(self, plaintext: bytes) -> bytes:
        key = self.ensure_master_key()
        nonce = secrets.token_bytes(12)
        ct = AESGCM(key).encrypt(nonce, plaintext, None)
        return nonce + ct

    def decrypt_bytes(self, blob: bytes) -> bytes:
        key = self.ensure_master_key()
        nonce, ct = blob[:12], blob[12:]
        return AESGCM(key).decrypt(nonce, ct, None)

    def _account_blob_path(self, account_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", account_id)
        return self.vault_dir / f"{safe}.keyring.enc"

    @contextmanager
    def isolated_env(self, account_id: str) -> Generator[tuple[Path, dict[str, str]]]:
        """Materialize decrypted keyring into 0700 tmpfs dir, re-encrypt on exit, and wipe."""
        self.vault_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.run_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.run_root, 0o700)

        run_dir = self.run_root / f"{account_id}-{os.getpid()}-{secrets.token_hex(6)}"
        run_dir.mkdir(mode=0o700)
        xdg_data = run_dir / "data"
        xdg_data.mkdir(mode=0o700)

        safe_acc = re.sub(r"[^a-zA-Z0-9_-]", "_", account_id)
        acc_home = self.vault_dir.parent / "state" / safe_acc / "home"
        xdg_config = acc_home / ".config"
        xdg_config.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(acc_home, 0o700)
        # Ensure no legacy plaintext token.json exists in persistent HOME
        legacy_token = xdg_config / "colab-cli" / "token.json"
        legacy_token.unlink(missing_ok=True)

        keyring_dir = xdg_data / "python_keyring"
        keyring_file = keyring_dir / "keyring_pass.cfg"
        blob_path = self._account_blob_path(account_id)

        if blob_path.exists():
            keyring_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            pt = self.decrypt_bytes(blob_path.read_bytes())
            fd = os.open(keyring_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, pt)
            finally:
                os.close(fd)

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(acc_home),
            "XDG_DATA_HOME": str(xdg_data),
            "XDG_CONFIG_HOME": str(xdg_config),
            "PYTHON_KEYRING_BACKEND": KEYRING_BACKEND,
        }
        try:
            yield run_dir, env
        finally:
            if keyring_file.exists():
                updated = keyring_file.read_bytes()
                enc = self.encrypt_bytes(updated)
                tmp_blob = blob_path.with_suffix(".tmp")
                fd = os.open(tmp_blob, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    os.write(fd, enc)
                    os.fsync(fd)
                finally:
                    os.close(fd)
                os.replace(tmp_blob, blob_path)
            self._secure_rmtree(run_dir)

    @staticmethod
    def _secure_rmtree(path: Path) -> None:
        if path.is_file() or path.is_symlink():
            try:
                if path.is_file() and not path.is_symlink():
                    size = path.stat().st_size
                    if size > 0:
                        with path.open("r+b") as f:
                            f.write(b"\x00" * size)
                            f.flush()
            except OSError:
                pass
            path.unlink(missing_ok=True)
            return
        if path.is_dir():
            for child in list(path.iterdir()):
                CredentialVault._secure_rmtree(child)
            shutil.rmtree(path, ignore_errors=True)

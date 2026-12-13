"""Security primitives: flock guard, AES-256-GCM vault, log sanitizer, and API key hashing."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import tempfile
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import IO, Any

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEYRING_BACKEND = "keyrings.alt.file.PlaintextKeyring"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"ya29\.[A-Za-z0-9\-_]+"),
    re.compile(r"1//[A-Za-z0-9\-_]{20,}"),
    re.compile(r"rpa_[A-Za-z0-9]{16,}"),
    re.compile(r"whsec_[A-Za-z0-9\-_]{16,}"),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(
        r"(?i)(refresh_token|access_token|client_secret|cookie|api_key|private_key|x-worker-token)\s*[:=]\s*['\"]?[^\s'\",}]+"
    ),
)
_RUN_DIR_PID_RE = re.compile(r"^[a-zA-Z0-9_-]+-(\d+)-[0-9a-f]+$")


class SingleInstanceError(RuntimeError):
    """Raised when another Control Plane writer instance holds the flock."""


class SingleInstanceLock:
    """Process-level non-blocking flock ensuring single-writer Control Plane."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self._fp: IO[str] | None = None

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fp = self.lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fp.close()
            raise SingleInstanceError(
                f"Another Colab.casa Control Plane instance holds {self.lock_path}"
            ) from exc
        fp.seek(0)
        fp.truncate()
        fp.write(f"{os.getpid()}\n")
        fp.flush()
        self._fp = fp

    def release(self) -> None:
        if self._fp is not None:
            try:
                fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
            finally:
                self._fp.close()
                self._fp = None


_PEM_BEGIN_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_PEM_END_RE = re.compile(r"-----END [A-Z0-9 ]*PRIVATE KEY-----")


class LogSanitizer:
    """Fail-closed stateful streaming sanitizer that redacts secrets before writing to disk."""

    def __init__(self, extra_secrets: list[str] | None = None) -> None:
        extras: list[str] = []
        for s in extra_secrets or []:
            if len(s) >= 8:
                extras.append(s)
            for line in s.splitlines():
                stripped = line.strip()
                if len(stripped) >= 8 and stripped not in extras:
                    extras.append(stripped)
        self._extra = extras
        self._in_pem_block = False

    def sanitize_line(self, line: str) -> str:
        if self._in_pem_block:
            if _PEM_END_RE.search(line):
                self._in_pem_block = False
            suffix = "\n" if line.endswith("\n") else ""
            return f"[REDACTED_PEM_LINE]{suffix}"

        if _PEM_BEGIN_RE.search(line):
            if not _PEM_END_RE.search(line):
                self._in_pem_block = True
            suffix = "\n" if line.endswith("\n") else ""
            return f"[REDACTED_PEM_BLOCK]{suffix}"

        out = line
        for pat in _SECRET_PATTERNS:
            out = pat.sub("[REDACTED]", out)
        for secret in self._extra:
            if secret in out:
                out = out.replace(secret, "[REDACTED]")
        return out


def safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
    """Resolve rel_path strictly beneath base_dir, rejecting traversal and symlink escapes."""
    if not rel_path or rel_path.startswith("/") or "\x00" in rel_path:
        raise ValueError("Invalid relative artifact path")
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / rel_path).resolve()
    if candidate != base_resolved and base_resolved not in candidate.parents:
        raise ValueError(f"Path escapes base directory: {rel_path!r}")
    return candidate


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class CredentialVault:
    """AES-256-GCM vault with per-account mutex, dual-dir isolation, and PID-safe tmpfs sweep."""

    def __init__(self, vault_dir: Path, master_key_path: Path, run_root: Path) -> None:
        self.vault_dir = vault_dir
        self.master_key_path = master_key_path
        self.run_root = run_root
        self._account_locks: dict[str, asyncio.Lock] = {}

    def _get_account_lock(self, account_id: str) -> asyncio.Lock:
        lock = self._account_locks.get(account_id)
        if lock is None:
            lock = asyncio.Lock()
            self._account_locks[account_id] = lock
        return lock

    def ensure_master_key(self) -> bytes:
        self.master_key_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            fd = os.open(
                self.master_key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
        except FileExistsError:
            os.chmod(self.master_key_path, 0o600)
            key = self.master_key_path.read_bytes()
            if len(key) != 32:
                raise RuntimeError("Invalid master key length; expected 32 bytes") from None
            return key
        key = AESGCM.generate_key(bit_length=256)
        try:
            os.write(fd, key)
            os.fsync(fd)
        finally:
            os.close(fd)
        return key

    def cleanup_stale_run_dirs(self) -> int:
        """Sweep leftover tmpfs directories whose owning PID is no longer alive."""
        if not self.run_root.exists():
            return 0
        removed = 0
        for child in list(self.run_root.iterdir()):
            m = _RUN_DIR_PID_RE.match(child.name)
            if m is not None and _pid_is_alive(int(m.group(1))):
                continue
            self._secure_rmtree(child)
            removed += 1
        return removed

    def encrypt_bytes(self, plaintext: bytes, *, aad: bytes | None = None) -> bytes:
        key = self.ensure_master_key()
        nonce = secrets.token_bytes(12)
        return nonce + AESGCM(key).encrypt(nonce, plaintext, aad)

    def decrypt_bytes(self, blob: bytes, *, aad: bytes | None = None) -> bytes:
        key = self.ensure_master_key()
        return AESGCM(key).decrypt(blob[:12], blob[12:], aad)

    def account_home_dir(self, account_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", account_id)
        return self.vault_dir.parent / "state" / safe / "home"

    def account_sessions_file(self, account_id: str) -> Path:
        return self.account_home_dir(account_id) / ".config" / "colab-cli" / "sessions.json"

    def _account_blob_path(self, account_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", account_id)
        return self.vault_dir / f"{safe}.keyring.enc"

    def _account_lock_file(self, account_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", account_id)
        return self.vault_dir / f"{safe}.lock"

    def _secret_blob_path(self, account_id: str, namespace: str) -> Path:
        safe_acc = re.sub(r"[^a-zA-Z0-9_-]", "_", account_id)
        safe_ns = re.sub(r"[^a-zA-Z0-9_-]", "_", namespace)
        return self.vault_dir / f"{safe_acc}.{safe_ns}.enc"

    def save_account_secret_json(
        self,
        account_id: str,
        namespace: str,
        payload: dict[str, Any],
        *,
        overwrite: bool = True,
    ) -> Path:
        """Encrypt a provider credential JSON dict into the vault with AES-256-GCM + AAD."""
        self.vault_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        safe_acc = re.sub(r"[^a-zA-Z0-9_-]", "_", account_id)
        safe_ns = re.sub(r"[^a-zA-Z0-9_-]", "_", namespace)
        aad = f"colab-casa:secret:v1:{safe_ns}:{safe_acc}".encode()
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        enc = self.encrypt_bytes(raw, aad=aad)
        target = self._secret_blob_path(account_id, namespace)
        if not overwrite and target.exists():
            raise FileExistsError(
                f"Encrypted {namespace} credentials already exist for account '{account_id}'"
            )
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=self.vault_dir, prefix=".sec_", delete=False
            ) as fp:
                tmp_path = Path(fp.name)
                os.chmod(tmp_path, 0o600)
                fp.write(enc)
                fp.flush()
                os.fsync(fp.fileno())
            if not overwrite:
                try:
                    os.link(tmp_path, target)
                except FileExistsError:
                    raise FileExistsError(
                        f"Encrypted {namespace} credentials already exist for '{account_id}'"
                    ) from None
                tmp_path.unlink(missing_ok=True)
                tmp_path = None
            else:
                os.replace(tmp_path, target)
                tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        return target

    def delete_account_secret_json(self, account_id: str, namespace: str) -> None:
        """Securely wipe and remove an encrypted provider secret file."""
        target = self._secret_blob_path(account_id, namespace)
        if target.exists():
            self._secure_rmtree(target)

    def load_account_secret_json(self, account_id: str, namespace: str) -> dict[str, Any]:
        """Decrypt a provider credential JSON dict from the vault."""
        safe_acc = re.sub(r"[^a-zA-Z0-9_-]", "_", account_id)
        safe_ns = re.sub(r"[^a-zA-Z0-9_-]", "_", namespace)
        aad = f"colab-casa:secret:v1:{safe_ns}:{safe_acc}".encode()
        target = self._secret_blob_path(account_id, namespace)
        if not target.exists():
            raise FileNotFoundError(
                f"No encrypted {namespace} credentials found in vault for account '{account_id}'"
            )
        pt = self.decrypt_bytes(target.read_bytes(), aad=aad)
        data = json.loads(pt.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Vault secret payload must be a JSON object")
        return data

    @asynccontextmanager
    async def unseal_secret_files(
        self, account_id: str, files: dict[str, bytes]
    ) -> AsyncGenerator[dict[str, Path]]:
        """Materialize temporary 0600 secret files in tmpfs and zero-wipe them on exit."""
        self.run_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.run_root, 0o700)
        safe_acc = re.sub(r"[^a-zA-Z0-9_-]", "_", account_id)
        run_dir = self.run_root / f"{safe_acc}-{os.getpid()}-{secrets.token_hex(6)}"
        run_dir.mkdir(mode=0o700)
        try:
            paths: dict[str, Path] = {}
            for name, content in files.items():
                if not name or "/" in name or "\\" in name or ".." in name:
                    raise ValueError(f"Invalid tmpfs secret filename: {name!r}")
                p = run_dir / name
                with p.open("wb") as fp:
                    os.chmod(p, 0o600)
                    fp.write(content)
                    fp.flush()
                paths[name] = p
            yield paths
        finally:
            self._secure_rmtree(run_dir)

    @asynccontextmanager
    async def isolated_env(self, account_id: str) -> AsyncGenerator[tuple[Path, dict[str, str]]]:
        """Serialize per-account CLI calls; materialize keyring in tmpfs and re-encrypt on exit."""
        async with self._get_account_lock(account_id):
            self.vault_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.run_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(self.run_root, 0o700)

            lock_fp = self._account_lock_file(account_id).open("a+", encoding="utf-8")
            acquired = False
            try:
                while True:
                    try:
                        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        acquired = True
                        break
                    except BlockingIOError:
                        await asyncio.sleep(0.02)

                safe_acc = re.sub(r"[^a-zA-Z0-9_-]", "_", account_id)
                aad = f"colab-casa:v1:{safe_acc}".encode()
                run_dir = self.run_root / f"{safe_acc}-{os.getpid()}-{secrets.token_hex(6)}"
                run_dir.mkdir(mode=0o700)
                try:
                    xdg_data = run_dir / "data"
                    xdg_data.mkdir(mode=0o700)

                    acc_home = self.account_home_dir(account_id)
                    xdg_config = acc_home / ".config"
                    xdg_config.mkdir(parents=True, exist_ok=True, mode=0o700)
                    os.chmod(acc_home, 0o700)
                    (xdg_config / "colab-cli" / "token.json").unlink(missing_ok=True)

                    keyring_dir = xdg_data / "python_keyring"
                    keyring_file = keyring_dir / "keyring_pass.cfg"
                    blob_path = self._account_blob_path(account_id)

                    if blob_path.exists():
                        keyring_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                        pt = self.decrypt_bytes(blob_path.read_bytes(), aad=aad)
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
                            enc = self.encrypt_bytes(keyring_file.read_bytes(), aad=aad)
                            tmp_blob = blob_path.with_suffix(".tmp")
                            fd = os.open(
                                tmp_blob, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
                            )
                            try:
                                os.write(fd, enc)
                                os.fsync(fd)
                            finally:
                                os.close(fd)
                            os.replace(tmp_blob, blob_path)
                finally:
                    self._secure_rmtree(run_dir)
            finally:
                if acquired:
                    fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
                lock_fp.close()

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


class AuthCrypto:
    """High-entropy API key generation/hashing and Argon2id password verification."""

    _argon2 = PasswordHasher()

    @staticmethod
    def generate_api_key() -> tuple[str, str, str]:
        """Return (plaintext_key, key_prefix, sha256_hex_hash)."""
        prefix = f"cc_{secrets.token_hex(4)}"
        secret = secrets.token_urlsafe(32)
        plaintext = f"{prefix}_{secret}"
        key_hash = hashlib.sha256(plaintext.encode("utf-8")).hexdigest()
        return plaintext, prefix, key_hash

    @staticmethod
    def hash_api_key(plaintext: str) -> str:
        return hashlib.sha256(plaintext.encode("utf-8")).hexdigest()

    @staticmethod
    def verify_api_key(plaintext: str, expected_hash: str) -> bool:
        return hmac.compare_digest(AuthCrypto.hash_api_key(plaintext), expected_hash)

    @classmethod
    def hash_password(cls, password: str) -> str:
        return cls._argon2.hash(password)

    @classmethod
    def verify_password(cls, password: str, password_hash: str) -> bool:
        try:
            return cls._argon2.verify(password_hash, password)
        except VerifyMismatchError:
            return False

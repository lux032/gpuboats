"""Security primitives: flock guard, AES-256-GCM vault, log sanitizer, and API key hashing."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from collections import deque
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import IO, Any, ClassVar
from urllib.parse import parse_qs, unquote, urlsplit

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEYRING_BACKEND = "keyrings.alt.file.PlaintextKeyring"
COLAB_EGRESS_PROXY_NAMESPACE = "colab_egress_proxy"


def proxy_secret_tokens(proxy_url: str | None) -> list[str]:
    """Extract raw/decoded proxy URL and embedded credential substrings for LogSanitizer."""
    if not proxy_url or not proxy_url.strip():
        return []
    cleaned = proxy_url.strip()
    tokens: list[str] = []

    def _add(val: str | None) -> None:
        if val and val not in tokens:
            tokens.append(val)

    _add(cleaned)
    _add(unquote(cleaned))
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return tokens
    raw_user = parsed.username
    raw_pass = parsed.password
    dec_user = unquote(raw_user) if raw_user else None
    dec_pass = unquote(raw_pass) if raw_pass else None
    if raw_user and raw_pass:
        _add(f"{raw_user}:{raw_pass}")
    if dec_user and dec_pass:
        _add(f"{dec_user}:{dec_pass}")
    _add(raw_pass)
    _add(dec_pass)
    _add(raw_user)
    _add(dec_user)
    return tokens

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"ya29\.[A-Za-z0-9\-_]+"),
    re.compile(r"1//[A-Za-z0-9\-_]{20,}"),
    re.compile(r"rpa_[A-Za-z0-9]{16,}"),
    re.compile(r"whsec_[A-Za-z0-9\-_]{16,}"),
    re.compile(r"gb_setup_[A-Za-z0-9\-_]{16,}"),
    re.compile(r"gpu_boats_session=[A-Za-z0-9\-_]{16,}", re.IGNORECASE),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(
        r"(?i)(refresh_token|access_token|client_secret|cookie|api_key|private_key|"
        r"x-worker-token|x-csrf-token|setup_token|admin_password|new_password|"
        r'current_password|password)["\']?\s*[:=]\s*'
        r'(?:"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|[^\s\'",}]+)'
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
                f"Another GPU.Boats Control Plane instance holds {self.lock_path}"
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
_PEM_MARKER_RE = re.compile(r"-----((?:BEGIN|END) [A-Z0-9 ]*PRIVATE KEY)-----")


class LogSanitizer:
    """Fail-closed stateful streaming sanitizer that redacts secrets before writing to disk."""

    def __init__(self, extra_secrets: list[str] | None = None) -> None:
        extras: list[str] = []
        for s in extra_secrets or []:
            if len(s) >= 6 and s not in extras:
                extras.append(s)
            for line in s.splitlines():
                stripped = line.strip()
                if len(stripped) >= 6 and stripped not in extras:
                    extras.append(stripped)
        # Sort longest-first so compound secrets are redacted in full before shorter substrings
        extras.sort(key=len, reverse=True)
        self._extra = extras
        self._in_pem_block = False

    def sanitize_line(self, line: str) -> str:
        was_in_pem = self._in_pem_block
        saw_marker = False
        for m in _PEM_MARKER_RE.finditer(line):
            saw_marker = True
            self._in_pem_block = m.group(1).startswith("BEGIN")
        if was_in_pem:
            suffix = "\n" if line.endswith("\n") else ""
            return f"[REDACTED_PEM_LINE]{suffix}"
        if saw_marker:
            suffix = "\n" if line.endswith("\n") else ""
            return f"[REDACTED_PEM_BLOCK]{suffix}"

        out = line
        # Redact exact custom secrets FIRST (longest-first) so embedded regex tokens
        # (e.g. prefix-sk-xxx-suffix) never shatter the custom secret match (P1-07 B).
        for secret in self._extra:
            if secret in out:
                out = out.replace(secret, "[REDACTED]")
        for pat in _SECRET_PATTERNS:
            out = pat.sub("[REDACTED]", out)
        return out

    @property
    def max_extra_secret_len(self) -> int:
        return max((len(s) for s in self._extra), default=0)

    def observe_discarded_line_prefix(self, raw_text: str) -> None:
        """Preserve stateful PEM redaction when an oversized line is discarded (N-09, P2-C)."""
        for m in _PEM_MARKER_RE.finditer(raw_text):
            self._in_pem_block = m.group(1).startswith("BEGIN")

    def find_safe_raw_split(self, raw_text: str, proposed_cut: int) -> int:
        """Return safe raw prefix cut <= proposed_cut via fixed-point guard (R-10, N-09)."""
        if self._in_pem_block or _PEM_BEGIN_RE.search(raw_text):
            return 0
        cut = min(max(0, proposed_cut), len(raw_text))
        if cut <= 0:
            return 0
        # Fixed-point loop ensures whitespace snapping NEVER moves cut back inside a
        # space-containing custom secret or regex match; fail closed if unconverged (P1-07 A).
        converged = False
        for _ in range(32):
            prev = cut
            # 1. Never cut inside any active regex secret match
            for pat in _SECRET_PATTERNS:
                for match in pat.finditer(raw_text):
                    if match.start() < cut <= match.end():
                        cut = min(cut, match.start())
            # 2. Never cut inside any known extra secret (including space-containing ones)
            for secret in self._extra:
                s_len = len(secret)
                search_start = max(0, cut - s_len)
                search_end = min(len(raw_text), cut + s_len)
                idx = raw_text.find(secret, search_start, search_end)
                while idx != -1:
                    if idx < cut < idx + s_len:
                        cut = min(cut, idx)
                        break
                    idx = raw_text.find(secret, idx + 1, search_end)
            # 3. Snap cut back to a whitespace boundary so we NEVER split an unbroken token
            while cut > 0 and not raw_text[cut - 1].isspace():
                cut -= 1
            # 4. Never cut right after an introducing keyword prefix (e.g. 'Bearer ')
            if cut > 0:
                prefix_tail = raw_text[max(0, cut - 64) : cut]
                m_tail = re.search(
                    r"(?i)(?:bearer\s+|(?:refresh_token|access_token|client_secret|cookie|api_key|"
                    r"private_key|x-worker-token|x-csrf-token|setup_token|admin_password|"
                    r'new_password|current_password|password)["\']?\s*[:=]\s*[\'"]?|'
                    r"-----BEGIN[A-Z0-9 ]*)$",
                    prefix_tail,
                )
                if m_tail is not None:
                    cut -= len(prefix_tail) - m_tail.start()
            if cut <= 0 or cut == prev:
                converged = True
                break
        return max(0, cut) if converged else 0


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


class VaultLockTimeoutError(TimeoutError):
    """Raised when acquiring the per-account CredentialVault flock times out."""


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
        aad = f"gpu-boats:secret:v1:{safe_ns}:{safe_acc}".encode()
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

    def save_account_egress_proxy(self, account_id: str, proxy_url: str) -> Path:
        """Encrypt a Colab outbound proxy URL into the vault (never stored in SQLite)."""
        return self.save_account_secret_json(
            account_id,
            COLAB_EGRESS_PROXY_NAMESPACE,
            {"assign_proxy_url": proxy_url.strip()},
            overwrite=True,
        )

    def has_account_egress_proxy(self, account_id: str) -> bool:
        """Return True if an encrypted Colab egress proxy blob exists on disk."""
        return self._secret_blob_path(account_id, COLAB_EGRESS_PROXY_NAMESPACE).exists()

    def load_account_egress_proxy(self, account_id: str) -> str | None:
        """Load decrypted Colab outbound proxy URL from the vault, or None if unset."""
        try:
            payload = self.load_account_secret_json(account_id, COLAB_EGRESS_PROXY_NAMESPACE)
        except FileNotFoundError:
            return None
        raw = payload.get("assign_proxy_url")
        return str(raw).strip() if isinstance(raw, str) and raw.strip() else None

    def delete_account_egress_proxy(self, account_id: str) -> None:
        """Securely remove the encrypted Colab outbound proxy URL for an account."""
        self.delete_account_secret_json(account_id, COLAB_EGRESS_PROXY_NAMESPACE)

    @asynccontextmanager
    async def account_lock(
        self, account_id: str, *, lock_timeout_seconds: float = 30.0
    ) -> AsyncGenerator[None]:
        """Acquire the per-account async + flock serialization lock (shared with isolated_env)."""
        async with self._get_account_lock(account_id):
            self.vault_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            lock_fp = self._account_lock_file(account_id).open("a+", encoding="utf-8")
            acquired = False
            try:
                lock_deadline = time.monotonic() + max(0.1, lock_timeout_seconds)
                while True:
                    try:
                        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        acquired = True
                        break
                    except BlockingIOError:
                        if time.monotonic() >= lock_deadline:
                            raise VaultLockTimeoutError(
                                f"Timed out after {lock_timeout_seconds:.1f}s waiting for "
                                f"account vault lock '{account_id}'"
                            ) from None
                        await asyncio.sleep(0.02)
                yield
            finally:
                if acquired:
                    with suppress(OSError):
                        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
                lock_fp.close()

    def load_account_secret_json(self, account_id: str, namespace: str) -> dict[str, Any]:
        """Decrypt a provider credential JSON dict from the vault."""
        safe_acc = re.sub(r"[^a-zA-Z0-9_-]", "_", account_id)
        safe_ns = re.sub(r"[^a-zA-Z0-9_-]", "_", namespace)
        aad = f"gpu-boats:secret:v1:{safe_ns}:{safe_acc}".encode()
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
    async def isolated_env(
        self, account_id: str, *, lock_timeout_seconds: float = 60.0
    ) -> AsyncGenerator[tuple[Path, dict[str, str]]]:
        """Serialize per-account CLI calls; materialize keyring in tmpfs and re-encrypt on exit."""
        async with self._get_account_lock(account_id):
            self.vault_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.run_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(self.run_root, 0o700)

            lock_fp = self._account_lock_file(account_id).open("a+", encoding="utf-8")
            acquired = False
            try:
                lock_deadline = time.monotonic() + max(0.1, lock_timeout_seconds)
                while True:
                    try:
                        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        acquired = True
                        break
                    except BlockingIOError:
                        if time.monotonic() >= lock_deadline:
                            raise VaultLockTimeoutError(
                                f"Timed out after {lock_timeout_seconds:.1f}s waiting for "
                                f"account vault lock '{account_id}'"
                            ) from None
                        await asyncio.sleep(0.02)

                safe_acc = re.sub(r"[^a-zA-Z0-9_-]", "_", account_id)
                aad = f"gpu-boats:v1:{safe_acc}".encode()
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

    @asynccontextmanager
    async def isolated_readonly_env(
        self, account_id: str, *, lock_timeout_seconds: float = 15.0
    ) -> AsyncGenerator[tuple[Path, dict[str, str]]]:
        """Materialize a per-call tmpfs keyring snapshot for concurrent Colab inference calls.

        Holds the per-account vault lock ONLY during brief decrypt (~ms) and conditional
        re-encrypt (only if the CLI refreshed the OAuth token), allowing concurrent
        `colab exec` calls on the same account to utilize remote engine parallel slots.
        """
        self.vault_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.run_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.run_root, 0o700)

        safe_acc = re.sub(r"[^a-zA-Z0-9_-]", "_", account_id)
        aad = f"gpu-boats:v1:{safe_acc}".encode()
        run_dir = self.run_root / f"{safe_acc}-ro-{os.getpid()}-{secrets.token_hex(6)}"
        run_dir.mkdir(mode=0o700)
        orig_digest: str | None = None
        blob_path = self._account_blob_path(account_id)
        keyring_file = run_dir / "data" / "python_keyring" / "keyring_pass.cfg"

        async def _acquire_file_lock(fp: Any) -> None:
            deadline = time.monotonic() + max(0.1, lock_timeout_seconds)
            while True:
                try:
                    fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise VaultLockTimeoutError(
                            f"Timed out after {lock_timeout_seconds:.1f}s waiting for "
                            f"account vault lock '{account_id}'"
                        ) from None
                    await asyncio.sleep(0.01)

        orig_ciphertext: bytes | None = None
        try:
            async with self._get_account_lock(account_id):
                lock_fp = self._account_lock_file(account_id).open("a+", encoding="utf-8")
                locked = False
                try:
                    await _acquire_file_lock(lock_fp)
                    locked = True
                    xdg_data = run_dir / "data"
                    xdg_data.mkdir(mode=0o700)
                    acc_home = self.account_home_dir(account_id)
                    xdg_config = acc_home / ".config"
                    xdg_config.mkdir(parents=True, exist_ok=True, mode=0o700)
                    os.chmod(acc_home, 0o700)
                    (xdg_config / "colab-cli" / "token.json").unlink(missing_ok=True)
                    # Snapshot Colab session state into per-call tmpfs HOME to avoid races
                    home_snap = run_dir / "home"
                    snap_cfg_dir = home_snap / ".config" / "colab-cli"
                    snap_cfg_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                    os.chmod(home_snap, 0o700)
                    os.chmod(home_snap / ".config", 0o700)
                    src_sessions = xdg_config / "colab-cli" / "sessions.json"
                    if src_sessions.is_file():
                        dst_sessions = snap_cfg_dir / "sessions.json"
                        sess_bytes = src_sessions.read_bytes()
                        sfd = os.open(dst_sessions, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                        try:
                            os.write(sfd, sess_bytes)
                        finally:
                            os.close(sfd)
                    if blob_path.exists():
                        keyring_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                        orig_ciphertext = blob_path.read_bytes()
                        pt = self.decrypt_bytes(orig_ciphertext, aad=aad)
                        orig_digest = hashlib.sha256(pt).hexdigest()
                        fd = os.open(keyring_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                        try:
                            os.write(fd, pt)
                        finally:
                            os.close(fd)
                finally:
                    if locked:
                        with suppress(OSError):
                            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
                    lock_fp.close()

            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(run_dir / "home"),
                "XDG_DATA_HOME": str(run_dir / "data"),
                "XDG_CONFIG_HOME": str(run_dir / "home" / ".config"),
                "PYTHON_KEYRING_BACKEND": KEYRING_BACKEND,
            }
            try:
                yield run_dir, env
            finally:
                if orig_ciphertext is not None and keyring_file.exists():
                    new_bytes = keyring_file.read_bytes()
                    new_digest = hashlib.sha256(new_bytes).hexdigest()
                    if new_digest != orig_digest:
                        async with self._get_account_lock(account_id):
                            lock_fp = self._account_lock_file(account_id).open(
                                "a+", encoding="utf-8"
                            )
                            locked = False
                            try:
                                await _acquire_file_lock(lock_fp)
                                locked = True
                                # Ciphertext CAS: discard stale writeback if blob changed/deleted
                                if (
                                    blob_path.exists()
                                    and blob_path.read_bytes() == orig_ciphertext
                                ):
                                    enc = self.encrypt_bytes(new_bytes, aad=aad)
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
                                if locked:
                                    with suppress(OSError):
                                        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
                                lock_fp.close()
        finally:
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


class PasswordPoolBusyError(RuntimeError):
    """Raised when the bounded Argon2id password worker pool is saturated."""


class PasswordWorkerPool:
    """Bounded off-loop Argon2id executor holding capacity until worker futures actually finish."""

    def __init__(
        self,
        *,
        max_workers: int = 2,
        max_queued: int = 4,
        queue_timeout_seconds: float = 2.0,
    ) -> None:
        self.max_workers = max(1, max_workers)
        self.max_queued = max(0, max_queued)
        self.queue_timeout_seconds = max(0.05, queue_timeout_seconds)
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="boats-argon2",
        )
        self._lock = threading.Lock()
        self._active_futures = 0
        self._waiters: deque[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = deque()

    @property
    def active_submitted(self) -> int:
        with self._lock:
            return self._active_futures

    def _wake_next_waiter_locked(self) -> None:
        while self._waiters and self._active_futures < self.max_workers:
            w_loop, w_fut = self._waiters.popleft()
            if w_fut.done() or w_loop.is_closed():
                continue
            self._active_futures += 1

            def _grant(fut: asyncio.Future[None] = w_fut) -> None:
                if not fut.done():
                    fut.set_result(None)
                else:
                    # Caller cancelled right as slot was granted; hand slot back safely
                    self._release_slot()

            try:
                w_loop.call_soon_threadsafe(_grant)
            except RuntimeError:
                self._active_futures -= 1
                continue
            return

    def _release_slot(self) -> None:
        with self._lock:
            self._active_futures = max(0, self._active_futures - 1)
            self._wake_next_waiter_locked()

    async def _acquire_slot(self) -> None:
        loop = asyncio.get_running_loop()
        wait_fut: asyncio.Future[None] | None = None
        with self._lock:
            if self._active_futures < self.max_workers:
                self._active_futures += 1
                return
            if len(self._waiters) >= self.max_queued:
                raise PasswordPoolBusyError(
                    "Authentication worker capacity exceeded; retry shortly"
                )
            wait_fut = loop.create_future()
            self._waiters.append((loop, wait_fut))

        try:
            await asyncio.wait_for(wait_fut, timeout=self.queue_timeout_seconds)
        except TimeoutError as exc:
            with self._lock, suppress(ValueError):
                self._waiters.remove((loop, wait_fut))
            if wait_fut.done() and not wait_fut.cancelled():
                self._release_slot()
            raise PasswordPoolBusyError(
                "Authentication worker queue timed out; retry shortly"
            ) from exc
        except BaseException:
            with self._lock, suppress(ValueError):
                self._waiters.remove((loop, wait_fut))
            if wait_fut.done() and not wait_fut.cancelled():
                self._release_slot()
            raise

    async def run(self, fn: Any, *args: Any) -> Any:
        await self._acquire_slot()
        try:
            cf_fut = self._executor.submit(fn, *args)
        except BaseException:
            self._release_slot()
            raise
        # Admission slot stays held until the underlying worker thread truly finishes (P1-3)
        cf_fut.add_done_callback(lambda _f: self._release_slot())
        return await asyncio.wrap_future(cf_fut)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


_USERNAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{2,31}$")


class AuthCrypto:
    """High-entropy key/session tokens and bounded Argon2id password verification."""

    _argon2 = PasswordHasher()
    _default_pool = PasswordWorkerPool()
    _dummy_hash_lock = threading.Lock()
    _dummy_hash: str | None = None

    @staticmethod
    def validate_username(username: str) -> str:
        cleaned = username.strip()
        if not _USERNAME_RE.match(cleaned):
            raise ValueError(
                "Username must be 3-32 characters, start with alphanumeric, "
                "and contain only letters, digits, '.', '_' or '-'"
            )
        return cleaned

    @staticmethod
    def normalize_username(username: str) -> str:
        return username.strip().lower()

    @staticmethod
    def validate_password(password: str) -> None:
        if "\x00" in password:
            raise ValueError("Password cannot contain NUL bytes")
        if len(password) < 10:
            raise ValueError("Password must be at least 10 characters long")
        if len(password) > 128:
            raise ValueError("Password cannot exceed 128 characters")

    @staticmethod
    def generate_api_key() -> tuple[str, str, str]:
        """Return (plaintext_key, key_prefix, sha256_hex_hash)."""
        prefix = f"gb_{secrets.token_hex(4)}"
        secret = secrets.token_urlsafe(32)
        plaintext = f"{prefix}_{secret}"
        key_hash = hashlib.sha256(plaintext.encode("utf-8")).hexdigest()
        return plaintext, prefix, key_hash

    @staticmethod
    def hash_api_key(plaintext: str) -> str:
        return hashlib.sha256(plaintext.encode("utf-8")).hexdigest()

    @staticmethod
    def verify_api_key(plaintext: str, expected_hash: str) -> bool:
        return hmac.compare_digest(
            AuthCrypto.hash_api_key(plaintext).encode("utf-8"),
            expected_hash.encode("utf-8"),
        )

    @staticmethod
    def generate_session_token() -> tuple[str, str]:
        """Return (raw_cookie_token, sha256_hex_hash)."""
        raw = secrets.token_urlsafe(32)
        return raw, hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def hash_session_token(raw_token: str) -> str:
        return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

    @staticmethod
    def generate_csrf_token() -> str:
        return secrets.token_urlsafe(32)

    @staticmethod
    def generate_setup_token() -> str:
        return f"gb_setup_{secrets.token_urlsafe(32)}"

    @classmethod
    def _ensure_dummy_hash(cls) -> str:
        with cls._dummy_hash_lock:
            if cls._dummy_hash is None:
                cls._dummy_hash = cls._argon2.hash("gpu-boats-dummy-constant-time-sentinel")
            return cls._dummy_hash

    @classmethod
    def hash_password(cls, password: str) -> str:
        return cls._argon2.hash(password)

    @classmethod
    def verify_password(cls, password: str, password_hash: str) -> bool:
        try:
            return cls._argon2.verify(password_hash, password)
        except (VerifyMismatchError, InvalidHashError):
            return False

    @classmethod
    async def hash_password_async(
        cls, password: str, *, pool: PasswordWorkerPool | None = None
    ) -> str:
        worker = pool or cls._default_pool
        return str(await worker.run(cls.hash_password, password))

    @classmethod
    async def verify_password_async(
        cls,
        password: str,
        password_hash: str,
        *,
        pool: PasswordWorkerPool | None = None,
    ) -> bool:
        worker = pool or cls._default_pool
        return bool(await worker.run(cls.verify_password, password, password_hash))

    @classmethod
    def _verify_dummy_sync(cls, password: str) -> bool:
        # Compute/cache dummy hash INSIDE the worker thread so cold unknown-user login
        # never stalls the event loop (P2-4).
        dummy = cls._ensure_dummy_hash()
        return cls.verify_password(password, dummy)

    @classmethod
    async def verify_dummy_password_async(
        cls, password: str, *, pool: PasswordWorkerPool | None = None
    ) -> bool:
        worker = pool or cls._default_pool
        await worker.run(cls._verify_dummy_sync, password)
        return False


class AltchaError(ValueError):
    """Structured error raised when ALTCHA PoW payload fails validation."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message


class AltchaCrypto:
    """Self-hosted ALTCHA SHA-256 challenge generator and fail-closed verifier."""

    TIER_MAX_NUMBER: ClassVar[dict[int, int]] = {
        0: 80_000,
        1: 250_000,
        2: 600_000,
    }
    DEFAULT_TTL_SECONDS: int = 120
    MAX_CLOCK_SKEW_FUTURE_SECONDS: int = 180
    MAX_PAYLOAD_B64_LEN: int = 4096
    MAX_SOLUTION_NUMBER: int = 1_000_000

    @staticmethod
    def derive_hmac_key(master_key: bytes) -> bytes:
        return hmac.new(master_key, b"gpu-boats:altcha:v1", hashlib.sha256).digest()

    @classmethod
    def create_challenge(
        cls,
        hmac_key: bytes,
        *,
        tier: int = 0,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        now_unix: int | None = None,
    ) -> dict[str, Any]:
        clamped_tier = max(0, min(tier, 2))
        now = int(time.time()) if now_unix is None else int(now_unix)
        expires = now + max(10, min(ttl_seconds, cls.MAX_CLOCK_SKEW_FUTURE_SECONDS))
        maxnumber = cls.TIER_MAX_NUMBER[clamped_tier]
        salt = f"{secrets.token_hex(12)}?expires={expires}&tier={clamped_tier}"
        number = secrets.randbelow(maxnumber) + 1
        challenge = hashlib.sha256(f"{salt}{number}".encode()).hexdigest()
        signature = hmac.new(hmac_key, challenge.encode("ascii"), hashlib.sha256).hexdigest()
        return {
            "algorithm": "SHA-256",
            "challenge": challenge,
            "maxnumber": maxnumber,
            "salt": salt,
            "signature": signature,
        }

    @classmethod
    def verify_payload(
        cls,
        payload_b64: str,
        hmac_key: bytes,
        *,
        min_tier: int = 0,
        now_unix: int | None = None,
    ) -> tuple[str, int]:
        """Verify ALTCHA base64 payload and return (challenge_sha256_hash, expires_unix)."""
        if not isinstance(payload_b64, str) or not payload_b64.strip():
            raise AltchaError("CHALLENGE_REQUIRED", "Missing ALTCHA verification payload")
        raw_b64 = payload_b64.strip()
        if len(raw_b64) > cls.MAX_PAYLOAD_B64_LEN:
            raise AltchaError("INVALID_CHALLENGE", "ALTCHA payload exceeds maximum length")
        try:
            decoded = base64.b64decode(raw_b64.encode("ascii"), validate=True)
            obj = json.loads(decoded.decode("utf-8"))
        except Exception as exc:
            raise AltchaError("INVALID_CHALLENGE", "Malformed ALTCHA payload encoding") from exc
        if not isinstance(obj, dict):
            raise AltchaError("INVALID_CHALLENGE", "ALTCHA payload must be a JSON object")

        algorithm = obj.get("algorithm")
        challenge = obj.get("challenge")
        salt = obj.get("salt")
        signature = obj.get("signature")
        number = obj.get("number")

        if algorithm != "SHA-256":
            raise AltchaError("INVALID_CHALLENGE", "Unsupported ALTCHA algorithm")
        if (
            not isinstance(number, int)
            or isinstance(number, bool)
            or number < 0
            or number > cls.MAX_SOLUTION_NUMBER
        ):
            raise AltchaError("INVALID_CHALLENGE", "Invalid ALTCHA solution number")
        if (
            not isinstance(salt, str)
            or not salt
            or len(salt) > 256
            or not isinstance(challenge, str)
            or len(challenge) != 64
            or not isinstance(signature, str)
            or len(signature) != 64
        ):
            raise AltchaError("INVALID_CHALLENGE", "Invalid ALTCHA challenge fields")

        if "?" not in salt:
            raise AltchaError("INVALID_CHALLENGE", "ALTCHA salt missing parameters")
        _nonce, query_part = salt.split("?", 1)
        try:
            params = parse_qs(query_part, keep_blank_values=False, strict_parsing=True)
            expires_vals = params.get("expires", [])
            tier_vals = params.get("tier", [])
            if len(expires_vals) != 1 or len(tier_vals) != 1:
                raise ValueError("Expected single expires and tier values")
            expires_unix = int(expires_vals[0])
            payload_tier = int(tier_vals[0])
        except Exception as exc:
            raise AltchaError("INVALID_CHALLENGE", "Invalid ALTCHA salt parameters") from exc

        now = int(time.time()) if now_unix is None else int(now_unix)
        # Strict exclusive upper bound (P2-2): now == expires is rejected
        if now >= expires_unix:
            raise AltchaError("CHALLENGE_EXPIRED", "ALTCHA verification challenge has expired")
        if expires_unix > now + cls.MAX_CLOCK_SKEW_FUTURE_SECONDS:
            raise AltchaError("INVALID_CHALLENGE", "ALTCHA challenge expiry out of bounds")
        if payload_tier < min_tier:
            raise AltchaError(
                "CHALLENGE_DIFFICULTY_TOO_LOW",
                "ALTCHA challenge difficulty is below current requirement; please refresh",
            )

        expected_challenge = hashlib.sha256(f"{salt}{number}".encode()).hexdigest()
        if not hmac.compare_digest(
            expected_challenge.encode("utf-8"), challenge.encode("utf-8")
        ):
            raise AltchaError("INVALID_CHALLENGE", "ALTCHA proof-of-work solution mismatch")

        expected_sig = hmac.new(
            hmac_key, expected_challenge.encode("ascii"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(expected_sig.encode("utf-8"), signature.encode("utf-8")):
            raise AltchaError("INVALID_CHALLENGE", "ALTCHA signature verification failed")

        challenge_hash = hashlib.sha256(expected_challenge.encode("ascii")).hexdigest()
        return challenge_hash, expires_unix

    @staticmethod
    def solve_challenge(challenge_data: dict[str, Any]) -> str:
        """Deterministically solve a challenge dict and return base64 payload (used in tests)."""
        salt = str(challenge_data["salt"])
        target = str(challenge_data["challenge"])
        maxnumber = int(challenge_data["maxnumber"])
        signature = str(challenge_data["signature"])
        algorithm = str(challenge_data.get("algorithm", "SHA-256"))
        for n in range(0, maxnumber + 1):
            digest = hashlib.sha256(f"{salt}{n}".encode()).hexdigest()
            if digest == target:
                payload = {
                    "algorithm": algorithm,
                    "challenge": target,
                    "number": n,
                    "salt": salt,
                    "signature": signature,
                }
                return base64.b64encode(
                    json.dumps(payload, separators=(",", ":")).encode("utf-8")
                ).decode("ascii")
        raise ValueError("Unable to solve ALTCHA challenge within maxnumber")

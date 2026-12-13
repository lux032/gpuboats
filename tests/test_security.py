"""Security unit tests: flock, vault per-account lock, PID-safe sweep, sanitizer, path guard."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from colab_casa.security import (
    AuthCrypto,
    CredentialVault,
    LogSanitizer,
    SingleInstanceError,
    SingleInstanceLock,
    safe_resolve_under,
)


def test_single_instance_lock(tmp_path: Path) -> None:
    lock_file = tmp_path / "cp.lock"
    l1 = SingleInstanceLock(lock_file)
    l2 = SingleInstanceLock(lock_file)
    l1.acquire()
    try:
        with pytest.raises(SingleInstanceError):
            l2.acquire()
    finally:
        l1.release()
    l2.acquire()
    l2.release()


async def test_credential_vault_and_pid_safe_sweep(tmp_path: Path) -> None:
    run_root = tmp_path / "shm"
    vault = CredentialVault(tmp_path / "vault", tmp_path / "master.key", run_root)
    secret = "1//0gSuperSecretRefreshTokenValue987654321"

    async with vault.isolated_env("acc-1") as (run_dir, env):
        cfg = Path(env["XDG_DATA_HOME"]) / "python_keyring" / "keyring_pass.cfg"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(f"[colab]\ntoken = {secret}\n", encoding="utf-8")
        assert run_dir.exists()

    assert list(run_root.iterdir()) == []
    enc = (tmp_path / "vault" / "acc-1.keyring.enc").read_bytes()
    assert secret.encode() not in enc

    # Create one alive-PID dir (current process) and one dead-PID dir (999999)
    alive_dir = run_root / f"acc-1-{os.getpid()}-aaaaaa"
    dead_dir = run_root / "acc-1-999999-bbbbbb"
    alive_dir.mkdir(parents=True)
    dead_dir.mkdir(parents=True)

    swept = vault.cleanup_stale_run_dirs()
    assert swept == 1
    assert alive_dir.exists()
    assert not dead_dir.exists()


def test_log_sanitizer_and_path_guard(tmp_path: Path) -> None:
    san = LogSanitizer()
    line = (
        "err: Authorization: Bearer ya29.secretToken123 "
        "refresh_token=1//0gLongSecretTokenValue12345"
    )
    clean = san.sanitize_line(line)
    assert "ya29." not in clean
    assert "1//0g" not in clean
    assert "[REDACTED]" in clean

    good = safe_resolve_under(tmp_path, "job-1/output.json")
    assert tmp_path.resolve() in good.parents
    with pytest.raises(ValueError):
        safe_resolve_under(tmp_path, "../../etc/passwd")
    with pytest.raises(ValueError):
        safe_resolve_under(tmp_path, "/etc/passwd")


def test_auth_crypto() -> None:
    plaintext, prefix, key_hash = AuthCrypto.generate_api_key()
    assert plaintext.startswith(prefix)
    assert AuthCrypto.verify_api_key(plaintext, key_hash) is True
    assert AuthCrypto.verify_api_key(plaintext + "x", key_hash) is False

    pw_hash = AuthCrypto.hash_password("correct-horse-battery")
    assert AuthCrypto.verify_password("correct-horse-battery", pw_hash) is True
    assert AuthCrypto.verify_password("wrong", pw_hash) is False

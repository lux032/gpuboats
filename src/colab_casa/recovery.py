"""Offline single-writer emergency authentication recovery (enforces SingleInstanceLock)."""

from __future__ import annotations

from pathlib import Path

from colab_casa.config import Settings
from colab_casa.models import UserRecord, UserRole
from colab_casa.security import AuthCrypto, SingleInstanceLock
from colab_casa.storage import Storage, UserNotFoundError


def _cleanup_setup_token(token_path: Path) -> None:
    try:
        if token_path.exists() and not token_path.is_symlink():
            size = token_path.stat().st_size
            if size > 0:
                with token_path.open("r+b") as fp:
                    fp.write(b"\x00" * size)
                    fp.flush()
        token_path.unlink(missing_ok=True)
    except OSError:
        pass


async def offline_create_admin(
    *,
    data_dir: Path,
    username: str,
    display_name: str,
    password: str,
) -> UserRecord:
    """Create an administrator account offline while holding Control Plane's SingleInstanceLock."""
    clean_username = AuthCrypto.validate_username(username)
    clean_display = display_name.strip() or clean_username
    AuthCrypto.validate_password(password)

    cfg = Settings(data_dir=data_dir)
    lock = SingleInstanceLock(cfg.lock_file_path)
    lock.acquire()
    storage = Storage(cfg.db_path)
    try:
        await storage.open()
        pw_hash = AuthCrypto.hash_password(password)
        user = await storage.create_user(
            username=clean_username,
            display_name=clean_display,
            password_hash=pw_hash,
            role=UserRole.ADMIN,
        )
        _cleanup_setup_token(cfg.setup_token_path)
        return user
    finally:
        await storage.close()
        lock.release()


async def offline_reset_password(
    *,
    data_dir: Path,
    username: str,
    new_password: str,
    enable_user: bool = False,
) -> UserRecord:
    """Reset a user's password offline and revoke all sessions under SingleInstanceLock."""
    clean_username = username.strip()
    if not clean_username:
        raise ValueError("Username cannot be empty")
    AuthCrypto.validate_password(new_password)

    cfg = Settings(data_dir=data_dir)
    lock = SingleInstanceLock(cfg.lock_file_path)
    lock.acquire()
    storage = Storage(cfg.db_path)
    try:
        await storage.open()
        found = await storage.get_user_auth_by_username(clean_username)
        if found is None:
            raise UserNotFoundError(f"User '{clean_username}' not found")
        target_user, _old_hash, _cred_ver = found
        pw_hash = AuthCrypto.hash_password(new_password)
        updated = await storage.admin_reset_password_atomic(
            target_user.id, new_password_hash=pw_hash
        )
        if enable_user and updated.disabled:
            updated = await storage.update_user_atomic(target_user.id, disabled=False)
        return updated
    finally:
        await storage.close()
        lock.release()

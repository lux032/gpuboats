"""Interactive headless OAuth2 setup that encrypts credentials into AES-256-GCM vault."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from colab_poc.credentials import CredentialVault

DATA_DIR = Path.home() / "colab-casa" / "poc_data"
ACCOUNT_ID = "acc-primary"


def main() -> int:
    vault = CredentialVault(
        vault_dir=DATA_DIR / "vault",
        master_key_path=DATA_DIR / "master.key",
    )
    swept = vault.cleanup_stale_run_dirs()
    if swept:
        print(f"Swept {swept} stale tmpfs run dirs before auth.")

    with vault.isolated_env(ACCOUNT_ID) as (_run_dir, env):
        print("Starting interactive `colab --auth oauth2 whoami` inside isolated tmpfs...")
        print("Follow the OAuth URL printed below to authorize this VM.\n")
        colab_bin = shutil.which("colab")
        if colab_bin is None:
            print("ERROR: `colab` executable not found in PATH.")
            return 1
        proc = subprocess.run(  # noqa: S603 - fixed args, resolved colab executable
            [colab_bin, "--auth", "oauth2", "whoami"],
            env=env,
            check=False,
        )
        rc = proc.returncode

    blob = DATA_DIR / "vault" / f"{ACCOUNT_ID}.keyring.enc"
    if rc == 0 and blob.exists():
        print(f"\n[OK] OAuth2 token encrypted into {blob} ({blob.stat().st_size} bytes).")
        print("[OK] Temporary /dev/shm run directory wiped.")
    else:
        print(f"\n[WARN] Auth exited with code {rc}; encrypted blob exists={blob.exists()}")
    return rc


if __name__ == "__main__":
    sys.exit(main())

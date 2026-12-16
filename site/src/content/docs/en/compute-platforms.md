---
title: "02. Compute Platforms"
description: "Connect Google Colab, CompShare, AutoDL, Kaggle Kernels, Modal Sandboxes, RunPod, and self-hosted SSH GPU hosts into one AES-256-GCM encrypted vault."
lang: "en"
slugKey: "compute-platforms"
chapter: "02"
updated: "2026-12-16"
---

# 02. Compute Platforms

GPU.Boats unifies **7 GPU compute platforms** (plus zero-cost `mock` mode) behind a single **Compute Platforms** console. Every API key, OAuth2 keyring, and SSH private key is encrypted at rest with **AES-256-GCM** inside `/data/vault/` and materialized exclusively in `/dev/shm` tmpfs only for the duration of an active provider call.

![Compute Platforms Overview](/screenshots/en/02-platforms-overview.png)

---

## Supported Platforms Matrix

Open **Platforms → + Add Platform** to filter by region, billing model, or self-hosted nodes and follow the 3-step guided wizard:

![Guided 3-Step Add Compute Platform Wizard](/screenshots/en/02-add-platform-wizard.png)

| Provider ID | Billing & Quota | Supported Accelerators | Scale-to-Zero Endpoints | Credential & Security Highlights |
| :--- | :--- | :--- | :---: | :--- |
| **`colab`** (Google Colab) | Google AI Pro / Ultra CU | T4 · L4 · G4 · A100 | Yes | Official OAuth2 terminal auth; per-account `$HOME` + `/dev/shm` tmpfs split; never touches Google passwords |
| **`compshare`** (UCloud GPU) | Pay-as-you-go (CNY) | RTX 4090 · 3090 · L40S · A100 · H100 · H200 | Yes | Forces `--no-us3 --no-cfs` to avoid monthly disk billing; max-price CNY cap + isolated tmpfs HOME |
| **`autodl`** (AutoDL Elastic) | Pay-as-you-go (CNY cash + voucher) | RTX 4090 · 3090 · L40S · A40 · A100 · H100 | Yes | Allowlists `*.autodl.com` only; two-phase `power_off` → verify → `release`; OpenSSH PEM only (password login stripped) |
| **`kaggle`** (Kaggle Kernels) | Free weekly GPU/TPU quota | CPU · T4 · L4 · TPU v5e-8 | **Batch Only** | Hardcodes `is_private=true`; tmpfs `0600` `kaggle.json`; strict 8 MB input bundle cap |
| **`modal`** (Modal Serverless) | Per-second billing (USD) | T4 · L4 · A10G · A100 · H100 | Yes | Read-only `whoami` probe + bounded timeout cancellation + isolated Sandbox per `installation_id` |
| **`runpod`** (RunPod On-Demand) | Per-second billing (USD) | RTX 4090 · L40S · A100 · H100 | Yes | Allowlists `api.runpod.io` HTTPS GraphQL; auto-generates sealed Ed25519 SSH keypair injected via `PUBLIC_KEY` with TOFU host-key pinning |
| **`ssh`** (Self-Hosted Linux) | Own hardware (0% markup) | Any CUDA GPU / CPU | Yes | Strict OpenSSH (`BatchMode=yes`, `StrictHostKeyChecking=yes`, `IdentitiesOnly=yes`); Linux `/proc` + `pidfd` exact PID cleanup |
| **`mock`** (Local Simulator) | Virtual 1000 CU (0 real spend) | All cards | Yes | Deterministic zero-cost testing and workflow verification |

---

## Option 1: Google Colab Subscription

Best for developers with Google AI Pro / Ultra subscriptions who want to use bundled Compute Units without additional cloud invoices.

1. In the console, go to **Platforms → + Add Platform → Google Colab Subscription** and register an account ID (e.g. `colab-pro-1`) and display label (e.g. `Google Colab Pro (Primary)`).
2. Run the one-time official OAuth2 authorization flow directly on the host or inside the Docker container:
   ```bash
   # Docker Compose
   docker compose exec -it gpu-boats \
     /app/.venv/bin/gpu-boats accounts auth colab-pro-1 --data-dir /data

   # Zero-Docker local
   uv run --no-dev gpu-boats accounts auth colab-pro-1
   ```
3. Open the Google authorization link printed in the terminal and paste the verification code back. GPU.Boats seals the keyring into `/data/vault/` and wipes `/dev/shm` immediately.
4. Return to the console and click **Sync Usage** to inspect your live CU balance.

> **TIP**
>
> Set a **Monthly CU Cap (`max_monthly_cu`, 30-day rolling window)** on every account. It unifies batch job spend (including cancelled jobs that already started) and Scale-to-Zero endpoint spend so no single workflow can drain your subscription quota.

---

## Option 2: Self-Hosted Linux SSH GPU/CPU Node

Connect any on-premise, homelab, or VPC Linux server with an NVIDIA GPU (RTX 4090, L4, A100, etc.) or CPU directly over strict OpenSSH with zero remote daemon installation.

### Step 1: Prepare a dedicated SSH keypair and pinned host key

Create a **dedicated non-root compute user** on the target host (do **not** grant `docker` group or passwordless `sudo`), and add your public key to `~/.ssh/authorized_keys`.

Verify the host's `ed25519` fingerprint out-of-band (compare against `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub` on the node), then save `known_hosts.txt`:

```bash
ssh-keyscan -H -t ed25519 <node-ip-or-host> > known_hosts.txt
ssh-keygen -lf known_hosts.txt
```

### Step 2: Generate `ssh.json` under `umask 077`

Protect the temporary credentials file from other local users from the moment it is created:

```bash
(
  umask 077
  python3 - << 'PY' > ssh.json
import json, pathlib

creds = {
    "host": "10.20.0.93",
    "user": "gpuworker",
    "port": 22,
    "private_key_pem": pathlib.Path("~/.ssh/gpu_node_ed25519").expanduser().read_text(),
    "known_hosts": pathlib.Path("known_hosts.txt").read_text().strip(),
    "remote_root": "/home/gpuworker/.cache/gpu-boats-sessions",
    "python_bin": "python3",
}
print(json.dumps(creds, indent=2))
PY
)
```

### Step 3: Import via CLI over HTTPS and shred the plaintext file

```bash
export GPU_BOATS_URL="https://gpu.example.com"
export GPU_BOATS_API_KEY="gb_your_admin_key"

gpu-boats accounts create ssh-rtx4090-node "On-Prem RTX 4090 Node" \
  --provider ssh \
  --credentials-file ssh.json

# Remove local plaintext credentials immediately after Vault sealing
rm -f ssh.json
```

> **NOTE**
>
> **OS isolation boundary for bare SSH hosts**:
> - Every SSH execution writes a randomized `run-<12hex>.py` script under an isolated `.gb_exec/` directory with `PYTHONSAFEPATH=1` (physically separated from input data), sets `GPUBOATS_WORKDIR`, and cleans up processes using Linux `pidfd_open + pidfd_send_signal` and `/proc` verification (Linux compute hosts only).
> - Because unprivileged bare SSH lacks kernel cgroups isolation, if you run untrusted third-party scripts, isolate the compute user further with a dedicated restricted Linux account, systemd user scope, or container boundary on the target host.

---

## Option 3: CompShare / AutoDL / Kaggle / Modal / RunPod

All 5 remaining cloud providers include guided 3-step onboarding forms right inside the console:

1. Open **Platforms → + Add Platform** and filter by `China`, `Global`, or `Self / Mock`.
2. Click your provider card to enter **Step 2 (Configure & Register)** and supply its credentials (for RunPod, supply only your API key—GPU.Boats automatically generates and seals an ephemeral Ed25519 SSH keypair for pod execution; for CompShare, configure an optional CNY/hour `max_price` ceiling; for AutoDL, supply an OpenSSH PEM private key and register its public key in your AutoDL console).
3. Submit to reach **Step 3 (Verify & Launch)** and click **Sync Usage** to confirm connectivity and live balance.

---

## Fail-Closed Account Freezing & Unfreezing

GPU.Boats enforces **Fail-Closed billing protection**—preferring a conservative account freeze over silent overnight GPU spend:

- Whenever a remote `stop_runtime` call fails or absence cannot be confirmed via `list_sessions`, the scheduler marks the account **`frozen`**, blocking all new job dispatches and endpoint wakes on that account.
- Log in to the upstream cloud console to verify that no GPU instance remains running. If any runtime stays in `unknown`/`stopping` or any endpoint stays in `error`/`stopping`, resolve it via the audited admin escape hatch (`POST /api/v1/runtimes/<runtime_id>/acknowledge-stopped` or `POST /api/v1/endpoints/<endpoint_id>/acknowledge-stopped`), then unfreeze the account from the console or CLI:
  ```bash
  gpu-boats accounts unfreeze <account_id>
  ```
- **Upgrading legacy databases**: After upgrading from older schema versions, historical queued jobs or frozen records whose mode cannot be proven are isolated as `legacy_unknown` so they never auto-dispatch to paid live GPUs. Administrators can explicitly promote them via `POST /api/v1/jobs/<job_id>/confirm-mode?target_mode=live` or cancel them.

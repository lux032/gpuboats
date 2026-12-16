---
title: "02. Compute Platforms"
description: "Connect Google Colab, CompShare, AutoDL, Modal Sandboxes, RunPod, Kaggle Kernels, and self-hosted SSH GPU hosts into one encrypted vault."
lang: "en"
slugKey: "compute-platforms"
chapter: "02"
updated: "2026-12-15"
---

# 02. Compute Platforms

GPU.Boats manages **7 GPU compute providers** from a unified **Compute Platforms** page. Every credential is encrypted with **AES-256-GCM** inside `/data/vault/` and never stored in SQLite or returned by any API endpoint.

![Compute Platforms Overview](/screenshots/02-platforms-overview.png)

---

## Platform Matrix

| Platform | Region / Fit | Accelerators | Scale-to-Zero Endpoints | Credential Storage |
| :--- | :--- | :--- | :---: | :--- |
| **Google Colab** | Global (AI Pro / Ultra CU) | T4 · L4 · G4 · A100 · H100 | Yes | Isolated OAuth2 keyring in AES-256-GCM Vault |
| **CompShare (UCloud)** | China Mainland | RTX 4090 · 5090 · A100 · H200 | Yes | Public/Private API keys + `compshare-cli` |
| **AutoDL** | China Mainland | RTX 3090 · 4090 · A100 · H800 | Yes | OpenAPI Token + OpenSSH PEM key (password login disabled) |
| **Modal Sandboxes** | Global Serverless | T4 · L4 · A10G · L40S · A100 · H100 | Yes | Token ID + Secret via isolated bridge subprocess |
| **RunPod** | Global Cloud | RTX 4090 · L4 · A100 · H100 | Yes | GraphQL API key + ephemeral Ed25519 SSH keypair |
| **Kaggle Kernels** | Free Weekly 30h Quota | T4x2 · P100 · TPU v3-8 | Batch Only | Username + API key (`is_private=True` hardcoded) |
| **Self-Hosted SSH** | Local / Homelab / VPC | Any CUDA GPU | Yes | Ed25519 key + pinned `known_hosts` (no TOFU bypass) |

---

## Guided 3-Step Onboarding Wizard

Open **Compute Platforms** → **Add Platform** to launch the guided wizard:

![Guided 3-Step Add Compute Platform Wizard](/screenshots/02-add-platform-wizard.png)

### 1. Google Colab (OAuth2 Vault Isolation)

1. Register an account ID (e.g. `colab-pro-1`) in the wizard.
2. Run the one-time interactive authorization command directly on the host or inside the Docker container:

```bash
# Docker Compose
docker compose exec -it gpu-boats /app/.venv/bin/gpu-boats accounts auth colab-pro-1

# Zero-Docker local
uv run gpu-boats accounts auth colab-pro-1
```

3. Paste the OAuth2 authorization code when prompted. GPU.Boats seals the keyring immediately into `/data/vault/colab-pro-1.enc` and wipes the tmpfs directory.
4. Click **Verify Auth & Sync Balance** in Step 3 to inspect your live CU balance.

### 2. CompShare & AutoDL (China Mainland Direct)

- **CompShare**: Enter your UCloud Public Key, Private Key, region (e.g. `cn-wlcb`), and optional `max_price` (CNY/hour safety ceiling). ModelScope mirror acceleration is enabled by default.
- **AutoDL**: Enter your OpenAPI Token, region sign (e.g. `west-B`), and an **OpenSSH PEM private key** (add the matching public key in your AutoDL console). Password/sshpass authentication is strictly prohibited; shutdown uses a fail-closed two-phase `power_off` → verify shutdown → `release` sequence.

### 3. Modal & RunPod (Global Serverless & On-Demand Pods)

- **Modal**: Provide `token_id` and `token_secret` (plus optional workspace `environment` and `idle_timeout_seconds`). Every sandbox is tagged with your `installation_id` so GPU.Boats never touches unrelated workloads in your Modal account.
- **RunPod**: Enter your RunPod API key. GPU.Boats can automatically generate and seal an Ed25519 SSH keypair for encrypted pod script execution (env secrets are streamed exclusively via `stdin`, never `argv`).

### 4. Kaggle Kernels & Self-Hosted SSH

- **Kaggle**: Enter your Kaggle username and API key. Every pushed batch kernel is hardcoded to `is_private=True` so your scripts and datasets are never published publicly.
- **Self-Hosted SSH**: For maximum host security, SSH private keys and pinned `known_hosts` are configured via the host-side encrypted vault CLI rather than uploaded over HTTP.

---

## Account Freezing & Unfreezing (Safety Fuse)

If GPU.Boats cannot verify that a remote GPU stopped (for example due to an upstream outage), it automatically marks that account **`frozen`** to stop further billing. Once the reconciler confirms cleanup—or after you verify absence in your cloud console—click **Unfreeze** (admin scope required).

Next: [03. Quick Start & 60+ Open-Source Models →](/docs/quick-start/)

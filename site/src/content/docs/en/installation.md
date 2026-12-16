---
title: "01. Installation & First-Time Setup"
description: "Deploy GPU.Boats in production with Docker Compose + Caddy TLS 1.3 PQC or launch locally in 5 minutes with Zero-Docker uv."
lang: "en"
slugKey: "installation"
chapter: "01"
updated: "2026-12-15"
---

# 01. Installation & First-Time Setup

Choose between **Docker Compose + Caddy (recommended for servers)** or **Zero-Docker `uv` (recommended for 5-minute local evaluation)**.

---

## System Requirements

| Requirement | Production (Docker Compose) | Local Zero-Docker (`uv`) |
| :--- | :--- | :--- |
| Operating System | Linux (Debian 13 / Ubuntu 24.04+) | Linux / macOS |
| Runtime | Docker Engine 27+ & Compose v2 | `uv` + Python `3.15.3` + Node.js `26 LTS` (for frontend build) |
| Compute | 2 vCPU / 2 GB RAM / 20 GB disk | 2 vCPU / 2 GB RAM |
| Networking | Ports `80` & `443` (automatic Let's Encrypt TLS 1.3 PQC) | Binds to `127.0.0.1:8000` by default |

> **IMPORTANT**
>
> GPU.Boats uses a **single-writer SQLite WAL architecture** (`Granian --workers 1` + `flock` exclusive lock). Never increase `--workers` or mount the same `/data` volume across multiple writer processes.

---

## Option A: Docker Compose + Caddy (Recommended)

The default `compose.yaml` starts two isolated containers: `gpu-boats` (non-root user `boats`, UID `10001`, `/dev/shm` tmpfs mounted `noexec,nosuid`) and `caddy:2.10-alpine` (automatic HTTPS with TLS 1.3 preferring post-quantum **`X25519MLKEM768`**).

### Step 1: Clone and configure `.env`

```bash
git clone https://github.com/web-casa/gpuboats.git
cd gpuboats
cp .env.example .env
```

Edit `.env` with your production domain:

```bash
GPU_BOATS_DOMAIN=gpu.example.com
GPU_BOATS_ALLOWED_ORIGINS=https://gpu.example.com
GPU_BOATS_PROVIDER_MODE=colab
GPU_BOATS_ALTCHA_ENABLED=true
```

### Step 2: Start services

```bash
docker compose up -d --build
docker compose ps
```

Verify health once Caddy issues your TLS certificate:

```bash
curl -fsS https://gpu.example.com/healthz
# Expected: {"status":"ok", ...}
```

### Step 3: Read the one-time Setup Token

On first launch (when zero users exist in SQLite), GPU.Boats writes a one-time setup token to `/data/.setup_token` (mode `0600`) and **never prints it in logs**.

```bash
docker compose exec gpu-boats cat /data/.setup_token
```

---

## Option B: Zero-Docker Local Launch

Ideal for evaluating the UI on your workstation or a private server without Docker:

```bash
git clone https://github.com/web-casa/gpuboats.git
cd gpuboats

# 1. Sync locked Python 3.15.3 environment
uv sync --python 3.15.3

# 2. Build the React 19 + Tailwind CSS v4 Console
(cd web && npm ci && npm run build)

# 3. Launch Control Plane + Web UI (mock mode spends 0 CU)
uv run gpu-boats up --provider-mode mock
```

> **NOTE**
>
> On Linux, `CredentialVault` isolates decrypted keys inside `/dev/shm/gpu-boats-run` (mode `0700`). On macOS or hosts without writable `/dev/shm`, GPU.Boats automatically falls back to a per-user `0700` temp directory and prints a startup reminder so you can point `GPU_BOATS_RUN_ROOT` to a RAM disk if desired.

To run real Google Colab GPUs locally, install the official CLI in an isolated `uv tool` environment:

```bash
uv tool install --python 3.15.3 --with keyrings.alt==5.0.2 google-colab-cli==0.8.1
```

---

## First-Time Web Initialization & Login

Open your console URL (`https://gpu.example.com` or `http://127.0.0.1:8000`):

![First-Time Administrator Initialization Wizard](/screenshots/01-setup-wizard.png)

1. Paste the **one-time Setup Token** read from `/data/.setup_token` (or `~/.local/share/gpu-boats/.setup_token`).
2. Set your administrator username and a strong password (minimum 10 characters; hashed with **Argon2id**).
3. Wait ~100 ms for the local **ALTCHA** Web Worker to solve the SHA-256 proof-of-work challenge—zero third-party CAPTCHA requests ever leave your browser.
4. Click **Create Admin & Sign In**. The `.setup_token` file is wiped immediately on success.

![Sign-in screen with self-hosted ALTCHA SHA-256 PoW](/screenshots/01-login-altcha.png)

Next: [02. Connect Your Compute Platforms →](/docs/compute-platforms/)

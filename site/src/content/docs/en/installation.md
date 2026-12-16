---
title: "01. Installation & First-Time Setup"
description: "Deploy GPU.Boats in production with Docker Compose + Caddy TLS 1.3 PQC or launch locally with Zero-Docker uv, plus full .env reference and upgrade guide."
lang: "en"
slugKey: "installation"
chapter: "01"
updated: "2026-12-16"
---

# 01. Installation & First-Time Setup

Pick the setup path that fits your comfort level: **One-Command VPS Installer (`install.sh`)**, **AI Harness Deployment Prompt** (let your AI coding agent install it for you), **Manual Docker Compose + Caddy**, or **Zero-Docker `uv` Local Launch**.

---

## Option 0 (Easiest): One-Command VPS Installer (`install.sh`)

On any fresh Linux VPS (Debian, Ubuntu, Rocky, CentOS, etc.), run a single command to launch the guided bilingual installer:

```bash
# Download, inspect, and run (recommended)
curl -fsSLO https://gpu.boats/install.sh
bash install.sh

# Or run directly (reads interactive prompts from /dev/tty safely)
curl -fsSL https://gpu.boats/install.sh | bash
```

> **TIP**
>
> `https://gpu.boats/install.sh` is identical to [`install.sh`](https://github.com/web-casa/gpuboats/blob/main/install.sh) in the repository root. You can preview preflight checks and the generated `.env` without modifying the host via `bash install.sh --dry-run --domain gpu.example.com --yes`.

**Built-in beginner guardrails**:
1. Checks RAM/swap & free disk (warns with a copy-ready 2 GB swap command if RAM < 2 GB to avoid build OOMs);
2. Detects and optionally installs official Docker Engine & Compose v2;
3. Supports **both access modes safely**:
   - **Domain HTTPS mode (Recommended)**: Pre-checks ports `80`/`443` and DNS A records, writes an exact `0600` `.env` (eliminating `403 CSRF_FAILED`), and starts Caddy with automatic TLS 1.3 + `X25519MLKEM768` PQC;
   - **No-Domain Safe SSH Tunnel mode**: Binds strictly to `127.0.0.1:8000` (never exposing plaintext HTTP auth publicly) and prints a ready-to-copy `ssh -N -L 8000:127.0.0.1:8000` command for your laptop.
4. **Built-in day-2 operations & idempotent safety**: Re-running `install.sh` (including `--yes`) on an existing `.env` automatically preserves your configuration and routes to `--upgrade` unless `--overwrite-env` is explicitly passed (which saves a `0600` `.env.bak.<ts>` backup first). `--upgrade` takes an online SQLite WAL snapshot when running or a consistent offline `/data` volume backup when stopped, aborting fail-closed if backup fails. Also supports `--dry-run`, `--status`, and `--uninstall` (preserves `/data` & `master.key` by default):
   ```bash
   # Non-interactive install (domain HTTPS)
   bash install.sh --domain gpu.example.com --mode colab --install-docker --yes

   # Non-interactive install (no-domain SSH tunnel + 0-CU mock demo)
   bash install.sh --local-tunnel --mode mock --install-docker --yes

   # Online WAL snapshot backup + upgrade
   bash /opt/gpu-boats/install.sh --upgrade
   ```

---

## Option 0.5 (Let AI Deploy It): AI Harness Prompt

Using **Antigravity**, **Claude Code**, **Codex**, **OpenCode**, or **Cursor**? Copy the prompt below (or fetch raw Markdown at [deploy-prompt.md](/deploy-prompt.md)), fill in the first 3 lines—or leave them blank so the agent asks you—and let your AI harness preflight, confirm, deploy, and verify everything safely:

```markdown
Please securely install, configure, and verify **GPU.Boats** (self-hosted GPU compute control plane & Scale-to-Zero model serving platform) on my Linux VPS (or local machine).

### My Deployment Parameters (ask me briefly for anything left blank)
- **Target Host**: `<SSH target like "ssh root@1.2.3.4" / "ssh my-vps", or "local machine">`
- **Access Mode**: `<domain pointing to this VPS e.g. gpu.example.com, OR "no domain — use safe SSH tunnel">`
- **Initial Provider Mode**: `<default: colab (live GPU clouds); use mock for 0-CU evaluation>`
- **Also configure local AI Harness MCP (`FastMCP 4`)?**: `<optional: yes / later>`

### Mandatory Security & Architecture Guardrails
1. **Preserve Single-Writer SQLite WAL**: GPU.Boats runs `Granian --workers 1` + `flock`. Never increase `--workers` or mount `/data` across multiple writers.
2. **Never Expose Plaintext HTTP Auth to the Public Internet**:
   - **Domain mode**: Run the full `compose.yaml` stack with Caddy 2.10+ (automatic HTTPS, TLS 1.3 preferring post-quantum `X25519MLKEM768`). Set `GPU_BOATS_ALLOWED_ORIGINS=https://<domain>`, `GPU_BOATS_COOKIE_SECURE=always`, and `GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH=false`.
   - **No-domain mode**: Bind port `8000` strictly to `127.0.0.1:8000` via `compose.override.yaml` and run only the `gpu-boats` service (no Caddy). Access exclusively via local `ssh -N -L 8000:127.0.0.1:8000`—never expose `0.0.0.0:8000` publicly.
3. **Valid Configuration Values**: `GPU_BOATS_COOKIE_SECURE` only accepts `always`, `auto`, or `never` (never `true`/`false`); keep `GPU_BOATS_ALTCHA_ENABLED=true`; set `.env` permissions to `0600`.
4. **Zero Secret Leakage**: Never print `/data/.setup_token`, passwords, API keys, or cloud credentials in chat output or commit them to Git.
5. **Repository Fallback**: Try `https://github.com/web-casa/gpuboats.git` first; if it returns 404, automatically fall back to `https://github.com/web-casa/colabcasa.git`.

### Execute in 5 Structured Steps (Confirm Before Write Actions)
1. **Read-Only Preflight**: Clarify missing parameters; check OS, RAM/swap (warn if <2 GB RAM without swap), disk space, Docker Engine & Compose v2; in domain mode, check ports 80/443 and DNS A record.
2. **Confirm Plan**: Report preflight results, target directory (default `/opt/gpu-boats`), and access mode, then ask for confirmation before making changes.
3. **Deploy**: Prefer downloading/inspecting `install.sh` (`https://gpu.boats/install.sh` or repo root) and running non-interactively:
   - Domain mode: `bash install.sh --domain <domain> --mode <colab|mock> --install-docker --yes`
   - Tunnel mode: `bash install.sh --local-tunnel --mode <colab|mock> --install-docker --yes`
4. **End-to-End Verification**: Confirm `docker compose ps` (`healthy`), `/healthz` HTTP 200, `/api/v1/auth/status`, and `openssl s_client` TLS 1.3 verification in domain mode.
5. **Safe Handover**: Return console URL (or `ssh -N -L 8000:127.0.0.1:8000 ...` tunnel command), the command `docker exec gpu-boats cat /data/.setup_token` (do not print the token yourself), Colab OAuth command, and `--upgrade` command; if MCP setup was requested, wait for me to mint a scoped API key before configuring `gpu-boats mcp serve`.
```

---

## System Requirements

| Requirement | Production (Docker Compose) | Local Zero-Docker (`uv`) |
| :--- | :--- | :--- |
| Operating System | Linux (Debian 13 / Ubuntu 24.04+) | Linux / macOS |
| Runtime | Docker Engine 27+ & Compose v2/v5 | `uv` + Python `3.15.3` + Node.js `26 LTS` (for frontend build) |
| Compute | 2 vCPU / 2 GB RAM / 20 GB disk | 2 vCPU / 2 GB RAM |
| Networking | Ports `80` & `443` (automatic Let's Encrypt TLS 1.3 PQC) | Binds to `127.0.0.1:8000` by default |

> **IMPORTANT**
>
> GPU.Boats uses a **single-writer SQLite WAL architecture** (`Granian --workers 1` + `flock` exclusive lock). Never increase `--workers` or mount the same `/data` volume across multiple writer processes.

---

## Option A: Docker Compose + Caddy (Recommended)

The default `compose.yaml` starts two isolated containers: `gpu-boats` (non-root user `boats`, UID `10001`, `/dev/shm` tmpfs mounted `noexec,nosuid`) and `caddy:2.10-alpine` (automatic HTTPS with TLS 1.3 preferring post-quantum **`X25519MLKEM768`** key exchange).

### Step 1: Clone and configure `.env`

```bash
git clone https://github.com/web-casa/gpuboats.git
cd gpuboats
cp .env.example .env
chmod 600 .env
```

Edit `.env` with your production domain and security defaults:

```ini
# Public domain served by Caddy (automatic HTTPS certificate)
GPU_BOATS_DOMAIN=gpu.example.com

# MUST match the exact browser origin (otherwise sign-in & writes return 403 CSRF_FAILED)
GPU_BOATS_ALLOWED_ORIGINS=https://gpu.example.com

# Runtime mode: "colab" for live GPU scheduling, "mock" for zero-CU evaluation
GPU_BOATS_PROVIDER_MODE=colab

# Keep hardened authentication defaults enabled
GPU_BOATS_ALTCHA_ENABLED=true
GPU_BOATS_COOKIE_SECURE=always
GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH=false
GPU_BOATS_TRUST_PROXY_HEADERS=true
GPU_BOATS_TRUSTED_PROXY_CIDRS=172.30.99.2/32

# Optional: one-time headless initial admin creation (ignored once any user exists)
# GPU_BOATS_ADMIN_USERNAME=admin
# GPU_BOATS_ADMIN_PASSWORD=UseAStrongPasswordAtLeast10Chars

# Artifact backend: local (stored in /data) or s3 (see Chapter 06)
GPU_BOATS_ARTIFACT_BACKEND=local
```

> **WARNING**
>
> **Two common configuration pitfalls**:
> 1. **`GPU_BOATS_ALLOWED_ORIGINS` must match your exact `https://<domain>` origin** (including scheme and any non-standard port), otherwise sign-in or write actions fail with `403 CSRF_FAILED` (`Origin header does not match allowed application origin`).
> 2. **`GPU_BOATS_COOKIE_SECURE` only accepts `always`, `auto`, or `never`** (do **not** use `true`/`false`). Keep `always` for public HTTPS deployments.

### Step 2: Build and start services

```bash
docker compose up -d --build
docker compose ps
```

When `gpu-boats` reports **`Up ... (healthy)`**, the control plane, web console assets, and SQLite migrations are ready. Verify health:

```bash
curl -fsS https://gpu.example.com/healthz
# Expected: {"status":"ok", ...}
```

### Step 3: Verify TLS 1.3 Post-Quantum Handshake (Optional)

With OpenSSL 3.5+, verify that Caddy negotiates TLS 1.3 and `X25519MLKEM768`:

```bash
openssl s_client -connect gpu.example.com:443 -servername gpu.example.com \
  -verify_return_error -verify_hostname gpu.example.com </dev/null 2>&1 \
  | grep -E "Verify return code|Protocol|Cipher|Negotiated TLS1.3 group"
```

Expected output includes `Protocol : TLSv1.3`, `Negotiated TLS1.3 group: X25519MLKEM768`, and `Verify return code: 0 (ok)`.

---

## Option B: Zero-Docker Local Launch

Ideal for evaluating the full UI on a workstation or private server without Docker:

```bash
git clone https://github.com/web-casa/gpuboats.git
cd gpuboats

# 1. Build the React 19 + Tailwind CSS v4 Console (required on first source checkout)
(cd web && npm ci --no-audit --no-fund && npm run build)

# 2. Sync locked Python 3.15.3 runtime dependencies
uv sync --python 3.15.3 --locked --no-dev

# 3. Inspect local prerequisites (Python 3.15.3, /dev/shm, OpenSSH, CLIs, web/dist)
uv run --no-dev gpu-boats doctor

# 4. Launch Control Plane + Web UI (mock spends 0 CU; use colab for live GPUs)
uv run --no-dev gpu-boats up --provider-mode mock --host 127.0.0.1 --port 8000 --no-open
```

- **Install optional cloud provider CLIs** into isolated `uv tool` environments (already pre-installed in the Docker image):
  ```bash
  uv tool install --python 3.15.3 --with keyrings.alt==5.0.2 google-colab-cli==0.8.1
  uv tool install --python 3.15.3 compshare-cli==0.5.9
  uv tool install --python 3.15.3 kaggle==2.2.5
  ```
- **Running Zero-Docker on a remote Linux server**: `gpu-boats up` binds strictly to `127.0.0.1:8000` to prevent plaintext authentication over untrusted networks. Tunnel safely over SSH instead of exposing port `8000` publicly:
  ```bash
  ssh -N -L 8000:127.0.0.1:8000 your-user@your-server
  # Then open http://127.0.0.1:8000 in your local browser
  ```

> **NOTE**
>
> On Linux, `CredentialVault` isolates decrypted keys inside `/dev/shm/gpu-boats-run` (mode `0700`). On macOS or hosts without writable `/dev/shm`, GPU.Boats falls back to a per-user `0700` temp directory and logs a startup notice so you can point `GPU_BOATS_RUN_ROOT` to a RAM disk if desired.

---

## First-Time Web Initialization & Login

### 1. Read the one-time Setup Token

When zero users exist in SQLite and `GPU_BOATS_ADMIN_USERNAME/PASSWORD` are not set, GPU.Boats writes a high-entropy one-time setup token to `/data/.setup_token` (mode `0600`) and **never prints it to logs or stdout**:

```bash
# Docker Compose
docker compose exec gpu-boats cat /data/.setup_token

# Zero-Docker local (default data dir ~/.local/share/gpu-boats)
cat ~/.local/share/gpu-boats/.setup_token
```

### 2. Complete the First-Time Setup Wizard

Open your console URL (`https://gpu.example.com` or `http://127.0.0.1:8000`):

1. Wait ~200–600 ms for the local Web Worker **ALTCHA SHA-256 PoW** challenge to pass (zero third-party CAPTCHA requests).
2. Paste the `gb_setup_...` token, choose an administrator username, display name, and a strong password (**at least 10 characters**, hashed with **Argon2id**).
3. Click **Create Administrator**. GPU.Boats immediately deletes `.setup_token` and issues an `HttpOnly; SameSite=Strict` session cookie.

![First-Time Administrator Initialization Wizard](/screenshots/en/01-setup-wizard.png)

### 3. Everyday Sign-In

Once initialized, administrators and team members sign in via the standard login screen protected by self-hosted ALTCHA PoW, adaptive IP + username rate limiting, and CSRF Origin validation:

![Sign-in screen with self-hosted ALTCHA SHA-256 PoW](/screenshots/en/01-login-altcha.png)

> **TIP**
>
> **Remember this device** keeps sessions active for 7 days by default (configurable via `GPU_BOATS_SESSION_TTL_HOURS`). You can revoke every device instantly from the top-right user menu or [06. Teams, S3 Storage & Recovery](/docs/team-security/).

---

## Complete `.env` Environment Variables Reference

All runtime settings use the `GPU_BOATS_` prefix (full template in [`.env.example`](https://github.com/web-casa/gpuboats/blob/main/.env.example)):

| Variable | Default / Example | Allowed Values & Purpose |
| :--- | :--- | :--- |
| `GPU_BOATS_DOMAIN` | `gpu.boats` | Public hostname served by Caddy for automatic Let's Encrypt TLS |
| `GPU_BOATS_PROVIDER_MODE` | `colab` | `colab` (live cloud GPU scheduling) or `mock` (0-CU local evaluation) |
| `GPU_BOATS_BOOTSTRAP_API_KEY` | *(empty)* | Optional high-entropy admin Bearer key (`gb_boot0000_...`) for headless CLI/MCP bootstrap |
| `GPU_BOATS_ALTCHA_ENABLED` | `true` | Enables self-hosted Web Worker SHA-256 PoW on setup & sign-in |
| `GPU_BOATS_SESSION_TTL_HOURS` | `168` | Browser session lifetime in hours when "Remember this device" is checked |
| `GPU_BOATS_COOKIE_SECURE` | `always` | `always` / `auto` / `never` — keep `always` behind HTTPS |
| `GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH` | `false` | Must stay `false` in production; blocks plaintext HTTP auth |
| `GPU_BOATS_TRUST_PROXY_HEADERS` | `true` | Trusts `X-Forwarded-*` headers only from `GPU_BOATS_TRUSTED_PROXY_CIDRS` |
| `GPU_BOATS_TRUSTED_PROXY_CIDRS` | `172.30.99.2/32` | Comma-separated proxy CIDRs (matches Caddy's static bridge IP in `compose.yaml`) |
| `GPU_BOATS_ALLOWED_ORIGINS` | `https://gpu.boats` | Exact allowed browser origins for CSRF protection |
| `GPU_BOATS_ADMIN_USERNAME` | *(unset)* | Optional one-time headless admin username (requires password; remove after boot) |
| `GPU_BOATS_ADMIN_PASSWORD` | *(unset)* | Optional one-time headless admin password (≥10 chars; ignored once any user exists) |
| `GPU_BOATS_GPU_KILL_SWITCH` | `false` | Startup kill switch; when `true`, rejects all new GPU jobs & endpoint wakes (`503 GPU_KILL_SWITCH_ACTIVE`) |
| `GPU_BOATS_ALLOW_PRIVATE_WEBHOOKS` | `false` | Allows RFC1918 webhook targets for LAN testing (cloud IMDS remains permanently blocked) |
| `GPU_BOATS_WEBHOOK_TIMEOUT_SECONDS` | `10.0` | Per-attempt outbound webhook HTTP timeout in seconds |
| `GPU_BOATS_MAX_WARM_ENDPOINTS_PER_ACCOUNT` | `1` | Max simultaneous non-sleeping model endpoints per compute account |
| `GPU_BOATS_MAX_TOTAL_WARM_ENDPOINTS` | `2` | Global cap on simultaneous non-sleeping model endpoints |
| `GPU_BOATS_MAX_ARTIFACT_BYTES` | `52428800` | Max single upload/download artifact size in bytes (default `50 MiB`) |
| `GPU_BOATS_ARTIFACT_BACKEND` | `local` | `local` (`/data/artifacts`) or `s3` (AWS S3 / Cloudflare R2 / HTTPS MinIO) |
| `GPU_BOATS_S3_ENDPOINT_URL` | *(empty)* | Leave empty for AWS S3; set HTTPS endpoint URL for R2 or MinIO |
| `GPU_BOATS_S3_BUCKET` | *(unset)* | Target S3/R2 bucket name when `ARTIFACT_BACKEND=s3` |
| `GPU_BOATS_S3_REGION` | `auto` | Region (`auto` for Cloudflare R2, e.g. `us-east-1` for AWS/MinIO) |
| `GPU_BOATS_S3_PREFIX` | `gpu-boats/` | Optional object key prefix inside the bucket |
| `GPU_BOATS_S3_ACCESS_KEY_ID` | *(unset)* | S3/R2 access key ID |
| `GPU_BOATS_S3_SECRET_ACCESS_KEY` | *(unset)* | S3/R2 secret access key |

---

## Production Upgrades & Safe Rollback

Before pulling a new release, take an online SQLite WAL snapshot (never raw-copy `gpu_boats.db` while running):

```bash
# 1. Record current commit hash for rollback & snapshot SQLite online
git rev-parse --short HEAD
docker compose exec gpu-boats python3 -c \
  "import sqlite3; s=sqlite3.connect('/data/gpu_boats.db'); d=sqlite3.connect('/data/pre-upgrade.db'); s.backup(d); d.close(); s.close()"

# 2. Pull latest release and rebuild cleanly
git pull --ff-only origin main
docker compose up -d --build
docker compose ps
```

If an upgrade needs rollback, stop `gpu-boats`, check out the previous tag/commit, restore `/data/pre-upgrade.db` (if a schema migration ran), and start again with `docker compose up -d --build`.

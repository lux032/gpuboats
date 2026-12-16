---
title: "06. Teams, S3 Storage & Recovery"
description: "Configure 2-tier team RBAC, offload artifacts to S3/R2/MinIO, protect /data & master.key backups, perform offline admin password recovery, and troubleshoot production issues."
lang: "en"
slugKey: "team-security"
chapter: "06"
updated: "2026-12-16"
---

# 06. Teams, S3 Storage & Operations Recovery

Manage multi-user access safely, monitor active runtimes via A2UI Quick Dispatch, offload artifacts to S3-compatible object storage, protect `/data` backups, and troubleshoot production deployments.

---

## 1. Compute Overview & A2UI Quick Dispatch

The **Overview** page summarizes workspace-wide CU balances, active GPU instances, running/queued jobs, Colab reference accelerator rates (including 15-minute estimates), and the declarative **A2UI Trusted Catalog** quick dispatcher:

![Compute Overview and A2UI Quick Dispatch Panel](/screenshots/en/06-overview-runtimes.png)

> **TIP**
>
> Every CU-spending action rendered by A2UI requires explicit human confirmation—it never allocates a GPU without your click.

---

## 2. 2-Tier Team RBAC (`admin` vs `member`)

GPU.Boats enforces an unambiguous **2-tier RBAC model**: `admin` and `member`.

From **Team & Security**, administrators inspect session scopes, change their own password (atomically rotating the current cookie and revoking all other devices), sign out all devices, and create, disable, or reset passwords for team members:

![Team & Security Admin Console](/screenshots/en/06-team-security.png)

### `admin` vs `member` Permission Matrix

| Capability | `admin` | `member` |
| :--- | :---: | :---: |
| Browse 66 models & run VRAM/CU preflight | Allowed | Allowed |
| Run the 15 built-in batch & eval templates | Allowed | Allowed |
| Invoke or manually wake published endpoints (`endpoints:invoke`) | Allowed | Allowed |
| Create, manually sleep, or delete endpoints (`endpoints:manage`) | Allowed | Denied (`403`) |
| View / cancel / download job logs & artifacts | All workspace jobs | **Own jobs only** (`403` on others) |
| Job `idempotency_key` namespace | Isolated per user | **Isolated per user** (no cross-member collisions) |
| Stop active runtimes (`POST /api/v1/runtimes/{id}/stop`) | Any runtime | Own job runtimes only (`403` on others) |
| Submit custom raw scripts or manage compute platforms | Allowed | Denied (`403`) |
| Integrations (API Keys / Webhooks) & Team Management | Allowed | **Hidden in UI, `403` on API** |

When a `member` (e.g. `@alex-dev`) signs in, **Integrations** is hidden automatically, **Team & Security** narrows to personal **Security**, and the **Jobs** table displays only their own jobs:

![Member RBAC Scoped View with Automatic Menu Narrowing and Job Isolation](/screenshots/en/06-member-rbac-view.png)

> **IMPORTANT**
>
> **Real-time session revocation**: The moment an admin disables a member or resets their password, every browser session immediately returns `401`, and active **SSE log streams re-verify session validity before every bounded chunk (including final drain) and disconnect with a `revoked` event**.

---

## 3. S3 / Cloudflare R2 / MinIO Artifact Storage

By default (`GPU_BOATS_ARTIFACT_BACKEND=local`), uploaded inputs, job outputs, and checkpoints are stored with `0600` permissions in `/data/artifacts`. Switch to any S3v4-compatible backend in `.env`:

| Storage Backend | `GPU_BOATS_ARTIFACT_BACKEND` | `GPU_BOATS_S3_ENDPOINT_URL` | `GPU_BOATS_S3_REGION` | TLS Certificates |
| :--- | :--- | :--- | :--- | :--- |
| **Local disk (default)** | `local` | *(empty)* | *(empty)* | Not applicable |
| **AWS S3** | `s3` | **Leave empty `""`** (uses AWS regional endpoint) | e.g. `us-east-1` / `ap-northeast-1` | System root store |
| **Cloudflare R2** | `s3` | `https://<account-id>.r2.cloudflarestorage.com` | `auto` | System root store |
| **Self-hosted HTTPS MinIO / Ceph** | `s3` | `https://s3.your-domain.internal:9000` | e.g. `us-east-1` | Mount merged CA bundle via `AWS_CA_BUNDLE` |

Example `.env` snippet:

```ini
GPU_BOATS_ARTIFACT_BACKEND=s3
GPU_BOATS_S3_ENDPOINT_URL=https://<account-id>.r2.cloudflarestorage.com
GPU_BOATS_S3_BUCKET=gpu-boats-artifacts
GPU_BOATS_S3_REGION=auto
GPU_BOATS_S3_PREFIX=gpu-boats/
GPU_BOATS_S3_ACCESS_KEY_ID=<access-key>
GPU_BOATS_S3_SECRET_ACCESS_KEY=<secret-key>
```

> **WARNING**
>
> **Private-CA MinIO/S3 requires a merged root CA bundle**:
> GPU.Boats strictly enforces HTTPS-only S3 connections and forbids disabling certificate verification (`AWS_CA_BUNDLE=false|0|no|off` refuses startup, and external `AWS_ENDPOINT_URL` overrides are ignored). Append your internal root CA to the system CA bundle, mount it read-only in `compose.override.yaml` (e.g. `/etc/ssl/certs/custom-ca-bundle.crt:ro`), and set both `AWS_CA_BUNDLE` and `SSL_CERT_FILE` to that merged path so public Hugging Face and cloud provider HTTPS calls keep working.

---

## 4. `/data` Backup Rules (SQLite WAL + `master.key`)

All persistent state lives inside `/data` (Docker named volume `gpu_boats_data`):

- `/data/gpu_boats.db` (+ `-wal` / `-shm`): SQLite WAL state database (users, jobs, endpoints, CU ledger, audit log).
- `/data/vault/*.enc`: AES-256-GCM encrypted compute platform, SSH, and webhook secrets.
- `/data/master.key` (mode `0600`): Vault root encryption key.

**Never raw-copy `gpu_boats.db` while the control plane is running.** Use SQLite's online backup API:

```bash
# 1. Take a consistent online SQLite snapshot
docker compose exec gpu-boats python3 -c \
  "import sqlite3; s=sqlite3.connect('/data/gpu_boats.db'); d=sqlite3.connect('/data/backup.db'); s.backup(d); d.close(); s.close()"

# 2. Archive backup.db + master.key + vault/ to encrypted offsite storage
```

> **CAUTION**
>
> **Never lose `/data/master.key`!**
> Backing up `/data/vault/` without `/data/master.key` renders every sealed compute credential permanently unrecoverable—you would have to re-authorize and re-import every platform. Store an encrypted backup of `/data/master.key` separately with strict permissions.

---

## 5. Offline Emergency Admin Password Recovery

Because SQLite uses a single-writer file lock (`flock`), offline password recovery must run **after stopping the control plane process**:

### Docker Compose

```bash
# 1. Stop the control plane to release the single-instance flock
docker compose stop gpu-boats

# 2. Reset the admin password interactively (automatically revokes all existing sessions)
docker compose run --rm -it gpu-boats \
  /app/.venv/bin/gpu-boats auth reset-password --offline --username admin --data-dir /data

# 3. Restart the control plane
docker compose up -d gpu-boats
```

### Zero-Docker Local

```bash
# Stop the running `gpu-boats up` process first, then run:
uv run --no-dev gpu-boats auth reset-password \
  --offline --username admin --data-dir ~/.local/share/gpu-boats
```

---

## 6. Production Troubleshooting FAQ

| Symptom | Likely Cause | Resolution |
| :--- | :--- | :--- |
| Sign-in or write actions return `403 CSRF_FAILED` (Origin mismatch) | `GPU_BOATS_ALLOWED_ORIGINS` in `.env` does not match browser URL | Set `GPU_BOATS_ALLOWED_ORIGINS` to your exact `https://<domain>` and restart `gpu-boats` |
| Direct requests to container port `8000` return `400 HTTPS_REQUIRED` | Bypassed Caddy reverse proxy over plaintext HTTP | Always access production via Caddy `https://`; for local debugging tunnel over `ssh -L` to `127.0.0.1` |
| Startup fails with `ValidationError: cookie_secure` | Set `GPU_BOATS_COOKIE_SECURE=true` instead of enum value | Use `always`, `auto`, or `never` (`always` for HTTPS production) |
| Waking a second endpoint returns `503 ENDPOINT_CAPACITY_EXCEEDED` or `GLOBAL_ENDPOINT_CAPACITY_EXCEEDED` | Hit per-account (default `1`) or global (default `2`) warm slot limit | Sleep another warm endpoint or raise `GPU_BOATS_MAX_WARM_ENDPOINTS_PER_ACCOUNT` / `GPU_BOATS_MAX_TOTAL_WARM_ENDPOINTS` |
| Compute account becomes `frozen` and stops dispatching | Previous remote GPU stop could not be independently confirmed (fail-closed guard) | Confirm absence in the cloud console; clear any `unknown` runtime via `POST /api/v1/runtimes/<id>/acknowledge-stopped` or `error`/`stopping` endpoint via `POST /api/v1/endpoints/<id>/acknowledge-stopped`, then run `gpu-boats accounts unfreeze <id>` |
| Historical queued jobs stay `queued` after upgrading | Unproven legacy rows are isolated as `legacy_unknown` to prevent accidental paid live dispatches | Review and release with `POST /api/v1/jobs/<id>/confirm-mode?target_mode=live`, or cancel them |
| Webhook delivery fails with `redirect_blocked` or `400` | Target returned 301/302 redirect or resolved to private/cloud-IMDS IP | Point directly to the final non-redirecting HTTPS URL; for LAN testing set `GPU_BOATS_ALLOW_PRIVATE_WEBHOOKS=true` |

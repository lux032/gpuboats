---
title: "06. Teams, S3 Storage & Recovery"
description: "Configure 2-tier team RBAC, offload artifacts to S3 or Cloudflare R2, follow SQLite WAL backup rules, and perform offline admin password recovery."
lang: "en"
slugKey: "team-security"
chapter: "06"
updated: "2026-12-15"
---

# 06. Teams, S3 Storage & Operations Recovery

Manage multi-user access safely, offload job artifacts to S3-compatible object storage, and recover cleanly from host failures or forgotten administrator credentials.

---

## 1. 2-Tier Team RBAC (`admin` vs `member`)

Open **Team & Security** to manage your own password, revoke all active browser sessions, and onboard team members:

![Team & Security Admin Console](/screenshots/06-team-security.png)

| Capability | `admin` | `member` |
| :--- | :---: | :---: |
| Run Quick Start models & 14 templates | Yes | Yes |
| Invoke published Scale-to-Zero endpoints | Yes | Yes |
| View/cancel own jobs & stop own job runtimes | Yes | Own only |
| Manage Compute Platforms / unfreeze accounts | Yes | No |
| Create/delete Model Endpoints, API Keys, Webhooks | Yes | No |
| Create/disable users & reset member passwords | Yes | No |

When signed in as a `member`, admin-only navigation and credentials remain strictly hidden and enforced server-side:

![Member RBAC Scoped View](/screenshots/06-member-rbac-view.png)

---

## 2. Live Runtimes & Emergency Kill Switch

The **Overview** page shows active GPUs across all connected clouds, rolling monthly CU consumption, and direct stop controls:

![Overview and Active Runtimes Ledger](/screenshots/06-overview-runtimes.png)

To immediately pause all new GPU allocations during an incident, set `GPU_BOATS_GPU_KILL_SWITCH=true` and restart the container—queued GPU jobs remain paused while active cleanup continues normally.

---

## 3. S3 / Cloudflare R2 / MinIO Artifact Storage

By default, uploaded inputs and job outputs live in `/data/artifacts`. To offload them to S3-compatible storage, configure `.env`:

```bash
GPU_BOATS_ARTIFACT_BACKEND=s3
GPU_BOATS_S3_ENDPOINT_URL=https://<account-id>.r2.cloudflarestorage.com
GPU_BOATS_S3_BUCKET=gpu-boats-artifacts
GPU_BOATS_S3_REGION=auto
GPU_BOATS_S3_PREFIX=gpu-boats/
GPU_BOATS_S3_ACCESS_KEY_ID=<access-key>
GPU_BOATS_S3_SECRET_ACCESS_KEY=<secret-key>
```

> **IMPORTANT**
>
> TLS certificate verification for S3/R2 is permanently enforced (`verify=False` is forbidden). For private-CA MinIO deployments, mount your custom CA bundle into the container and set `AWS_CA_BUNDLE` + `SSL_CERT_FILE`.

---

## 4. `/data` Backup Rules (SQLite WAL + Master Key)

Everything persistent lives in `/data`:
- `/data/gpu_boats.db` (+ `-wal` / `-shm`): SQLite WAL database
- `/data/master.key` (mode `0600`): AES-256-GCM Vault root key
- `/data/vault/*.enc`: Encrypted provider & webhook secrets

**Never raw-copy `gpu_boats.db` while the server is running** without using SQLite online backup:

```bash
# 1. Take a consistent online SQLite snapshot
docker compose exec gpu-boats python3 -c \
  "import sqlite3; s=sqlite3.connect('/data/gpu_boats.db'); d=sqlite3.connect('/data/backup.db'); s.backup(d); d.close(); s.close()"

# 2. Archive backup.db + master.key + vault/ to encrypted offsite storage
```

> Keep `master.key` backed up separately with strict permissions; losing `master.key` renders `/data/vault/*.enc` unrecoverable.

---

## 5. Offline Emergency Password Recovery

If all administrators lose their password, reset it directly on the host/container (requires stopping the running server first so the single-writer `flock` is released):

```bash
docker compose stop gpu-boats
docker compose run --rm gpu-boats /app/.venv/bin/gpu-boats auth reset-password admin
docker compose start gpu-boats
```

Resetting an account password immediately revokes all active browser sessions across all devices.

Next: [07. API & SDK Reference →](/docs/api-sdk/)

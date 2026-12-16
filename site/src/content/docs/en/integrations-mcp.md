---
title: "05. Integrations, FastMCP 4 & CLI"
description: "Issue least-privilege Scoped API Keys, connect Antigravity/Claude Code/Codex via FastMCP 4, verify HMAC-SHA256 webhooks, and use the gpu-boats CLI."
lang: "en"
slugKey: "integrations-mcp"
chapter: "05"
updated: "2026-12-16"
---

# 05. Integrations, FastMCP 4 & CLI

GPU.Boats strictly separates browser console authentication (`HttpOnly` Session Cookie + CSRF + ALTCHA) from programmatic credentials (**Scoped Bearer API Keys**). From **Integrations**, follow the 3-step guided wizard to connect external web apps, AI coding harnesses, or async webhook consumers with least-privilege keys.

![Guided Integrations Wizard](/screenshots/en/05-integrations-wizard.png)

---

## 1. Least-Privilege Scoped API Keys

Open **Integrations → API Keys** (or Step 2 of Quick Connect) to mint a dedicated key. Plaintext keys are displayed once at creation, stored only as SHA-256 hashes in SQLite, and can be revoked instantly without affecting other clients:

| Scope | Allowed Operations | Typical Use Case |
| :--- | :--- | :--- |
| `endpoints:invoke` | Invoke `/embeddings`, `/rerank`, `/chat/completions`, and manual wake (`POST /api/v1/endpoints/{id}/wake`); **excludes listing** (`GET /api/v1/endpoints` / `gpu-boats endpoints list` requires `jobs:read`) | External websites, RAG backends, Dify |
| `jobs:read` | Read-only entry point: job status, sanitized logs, artifact downloads, plus listing accounts, providers, templates, estimator checks, runtimes, and endpoints | Monitoring dashboards, `gpu-boats endpoints list`, read-only CI |
| `jobs:write` | Submit raw custom Python scripts or cancel workspace jobs (job `env_vars` are AES-256-GCM sealed in Vault and wiped on completion, but raw script source is stored in SQLite—never hardcode secrets in script bodies; keys with `jobs:write` only receive minimal `{id, status, runtime_cleanup_state}` on cancel) | Trusted CI/CD pipelines |
| `templates:run` | Upload staged input files and run the 14 built-in declarative templates (cannot submit arbitrary raw scripts or cancel other users' jobs) | Batch data pipelines, MCP agent automation |
| `endpoints:manage` | Create, manually wake/sleep, and delete Scale-to-Zero model endpoints | Operations scripts |
| `webhooks:manage` | Create, list, test, and delete webhook subscriptions | Notification orchestration |
| `admin` | Full control-plane administration (compute platforms, team users, API keys, unfreeze, acknowledge-stopped) | Administrators only—never embed in apps |

> **CAUTION**
>
> Never embed an `admin` key in frontend code, public repositories, or low-trust apps. Follow least privilege: grant **only `endpoints:invoke`** to inference callers, and **`endpoints:invoke` + `jobs:read` + `templates:run`** to AI coding agents (add `jobs:write` or `endpoints:manage` only when explicitly required).

---

## 2. Connect AI Coding Agents via FastMCP 4 (`stdio`)

GPU.Boats ships a stateless **FastMCP 4** forwarding server (`gpu-boats mcp serve`) over `stdio` transport only. It never starts a second scheduler or touches SQLite directly—all tool calls forward over HTTPS to the Control Plane REST API and remain strictly atomic and non-blocking (e.g. `run_template` / `submit_job` returns `job_id` immediately without stalling the agent).

![FastMCP 4 mcpServers JSON Configuration Generator](/screenshots/en/05-mcp-and-keys.png)

### Step 1: Install the CLI on your workstation

```bash
uv tool install --python 3.15.3 git+https://github.com/web-casa/gpuboats.git
```

### Step 2: Add to Antigravity / Claude Code / Codex / OpenCode

```json
{
  "mcpServers": {
    "gpu-boats": {
      "command": "gpu-boats",
      "args": ["mcp", "serve"],
      "env": {
        "GPU_BOATS_URL": "https://gpu.example.com",
        "GPU_BOATS_API_KEY": "<YOUR_SCOPED_API_KEY>"
      }
    }
  }
}
```

### Registered FastMCP 4 Tools (15 Tools)

- **Discovery & Preflight**: `list_providers`, `estimate_model_fit`, `list_accounts`, `sync_account_usage`, `list_templates`
- **Batch Execution & Monitoring**: `run_template`, `submit_job`, `list_jobs`, `get_job_status`, `get_job_logs`, `cancel_job`, `list_job_checkpoints`, `list_job_artifacts`
- **Runtime Governance**: `list_runtimes`, `stop_runtime`

> **NOTE**
>
> Scale-to-Zero inference calls (`/embeddings`, `/rerank`, `/chat/completions`) and endpoint lifecycle commands use the standard OpenAI/Cohere REST APIs, Python/TypeScript SDKs, or `gpu-boats endpoints list|wake|sleep`.

### Step 3: Using a Private / Enterprise CA Certificate

GPU.Boats never disables TLS verification (`verify=False` is forbidden). If your control plane uses an internal CA, point clients to your trusted CA bundle:

```json
"env": {
  "GPU_BOATS_URL": "https://gpu.example.com",
  "GPU_BOATS_API_KEY": "<YOUR_SCOPED_API_KEY>",
  "SSL_CERT_FILE": "/path/to/your-company-ca.crt"
}
```

- **Python / `gpu-boats` CLI / FastMCP**: reads `SSL_CERT_FILE`.
- **Node.js / TypeScript SDK (`gpuBoatsClient.ts`)**: set `NODE_EXTRA_CA_CERTS=/path/to/your-company-ca.crt`.

---

## 3. Event Webhooks, HMAC-SHA256 Verification & SSRF Pinning

For multi-minute batch embedding, translation, or transcription jobs, configure callbacks under **Integrations → Webhooks**:

![Webhook Subscriptions and HMAC-SHA256 Signing](/screenshots/en/05-webhooks.png)

### Supported Events

- `job.succeeded`
- `job.failed`
- `job.cancelled`
- `endpoint.state_changed` (`warming` / `warm` / `draining` / `stopping` / `sleeping` / `error`)

> **NOTE**
>
> Outbound webhooks use a bounded in-memory queue (max 256 pending events, 4 async workers, dedicated DNS executor, up to 3 retries honoring `Retry-After`) for best-effort delivery so slow receivers never stall the control plane. For strict audit consistency, treat the REST API / SQLite ledger as the source of truth.

### Verify Signatures with the Built-In SDK Helpers

Every request carries `X-GpuBoats-Timestamp` (Unix seconds) and `X-GpuBoats-Signature` (`sha256=<hex>` over `f"{timestamp}.".encode() + raw_body`). Deduplicate deliveries by `event_id`.

**Python (`examples/integrations/python/gpu_boats_client.py`)**:

```python
from gpu_boats_client import GpuBoatsClient

ok = GpuBoatsClient.verify_webhook_signature(
    secret="whsec_...",
    timestamp_header=request.headers.get("X-GpuBoats-Timestamp"),
    signature_header=request.headers.get("X-GpuBoats-Signature"),
    raw_body=await request.body(),
)
```

**TypeScript (`examples/integrations/typescript/gpuBoatsClient.ts`)**:

```ts
import { GpuBoatsClient } from './gpuBoatsClient';

const ok = await GpuBoatsClient.verifyWebhookSignature(
  process.env.GPU_BOATS_WEBHOOK_SECRET!,
  request.headers.get('x-gpuboats-timestamp'),
  request.headers.get('x-gpuboats-signature'),
  new Uint8Array(await request.arrayBuffer())
);
```

### Built-In SSRF Protection

- **Public HTTPS only by default**: Rejects `http://`, loopback (`127.0.0.0/8`, `::1`), RFC1918 (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`), CGNAT (`100.64.0.0/10`), and IPv4-mapped IPv6 addresses (`::ffff:127.0.0.1`), pins the outbound connection to the validated resolved IP, and **blocks 301/302 redirects** (`redirect_blocked`).
- **Cloud metadata permanently blocked**: Even if `GPU_BOATS_ALLOW_PRIVATE_WEBHOOKS=true` is enabled for LAN testing, link-local ranges (`169.254.0.0/16`, `fe80::/10`), Alibaba Cloud metadata (`100.100.100.200`), and **AWS IPv6 IMDS (`fd00:ec2::254`)** are always rejected with `400`.

---

## 4. `gpu-boats` / `gpuboats` CLI Reference & Exit Codes

Both `gpu-boats` and the short alias `gpuboats` are installed:

```bash
export GPU_BOATS_URL="https://gpu.example.com"
export GPU_BOATS_API_KEY="gb_your_scoped_key"

# Local diagnostics, Zero-Docker launcher & offline admin auth
gpu-boats doctor
gpu-boats up --provider-mode mock
gpu-boats auth create-admin --offline --username admin --data-dir /data
gpu-boats auth reset-password --offline --username admin --data-dir /data

# Provider capabilities, VRAM preflight & accounts
gpu-boats providers
gpu-boats estimate --model Qwen/Qwen3.8-27B --quant awq-4bit --minutes 15
gpu-boats accounts list
gpu-boats accounts auth colab-pro-1
gpu-boats accounts unfreeze colab-pro-1

# Templates, Jobs, Runtimes & Endpoints
gpu-boats templates list
gpu-boats templates run gpu-smoke-test --account colab-pro-1 --gpu T4 --max-cu 1.0
gpu-boats jobs list --limit 20
gpu-boats jobs status <job_id>
gpu-boats jobs logs <job_id>
gpu-boats jobs cancel <job_id>
gpu-boats runtimes list --active-only
gpu-boats endpoints list
gpu-boats endpoints wake <endpoint_id>
gpu-boats endpoints sleep <endpoint_id>
gpu-boats mcp serve
```

### Standard CLI Exit Codes

- **`0`**: Command succeeded.
- **`1`**: Remote API returned an application/auth error (`4xx` / `5xx`) or network request failed.
- **`2`**: Invalid local CLI arguments, malformed `--params` JSON, or missing required flags.

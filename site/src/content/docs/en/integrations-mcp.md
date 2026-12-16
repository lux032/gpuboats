---
title: "05. Integrations, FastMCP 4 & CLI"
description: "Issue least-privilege Scoped API Keys, connect Antigravity/Claude Code/Codex via FastMCP 4, verify HMAC-SHA256 webhooks, and use the gpu-boats CLI."
lang: "en"
slugKey: "integrations-mcp"
chapter: "05"
updated: "2026-12-15"
---

# 05. Integrations, FastMCP 4 & CLI

Connect external websites, RAG pipelines, CI runners, and AI coding agents to GPU.Boats without ever sharing your administrator password or cloud provider credentials.

![Guided Integrations Wizard](/screenshots/05-integrations-wizard.png)

---

## 1. Issue Least-Privilege Scoped API Keys

Open **Integrations** → pick your scenario (**External App / Website API** or **AI Coding Agent MCP**) → issue a scoped key. Plaintext keys are displayed once and stored only as SHA-256 hashes in SQLite.

- **Web apps / RAG services**: Grant only `endpoints:invoke`.
- **AI coding agents (MCP)**: Grant `endpoints:invoke`, `jobs:read`, and `templates:run` (never `admin`).
- Revoke compromised keys instantly from the API Keys ledger without interrupting other clients.

![Scoped API Keys and FastMCP 4 Setup](/screenshots/05-mcp-and-keys.png)

---

## 2. Connect AI Coding Agents via FastMCP 4

GPU.Boats ships a stateless **FastMCP 4** forwarding server (`stdio` transport only) that talks exclusively to the Control Plane REST API—never spinning up a second scheduler or touching SQLite directly.

Add to your MCP configuration (**Antigravity**, **Claude Code**, **Codex**, or **OpenCode**):

```json
{
  "mcpServers": {
    "gpu-boats": {
      "command": "gpu-boats",
      "args": ["mcp", "serve", "--transport", "stdio"],
      "env": {
        "GPU_BOATS_URL": "https://gpu.example.com",
        "GPU_BOATS_API_KEY": "gb_your_scoped_mcp_key"
      }
    }
  }
}
```

Available non-blocking MCP tools include `estimate_model_fit`, `list_templates`, `run_template`, `get_job_status`, `list_endpoints`, and `invoke_endpoint`.

---

## 3. Event Webhooks with HMAC-SHA256 & SSRF Pinning

Subscribe to `job.succeeded`, `job.failed`, `job.cancelled`, or `endpoint.state_changed` from **Integrations → Webhooks**:

![Webhook Subscriptions and Delivery Log](/screenshots/05-webhooks.png)

Every outbound delivery:
- Validates DNS resolution against public IPs only (permanently blocking loopback, RFC1918, `100.64.0.0/10`, and `169.254.169.254` metadata endpoints) and **pins the TCP/TLS connection** to the validated IP;
- Retries transient `5xx` and `408`/`425`/`429` responses honoring `Retry-After` with jitter;
- Signs every payload with `HMAC-SHA256(signing_secret, f"{timestamp}.{raw_body}")` sent via `X-GpuBoats-Signature` and `X-GpuBoats-Timestamp`.

Verify signatures in Python:

```python
from gpu_boats_client import verify_webhook_signature

ok = verify_webhook_signature(
    signing_secret="whsec_...",
    timestamp_header=request.headers["X-GpuBoats-Timestamp"],
    signature_header=request.headers["X-GpuBoats-Signature"],
    raw_body=await request.body(),
)
```

---

## 4. `gpu-boats` CLI Quick Reference

Set `GPU_BOATS_URL` and `GPU_BOATS_API_KEY` (or pass `--base-url` / `--api-key`):

```bash
# Local doctor & Zero-Docker launch
gpu-boats doctor
gpu-boats up --provider-mode mock

# Accounts & Colab isolated OAuth2 vault
gpu-boats accounts list
gpu-boats accounts auth colab-pro-1
gpu-boats accounts unfreeze colab-pro-1

# Templates, Jobs & Endpoints
gpu-boats templates list
gpu-boats templates run gpu-smoke-test --account colab-pro-1 --gpu T4 --max-cu 1.0
gpu-boats jobs list
gpu-boats jobs logs <job_id>
gpu-boats endpoints list
gpu-boats endpoints wake <endpoint_id>
gpu-boats endpoints sleep <endpoint_id>
```

Next: [06. Teams, S3 Storage & Recovery →](/docs/team-security/)

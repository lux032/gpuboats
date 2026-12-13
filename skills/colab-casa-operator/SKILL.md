---
name: colab-casa-operator
description: >-
  Operate a self-hosted Colab.casa GPU Compute Control Plane via its FastMCP 4
  tools or `colab-casa` CLI. Use whenever an AI Agent needs to check Colab CU
  balance, launch declarative GPU templates (embedding-batch, rerank-batch,
  gpu-smoke-test), submit custom Python compute scripts under a CU budget cap,
  inspect paginated sanitized logs, cancel jobs, or verify GPU runtime release.
version: 1.0.0
---

# Colab.casa Operator Skill

## Operating Principles

1. **Always check account status and CU balance first**: call `list_accounts` and `sync_account_usage(account_id)` before submitting GPU work. Never submit GPU jobs to a `frozen` account; inspect `list_runtimes` and resolve `cleanup_unknown` first.
2. **Prefer declarative templates over ad-hoc scripts**: call `list_templates` to discover `gpu-smoke-test`, `embedding-batch`, and `rerank-batch`. Always pass an explicit `idempotency_key` and conservative `max_cu_budget`.
3. **Never block waiting for GPU execution**: `run_template` and `submit_job` return immediately with a `job_id`. Poll `get_job_status(job_id)` asynchronously and inspect `get_job_logs(job_id, offset=..., limit_bytes=8192)` in bounded pages.
4. **Verify clean release**: a job is only cleanly completed when `status == "succeeded"` AND `runtime_cleanup_state == "released"`. If a job is no longer needed, call `cancel_job(job_id)` immediately.
5. **Respect Colab platform compliance**: never deploy permanent always-on web servers or keep-alive scripts on Colab runtimes.

## MCP Configuration Example (Antigravity / Claude Code / Codex)

```json
{
  "mcpServers": {
    "colab-casa": {
      "command": "colab-casa",
      "args": ["mcp", "serve", "--transport", "stdio"],
      "env": {
        "COLAB_CASA_URL": "https://colab.casa",
        "COLAB_CASA_API_KEY": "cc_xxxxxxxx_..."
      }
    }
  }
}
```

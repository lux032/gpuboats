---
name: gpu-boats-operator
description: >-
  Operate a self-hosted GPU.Boats GPU Compute Control Plane via its FastMCP 4
  tools, REST API, or `gpu-boats` CLI. Use whenever an AI Agent needs to inspect
  accounts and CU balance, probe live Colab GPU hardware/VRAM, plan and deploy
  OpenAI-compatible Model Endpoints (including browser GPU session adoption and
  detach-only model swaps), run declarative batch templates, submit custom Python
  compute scripts under a CU budget cap, inspect sanitized logs, or verify clean
  GPU release.
metadata:
  version: "2.1.0"
---

# GPU.Boats Operator Skill

## Confirm idle sleep for each deployment

Before creating, redeploying, adopting or waking an endpoint (including an
inference call that could wake it), ask the user how long this GPU should
remain idle before sleep. Include model swaps and reuse of sleeping endpoints.
If the user explicitly chose a duration for this operation, use that choice
once. Otherwise wait for their answer before changing the endpoint or GPU.
Never infer consent from silence, a previous session, the stored value, a
planner payload or a default such as 30 minutes.

Explain that idle sleep may release even a browser-acquired GPU. Offer a
duration from 1 minute to 12 hours or disabling idle sleep. Show the current
session limit and CU budget separately. Disabling idle sleep can keep billing
active, and session limits, budgets and provider reclamation still apply.
If another limit would cut the requested time short, flag it before proceeding.

Set `idle_ttl_seconds` explicitly on creation or patch a reused sleeping
endpoint when needed (60–43200 seconds, or 0 for disabled). Read it back
with `get_endpoint` before adoption or wake. Stop on a mismatch. Report the
effective setting to the user. A new deployment requires a fresh choice.

## Operating Principles

1. **Always check account status & CU balance first**: call `list_accounts()` and
   `sync_account_usage(account_id)` before GPU operations. Never schedule work on a
   `frozen` account; inspect `list_runtimes()` and resolve `cleanup_unknown` first.
2. **Measure real hardware before choosing models**: for interactive Model Endpoints
   on browser-allocated Colab GPUs, call `list_remote_sessions(account_id)` and
   `probe_remote_session_hardware(account_id, remote_endpoint_id)` to get exact
   `nvidia-smi` VRAM, host RAM, and free disk, then call `plan_endpoint_for_hardware(...)`
   (or `preflight_endpoint(...)` with `usable_vram_gb` / `host_ram_gb`). See the
   companion `gpu-boats-deploy-advisor` skill for the full interactive selection playbook.
3. **Never block waiting for GPU boot or execution**: `adopt_endpoint`, `wake_endpoint`,
   `run_template`, and `submit_job` are strictly non-blocking. Poll `get_endpoint` /
   `get_endpoint_logs` or `get_job_status` / `get_job_logs` asynchronously.
4. **Preserve browser GPUs when swapping models**: call
   `sleep_endpoint(endpoint_id, detach_only=True)` to stop only the remote inference
   worker and keep the user's browser Colab VM alive; use `detach_only=False` only when
   explicitly releasing the GPU to 0 CU.
5. **Prefer declarative templates for batch jobs**: call `list_templates()` to discover
   `gpu-smoke-test`, `embedding-batch`, `rerank-batch`, `whisper-transcription`,
   `ocr-pdf-parsing`, `embedding-benchmark`, `llm-batch-inference`, and `llm-eval-arena`.
   Always pass an explicit `idempotency_key` and conservative `max_cu_budget`.
6. **Verify clean release & protect credentials**: confirm `runtime_cleanup_state == "released"`
   (jobs) or `state == "sleeping"` (endpoints) when done; never print API keys, OAuth
   tokens, or proxy secrets.

## Available FastMCP 4 Tools

- **Accounts & Hardware Discovery**:
  `list_providers`, `list_accounts`, `sync_account_usage`,
  `list_remote_sessions`, `probe_remote_session_hardware`
- **Model Selection & Preflight**:
  `estimate_model_fit`, `preflight_endpoint`, `plan_endpoint_for_hardware`
- **Model Endpoints Lifecycle**:
  `list_endpoints`, `get_endpoint`, `create_endpoint`, `update_endpoint`,
  `adopt_endpoint` (`wait=false`), `wake_endpoint` (`wait=false`),
  `sleep_endpoint` (`detach_only`), `get_endpoint_logs`
- **Batch Jobs & Runtimes**:
  `list_templates`, `run_template`, `submit_job`, `list_jobs`, `get_job_status`,
  `get_job_logs`, `list_job_checkpoints`, `list_job_artifacts`, `cancel_job`,
  `list_runtimes`, `stop_runtime`

## MCP Configuration Example (Antigravity / Claude Code / Codex / pi)

```json
{
  "mcpServers": {
    "gpu-boats": {
      "command": "gpu-boats",
      "args": ["mcp", "serve", "--transport", "stdio"],
      "env": {
        "GPU_BOATS_URL": "http://127.0.0.1:8000",
        "GPU_BOATS_API_KEY": "gb_xxxxxxxx_..."
      }
    }
  }
}
```

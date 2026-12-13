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

1. **Always run VRAM & CU preflight first**: call `estimate_model_fit(model_id=..., quantization=..., task_type=...)` before choosing a GPU. Never schedule FP8 models on T4 (lacks native FP8 Tensor Cores) or models that exceed GPU VRAM.
2. **Check account status and CU balance**: call `list_accounts` and `sync_account_usage(account_id)` before submitting GPU work. Never submit GPU jobs to a `frozen` account; inspect `list_runtimes` and resolve `cleanup_unknown` first.
3. **Prefer declarative templates over ad-hoc scripts**: call `list_templates` to discover `gpu-smoke-test`, `embedding-batch`, `rerank-batch`, `whisper-transcription`, `ocr-pdf-parsing`, `embedding-benchmark`, `llm-batch-inference`, and `llm-eval-arena`. Always pass an explicit `idempotency_key` and conservative `max_cu_budget`.
4. **Never block waiting for GPU execution**: `run_template` and `submit_job` return immediately with a `job_id`. Poll `get_job_status(job_id)` asynchronously and inspect `get_job_logs(job_id, offset=..., limit_bytes=8192)` in bounded pages.
5. **Verify clean release**: a job is only cleanly completed when `status == "succeeded"` AND `runtime_cleanup_state == "released"`. If a job is no longer needed, call `cancel_job(job_id)` immediately.
6. **Respect Colab platform compliance**: never deploy permanent always-on web servers or keep-alive scripts on Colab runtimes. Use offline batch inference (`llm-batch-inference`) with auto-release.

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

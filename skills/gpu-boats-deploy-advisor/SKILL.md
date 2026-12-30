---
name: gpu-boats-deploy-advisor
description: >-
  Hardware-aware LLM/embedding/rerank model selection and deployment advisor for
  GPU.Boats. Use whenever an external AI assistant (Antigravity, Claude Code,
  Codex, pi, OpenClaw) needs to inspect a user's live GPU card and measured
  VRAM/RAM/disk, compare Hugging Face / GGUF models for that exact card, pick
  optimal quantization & 128K KV cache settings, create or update a GPU.Boats
  endpoint, adopt a browser-allocated Colab GPU session (zero assign), monitor
  boot logs until warm, or swap models with `detach_only=true` without killing
  the GPU.
metadata:
  version: "1.1.0"
---

# GPU.Boats Hardware-Aware Deployment Advisor Skill

Help users go from **"I grabbed a GPU card (e.g. Colab A100/L4/G4/H100)"** to a
verified, optimally quantized, OpenAI-compatible model endpoint — using exact
measured VRAM, host RAM, and free disk instead of guesswork.

## Connection & Scope Prerequisites

Use whichever interface is available in your agent runtime:

| Interface | Config / Env | Auth Scope Needed |
| :--- | :--- | :--- |
| **FastMCP 4 (`gpu-boats` MCP)** | `gpu-boats mcp serve --transport stdio` with `GPU_BOATS_URL` + `GPU_BOATS_API_KEY` | `endpoints:manage` + `jobs:read` (add `endpoints:invoke` for smoke test) |
| **Direct REST API (`curl`)** | `Authorization: Bearer $GPU_BOATS_API_KEY` (or read from `~/.config/gpu-boats/api-key`) against `$GPU_BOATS_URL` (default `http://127.0.0.1:8000`) | Same as above |
| **`gpu-boats` CLI** | `GPU_BOATS_URL` + `GPU_BOATS_API_KEY` with `--json` | Same as above |

> **Security rule**: Never echo, log, or embed raw API keys, OAuth tokens, or
> proxy credentials in responses or files.

---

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

## End-to-End 6-Step Workflow

### Step 1 — Discover Accounts & Active Remote GPU Sessions (Zero Assign)

1. List compute accounts:
   - MCP: `list_accounts()`
   - REST: `GET /api/v1/accounts`
   - CLI: `gpu-boats accounts list --json`
   - Refuse to deploy on a `frozen` account; ask the user to resolve the freeze first.
2. List live remote GPU sessions on the target account (read-only, zero `POST /tun/m/assign`):
   - MCP: `list_remote_sessions(account_id="<acc>")`
   - REST: `GET /api/v1/accounts/<acc>/remote-sessions`
   - CLI: `gpu-boats accounts remote-sessions <acc> --json`
3. Inspect each session's `endpoint_id`, `accelerator`, `shape` (`high_mem`), `adoptable`,
   `bound_endpoint_id`, `usable_vram_gb`, and any cached `live_*` telemetry.

### Step 2 — Probe Ground-Truth Live GPU / VRAM / RAM / Disk

Do **not** assume A100 is always 40GB or 80GB — measure the actual VM before selecting
a large model or quantization:

- MCP: `probe_remote_session_hardware(account_id="<acc>", remote_endpoint_id="<rid>")`
- REST: `POST /api/v1/accounts/<acc>/remote-sessions/<rid>/probe`
- CLI: `gpu-boats accounts probe-session <acc> <rid> --json`

What this returns (safely cleans up its temporary probe alias & kernel, zero `assign`):
- `gpu_name` (e.g. `NVIDIA A100-SXM4-80GB`, `NVIDIA L4`, `NVIDIA RTX PRO 6000`)
- `vram_total_mb`, `vram_free_mb`, `usable_vram_gb` (exact measured ceiling!)
- `host_ram_gb`, `free_disk_gb` (critical before pulling 30–70 GiB GGUF weights)
- `compute_capability`, `supports_bf16`, `supports_fp8`

### Step 3 — Plan & Rank Candidate Models Against Exact Measured Hardware

Call the planner endpoint with the user's candidate Hugging Face repo IDs (or omit
`candidate_models` to evaluate built-in curated presets):

- MCP:
  ```json
  plan_endpoint_for_hardware({
    "account_id": "<acc>",
    "remote_endpoint_id": "<rid>",
    "candidate_models": [
      "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
      "HauhauCS/Qwen3.5-122B-A10B-Uncensored-HauhauCS-Aggressive"
    ],
    "capability": "llm",
    "target_context_length": 131072,
    "parallel_slots": 1,
    "kv_cache_type": "q8_0",
    "max_daily_cu": 120.0
  })
  ```
- REST: `POST /api/v1/endpoints/plan-for-hardware`
- CLI:
  ```bash
  gpu-boats endpoints plan \
    --account <acc> --remote-session <rid> \
    --models "org/model-a-GGUF,org/model-b-GGUF" \
    --target-ctx 131072 --slots 1 --kv-cache q8_0 --json
  ```

For fine-grained single-model verification with custom overrides, call
`preflight_endpoint` (`POST /api/v1/endpoints/preflight`) passing the measured
`usable_vram_gb` and `host_ram_gb`.

#### Model Selection Rules of Thumb
- **Verify real Hugging Face repo IDs**: Never confuse Ollama library slugs (e.g.
  `org/model:tag`) with Hugging Face repos; HTTP `401` on Hugging Face can mean the
  repo ID does not exist.
- **Single-user coding/audit agents (`pi` / Claude-style tool loops)**:
  - Default to **`parallel_slots=1`** and **`kv_cache_type="q8_0"`** (cuts KV VRAM
    by 4× compared to `slots=2, f16`, unlocking **128K** on L4/A100). On A100 80GB
    with plenty of headroom (>30 GiB free), `f16` KV is also fine.
  - Prefer **hybrid linear/full-attention architectures** (`qwen35`, `qwen35moe`,
    `qwen4exp`) for 128K+ agentic sessions — their 128K KV cache is ~1.5–4.5 GiB,
    whereas 80+ layer pure-dense Transformers require 20+ GiB KV cache at 128K.
  - Favor **`Q8_0`** or **`Q6_K`** over `BF16`/`F16` GGUFs on Colab (half the
    download time, ~2× decode speed, virtually identical quality).
  - Always verify `disk_fit == true` against `free_disk_gb` before recommending 60+ GiB
    weights.

### Step 4 — Present Ranked Options & Confirm With User

Before mutating any live GPU or creating a paid endpoint, show a concise comparison:
- Detected hardware (`gpu_name`, `usable_vram_gb`, `host_ram_gb`, `free_disk_gb`, est. CU/hr)
- Top 2–3 ranked candidates (`recommended_quant`, `estimated_download_gb`, `recommended_max_model_len`,
  `vram_breakdown.total_vram_gb / usable_vram_gb`, fit status, any risks)
- Any compatible `existing_matching_endpoints` that can be reused instead of creating duplicates

Ask the user to confirm which option to deploy (unless they already gave explicit
approval to deploy the top recommendation). Confirm idle sleep separately
for this deployment as described above, even when the model is already chosen.

### Step 5 — Create/Update & Adopt Non-Blockingly (Never Kill a Live Browser GPU!)

1. **Swapping models on an already-bound browser GPU**:
   - **ALWAYS** detach first with **`detach_only=true`**:
     - MCP: `sleep_endpoint(endpoint_id="<old_id>", detach_only=True)`
     - REST: `POST /api/v1/endpoints/<old_id>/sleep?detach_only=true`
     - CLI: `gpu-boats endpoints sleep <old_id> --detach-only --json`
   - This stops only the remote inference worker and releases the local alias while
     **keeping the user's browser Colab VM alive**. Never pass `detach_only=false`
     unless the user explicitly wants to terminate the VM and stop CU billing.
2. **Create or update the endpoint while `sleeping` (0 CU)**:
   - Reuse a matching sleeping endpoint via `update_endpoint(...)` (`PATCH /api/v1/endpoints/{id}`), OR
   - For a new endpoint, enter the confirmed `idle_ttl_seconds` in the candidate’s
     `ready_create_payload` before `create_endpoint(...)` (`POST /api/v1/endpoints`).
   - For either path, verify the stored value before connecting the GPU.
   - Do **not** call `wake_endpoint` when adopting an existing browser GPU — `wake`
     allocates a *new* runtime via `POST /tun/m/assign`.
3. **Adopt asynchronously (non-blocking)**:
   - MCP: `adopt_endpoint(endpoint_id="<ep_id>", remote_endpoint_id="<rid>")` (uses `wait=false`)
   - REST: `POST /api/v1/endpoints/<ep_id>/adopt?wait=false` with `{"remote_endpoint_id": "<rid>"}`
   - CLI: `gpu-boats endpoints adopt <ep_id> <rid> --no-wait --json`
4. **Poll until `warm`**:
   - Poll `get_endpoint("<ep_id>")` and `get_endpoint_logs("<ep_id>")` every 30–60 seconds
     (never hold a blocking HTTP call for 5+ minutes inside an MCP tool).
   - Confirm `state == "warm"`, `health_failures == 0`, and check live VRAM & context in logs.

### Step 6 — Verify Live Metadata & Hand Back Client Config

1. Query live OpenAI model metadata:
   `GET <GPU_BOATS_URL>/api/v1/endpoints/<ep_id>/models`
   Confirm `max_model_len`, `active_accelerator`, and `state == "warm"`.
2. Optionally run 1 short streaming completion (`max_tokens: 16`, `stream: true`) to
   confirm end-to-end inference works cleanly.
3. Deliver to the user:
   - OpenAI-compatible Base URL: `<GPU_BOATS_URL>/api/v1/endpoints/<ep_id>`
   - Model ID, verified effective context window (`max_model_len`), measured VRAM headroom
   - Ready-to-use client / `pi` config snippet (referencing key via file/env, never plaintext)

---

## Hard Operational Guardrails

- **Never restart the GPU.Boats server/container while an endpoint is `warming` or actively serving**.
- **Never bypass the REST/MCP/CLI Service layer** (never mutate SQLite or invoke `colab` CLI directly).
- **Respect anti-ban limits**: prefer browser GPU adoption (`adopt`) over aggressive automated hunting; never disable `round_backoff_seconds` or rate-limit floors.
- **Keep MCP tool calls atomic**: always adopt/wake with `wait=false` and poll status/logs.

---
title: "04. Scale-to-Zero Model Endpoints"
description: "Deploy OpenAI-compatible Chat/Embedding and Cohere-compatible Rerank endpoints that sleep to 0 CU when idle and wake automatically on request."
lang: "en"
slugKey: "model-endpoints"
chapter: "04"
updated: "2026-12-16"
---

# 04. Scale-to-Zero On-Demand Model Endpoints

Cloud GPU notebooks (such as Google Colab) and pay-per-second cloud pods are designed for bursty workloads—not 24/7 idle hosting. **GPU.Boats Model Endpoints** bridges that gap by turning supported open-source models into standard **OpenAI / Cohere compatible APIs**:

- **Sleep at `0 CU` when idle**: With no traffic, endpoints remain `sleeping` with zero GPU allocation.
- **Automatic cold wake on request**: When your RAG pipeline, web backend, or Dify calls the endpoint, GPU.Boats provisions a remote GPU, launches a loopback-only token-authenticated inference worker, and serves low-latency warm requests.
- **Automatic drain & release**: Reaching the idle timeout (`idle_ttl_seconds`), maximum session length (`max_session_seconds`), or daily/monthly CU hard cap drains in-flight requests and releases the GPU cleanly back to `0 CU`.

---

## Lifecycle State Machine

```text
sleeping (0 CU)
   |  Incoming API request (or manual Wake)
   v
warming  --> provisions remote GPU & loopback worker (0600 random token)
   |
   v
warm     --> serves /embeddings, /rerank, /chat/completions at low latency
   |  Idle TTL reached, daily/monthly CU cap hit, or 3 consecutive worker failures
   v
draining --> drains in-flight requests, terminates remote GPU, verifies absence
   |
   v
sleeping (0 CU)
```

---

## Creating an Endpoint in One Sentence

Navigate to **Endpoints → New Endpoint**. The natural-language sentence builder covers **35 curated endpoint models** across Embedding, Rerank, and Chat/Translation LLMs:

![Scale-to-Zero Endpoint Creation Wizard](/screenshots/en/04-endpoints-wizard.png)

Click any highlighted chip to customize:

1. **Model**: Embedding (`EmbeddingGemma 2`, `BGE-M3`, `pplx-embed-v2-late-0.6b`), Rerank (`Jina Reranker v3.5`, `BGE-Reranker-v2-M3`), Chat/Translation (`LFM3-1.7B`, `SenseNova-Loop-9B`, `Qwen3.8-27B`, `Hy-MT3-7B`), or tiered MoE (`Qwen4-35B-A3B` via `Strata`/`Magnitude`).
2. **Protocol**:
   - **Embeddings API** → OpenAI-compatible `POST /api/v1/endpoints/{id}/embeddings`
   - **Rerank API** → Cohere-compatible `POST /api/v1/endpoints/{id}/rerank`
   - **Chat & Translate API** → OpenAI-compatible `POST /api/v1/endpoints/{id}/chat/completions`
3. **Path Slug**: Semantic endpoint ID (e.g. `ep-embeddinggemma-2`, `rag-rerank-v1`, `qwen38-chat`).
4. **Idle Sleep Timeout (`idle_ttl_seconds`)**: `60` to `900` seconds (1–15 minutes).
5. **Daily CU Hard Cap (`max_daily_cu`)**: Metered per UTC calendar day (automatically splits across UTC `00:00` boundaries).

Clicking **Create & Open Live Test →** registers the endpoint in **`sleeping` (`0 CU`)** state without spending quota immediately.

---

## Live Playground & Drop-In Code Snippets

Switch to **My Endpoints** and open any endpoint to test warm responses side-by-side with copyable `Python`, `cURL`, and `TypeScript` integration snippets:

![Active Model Endpoint with Live Playground and Copyable SDK Code](/screenshots/en/04-endpoints-active-code.png)

- **Top control bar**: Live state badge (`Warm` / `Warming` / `Sleeping (0 CU)`), accelerator, quantization, idle TTL, daily CU progress, plus one-click **Sleep (0 CU)** and **Wake**.
- **Left Live Test Request**: Send a test payload and inspect the exact `HTTP 200` JSON response.
- **Right Integration Snippet**: Drop-in `openai` SDK, `cURL`, and TypeScript code (issue a minimal `endpoints:invoke` key in [Chapter 05](/docs/integrations-mcp/)—never put an `admin` key in application code).

---

## Calling Endpoints from Your Application

### 1. Standard OpenAI Python SDK (Embedding / Chat)

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://gpu.example.com/api/v1/endpoints/ep-embeddinggemma-2",
    api_key="gb_live_YOUR_SCOPED_KEY",  # endpoints:invoke scope only
)

# Pass extra_body={"wait": True} to wait synchronously if waking from 0 CU
res = client.embeddings.create(
    model="google/embeddinggemma-2",
    input=["GPU.Boats Scale-to-Zero GPU endpoints sleep to 0 CU when idle."],
    extra_body={"wait": True},
)
print("Vector dimensions:", len(res.data[0].embedding))
```

### 2. Built-In Resilient Client (Automatic `503 ENDPOINT_WARMING` Retry)

Copy `examples/integrations/python/gpu_boats_client.py` (or `typescript/gpuBoatsClient.ts`). It automatically retries `503 ENDPOINT_WARMING`, `503 ENDPOINT_DRAINING`, and `503 ENDPOINT_NOT_READY` honoring `Retry-After` up to a monotonic deadline (default 180s) while blocking 3xx redirects so Bearer tokens never leak:

```python
from gpu_boats_client import GpuBoatsClient

with GpuBoatsClient(
    base_url="https://gpu.example.com",
    api_key="gb_live_YOUR_SCOPED_KEY",
) as gb:
    vectors = gb.embeddings("ep-embeddinggemma-2", ["Hello GPU.Boats"])
    ranked = gb.rerank("ep-jina-reranker", query="Linux epoll", documents=["doc A", "doc B"])
    reply = gb.chat("ep-lfm3-1-7b", [{"role": "user", "content": "Explain Scale-to-Zero."}])
```

---

## Concurrency Caps, Cost Metering & Emergency Kill Switch

1. **Per-account & global warm concurrency caps (default `1` / `2`)**:
   - Controlled by `GPU_BOATS_MAX_WARM_ENDPOINTS_PER_ACCOUNT=1` and `GPU_BOATS_MAX_TOTAL_WARM_ENDPOINTS=2`.
   - Counts all non-sleeping endpoints (`warming`, `warm`, `draining`, `stopping`, and `error` still holding a runtime). Exceeding per-account or global limits returns `503 ENDPOINT_CAPACITY_EXCEEDED` or `503 GLOBAL_ENDPOINT_CAPACITY_EXCEEDED`.
2. **Atomic daily & 30-day rolling monthly CU guardrails**:
   - Before entering `warming`, SQLite WAL atomically checks both endpoint `max_daily_cu` and account `max_monthly_cu` and reserves a 2-minute cold-wake minimum (`422 BUDGET_EXCEEDED` / `422 MONTHLY_BUDGET_EXCEEDED` on breach).
   - Warm duration is metered strictly by wall-clock elapsed time (never inflating bursty calls). Hitting `max_session_seconds` or either CU cap immediately transitions to `draining` (`503 ENDPOINT_DRAINING`) and releases the GPU to `0 CU`.
3. **Restart self-healing, 3-failure circuit breaker & admin escape hatch**:
   - Remote workers authenticate via a `0600` random token; if the control plane container restarts, the next wake cleanly terminates any orphaned worker before creating a fresh runtime.
   - Three consecutive remote worker failures (`ENDPOINT_UPLOAD_FAILED` / `ENDPOINT_INVOKE_FAILED` / `ENDPOINT_RESPONSE_MISSING`) trip an atomic CAS circuit breaker that drains and releases the GPU.
   - If an upstream cloud outage leaves an endpoint stuck in `error`/`stopping` after manual cloud verification, an admin can clear it via `POST /api/v1/endpoints/{id}/acknowledge-stopped` and then run `gpu-boats accounts unfreeze <account_id>`.
4. **Global Emergency GPU Kill Switch (`GPU_BOATS_GPU_KILL_SWITCH`)**:
   - Set `GPU_BOATS_GPU_KILL_SWITCH=true` in `.env` and recreate the container (`docker compose up -d --force-recreate gpu-boats`) to block all new GPU allocations and endpoint wakes immediately (`503 GPU_KILL_SWITCH_ACTIVE`) while keeping CPU jobs, log inspection, and cleanup active.

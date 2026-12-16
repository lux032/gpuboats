---
title: "04. Scale-to-Zero Model Endpoints"
description: "Deploy OpenAI-compatible Chat/Embedding and Cohere-compatible Rerank endpoints that sleep to 0 CU when idle and wake automatically on request."
lang: "en"
slugKey: "model-endpoints"
chapter: "04"
updated: "2026-12-15"
---

# 04. Scale-to-Zero On-Demand Model Endpoints

Cloud GPU notebooks (such as Google Colab) and pay-per-second cloud pods are designed for bursty workloads—not 24/7 idle hosting. **GPU.Boats Model Endpoints** bridges that gap by turning any supported open-source model into a standard **OpenAI / Cohere compatible API** that sleeps to `0 CU` when idle and wakes transparently on demand.

---

## Lifecycle State Machine

```text
sleeping (0 CU)
   │  Incoming API request (or manual Wake)
   ▼
warming  ──► provisions remote GPU & loopback worker (loopback-only, token-authenticated)
   │
   ▼
warm     ──► serves /embeddings, /rerank, /chat/completions at low latency
   │  Idle TTL reached, daily/monthly CU cap hit, or 3 consecutive worker failures
   ▼
draining ──► waits for in-flight requests, terminates remote GPU, verifies absence
   │
   ▼
sleeping (0 CU)
```

---

## Creating an Endpoint in Plain Language

Navigate to **Model Endpoints** → **Create Endpoint**. The sentence-style builder guides you through model selection, GPU card, idle sleep timeout (e.g. `5 minutes`), and hard daily CU budget cap:

![Scale-to-Zero Endpoint Creation Wizard](/screenshots/04-endpoints-wizard.png)

Supported capabilities & engines:

- **Embedding (`embedding`)**: OpenAI-compatible `POST /api/v1/endpoints/{id}/embeddings` (e.g. `google/embeddinggemma-2`, `BAAI/bge-m3`, `perplexity-ai/pplx-embed-v2-late-0.6b`).
- **Rerank (`rerank`)**: Cohere-compatible `POST /api/v1/endpoints/{id}/rerank` (e.g. `jinaai/jina-reranker-v3.5`, `BAAI/bge-reranker-v2-m3`).
- **Chat / LLM (`llm`)**: OpenAI-compatible `POST /api/v1/endpoints/{id}/chat/completions` powered by `vLLM`, `Strata`, or `Magnitude` (e.g. `LiquidAI/LFM3-1.7B`, `Qwen/Qwen3.8-27B`, `tencent/Hy-MT3-7B`).

---

## Live Playground & Drop-In Code Snippets

Once created, test your endpoint directly inside the console **Live Playground** and copy ready-to-run `Python`, `TypeScript`, or `curl` snippets:

![Active Model Endpoint with Live Playground and Copyable SDK Code](/screenshots/04-endpoints-active-code.png)

---

## Hard Cost & Health Safeguards

1. **Daily & 30-day rolling monthly CU caps**: Checked atomically in SQLite WAL on every warm invocation and background idle accrual. Exceeding either cap immediately drains and sleeps the GPU (`422 BUDGET_EXCEEDED` / `MONTHLY_BUDGET_EXCEEDED`).
2. **Concurrent warm capacity limits**: Defaults to `GPU_BOATS_MAX_WARM_ENDPOINTS_PER_ACCOUNT=1` and `GPU_BOATS_MAX_TOTAL_WARM_ENDPOINTS=2` so accidental fan-out never explodes billing.
3. **3-failure health circuit breaker**: If the remote worker fails 3 consecutive requests (including malformed JSON or invalid schema responses), GPU.Boats atomically transitions the endpoint to `draining` via CAS and terminates the GPU to `0 CU`.
4. **Admin escape hatch**: If an upstream cloud outage leaves an endpoint stuck in `error` after manual verification in the cloud console, an administrator can clear it cleanly via `POST /api/v1/endpoints/{id}/acknowledge-stopped`.

Next: [05. Integrations, FastMCP 4 & CLI →](/docs/integrations-mcp/)

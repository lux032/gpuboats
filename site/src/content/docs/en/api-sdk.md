---
title: "07. API & SDK Reference"
description: "Drop-in zero-dependency Python and TypeScript clients, OpenAI/Cohere endpoint contracts, error codes, webhook verification, and HTTP 503 wake-retry semantics."
lang: "en"
slugKey: "api-sdk"
chapter: "07"
updated: "2026-12-16"
---

# 07. API & SDK Reference

GPU.Boats exposes a clean REST control plane alongside two **single-file, zero-dependency SDKs** in `examples/integrations/` that drop straight into Python, Node.js, Bun, Deno, or Cloudflare Workers applications.

---

## Authentication & Scopes

External clients authenticate with a **Scoped API Key** (`Authorization: Bearer <key>`). Browser console sessions use `HttpOnly; SameSite=Strict` cookies paired with `X-CSRF-Token` and `Origin` verification.

| Scope | Allowed Operations |
| :--- | :--- |
| `endpoints:invoke` | Invoke `/embeddings`, `/rerank`, `/chat/completions`, and manual wake (`POST /api/v1/endpoints/{id}/wake`); **excludes listing** (`GET /api/v1/endpoints` requires `jobs:read`) |
| `endpoints:manage` | Create, manually wake/sleep, and delete model endpoints |
| `jobs:read` | Read-only entry point: job status, sanitized logs (REST & SSE), artifact downloads, plus listing accounts, providers, templates, estimator checks, runtimes, and endpoints |
| `jobs:write` | Submit custom script jobs, cancel jobs, and stop own job runtimes |
| `templates:run` | Upload staged input files, invoke the VRAM/CU preflight estimator (`POST /api/v1/estimator/check`), and run built-in templates |
| `webhooks:manage` | Create, list, test, and delete webhook subscriptions |
| `admin` | Full administrative access (platforms, unfreeze, team users, API keys, acknowledge-stopped) |

---

## Core Model Endpoint Contracts

### Embeddings (OpenAI-Compatible)

```http
POST /api/v1/endpoints/{endpoint_id}/embeddings
Authorization: Bearer <YOUR_SCOPED_API_KEY>
Content-Type: application/json
```

```json
{
  "input": ["Linux epoll event loop optimization", "Scale-to-Zero GPU serving"],
  "normalize": true,
  "wait": true
}
```

### Rerank (Cohere-Compatible)

```http
POST /api/v1/endpoints/{endpoint_id}/rerank
Authorization: Bearer <YOUR_SCOPED_API_KEY>
Content-Type: application/json
```

```json
{
  "query": "Linux epoll tuning",
  "documents": ["Cooking pasta recipe", "Linux kernel epoll tuning guide"],
  "top_n": 1,
  "return_documents": true,
  "wait": true
}
```

### Chat Completions (OpenAI-Compatible)

```http
POST /api/v1/endpoints/{endpoint_id}/chat/completions
Authorization: Bearer <YOUR_SCOPED_API_KEY>
Content-Type: application/json
```

```json
{
  "messages": [
    { "role": "system", "content": "Be concise and technical." },
    { "role": "user", "content": "Why do Scale-to-Zero GPU endpoints save quota?" }
  ],
  "max_tokens": 512,
  "temperature": 0.3,
  "wait": true
}
```

---

## HTTP 503 Wake & Error Contract

| Status | `error_code` | Meaning & Client Action |
| :---: | :--- | :--- |
| `503` | `ENDPOINT_WARMING` | Remote GPU is provisioning or loading weights; sleep per `Retry-After` and retry |
| `503` | `ENDPOINT_DRAINING` | Endpoint is draining to sleep; retry shortly to trigger a fresh wake |
| `503` | `ENDPOINT_NOT_READY` | Concurrent state transition; retry after brief backoff |
| `503` | `ENDPOINT_CAPACITY_EXCEEDED` / `GLOBAL_ENDPOINT_CAPACITY_EXCEEDED` | Per-account or global warm endpoint limit reached; sleep another endpoint or raise the cap |
| `503` | `GPU_KILL_SWITCH_ACTIVE` | `GPU_BOATS_GPU_KILL_SWITCH=true` is active; all new GPU allocations and wakes are paused |
| `422` | `BUDGET_EXCEEDED` / `MONTHLY_BUDGET_EXCEEDED` | Hard daily or 30-day rolling CU budget reached; runtime automatically put to sleep |
| `502` | `ENDPOINT_INVALID_RESPONSE` | Remote worker returned malformed JSON/schema; 3 consecutive errors trip the circuit breaker |
| `409` | `ENDPOINT_BUSY` | Concurrent lifecycle lock held during cold start; retry management request |

---

## Python Client (Zero Dependencies)

Copy `examples/integrations/python/gpu_boats_client.py` into your project:

```python
from gpu_boats_client import GpuBoatsClient

with GpuBoatsClient(
    "https://gpu.example.com",
    "gb_scoped_key",
    timeout=180.0,
    max_retry_seconds=180.0,
    max_response_bytes=32 * 1024 * 1024,
) as client:
    vectors = client.embeddings("ep-embeddinggemma-2", ["hello world"])
    ranked = client.rerank(
        "ep-jina-reranker",
        query="kernel tuning",
        documents=["pasta recipe", "linux kernel sysctl guide"],
        top_n=1,
    )
    reply = client.chat(
        "ep-lfm3-1-7b",
        [{"role": "user", "content": "Summarize GPU.Boats in one sentence."}],
    )

# Built-in HMAC-SHA256 webhook signature verifier (5-minute replay window)
is_valid = GpuBoatsClient.verify_webhook_signature(
    secret="whsec_...",
    timestamp_header=request.headers.get("X-GpuBoats-Timestamp"),
    signature_header=request.headers.get("X-GpuBoats-Signature"),
    raw_body=raw_body_bytes,
)
```

> **NOTE**
>
> **Built-in defensive guarantees**:
> - **Fail-closed 3xx redirect blocking**: Always installs `_NoRedirectHandler` (stripping any `HTTPRedirectHandler` even from custom injected `OpenerDirector` instances) so `Authorization: Bearer` tokens never leak across redirects.
> - **Monotonic wall-clock deadlines**: Enforces per-read socket timeouts against a shared deadline, even on slow-trickling HTTP streams.
> - **32 MiB response byte cap**: Checks `Content-Length` and streams incrementally, immediately closing 503 sockets and replaying readable error bodies on re-raise.

---

## TypeScript Client (Node 20+ / Bun / Deno / Workers)

Copy `examples/integrations/typescript/gpuBoatsClient.ts` into your project:

```ts
import { GpuBoatsClient } from './gpuBoatsClient';

const client = new GpuBoatsClient('https://gpu.example.com', process.env.GPU_BOATS_KEY!, {
  maxRetryMs: 180_000,
  timeoutMs: 180_000,
  maxResponseBytes: 32 * 1024 * 1024,
});

const vectors = await client.embeddings('ep-embeddinggemma-2', ['Scale-to-Zero embeddings']);
const ranked = await client.rerank('ep-jina-reranker', 'epoll tuning', [
  'pasta recipe',
  'Linux epoll guide',
]);
const reply = await client.chat('ep-lfm3-1-7b', [
  { role: 'user', content: 'List three benefits of self-hosted GPU orchestration.' },
]);

// Built-in Web Crypto HMAC-SHA256 webhook verifier
const ok = await GpuBoatsClient.verifyWebhookSignature(
  process.env.GPU_BOATS_WEBHOOK_SECRET!,
  req.headers.get('x-gpuboats-timestamp'),
  req.headers.get('x-gpuboats-signature'),
  new Uint8Array(await req.arrayBuffer())
);
```

---

## Operator Escape Hatches (Admin Only)

When an external cloud provider outage leaves a runtime or endpoint stuck in `unknown` / `error` after you have verified absence directly in the cloud console:

- `POST /api/v1/runtimes/{runtime_id}/acknowledge-stopped?note=...`
- `POST /api/v1/endpoints/{endpoint_id}/acknowledge-stopped?note=...`
- `POST /api/v1/accounts/{account_id}/unfreeze`

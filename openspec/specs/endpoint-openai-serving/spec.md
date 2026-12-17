# endpoint-openai-serving Specification

## Purpose

Hardens the remote Colab T4 model worker for safe concurrent serving and high-quality instruction/translation output, while making GPU.Boats endpoints drop-in compatible with real-world OpenAI SDKs and browser/desktop translation clients (such as Immersive Translate, Bob, and Pot).

## Requirements

### Requirement: Thread-safe remote serving with T4 memory guardrails and native chat templates
The remote Colab worker SHALL safely handle concurrent requests and enforce T4 VRAM guardrails without corrupting inference state or breaking instruction-tuned chat templates.

#### Scenario: LLM endpoints run via loopback `vllm serve` with T4 safety flags
- **WHEN** an `llm` endpoint boots on a Colab T4 runtime
- **THEN** the worker launches a loopback-only (`127.0.0.1`) `vllm serve` server configured with `--dtype half`, `--enforce-eager`, `--gpu-memory-utilization 0.88`, `--max-model-len <configured_or_recommended>`, and `--trust-remote-code` disabled, forwarding `/chat/completions` so native tokenizer chat templates, continuous batching, real token usage counts, and accurate `finish_reason` are used

#### Scenario: Embedding and Rerank workers serialize GPU execution in FP16
- **WHEN** concurrent requests hit an `embedding` or `rerank` endpoint on T4
- **THEN** the remote worker loads the model with explicit `float16` weights on CUDA and guards inference calls with a synchronization lock so concurrent requests cannot race on CUDA/tokenizer state or spike VRAM into OOM

#### Scenario: Cold-start bootstrap emits progress heartbeats and preserves error tracebacks
- **WHEN** a fresh Colab T4 runtime installs dependencies and downloads model weights during wake
- **THEN** the launcher script emits periodic progress output to prevent `colab exec` idle timeout termination, terminates orphaned child processes on timeout, and returns up to `2000` characters of sanitized diagnostic log on failure

### Requirement: OpenAI and translation-client protocol compatibility
Endpoint APIs SHALL support the core OpenAI HTTP contract required by SDKs and translation clients while preserving existing GPU.Boats authentication and CSRF boundaries.

#### Scenario: Streaming chat completions via SSE (`stream: true`)
- **WHEN** a client calls `POST /api/v1/endpoints/{id}/chat/completions` with `stream: true`
- **THEN** the endpoint responds with `Content-Type: text/event-stream`, emitting OpenAI-compatible `chat.completion.chunk` SSE events followed by `data: [DONE]`

#### Scenario: Model discovery endpoint for client connection testing
- **WHEN** an authenticated client calls `GET /api/v1/endpoints/{id}/models` with `endpoints:invoke` scope
- **THEN** the API returns HTTP `200` with an OpenAI-compatible model list payload containing `ep.model_name`

#### Scenario: Scoped CORS for Bearer-authenticated endpoint routes
- **WHEN** a browser extension or web translation client sends an `OPTIONS` preflight or cross-origin `POST`/`GET` request with `Authorization: Bearer <key>` to `/api/v1/endpoints/{id}/*`
- **THEN** the API responds with appropriate `Access-Control-Allow-*` headers (`allow_credentials=false`), without weakening cookie/CSRF protections on Control Plane management routes

#### Scenario: Permissive OpenAI chat request fields and thinking-mode control
- **WHEN** a client sends `/chat/completions` with `role: "developer"` or `"tool"`, multimodal text-part arrays (`[{"type":"text","text":"..."}]`), empty system prompts, explicit `null` for `max_tokens`/`temperature`, `max_completion_tokens`, `top_p`, `stop`, `frequency_penalty`, `presence_penalty`, or `enable_thinking: false`
- **THEN** the API accepts the payload, normalizes text content and aliases (`max_completion_tokens` -> `max_tokens`, `developer` -> `system` when needed), and forwards sampling/thinking controls to the remote engine so translation output is not polluted by `<think>` blocks

### Requirement: Client 4xx error isolation and reduced per-request transport overhead
Malformed or oversized user inference requests SHALL NOT trigger the remote worker health circuit breaker, and routine inference calls SHALL minimize synchronous Colab CLI round-trips.

#### Scenario: Remote 4xx client error does not count toward circuit breaker
- **WHEN** the remote worker returns HTTP `400` or `422` for an invalid user input (e.g., prompt exceeding `max_model_len`)
- **THEN** the Control Plane returns HTTP `400`/`422` to the caller without incrementing `health_failures` or draining an always-on endpoint

#### Scenario: Remote request/response temp file cleanup does not block HTTP response
- **WHEN** an inference request completes downloading the response JSON from Colab
- **THEN** the Control Plane returns the inference response immediately while executing remote temporary file cleanup asynchronously (still tracked for graceful shutdown)

### Requirement: Copyable OpenAI Base URL and translation-client snippets
The Console SHALL provide a dedicated OpenAI Base URL copy bar (`/api/v1/endpoints/{id}` without trailing `/chat/completions`) and accurate code/plugin configuration snippets matching the endpoint's lifecycle mode.

#### Scenario: Copy Base URL for translation plugins
- **WHEN** a user views an `llm` endpoint's integration panel
- **THEN** the UI shows separate copy controls for **OpenAI Base URL** (`.../api/v1/endpoints/{id}`), **Model ID** (`ep.model_name`), and full request examples reflecting whether the endpoint is `always_on` or `scale_to_zero`

# endpoint-model-preflight Specification

## Purpose

Replaces unreliable hardcoded model catalogs with a custom-first Hugging Face model selection workflow backed by live pre-flight compatibility inspection, deterministic creation-time guardrails for Google Colab T4 (15.0 GiB usable VRAM, SM 7.5), and a slim set of live-verified T4 presets.

## Requirements

### Requirement: Live endpoint pre-flight compatibility check
The system SHALL expose `POST /api/v1/endpoints/preflight` to inspect a target Hugging Face `model_name`, `capability`, `accelerator`, `quantization`, and optional `max_model_len` before endpoint creation, returning structured compatibility status (`compatible`, `warning`, `incompatible`), blockers, warnings, detected quantization, estimated VRAM breakdown, and recommended `max_model_len`.

#### Scenario: Valid custom Hugging Face model with case-mismatched repo ID
- **WHEN** a user submits a valid custom Hugging Face repo ID whose casing differs from canonical casing (triggering HTTP `307` on `huggingface.co`)
- **THEN** the pre-flight inspector follows bounded same-origin redirects (`<= 3` hops strictly on `https://huggingface.co`), fetches `/api/models/{id}` and `config.json` concurrently, and returns accurate metadata and fit status

#### Scenario: Detect fake AWQ on an unquantized repository
- **WHEN** pre-flight is called with `quantization="awq"` for a repository whose `config.json` has no `quantization_config` with `quant_method="awq"`
- **THEN** pre-flight returns `status="incompatible"` with a blocker explaining that the repository is not pre-quantized for AWQ and suggesting an `*-AWQ` repository or `auto`/`fp16`

#### Scenario: Detect T4-incompatible precision, gated access, or custom remote code
- **WHEN** pre-flight inspects a repository on `T4` that is gated (`gated` truthy), requires `trust_remote_code` (`auto_map` present in `config.json`), or uses hardware-unsupported quantization (`fp8`, `mxfp4`, or explicit `bf16`)
- **THEN** pre-flight returns `status="incompatible"` with specific actionable blocker codes and messages

#### Scenario: Detect capability and repository format mismatches
- **WHEN** pre-flight receives a GGUF-only, Diffusers (`model_index.json`), Whisper/ASR, or Embedding-only repository for an `llm` endpoint—or a CausalLM repository for a `rerank` endpoint
- **THEN** pre-flight returns `status="incompatible"` with a `CAPABILITY_MODEL_MISMATCH` blocker

### Requirement: Realistic Colab T4 VRAM budget and automatic `max_model_len` sizing
The system SHALL evaluate Colab T4 endpoints against `15.0 GiB` usable VRAM (`~13.2 GiB` usable under `gpu_memory_utilization=0.88`), computing weight memory from per-dtype `safetensors.parameters` when available (and traversing nested `text_config` for multimodal/hybrid models), and SHALL derive a safe `recommended_max_model_len`.

#### Scenario: Model fits T4 weights but native context length is huge
- **WHEN** pre-flight inspects a T4-sized model such as `tencent/Hy-MT3-1.8B` (1.79B FP16, `max_position_embeddings=262144`) or `Qwen/Qwen2.5-7B-Instruct-AWQ` (~5.6 GB real AWQ)
- **THEN** pre-flight returns `status="compatible"` (or `warning` if context was capped) and calculates a safe `recommended_max_model_len` (such as `4096` or `8192`) that fits within remaining T4 KV-cache headroom

#### Scenario: Unquantized 7B+ model overflows T4 VRAM
- **WHEN** pre-flight inspects an unquantized 7B+ FP16/BF16 model (e.g., `tencent/Hy-MT3-7B` or `google/gemma-4-E4B-it` at 8.0B) on `T4`
- **THEN** pre-flight returns `status="incompatible"` (`OOM`) showing required VRAM vs T4's 15.0 GiB limit and recommending a `<=4B` FP16 model, a pre-quantized `*-AWQ`/`*-GPTQ` repo, or upgrading to `L4`

### Requirement: Creation-time validation guardrails
`POST /api/v1/endpoints` SHALL enforce deterministic compatibility checks before persisting an endpoint, including HF repo ID format validation, accelerator-quantization compatibility (blocking both `fp8` and `bf16` on T4), and supported quantization values (`auto`, `fp16`, `bf16`, `awq`, `gptq`, `fp8`).

#### Scenario: Reject BF16 or FP8 quantization on T4 at creation time
- **WHEN** a caller calls `POST /api/v1/endpoints` with `accelerator="T4"` and `quantization="bf16"` or `quantization="fp8"`
- **THEN** the API rejects the request with HTTP `422` (`UNSUPPORTED_QUANTIZATION`)

#### Scenario: Reject pre-flight blockers on endpoint creation unless offline fallback
- **WHEN** a caller calls `POST /api/v1/endpoints` with a model that fails deterministic HF pre-flight checks (e.g., 404 non-existent repo, gated repo, `auto_map` required, fake AWQ, or T4 OOM)
- **THEN** the API rejects the request with HTTP `422` and structured error details before creating the endpoint; if Hugging Face Hub is temporarily unreachable, creation falls back to local deterministic validation with a warning

### Requirement: Custom-first model picker and slim verified T4 presets
The Console endpoint creation flow SHALL promote custom Hugging Face model ID input with live pre-flight feedback to a first-class primary control, replace the 35-model endpoint preset dump with a slim list of live-verified T4-compatible presets, and sanitize QuickStart prefill handoffs.

#### Scenario: User enters any custom Hugging Face model ID directly
- **WHEN** a user types or pastes a Hugging Face repo ID in the primary model field of the Endpoint Builder
- **THEN** the UI runs debounced pre-flight checks, displays VRAM fit, detected quantization, blockers/warnings, and auto-fills recommended `quantization` and `max_model_len` (blocking submission when hard blockers exist)

#### Scenario: Slim verified T4 presets and sanitized QuickStart handoff
- **WHEN** a user opens quick presets in the Endpoint Builder or clicks "Deploy as Endpoint" from QuickStart
- **THEN** the Endpoint Builder presents only live-verified T4-safe presets (ungated, `auto_map=false`, authentic quantization config), QuickStart no longer marks unquantized 7B–15B models as `t4Fit: true` or blindly forces `quantization="awq"`, and any QuickStart prefill immediately triggers live pre-flight verification

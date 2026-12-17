# Design

## Context

See `proposal.md` for motivation and scope. Existing GPU.Boats endpoint management (`src/gpu_boats/endpoints.py`, `storage.py`, `services.py`, `estimator.py`, `api.py`, `web/src/components/EndpointsView.tsx`) was built strictly for Scale-to-Zero on-demand endpoints with:
- SQLite `CHECK` constraints locking `idle_ttl_seconds` to `60..900` and `max_session_seconds` to `300..7200`, enforced in three independent places (`storage.find_stale_endpoints`, `endpoints.reap_stale_endpoints`, `endpoints._acquire_invoke_lease`).
- `last_health_at` overloaded as the wall-clock CU billing watermark updated every 60s.
- Fail-closed stop logic (`_stop_and_verify_runtime`) that freezes the entire account if `colab stop` returns non-zero (which happens when Google Colab reclaims a VM after ~12h).
- In-memory-only `_worker_tokens` causing Control Plane restarts to tear down live runtimes.
- Offline `vllm.LLM.generate()` behind `ThreadingHTTPServer` (not thread-safe), raw `"role: content\nassistant:"` prompt concatenation, zero T4 `max_model_len`/`enforce_eager` guardrails, and 5 sequential `colab` CLI calls per request under a per-account `CredentialVault.isolated_env` lock.
- A 35-model frontend preset catalog where live HF verification showed 28/35 fail immediately on T4 (fake AWQ, missing repos, `auto_map=True`, parameter mislabeling) and no OpenAI SSE/`/models`/CORS support for translation clients.

All changes must preserve `AGENTS.md` invariants: single-writer `aiosqlite` WAL (`await cur.close()` before `commit()`), static parameterized SQL, service-layer encapsulation, no `shell=True`, `LogSanitizer` on all subprocess output, encrypted-only secrets in `CredentialVault`, TLS verification preserved, and default `MockProvider` test isolation.

## Goals / Non-Goals

**Goals:**
- Deliver reliable Google Colab T4 Always-On endpoints with zero idle/session eviction, lightweight keep-alive, bounded self-healing after ~12h Colab reclamation without false account freezes, Control Plane restart survival, and hard CU/kill-switch guardrails.
- Make custom Hugging Face model IDs + live pre-flight verification the primary endpoint deployment UX, accurately sizing against Colab T4's 15.0 GiB usable VRAM and blocking deterministic failures before provisioning.
- Upgrade remote LLM serving to loopback `vllm serve` with T4 safety flags and make endpoints drop-in usable from OpenAI SDKs and translation clients (Immersive Translate, Bob, Pot).
- Keep full backward compatibility for existing `scale_to_zero` endpoints and unit tests.

**Non-Goals:**
- Always-on specialization for non-Colab providers (SSH, AutoDL, RunPod, CompShare, Modal).
- Gated Hugging Face repository authentication (`HF_TOKEN` vault plumbing).
- New FastMCP endpoint tools in `mcp_server.py`.
- Online 4-bit quantization (`bitsandbytes`) for unquantized 7B+ weights on T4.

## Decisions

### 1. Always-On Data Model & Triple-Gate Lifecycle Control
- **Decision**: Add explicit columns to `model_endpoints` via a post-line-702 migration in `storage.py`:
  - `lifecycle_mode TEXT NOT NULL DEFAULT 'scale_to_zero' CHECK(lifecycle_mode IN ('scale_to_zero','always_on'))`
  - `keep_warm_active INTEGER NOT NULL DEFAULT 0`
  - `pause_reason TEXT` (`NULL | 'manual' | 'daily_budget' | 'monthly_budget' | 'kill_switch' | 'self_heal_exhausted' | 'account_inactive'`)
  - `last_keepalive_at INTEGER` (decoupled from CU watermark `last_health_at`)
  - `max_model_len INTEGER` (nullable; computed or overridden per endpoint)
  - `rewake_attempts INTEGER NOT NULL DEFAULT 0`
  - `next_rewake_at INTEGER`
  - Relax `idle_ttl_seconds` SQLite `CHECK` to `BETWEEN 60 AND 7200` via an idempotent table-rebuild migration positioned **after** the legacy `'draining'`/`provider_mode` rebuild block (`storage.py:630-702`), and refactor all 7 positional `SELECT`s to share a single `_ENDPOINT_SELECT_COLS` constant.
- **Why over `idle_ttl_seconds = 0`**: An explicit `lifecycle_mode` + `keep_warm_active` + `pause_reason` cleanly separates desired intent ("this is an always-on endpoint") from temporary operator/safety state ("paused manually" vs "paused by daily budget"), preventing background loops from fighting `POST /sleep`.
- **Triple gate update**: Guard `idle_ttl_seconds` and `max_session_seconds` checks in `storage.find_stale_endpoints`, `endpoints.reap_stale_endpoints`, AND `endpoints._acquire_invoke_lease` with `not (ep.lifecycle_mode == "always_on" and ep.keep_warm_active)`.
- **Daily budget policy**: Exhaustion sets `keep_warm_active = False` and `pause_reason = "daily_budget"`; it does **not** auto-resume at UTC midnight (aligning `services.py` date comparison to `>=` like `storage.py`). Operator explicitly calls `POST /wake` or raises `max_daily_cu` via `PATCH` + resumes.
- **Capacity defaults**: Raise `Settings.max_warm_endpoints_per_account` default from `1` to `2` and `max_total_warm_endpoints` from `2` to `4` (existing capacity tests pass explicit `Settings` overrides).

### 2. Colab Keep-Alive, 12h Reclamation Self-Heal & Account-Freeze Safety
- **Decision**:
  - Run a lightweight `/healthz` keep-alive probe inside the reconciler cycle for `always_on` + `keep_warm_active` + `state == "warm"` endpoints when:
    1. `self._inflight.get(ep.id, 0) == 0`, AND
    2. `max(last_invoked_at or 0, last_keepalive_at or 0, warmed_at or 0)` is older than `keepalive_interval_seconds` (default `480s` / 8 min — well inside Colab's ~90 min idle disconnect, low CLI overhead).
  - The probe uses a single `provider.execute_script` calling `http://127.0.0.1:{worker_port}/healthz` with `GPUBOATS_EP_TOKEN` injected via `env_vars` (0600 tmpfs wrapper). On `200`, update `last_keepalive_at` ONLY (never touch `last_health_at`).
  - **Lock-timeout safety**: If `CredentialVault.isolated_env` raises `TimeoutError` (local per-account lock busy with another Colab command), log and skip the tick without incrementing `health_failures`.
  - **12h VM reclamation handling**: In `_stop_and_verify_runtime`, preserve R-03 by always calling `provider.stop_runtime` first. If `stop_runtime` returns `returncode != 0` and the provider supports `list_sessions` + `supports_named_sessions`, run bounded absence verification: if the target runtime (`provider_runtime_id` / `session_name`) is absent AND zero unnamed (`local_name is None`) sessions exist across `absence_verify_attempts`, treat the runtime as confirmed gone rather than `CLEANUP_UNKNOWN` + `FROZEN`.
  - **Self-heal backoff**: When an active always-on endpoint transitions to `sleeping` unexpectedly (health probe failure or startup crash recovery), schedule background re-wake on subsequent reconciler ticks when `now_ms() >= next_rewake_at`, using backoff `[60s, 180s, 600s]`. After 3 consecutive failures, set `keep_warm_active = False`, `pause_reason = "self_heal_exhausted"`, and emit `endpoint.state_changed` webhook with `lifecycle_mode`, `keep_warm_active`, `pause_reason`, and sanitized `last_error`.
- **Alternatives considered**: Keeping strict `stop_runtime rc==0` check would permanently freeze the Colab account every 12h on normal Google VM reclamation.

### 3. Control Plane Restart Survival via Vault-Persisted Worker Tokens
- **Decision**: Accept optional `vault: CredentialVault | None = None` in `EndpointManager.__init__` (wired in `app.py`). On wake, persist `{token, lease_epoch, provider_runtime_id}` in `CredentialVault` under dedicated namespace `"endpoint_token"` (`endpoint_id` key), alongside in-memory `_worker_tokens` cache.
  - On Control Plane startup (`reconcile_once(startup=True)`), for `warm` non-mock endpoints: load token from vault (if present and matching `lease_epoch` + `provider_runtime_id`), probe remote `/healthz` once before accruing post-downtime CU or serving traffic. If healthy (`200`), populate `_worker_tokens[ep.id]` and keep warm; if dead/unreachable, run confirmed cleanup (using Decision 2's reclamation check) and let always-on self-heal re-wake it.
  - Delete vault token on all 4 exit paths (`_wake_unlocked` rollback, `_sleep_unlocked`, `acknowledge_stopped`, `delete_endpoint`) plus add an orphan `*.endpoint_token.enc` sweep in `scheduler.py`.
  - When `vault` is `None` (existing unit tests like `test_bug008_and_codex_idle_budget_reap_on_remote_provider` that clear `mgr._worker_tokens`), preserve exact fail-closed recycle behavior.

### 4. Remote Worker Architecture: Loopback `vllm serve` & Locked FP16 SentenceTransformers
- **Decision**:
  - For `capability == "llm"` and `engine == "vllm"` (default): instead of `vllm.LLM` inside `ThreadingHTTPServer`, spawn a loopback child process `python -m vllm.entrypoints.openai.api_server --host 127.0.0.1 --port <internal_port> --model <MODEL_NAME> --max-model-len <MAX_LEN> --gpu-memory-utilization 0.88 --max-num-seqs 4` (adding `--dtype half --enforce-eager` when `torch.cuda.get_device_capability(0)[0] < 8`, `--revision` if set, and `--quantization <q>` only for explicit non-`auto` pre-quantized values like `awq`/`gptq`/`fp8`), mirroring the existing `strata` subprocess proxy pattern in `_build_remote_worker_script`.
  - Proxy `/chat/completions` through the authenticated loopback wrapper (validating `X-Worker-Token` from `GPUBOATS_EP_TOKEN` env / `.gpuboats_ep_token` file), passing `messages`, `max_tokens`, `temperature`, `top_p`, `stop`, `frequency_penalty`, `presence_penalty`, and `chat_template_kwargs={"enable_thinking": ...}` when specified.
  - For `embedding` / `rerank`: wrap `encode()` / `predict()` with a `threading.Lock()`, pass `model_kwargs={"torch_dtype": torch.float16}` when CUDA is available, and upgrade `sentence-transformers` install floor (`>=3.4.1,<6` or unpinned compatible wheel with `uv pip install` preference) while keeping `trust_remote_code=False`.
  - Wrap `Handler.do_POST` in `try/except`: return structured HTTP `400`/`422` JSON for input/validation errors (e.g., context overflow from `vllm serve`) and have `_invoke_remote_json` propagate remote `4xx` directly to callers as `EndpointError(status_code=400/422)` **without** calling `_record_worker_failure`.
  - In `start.py`: print periodic progress lines (`WAITING:<elapsed>s`) every 15s to prevent `colab exec --timeout` idle kills, terminate `proc` group on timeout, and return up to 2000 chars of log on failure.
  - **Reduce per-request CLI overhead**: In `_invoke_remote_json`, fold stale JSON sweeping + immediate `req_p.unlink()` inside `call.py`, and run remote `resp_p` cleanup asynchronously after returning the HTTP response (still registered in `self._cleanup_tasks` for `shutdown()` drain), cutting synchronous per-request CLI round-trips from 5 to 4 (and avoiding blocking clients on cleanup).
- **Alternatives considered**: Putting a `threading.Lock()` around offline `vllm.LLM.generate()` fixes crashes but still lacks continuous batching, native OpenAI error/usage semantics, and clean `chat_template_kwargs` support. Loopback `vllm serve` solves all four in one stroke.

### 5. Pre-flight Inspection & Realistic T4 Sizing (`estimator.py`)
- **Decision**:
  - Upgrade `fetch_hf_model_metadata` to:
    1. Allow up to 3 redirects strictly verified to stay on `https://huggingface.co` (SSRF-safe).
    2. Fetch `/api/models/{id}` and `/{id}/raw/main/config.json` concurrently via `asyncio.gather` (within a bounded 6s timeout).
    3. Extract: `gated`, `pipeline_tag`, `tags`, `siblings` filenames (detecting `*.gguf`, `model_index.json`, `modules.json`), `safetensors.parameters` (per-dtype parameter counts), `sha`, `architectures`, `model_type`, `auto_map`, `quantization_config` (`quant_method`, `bits`), `max_position_embeddings`, `dtype`/`torch_dtype`, and descend into `cfg["text_config"]` when top-level keys are absent.
  - Add `POST /api/v1/endpoints/preflight` (scope `endpoints:manage` or `jobs:read`) backed by `preflight_endpoint_model(...)` in `estimator.py` / `services.py`:
    - Use `15.0 GiB` usable VRAM for `T4` (`15.0 * 0.88 = 13.2 GiB` available for vLLM; subtract `1.5 GiB` eager runtime overhead).
    - Compute exact weight bytes from `safetensors.parameters` when available (handling mixed BF16 embed/lm_head + INT4 quantized weights in real AWQ repos like `Qwen3-8B-AWQ`).
    - Compute `recommended_max_model_len` clamped to `[2048, min(native_max_pos, 8192)]` (defaulting to `4096` on T4 when tight); emit `OOM` blocker if `< 2048` or weights exceed headroom.
    - Hard blockers: 404/invalid repo, `gated` truthy, `auto_map` truthy (incompatible with `trust_remote_code=False`), fake AWQ/GPTQ (requested quant absent in `quantization_config`), T4-incompatible `fp8`/`mxfp4`/`bf16`, capability/architecture mismatch (GGUF/Diffusers/Whisper/Embedding vs LLM/Rerank), and OOM.
  - Call the same deterministic validation in `services.create_endpoint` (gracefully degrading to local offline checks with a warning if HF Hub times out / is unreachable in air-gapped tests).

### 6. OpenAI Translation Client Compatibility & Console UX
- **Decision**:
  - **Synthetic SSE streaming**: Add `stream: bool = False` to `EndpointChatRequest`. When `stream=True`, `POST /api/v1/endpoints/{id}/chat/completions` returns `StreamingResponse(media_type="text/event-stream")` emitting OpenAI `chat.completion.chunk` JSON frames (role + content delta, finish chunk with usage, `data: [DONE]`).
  - **Model discovery**: Add `GET /api/v1/endpoints/{id}/models` (`endpoints:invoke` scope) returning `{"object": "list", "data": [{"id": ep.model_name, "object": "model", "created": ep.created_at // 1000, "owned_by": "gpu-boats"}]}`.
  - **Scoped CORS**: Add route-scoped CORS/OPTIONS handling strictly for `/api/v1/endpoints/{id}/*` with `allow_credentials=False` (configurable via `Settings.allowed_origins` or `*` for Bearer-only endpoint routes since cookies are never accepted with `allow_credentials=False`), preserving strict same-origin/CSRF policy for all session-authed Control Plane APIs.
  - **Permissive Chat schema**: Expand `ChatMessage` to accept `role: Literal["system", "developer", "user", "assistant", "tool"]`, allow empty string content and OpenAI text-part lists (`[{"type": "text", "text": "..."}]` normalized to string), allow `max_tokens: int | None`, `max_completion_tokens: int | None`, `temperature: float | None`, `top_p`, `stop`, `frequency_penalty`, `presence_penalty`, `enable_thinking: bool | None`.
  - **Frontend UX**:
    - Fix `App.tsx` to pass `canManageEndpoints = hasAdminScope || authScopes.includes('endpoints:manage')`.
    - Promote custom HF model ID input + debounced pre-flight status card to primary UI in `EndpointsView.tsx`; replace the 35-model endpoint preset dump with 6–7 live-verified T4 presets (`tencent/Hy-MT3-1.8B`, `Qwen/Qwen2.5-7B-Instruct-AWQ`, `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen3-4B-Instruct-2507`, `BAAI/bge-m3`, `Qwen/Qwen3-Embedding-0.6B`, `BAAI/bge-reranker-v2-m3`), and fix misleading `t4Fit: true` / blind `quantization="awq"` prefills in `QuickStartView.tsx`.
    - Add Always-On toggle + daily CU burn readout (`~47.0 CU/24h` on T4, default `50 CU`) in Sentence Builder, an Edit modal wired to `PATCH /api/v1/endpoints/{id}`, `last_error` / `pause_reason` / self-heal status badges, and a dedicated **OpenAI Base URL** copy bar.
  - **CLI**: Raise `cli.py` timeout for `endpoints wake` (e.g. `600s`) and add `endpoints create` / `endpoints update` / `endpoints delete` subcommands.

## Risks / Trade-offs

- **[Risk] Colab `vllm` package install slowness or PyTorch ABI churn on cold T4 VM** → Mitigation: Prefer `uv pip install` with `--no-build-isolation` / compatible version range; emit progress heartbeats in `start.py` every 15s and raise `execute_script` bootstrap timeout to `720s` so legitimate first-time installs are not killed prematurely.
- **[Risk] Always-on T4 endpoint accidentally burning user's Colab CU balance** → Mitigation: Prominent 24h CU burn readout in UI (`~47 CU/day`), explicit `max_daily_cu` hard stop that sets `keep_warm_active=False` (no silent UTC midnight auto-restart), and immediate override by `max_monthly_cu` and `GPU_BOATS_GPU_KILL_SWITCH`.
- **[Risk] Hugging Face Hub transient downtime blocking endpoint creation** → Mitigation: Pre-flight distinguishes hard repo incompatibilities (404, gated, OOM, fake AWQ) from network/timeout errors; network errors surface a clear warning and fall back to local deterministic checks (`fp8`/`bf16` on T4, preset/heuristic fit) rather than permanently blocking deployment.
- **[Risk] Synthetic SSE (`stream: true`) still waits for full generation before first token** → Mitigation: Acceptable for lightweight translation APIs (short paragraphs take 1–3s once warm on T4) while immediately unlocking Immersive Translate / Bob / Pot without opening inbound ports on Colab.
- **[Risk] Existing unit tests breaking due to new columns or vault token persistence** → Mitigation: Default all new columns/parameters to `scale_to_zero` / `keep_warm_active=False`, keep `vault: CredentialVault | None = None` optional in `EndpointManager.__init__`, and preserve BUG-008 fail-closed behavior when vault has no matching token.

## Migration Plan

1. **Database**: On Control Plane startup, `Storage.init()` automatically executes the idempotent post-line-702 migration adding new `model_endpoints` columns and relaxing the `idle_ttl_seconds` `CHECK` constraint (`60..7200`). Existing rows default cleanly to `lifecycle_mode='scale_to_zero'`, `keep_warm_active=0`, `pause_reason=NULL`.
2. **Rollback**: Because new columns are additive with safe defaults, rolling back the application binary leaves existing `scale_to_zero` endpoints readable (or restore SQLite backup taken before upgrade if `idle_ttl_seconds > 900` rows were created).
3. **Verification**: Run full quality gates (`uv run ruff check src tests`, `uv run ty check src tests`, `uv run pytest -v`, frontend `npm run build` / typecheck) on the isolated dev VM per `AGENTS.md`, followed by one bounded live Colab T4 smoke test validating pre-flight, wake, keep-alive, OpenAI SSE translation, and clean sleep release.

# Design: Redesign Model Endpoints Workbench & Unified GPU Hunting

## Context

See `proposal.md` for motivation and capability boundaries.

Currently, GPU.Boats shares a single `EndpointManager` (`src/gpu_boats/endpoints.py`) between **Media Studio** and **Model Endpoints**, yet their API surfaces and UX diverged significantly during rapid Media Studio iterations:

- **Preflight & Multi-GPU mismatch**: `POST /api/v1/endpoints/preflight` evaluates a single `accelerator` (UI defaults to `T4`), `_build_t4_recommendations` hardcodes `_USABLE_VRAM_GB["T4"]`, and `services.create_endpoint` re-runs `preflight_endpoint_model` in a loop across every tier in `accelerator_fallback`, rejecting mixed-VRAM ladders whenever a large `max_model_len` fits `A100` but not `L4`.
- **Hunting & Observability gap**: `EndpointsView.tsx` hides `HuntingLadderEditor` inside a collapsed advanced panel, fails to wire `inter_tier_cooldown_seconds` / `round_backoff_seconds` setters (hardcoding `5s` and `[60, 120, 180]`), uses the wrong `accountId` state instead of `activeAcc`, lacks `/api/v1/endpoints/{id}/logs`, has hardcoded `"ComfyUI"` deploy stage strings in `endpoints.py`, blocks synchronously on `/wake` (hitting 240s frontend timeouts during 35B+ model downloads), and omits `acknowledge-stopped` / account unfreeze / `schedule_config` UI.
- **Lifecycle & Budget defects**: `EndpointsView.tsx` splits `always_on` vs `scale_to_zero` into conflicting controls, hardcodes `max_session_seconds: 3600` (killing 2h scale-to-zero endpoints at 1h), hardcodes T4/L4 CU presets `[4, 15, 24, 50, 120]` against a backend `max_daily_cu` cap of `500.0`, and `endpoints.py` only sends Colab `/healthz` keep-alive probes for `always_on` endpoints (leaving 2h–12h `scale_to_zero` endpoints vulnerable to Colab's ~90m native idle disconnect).

## Goals / Non-Goals

**Goals:**
- Deliver a clean, two-column **Structured Deployment Workbench** for LLM / Embedding / Rerank endpoints where model preflight, GPU hunting ladder, unified idle-sleep/always-on policy, and dynamic CU budget guardrails are all first-class and immediately operable.
- Evaluate all candidate GPUs in a **single Hugging Face pre-flight probe** (`accelerator_matrix`) and generalize GGUF 4-tier recommendations beyond T4.
- Support mixed-VRAM hunting ladders safely via **Strategy 2A**: keep deterministic blockers strict (weights OOM, unsupported quant/arch, gated/auto_map), persist server-owned per-tier safe `max_model_len` caps, and clamp `max_model_len` offline upon acquiring `active_accelerator`.
- Achieve full operational parity with Media Studio: non-blocking async wake (`?wait=false`), universal `GET /api/v1/endpoints/{id}/logs`, engine-accurate stage messages, SGT/JST scheduled wake, zero-CU hunt cancellation, and fail-closed recovery controls.
- Fix extended-idle Colab keep-alive, `max_session_seconds` truncation, and `max_daily_cu` ceiling (`1000.0`).

**Non-Goals:**
- Changing the underlying Colab CLI credential isolation, fail-closed stop verification, or SQLite WAL single-writer architecture (`AGENTS.md` invariants remain untouched).
- Adding image generation creation flows into the Model Endpoints Workbench (Image Studio stays the dedicated image creation/serving experience; existing non-studio `image` endpoints remain viewable/manageable in the endpoints list).
- Dynamic per-tier GGUF weight file switching at wake time (an endpoint binds to one pinned `model_file` / `model_revision`; adaptive clamping adjusts `max_model_len` only).

## Decisions

### Decision 1: Single-Probe Multi-Accelerator Matrix (`accelerator_matrix`)
- **Choice**: Extend `EndpointPreflightRequest` with `candidate_accelerators: list[str] | None = None` (defaulting to the target accelerator plus standard GPU tiers when omitted or passed by UI from `provider.accelerators`) and extend `EndpointPreflightResponse` with:
  - `accelerator_matrix: list[AcceleratorPreflightItem]` — one entry per distinct candidate GPU containing `accelerator`, `usable_vram_gb`, `status` (`"compatible" | "risky" | "incompatible"`), `primary_issue_code`, `primary_issue_message`, `estimated_total_vram_gb`, `headroom_gb`, `recommended_max_model_len`, `cu_per_hour`, `estimated_daily_cu`.
  - `target_recommendations: list[T4RecommendationProfile]` — generalized 4-tier GGUF recommendations calculated against the primary requested `accelerator`'s usable VRAM; keep `t4_recommendations` populated when `accelerator == "T4"` (or via T4 budget) for strict backward compatibility.
- **Rationale**: Fetching HF API `/api/models/{id}`, file tree, `config.json`, and GGUF binary headers is the only expensive network I/O. Once fetched, evaluating VRAM/quant compatibility across 5–6 GPUs is pure in-memory arithmetic (<1 ms). This eliminates N× redundant HF requests during both UI preflight and `services.create_endpoint` / `update_endpoint` multi-tier validation.
- **Alternative considered**: Having the frontend issue parallel `/preflight` calls per GPU. Rejected because it multiplies HF Hub rate-limit pressure by 5× and creates race conditions in UI state.

### Decision 2: Adaptive Context Clamping (`tier_max_model_lens`) for Mixed-VRAM Ladders (Strategy 2A)
- **Choice**:
  - During `create_endpoint` / `update_endpoint`, run a single preflight with `candidate_accelerators = distinct_accs` (all GPUs in `accelerator_fallback` plus primary `accelerator`).
  - For each tier in the ladder, evaluate hard compatibility at minimum viable context (`min_ctx = min(requested_ctx, 2048)` or `2048` when unset). If a tier fails architecture/quant checks (e.g., FP8/BF16 on T4) or cannot fit weights + `min_ctx` (hard OOM), **reject creation/update with HTTP 422**.
  - For every passing tier, record its safe `max_model_len` cap (`min(requested_or_recommended_ctx, tier_safe_ctx)`) into a **server-owned** `engine_config["tier_max_model_lens"]` dict (e.g. `{"G4": 32768, "A100": 16384, "L4": 4096}`). Add `"tier_max_model_lens"` to `SERVER_OWNED_ENGINE_CONFIG_KEYS` (extending `LLAMACPP_INTEGRITY_KEYS` stripping for ALL engines) so operator input can never forge or inject arbitrary caps.
  - Inside `EndpointManager._wake_unlocked`, immediately after `acquired_tier` is allocated and `active_accelerator` is persisted, compute `effective_max_model_len` using `tier_max_model_lens.get(active_acc)` clamped against `ep.max_model_len`, pass it into `_build_remote_worker_script`, record a clear control-plane deploy event when clamped (`"已按实得卡型 L4 显存自适应上下文: 16384 -> 4096"`), and expose `active_max_model_len` in `GET /api/v1/endpoints/{id}/logs`.
- **Rationale**: Zero HF network dependency at wake time (works offline / immune to HF latency), preserves full context on big GPUs (`A100`/`G4`/`H100`) while guaranteeing fallback tiers (`L4`) never OOM on KV cache, and requires no SQLite schema migration since `engine_config_json` already exists on `model_endpoints`.
- **Alternative considered**: Adding a new SQLite column or re-running HF preflight inside `_wake_unlocked`. Rejected to avoid unnecessary schema churn and wake-time external network failures.

### Decision 3: Backward-Compatible Asynchronous Wake (`POST /api/v1/endpoints/{id}/wake?wait=false`)
- **Choice**:
  - Keep `wait: bool = True` as the default query parameter on `POST /api/v1/endpoints/{endpoint_id}/wake` so `gpu-boats` CLI and all existing synchronous integration tests behave identically.
  - When `wait=false`:
    1. Run fast synchronous guards (`_assert_endpoint_allowed`, kill switch, provider capability check, existing `warm`/`hunting`/`warming` idempotent short-circuit).
    2. Acquire per-endpoint lock briefly to run `atomic_try_start_endpoint_wake` (verifying account active, daily/monthly budget, capacity, cleanup pending, and transitioning state to `warming`) **before** returning.
    3. Spawn a tracked background task in `self._bg_tasks` executing the remaining tier-probing / hunting transition / worker bootstrap with the already-reserved `lease_epoch` and `session_name`, and return the `warming` `ModelEndpointRecord` immediately.
    4. Guard against race/cancellation: if the user calls `sleep` while the background wake is probing or bootstrapping, signal a per-endpoint wake cancel event (reusing the existing `cancel_event` plumbing in `_wake_unlocked`!) and cleanly release any allocated runtime.
- **Rationale**: Synchronously failing fast on invalid state/budget while moving multi-minute Colab allocation + 35B weight downloads to the background gives instant UI responsiveness, eliminates 240s HTTP timeouts, and keeps single-flight lease safety intact.
- **Alternative considered**: Always returning 202 asynchronously for `/wake`. Rejected because it breaks existing CLI workflows and 10+ existing synchronous API tests.

### Decision 4: Universal Endpoint Live Logs & Engine-Aware Stage Telemetry
- **Choice**:
  - Add `GET /api/v1/endpoints/{endpoint_id}/logs?tail=120&refresh_remote=false` (scope `jobs:read`), returning `EndpointRuntimeLogsResponse` (type-compatible superset of `MediaStudioRuntimeLogsResponse`, adding `engine` and `active_max_model_len`).
  - Refactor hardcoded `"ComfyUI"` stage strings in `EndpointManager.get_endpoint_live_status` and `_wake_unlocked` to derive human-readable engine names from `_resolve_endpoint_engine(ep)` (`vLLM`, `llama.cpp`, `SentenceTransformers`, `ComfyUI`).
  - Also emit periodic download/boot progress into control-plane deploy events during `vllm` / `llamacpp` bootstrap so the logs drawer shows live progress rather than silence.

### Decision 5: Unified Idle-Sleep, Extended-Idle Keep-Alive & Dynamic Budget Guardrail
- **Choice**:
  - **Backend keep-alive fix**: In `EndpointManager` background reconciliation (`endpoints.py:6929`), expand periodic `/healthz` keep-alive eligibility from `active_always_on` to:
    `active_always_on or (ep.lifecycle_mode == "scale_to_zero" and (ep.idle_ttl_seconds == 0 or ep.idle_ttl_seconds > 1800))`.
    The probe updates ONLY `last_keepalive_at` — NEVER `last_invoked_at` (so `idle_ttl_seconds` still expires accurately) and NEVER `last_health_at` (so wall-clock CU billing remains exact).
  - **Backend CU ceiling**: Raise `max_daily_cu` validation upper bound from `500.0` to `1000.0` in `CreateEndpointRequest`, `UpdateEndpointRequest`, and `UpsertMediaStudioRuntimeRequest` (covering H100 24h ≈ 528 CU with headroom).
  - **Frontend unified controls**: Replace the two-mode split with a single **Idle Auto-Sleep** selector (`5m / 15m / 30m / 1h / 2h / 4h (保卡推荐) / 6h / 12h / 不自动休眠（24h 常驻自愈）`). Selecting finite durations sends `lifecycle_mode="scale_to_zero"`, `idle_ttl_seconds=<sec>`, `max_session_seconds=max(43200, idle_ttl_seconds)`; selecting `不自动休眠` sends `lifecycle_mode="always_on"`, `idle_ttl_seconds=0`, `max_session_seconds=43200`.
  - **Dynamic CU guardrail**: Compute `[minRate, maxRate]` across the configured ladder tiers using `GPU_CU_RATES`, display exact continuous-runtime coverage range, generate 4 dynamic quick-fill chips (`~2h`, `~6h`, `~12h`, `24h`) scaled to the primary/top tier, and show a non-blocking warning if `maxDailyCu` covers `< 1h` on the highest-cost tier.

### Decision 6: Structured Deployment Workbench Architecture (Frontend)
- **Choice**: Decompose `EndpointsView.tsx` (currently 4,687 lines monolithic) into cohesive modules under `web/src/components/endpoints/` (or sibling components alongside `EndpointsView.tsx`):
  1. `EndpointWorkbench.tsx`: Two-column creation view (left 4-section configuration flow + right sticky live summary & actions: `创建端点 (0 CU)` and `创建并立即抢卡启动`). Only exposes `llm`, `embedding`, `rerank` protocols; auto-sanitizes pasted Hugging Face URLs (`https://huggingface.co/org/repo/...` -> `org/repo`) with inline validation feedback.
  2. `EndpointRuntimeDrawer.tsx` (or expandable detail panel): Unified runtime inspection for any endpoint — live state, hunting status & 0-CU cancel, `GET /api/v1/endpoints/{id}/logs` dual-tab log viewer (3s auto-poll when `hunting`/`warming`), edit configuration (including full `HuntingLadderEditor`, unified sleep, dynamic CU guardrail, SGT/JST `schedule_config`), fail-closed `acknowledge-stopped` & account `unfreeze` recovery controls.
  3. Enhance `HuntingLadderEditor.tsx`: Accept optional `templates` prop (so Model Endpoints passes LLM-tailored templates while Media Studio keeps its H3/Budget templates without regression) and optional `tierCompatibilityMap` prop (rendering per-tier VRAM headroom / risk / OOM badge + one-click remove button).
- **Rationale**: Keeps `HuntingLadderEditor` as the single source of truth shared by both Media Studio and Model Endpoints, eliminates duplicate conflicting GPU dropdowns, and keeps code maintainable.

## Risks / Trade-offs

- **[Risk] Background wake race with immediate `sleep` or `delete`** → **Mitigation**: Track a per-endpoint `asyncio.Event` in `_wake_cancel_events` (same pattern as `_hunting_cancel`) and pass it into `_wake_unlocked`; `sleep()` / `delete_endpoint()` sets the cancel event before awaiting the bounded lock, ensuring any in-flight allocation/bootstrap aborts and cleans up fail-closed.
- **[Risk] Extended-idle `scale_to_zero` keep-alive probe fails transiently due to Colab disconnect** → **Mitigation**: Reuse the existing `health_failures` threshold (3 consecutive failures) to drain/sleep cleanly, without auto-self-healing (self-heal remains exclusive to `always_on` so `scale_to_zero` never unexpectedly re-spends CU).
- **[Risk] Large models (e.g. 35B GGUF) with `n_gpu_layers` partial CPU offload when falling back to smaller GPU** → **Mitigation**: Keep Strategy 2A focused on deterministic `max_model_len` clamping for full-GPU-fitting tiers; tiers that cannot fit weights + minimum context (`2048`) remain blocked with explicit suggestion to pick a smaller quant or remove that tier from the ladder.
- **[Risk] Existing frontend E2E/unit selectors (`data-testid`) breaking during `EndpointsView` refactor** → **Mitigation**: Preserve key `data-testid` hooks where applicable (tabs, preflight card, GGUF variants, risky consent checkbox, endpoint list rows, edit/wake/sleep/cancel-hunt buttons) and update any obsolete sentence-builder-only test assertions cleanly.

## Migration Plan

- **Zero SQLite schema migration required**: `model_endpoints` already has `accelerator_fallback_json`, `hunting_config_json`, `schedule_config_json`, `engine_config_json`, `idle_ttl_seconds`, `max_session_seconds`, and `max_daily_cu`.
- **Backward compatibility**:
  - `POST /api/v1/endpoints/{id}/wake` defaults `wait=true`, keeping CLI and existing API callers unchanged.
  - `POST /api/v1/endpoints/preflight` makes `candidate_accelerators` optional and preserves `t4_recommendations` alongside `accelerator_matrix` and `target_recommendations`.
  - Existing `image` endpoints created outside Media Studio remain visible and controllable in the "My Endpoints" ledger.
- **Rollback**: All changes are additive on API contracts and self-contained in Control Plane + React bundle; reverting commits restores prior behavior with no DB rollback needed.

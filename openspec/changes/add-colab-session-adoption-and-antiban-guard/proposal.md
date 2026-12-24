# Proposal

## Why

Google Colab's `POST /tun/m/assign` CLI allocation path currently drops GPU requests after a ~30s gateway timeout (`HTTP 503`) during regional congestion and auto-blocks paid accounts (`"suspected abusive activity"`, `outcome: 5`) when automated scripts run rapid retry loops (`googlecolab/colabtools#6523`, `#6519`; `google-colab-cli#273`, `#282`, `#292`). Meanwhile, the Colab Web UI connects in ~12 seconds (with automatic tier downgrade when A100/G4 are out of stock), and `colab sessions` (`GET /tun/m/assignments`) can immediately inspect and reuse those browser-allocated runtimes without ever hitting `POST /tun/m/assign`.

GPU.Boats needs both a strict **anti-ban guardrail** for automated hunting (with optional regional egress proxy support) and a first-class **browser session adoption** workflow so users can safely keep their paid Colab accounts unblocked while deploying LLM and Image Studio endpoints onto browser-connected GPUs.

## What Changes

- **Browser Session Adoption (Model Endpoints & Image Studio)**:
  - Add read-only remote session discovery (`GET /api/v1/accounts/{account_id}/remote-sessions`) backed by `colab sessions`, tagging each live Colab assignment as adoptable (browser/external) or already bound to an endpoint/job, and computing per-endpoint hardware compatibility and capped `max_model_len`.
  - Add endpoint adoption (`POST /api/v1/endpoints/{id}/adopt` and `POST /api/v1/media-studio/runtime/adopt`) through the unified `services` / `EndpointManager` pipeline: validates exclusivity, budgets, kill-switch, and VRAM compatibility, writes a locked lightweight stub entry (`token_expires_at: null`) to `$HOME/.config/colab-cli/sessions.json` so `google-colab-cli 0.8.1` refreshes `runtimeProxyInfo` automatically on first use, and bootstraps the remote worker with **zero** `POST /tun/m/assign` calls.
  - Default sleep/idle-eviction on adopted sessions still runs managed release (`colab stop`) to prevent accidental CU burn, while adding an explicit `detach_only=true` option on manual `POST /api/v1/endpoints/{id}/sleep` (and Studio sleep) that terminates only the GPU.Boats worker process and unbinds locally without tearing down the user's browser Colab VM.
- **Anti-Ban Guardrails for Colab Hunting** (**BREAKING** for aggressive `<60s` hunting configs):
  - Detect fatal anti-abuse rejections in `ColabProvider.create_runtime()`: inspect only the newly appended sanitized delta of `colab.log` for `"outcome": 5` / abuse block phrases, trip a fast-503 breaker on 2 consecutive `<3s` HTTP 503 failures, and treat `HTTP 412` (`TooManyAssignments`) as a non-retryable halt.
  - Trigger account-wide hunting halt across all endpoints bound to that account on fatal abuse detection (`pause_reason="anti_abuse_guard"`) and dispatch an immediate high-priority Telegram alert.
  - Persist a per-account sliding-window `assign` ledger in SQLite enforcing cross-endpoint minimums (`>= 30s` between any two `assign` calls on the same account) and rolling caps (default `10/hour`, `40/24h`; hitting the cap pauses hunting with `pause_reason="hunt_rate_limited"`).
  - Raise `HuntingConfig` safety floors and defaults: `round_backoff_seconds` default `[90, 180, 300, 600]` with ±20% randomized jitter (floor raised from `15s` to `60s`), `inter_tier_cooldown_seconds` default `15` (floor raised from `3s` to `10s`), replacing the aggressive `15/20/30s` UI preset and safely clamping legacy DB configs at runtime.
  - Prevent unrelated browser-created unnamed sessions (`local_name=None`) from falsely freezing accounts during hunting checks or normal stop verification when our target session's `endpoint_id` is explicitly absent.
- **Per-Account Encrypted Colab Egress Proxy**:
  - Allow configuring an optional `assign_proxy_url` per Colab account (`PATCH /api/v1/accounts/{account_id}/proxy` or account settings), stored encrypted in `CredentialVault` (never persisted in plaintext SQLite or exposed in logs/API responses, returning only `assign_proxy_configured` and masked host hint) and injected into `colab` CLI child process env (`HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY`) with `LogSanitizer` redaction.
- **Web Console & CLI Integration**:
  - Add "接管浏览器 Colab 会话" (Adopt Browser Session) controls to both Model Endpoints Workbench/Drawer and Image Studio Compute Drawer, plus manual "仅解绑保留卡 (Detach)" action.
  - Add per-account anti-abuse rate-limit status + optional Egress Proxy configuration in Accounts View, and update `HuntingLadderEditor` backoff presets/floors.

## Capabilities

### New Capabilities
- `colab-session-adoption`: Read-only discovery, exclusive validation, zero-`assign` session binding, VRAM/context adaptation, and managed-vs-detach lifecycle for browser-allocated Colab GPU runtimes across Model Endpoints and Image Studio.
- `colab-egress-proxy`: Vault-encrypted per-account outbound proxy configuration and sanitized env injection for routing Colab CLI allocation requests through alternative regional egress nodes.

### Modified Capabilities
- `gpu-preemption-hunting`: Strengthen anti-abuse guardrails (`outcome: 5`, fast-503, `412` fatal circuit breakers; per-account persistent sliding-window `assign` quotas `10/h` & `40/24h`; safer `>= 60s` jittered backoff floors & `>= 10s` inter-tier cooldown; Telegram anti-abuse alerts; updated Console hunting presets; safe coexistence with browser sessions).
- `endpoint-always-on-lifecycle`: Support optional `detach_only=true` on manual endpoint sleep (terminating the remote worker without unassigning the Colab runtime) and safe runtime absence verification when unrelated browser sessions exist on the account.

## Impact

- **Backend**: `src/gpu_boats/models.py`, `src/gpu_boats/storage.py`, `src/gpu_boats/security.py`, `src/gpu_boats/providers/base.py`, `src/gpu_boats/providers/colab.py`, `src/gpu_boats/providers/mock.py`, `src/gpu_boats/endpoints.py`, `src/gpu_boats/services.py`, `src/gpu_boats/api.py`, `src/gpu_boats/notifications.py`, `src/gpu_boats/cli.py`.
- **Frontend**: `web/src/lib/api.ts`, `web/src/components/HuntingLadderEditor.tsx`, `web/src/components/EndpointsView.tsx`, `web/src/components/endpoints/EndpointRuntimeDrawer.tsx`, `web/src/components/endpoints/EndpointWorkbench.tsx`, `web/src/components/StudioComputeDrawer.tsx`, `web/src/components/AccountsView.tsx`.
- **Database**: Additive idempotent SQLite migration adding `account_assign_events` table (for persistent sliding-window anti-abuse rate limiting) and `adopted_external` flag column on `model_endpoints` (no destructive changes; legacy hunting configs safely clamped on load/execution).
- **Security**: Strictly preserves `AGENTS.md` invariants — single-writer `services` layer, `create_subprocess_exec`, `LogSanitizer`, Vault-only credential storage for proxy URLs, TLS 1.3 PQC intact, zero real GPU calls in automated tests.

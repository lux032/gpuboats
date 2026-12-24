# Spec Delta

## Purpose

Enables operators and users to discover live external or browser-allocated Google Colab GPU runtimes via read-only session listing and adopt an unassigned runtime directly into a Model Endpoint or Image Studio runtime with zero `POST /tun/m/assign` calls, full VRAM/context adaptation, and safe managed-or-detach lifecycle handling.

## ADDED Requirements

### Requirement: Read-only discovery of active remote Colab sessions
The system SHALL expose `GET /api/v1/accounts/{account_id}/remote-sessions` (requiring `endpoints:manage` or `admin` scope, with optional `endpoint_id` query parameter) to list currently active remote assignments on the account using a read-only session listing call without triggering any runtime allocation request.

#### Scenario: List active browser-allocated GPU runtime alongside bound status
- **WHEN** an operator calls `GET /api/v1/accounts/{account_id}/remote-sessions` while the account has one browser-allocated `L4` runtime and one runtime already bound to an active GPU.Boats endpoint
- **THEN** the API returns HTTP `200` with both remote sessions including `endpoint_id`, normalized `accelerator`, `high_mem` / `shape`, `external` flag (`true` when untracked locally), `bound_endpoint_id` (or `bound_job_id`), and `adoptable` (`true` only when unbound and eligible)

#### Scenario: Annotate hardware compatibility when `endpoint_id` is supplied
- **WHEN** an operator passes `?endpoint_id=<id>` to `GET /api/v1/accounts/{account_id}/remote-sessions` for an LLM endpoint with persisted VRAM profile or `tier_max_model_lens`
- **THEN** each returned session includes compatibility metadata (`compatible`, `recommended_max_model_len`, and blocking reason if the remote GPU lacks sufficient VRAM for the endpoint's configured model)

#### Scenario: Reject unsupported providers or unauthorized callers
- **WHEN** a caller lacks `endpoints:manage` / `admin` scope or queries an account whose provider does not support session listing or persistent endpoints
- **THEN** the API returns HTTP `403` for insufficient scope or HTTP `400` (`PROVIDER_ADOPTION_UNSUPPORTED`) without invoking remote allocation calls

### Requirement: Zero-assign adoption of an external Colab runtime into an endpoint
The system SHALL expose `POST /api/v1/endpoints/{id}/adopt` and `POST /api/v1/media-studio/runtime/adopt` (requiring `endpoints:manage` or `admin` scope, accepting `remote_endpoint_id` and optional `wait` boolean defaulting to `false`) to bind an active unbound Colab runtime to a sleeping or hunting endpoint, bootstrap the endpoint's configured worker directly on that runtime without calling `POST /tun/m/assign`, and transition the endpoint through `warming` to `warm`.

#### Scenario: Adopt a browser-allocated L4 into a sleeping LLM endpoint with automatic context capping
- **WHEN** an operator invokes `POST /api/v1/endpoints/{id}/adopt` with a valid unbound browser `L4` `remote_endpoint_id` for a sleeping `llamacpp` endpoint whose `max_model_len=131072` and `tier_max_model_lens={"A100": 131072, "L4": 32768}`
- **THEN** the system verifies budgets, account active state, kill switch, and remote presence via read-only listing, binds the remote runtime without calling `POST /tun/m/assign`, sets `active_accelerator="L4"` and `adopted_external=true`, automatically caps effective context to `32768`, starts the remote worker, streams deployment progress via `GET /api/v1/endpoints/{id}/logs`, and transitions the endpoint to `warm`

#### Scenario: Adopt a browser runtime while endpoint is currently hunting
- **WHEN** an operator invokes `POST /api/v1/endpoints/{id}/adopt` on an endpoint currently in `state="hunting"`
- **THEN** the system cancels the background hunting loop at `0 CU`, clears hunting metadata, adopts the selected remote runtime, and deploys the worker onto it

#### Scenario: Adopt a browser runtime into Image Studio
- **WHEN** an operator invokes `POST /api/v1/media-studio/runtime/adopt` with a valid unbound Colab GPU `remote_endpoint_id`
- **THEN** the system binds that runtime to the managed Image Studio endpoint through the unified endpoint adoption service, boots ComfyUI with VRAM flags matching the adopted GPU, and returns the updated Studio runtime status

#### Scenario: Reject adoption of an already bound, vanished, or incompatible runtime
- **WHEN** `POST /api/v1/endpoints/{id}/adopt` targets a `remote_endpoint_id` that is already bound to another endpoint/job, no longer present on Colab, belongs to a frozen/inactive account, violates the GPU kill switch or daily/monthly CU budget, or cannot fit the model in VRAM (such as a 15 GB `T4` for a 35B model)
- **THEN** the API rejects the request with HTTP `409` or `422` and a structured error code (`REMOTE_SESSION_ALREADY_BOUND`, `REMOTE_SESSION_NOT_FOUND`, `ADOPT_VRAM_INCOMPATIBLE`, `BUDGET_EXCEEDED`, or `GPU_KILL_SWITCH_ACTIVE`) without mutating the remote session or creating any new GPU

### Requirement: Managed billing and cleanup for adopted sessions with rollback safety
Once adopted, the endpoint SHALL follow the unified CU billing, keep-alive, health circuit-breaker, budget enforcement, and idle-sleep lifecycle keyed to the adopted runtime's actual `active_accelerator`, and SHALL NOT silently destroy a user's external runtime if adoption fails before worker startup completes.

#### Scenario: Idle TTL or default sleep releases an adopted runtime to prevent CU burn
- **WHEN** an adopted endpoint reaches its `idle_ttl_seconds`, hits its daily/monthly CU cap, or receives default `POST /api/v1/endpoints/{id}/sleep` (`detach_only=false`)
- **THEN** the system settles accrued CU at the adopted `active_accelerator` rate, stops and confirms release of the remote Colab runtime, clears local session binding, and transitions the endpoint to `sleeping`

#### Scenario: Worker bootstrap failure on an adopted runtime cleans up worker and records error
- **WHEN** worker deployment fails after binding an adopted runtime (for example, model download failure or startup error)
- **THEN** the system terminates the partial worker process, settles startup CU accurately, cleans up local binding metadata according to fail-closed safety rules, and records a sanitized diagnostic error on the endpoint

### Requirement: Console browser session adoption workflow
The Web Console SHALL expose a "接管浏览器会话" (Adopt Browser Session) modal/panel in both the Model Endpoints Workbench/Runtime Drawer and the Image Studio Compute Drawer so operators can refresh live remote Colab sessions, see hardware/VRAM compatibility and binding badges, adopt an available browser GPU in one click, and view guidance confirming that closing the browser tab (without disconnecting/deleting the runtime) is safe once the endpoint reaches `warm`.

#### Scenario: Operator adopts a browser GPU from the Model Endpoints or Image Studio UI
- **WHEN** a user with `endpoints:manage` or `admin` scope opens the Adopt Browser Session panel for a sleeping or hunting endpoint, clicks Refresh, selects an adoptable `L4` or `A100` runtime, and confirms adoption
- **THEN** the Console calls `POST /api/v1/endpoints/{id}/adopt` (or `/api/v1/media-studio/runtime/adopt`) with `wait=false`, immediately opens the live deployment log view, displays an "外部接管" badge alongside the actual GPU tier, and provides both default Release Sleep and optional "仅解绑保留卡 (Detach)" controls once warm

# endpoint-always-on-lifecycle Specification

## Purpose

Manages the always-on lifecycle for Google Colab model endpoints so lightweight inference APIs (such as translation services) remain warm continuously without idle or session-duration eviction, while enforcing CU budgets, kill-switch guardrails, safe manual pause/resume, and bounded self-healing after Colab VM reclamation.

## Requirements

### Requirement: Endpoint lifecycle mode selection and editing
The system SHALL support two endpoint lifecycle modes—`scale_to_zero` (default) and `always_on`—at creation time and via `PATCH /api/v1/endpoints/{id}` (requiring `endpoints:manage` or `admin` scope). Scale-to-zero endpoints SHALL allow configuring `idle_ttl_seconds` between `60` and `7200` seconds.

#### Scenario: Create an always-on Colab endpoint
- **WHEN** an authorized caller creates an endpoint with `lifecycle_mode="always_on"` on a Colab account
- **THEN** the endpoint is persisted with `lifecycle_mode="always_on"`, `keep_warm_active=false`, and `state="sleeping"` (0 CU until woken or explicitly started), and returns the new lifecycle fields in the response

#### Scenario: Edit live-safe fields on a warm endpoint
- **WHEN** an authorized caller sends `PATCH /api/v1/endpoints/{id}` updating `lifecycle_mode`, `idle_ttl_seconds`, or `max_daily_cu` while the endpoint is `warm`
- **THEN** the system updates the fields atomically and, if the new `max_daily_cu` is at or below current `daily_estimated_cu`, drains and sleeps the endpoint with `pause_reason="daily_budget"`

#### Scenario: Reject runtime-bound mutations while endpoint is not sleeping
- **WHEN** a caller sends `PATCH /api/v1/endpoints/{id}` modifying `model_name`, `model_revision`, `quantization`, `accelerator`, `engine`, or `max_model_len` while `state` is not `sleeping`
- **THEN** the system rejects the request with HTTP `409` (`ENDPOINT_MUST_BE_SLEEPING`) without mutating the endpoint

### Requirement: Active always-on endpoints bypass idle and session eviction
When an endpoint has `lifecycle_mode="always_on"` and `keep_warm_active=true`, the system SHALL NOT evict, drain, or reject requests due to `idle_ttl_seconds` or `max_session_seconds`.

#### Scenario: Endpoint stays warm past idle TTL and max session duration
- **WHEN** an active always-on endpoint has remained `warm` with zero requests for longer than both `idle_ttl_seconds` and `max_session_seconds`
- **THEN** background reconciliation and request admission keep the endpoint `warm` and continue serving inference requests

#### Scenario: Scale-to-zero endpoint preserves existing eviction behavior
- **WHEN** a `scale_to_zero` endpoint exceeds `idle_ttl_seconds` without traffic or exceeds `max_session_seconds`
- **THEN** the system drains in-flight requests and sleeps the remote runtime to 0 CU

### Requirement: Manual sleep pauses auto-keep-warm and explicit wake resumes it
The system SHALL distinguish an operator's explicit stop from an unexpected runtime drop so manually slept always-on endpoints are never automatically restarted.

#### Scenario: Manual sleep pauses an always-on endpoint
- **WHEN** an operator calls `POST /api/v1/endpoints/{id}/sleep` on a warm `always_on` endpoint
- **THEN** the system stops and verifies release of the remote runtime, transitions state to `sleeping`, sets `keep_warm_active=false` and `pause_reason="manual"`, and background reconciliation does not re-wake it

#### Scenario: Explicit wake resumes an always-on endpoint
- **WHEN** an operator calls `POST /api/v1/endpoints/{id}/wake` on a paused `always_on` endpoint (with remaining budget and kill switch off)
- **THEN** the system sets `keep_warm_active=true`, clears `pause_reason`, resets `rewake_attempts=0`, and warms the Colab runtime

### Requirement: Budget caps and GPU kill switch override always-on mode
Hard cost and safety controls SHALL unconditionally override always-on persistence. Daily budget exhaustion SHALL pause automatic restarts until an operator manually resumes or raises the budget.

#### Scenario: Daily or monthly CU cap reached
- **WHEN** an active always-on endpoint's accrued CU reaches `max_daily_cu` or its account reaches `max_monthly_cu`
- **THEN** the system drains and sleeps the runtime, sets `keep_warm_active=false` and `pause_reason="daily_budget"` (or `"monthly_budget"`), emits an `endpoint.state_changed` webhook event including `pause_reason`, and does NOT auto-resume on UTC midnight reset

#### Scenario: Global GPU kill switch activated
- **WHEN** `GPU_BOATS_GPU_KILL_SWITCH` is enabled while a GPU always-on endpoint is running
- **THEN** the system drains and sleeps the GPU runtime, sets `keep_warm_active=false` and `pause_reason="kill_switch"`, and blocks self-heal re-wake attempts

### Requirement: Periodic keep-alive probe decoupled from CU metering
The system SHALL periodically probe active always-on Colab runtimes to prevent Colab idle disconnection without disturbing wall-clock CU accrual accuracy or starving active inference.

#### Scenario: Keep-alive skips busy or recently invoked endpoints
- **WHEN** a keep-alive interval elapses for an active always-on endpoint that currently has in-flight requests or was successfully invoked within the keep-alive window
- **THEN** the system skips the remote probe and continues normal CU accrual

#### Scenario: Keep-alive updates separate probe timestamp without altering CU watermark
- **WHEN** a lightweight `/healthz` probe succeeds on an idle warm always-on endpoint
- **THEN** the system records `last_keepalive_at` without resetting the CU metering watermark (`last_health_at`), preserving exact wall-clock CU accounting

#### Scenario: Local account credential lock timeout does not trip health circuit breaker
- **WHEN** a keep-alive probe fails to acquire the local per-account credential lock due to concurrent Colab activity
- **THEN** the system defers the probe without incrementing remote `health_failures`

### Requirement: Bounded self-healing after Colab VM reclamation without account freeze
When Google Colab reclaims a long-running VM (e.g., after ~12 hours) or the remote worker terminates unexpectedly, the system SHALL confirm the old runtime is gone without falsely freezing the account and SHALL attempt bounded self-healing with exponential backoff.

#### Scenario: Reclaimed Colab VM is confirmed absent and re-woken
- **WHEN** health probing detects a dead Colab runtime on an active always-on endpoint and `stop_runtime` returns a non-zero exit code because the session no longer exists
- **THEN** the system verifies via `list_sessions` that the target runtime is absent and no untracked unnamed sessions exist, clears the stale runtime identifiers without freezing the account, and schedules a background re-wake using exponential backoff (`60s -> 180s -> 600s`)

#### Scenario: Self-healing halts after three consecutive failures
- **WHEN** three consecutive self-heal re-wake attempts fail for an always-on endpoint
- **THEN** the system sets `keep_warm_active=false`, `pause_reason="self_heal_exhausted"`, records the sanitized error in `last_error`, and emits an `endpoint.state_changed` webhook alert

#### Scenario: Unconfirmed runtime release still fails closed
- **WHEN** `stop_runtime` fails and `list_sessions` still shows the target runtime or an untracked unnamed session
- **THEN** the system preserves the runtime identifiers, marks the endpoint `error`, freezes the account for operator inspection, and halts self-healing

### Requirement: Control Plane restart preserves running always-on Colab workers
The system SHALL persist per-endpoint worker authentication tokens in encrypted vault storage (bound to `lease_epoch` and `provider_runtime_id`) so a Control Plane restart can resume communicating with a still-healthy remote Colab worker without tearing it down.

#### Scenario: Control Plane restarts while Colab worker is still alive
- **WHEN** the Control Plane restarts and an endpoint row is `warm` with a matching encrypted worker token in vault
- **THEN** startup reconciliation probes the remote worker's `/healthz` endpoint and, upon `200 OK`, keeps the runtime warm and serving without re-creating the Colab VM

#### Scenario: Missing or mismatched vault token falls back to fail-closed cleanup
- **WHEN** an endpoint is `warm` after restart but its encrypted worker token is missing, unreadable, or bound to a different `lease_epoch`/`provider_runtime_id`
- **THEN** the system stops and confirms release of the orphaned runtime before allowing a fresh wake

### Requirement: Always-on visibility and cost transparency in Console and CLI
The Web UI and CLI SHALL clearly expose always-on mode, daily CU burn estimates, sub-states, last errors, and long-running wake timeouts.

#### Scenario: Console shows daily CU estimate and always-on sub-states
- **WHEN** a user selects `always_on` mode on a T4 endpoint in the Console
- **THEN** the UI displays the estimated 24-hour CU burn (~47.0 CU/day on T4), recommends a matching daily CU cap (default `50 CU`), displays `last_error` / `health_failures` when present, and distinguishes active, self-healing, manually paused, and budget-paused states with direct resume/edit actions

#### Scenario: Endpoints management respects `endpoints:manage` scope
- **WHEN** a user authenticates with a key or role having `endpoints:manage` (without `admin`)
- **THEN** the Console enables endpoint creation, editing, sleep, and deletion actions consistent with backend authorization

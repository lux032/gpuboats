# endpoint-always-on-lifecycle Specification

## Purpose

Manages the always-on lifecycle for Google Colab model endpoints so lightweight inference APIs (such as translation services) remain warm continuously without idle or session-duration eviction, while enforcing CU budgets, kill-switch guardrails, safe manual pause/resume, and bounded self-healing after Colab VM reclamation.

## Requirements

### Requirement: Endpoint lifecycle mode selection and editing
系统 SHALL 在所有受支持的推理后端（`auto`、`vllm`、`llamacpp`、`strata`、`magnitude`）的创建及 `PATCH /api/v1/endpoints/{id}`（需 `endpoints:manage` 或 `admin` 权限）中统一支持 `scale_to_zero`（默认）与 `always_on` 两种生命周期模式，且 `scale_to_zero` 允许配置 `60` 至 `7200` 秒的 `idle_ttl_seconds`。

#### Scenario: Create an always-on Colab endpoint
- **WHEN** 具备权限的调用方在 Colab 账号上创建 `lifecycle_mode="always_on"` 的端点（使用 `vllm`、`llamacpp`、`auto` 或 `SentenceTransformers`，可选指定 `model_file`、固定 `model_revision` 与 `engine_config`）
- **THEN** 系统持久化 `lifecycle_mode="always_on"`、`keep_warm_active=false`、`state="sleeping"`（唤醒前 0 CU），并在响应中返回完整的生命周期字段、`model_file` 与 `engine_config`

#### Scenario: Edit live-safe fields on a warm endpoint
- **WHEN** 具备权限的调用方在端点处于 `warm` 状态时发送 `PATCH /api/v1/endpoints/{id}` 更新 `lifecycle_mode`、`idle_ttl_seconds` 或 `max_daily_cu`
- **THEN** 系统原子更新配置；若调低后的 `max_daily_cu` 小于等于当日已计 `daily_estimated_cu`，则立即排空并休眠端点，记录 `pause_reason="daily_budget"`

#### Scenario: Reject runtime-bound mutations while endpoint is not sleeping
- **WHEN** 调用方在端点 `state` 非 `sleeping` 时发送 `PATCH /api/v1/endpoints/{id}` 修改 `model_name`、`model_revision`、`model_file`、`quantization`、`accelerator`、`engine`、`max_model_len` 或 `engine_config`
- **THEN** 系统返回 HTTP `409`（`ENDPOINT_MUST_BE_SLEEPING`）并保持原配置不变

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

### Requirement: `llamacpp` endpoints reuse the unified Colab lifecycle, CU metering, and failure cleanup pipeline
运行于 `llamacpp` 后端的端点 SHALL 完整复用现有 `EndpointManager` 的唤醒、保活、CU 计费、日/月预算停止、断线自愈、重启恢复、日志脱敏与 fail-closed 资源清理流水线，不得另起独立调度系统。

#### Scenario: `llamacpp` bootstrap failure or OOM rolls back and releases Colab GPU cleanly
- **WHEN** `llamacpp` 端点在二进制准备、GGUF 下载或 `llama-server` 启动（如 OOM）阶段失败
- **THEN** `EndpointManager` 自动停止并校验释放 Colab 运行时，原子结算启动耗时 CU，在 `last_error` 记录脱敏诊断信息，并将端点置为 `error`，绝不泄漏孤儿 GPU 会话

#### Scenario: `llamacpp` always-on endpoint recovers from abnormal worker exit and stops on CU cap
- **WHEN** 运行中的 `llamacpp` 常驻端点出现 `llama-server` 异常退出，或达到每日/每月 CU 预算上限
- **THEN** `/healthz` 返回 `503` 触发熔断排空与运行时释放；异常退出进入有限次指数退避自愈（`60s -> 180s -> 600s`），而 CU 预算耗尽则暂停常驻并标记 `pause_reason="daily_budget"`（或 `"monthly_budget"`）

#### Scenario: Backward-compatible SQLite migration preserves existing endpoints
- **WHEN** 控制面基于升级前的既有 SQLite 数据库启动
- **THEN** 启动迁移幂等升级 `model_endpoints` 表以允许 `engine='llamacpp'` 并新增可空列 `model_file` 与 `engine_config_json`，完整保留所有既有端点记录、运行状态与 CU 账本数据

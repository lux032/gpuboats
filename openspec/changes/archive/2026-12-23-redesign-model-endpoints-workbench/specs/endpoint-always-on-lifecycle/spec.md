# Spec Delta: endpoint-always-on-lifecycle

## MODIFIED Requirements

### Requirement: Endpoint lifecycle mode selection and editing
系统 SHALL 在所有受支持的推理后端（`auto`、`vllm`、`llamacpp`、`strata`、`magnitude`、`comfyui`）的创建及 `PATCH /api/v1/endpoints/{id}`（需 `endpoints:manage` 或 `admin` 权限）中统一支持 `scale_to_zero`（默认）与 `always_on` 两种生命周期模式，支持 `0`（不因空闲休眠）或 `60` 至 `43200` 秒（12 小时）的 `idle_ttl_seconds`、`300` 至 `43200` 秒的 `max_session_seconds`、`max_daily_cu` 上限放宽至 `1000.0`（覆盖 H100 全天 24h 运行），并统一支持配置端点级 `schedule_config`（Asia/Singapore 与 Asia/Tokyo 定时开服）。

#### Scenario: Create an always-on Colab endpoint
- **WHEN** 具备权限的调用方在 Colab 账号上创建 `lifecycle_mode="always_on"` 的端点（使用 `vllm`、`llamacpp`、`comfyui`、`auto` 或 `SentenceTransformers`，`idle_ttl_seconds=0`，可选 `max_daily_cu` 最高至 `1000`、`model_file`、固定 `model_revision`、`accelerator_fallback`、`hunting_config`、`schedule_config` 与 `engine_config`）
- **THEN** 系统持久化 `lifecycle_mode="always_on"`、`keep_warm_active=false`、`state="sleeping"`（唤醒前 0 CU），并在响应中返回完整的生命周期字段、`model_file`、`accelerator_fallback`、`hunting_config`、`schedule_config` 与 `engine_config`

#### Scenario: Create a long-idle scale-to-zero endpoint with aligned session ceiling and schedule
- **WHEN** 具备权限的调用方创建 `lifecycle_mode="scale_to_zero"`、`idle_ttl_seconds=14400`、`max_session_seconds=43200` 且附带 `schedule_config`（SGT/JST）的端点
- **THEN** 系统持久化完整空闲休眠时长、会话上限与定时开服配置，不再被 3600 秒会话上限提前截断

#### Scenario: Edit live-safe fields on a warm endpoint
- **WHEN** 具备权限的调用方在端点处于 `warm` 状态时发送 `PATCH /api/v1/endpoints/{id}` 更新 `lifecycle_mode`、`idle_ttl_seconds`、`max_session_seconds`、`max_daily_cu` 或 `schedule_config`
- **THEN** 系统原子更新配置；若调低后的 `max_daily_cu` 小于等于当日已计 `daily_estimated_cu`，则立即排空并休眠端点，记录 `pause_reason="daily_budget"`

#### Scenario: Reject runtime-bound mutations while endpoint is not sleeping
- **WHEN** 调用方在端点 `state` 非 `sleeping`（包含 `hunting`、`warming`、`warm`、`draining`）时发送 `PATCH /api/v1/endpoints/{id}` 修改 `model_name`、`model_revision`、`model_file`、`quantization`、`accelerator`、`accelerator_fallback`、`hunting_config`、`engine`、`max_model_len` 或 `engine_config`
- **THEN** 系统返回 HTTP `409`（`ENDPOINT_MUST_BE_SLEEPING`）并保持原配置不变

### Requirement: Periodic keep-alive probe decoupled from CU metering
The system SHALL periodically probe active always-on Colab runtimes—as well as warm `scale_to_zero` Colab runtimes configured with extended idle hold (`idle_ttl_seconds > 1800` or `idle_ttl_seconds == 0`) while within their idle window—to prevent Colab idle disconnection without disturbing wall-clock CU accrual accuracy, idle TTL expiration, or active inference.

#### Scenario: Keep-alive skips busy or recently invoked endpoints
- **WHEN** a keep-alive interval elapses for an eligible warm Colab endpoint that currently has in-flight requests or was successfully invoked within the keep-alive window
- **THEN** the system skips the remote probe and continues normal CU accrual

#### Scenario: Keep-alive updates separate probe timestamp without altering CU watermark
- **WHEN** a lightweight `/healthz` probe succeeds on an idle warm always-on endpoint or an extended-idle (`idle_ttl_seconds > 1800` or `0`) `scale_to_zero` endpoint before its idle TTL expires
- **THEN** the system records `last_keepalive_at` without resetting the CU metering watermark (`last_health_at`) or the user-traffic timestamp (`last_invoked_at`), preserving exact wall-clock CU accounting and timely auto-sleep once `idle_ttl_seconds` elapses without user requests

#### Scenario: Extended-idle scale-to-zero endpoint still sleeps at idle TTL
- **WHEN** a `scale_to_zero` endpoint with `idle_ttl_seconds=7200` has received keep-alive probes during idle time and reaches `7200` seconds since `last_invoked_at`
- **THEN** background reconciliation drains and sleeps the runtime to `0 CU` as configured

#### Scenario: Local account credential lock timeout does not trip health circuit breaker
- **WHEN** a keep-alive probe fails to acquire the local per-account credential lock due to concurrent Colab activity
- **THEN** the system defers the probe without incrementing remote `health_failures`

### Requirement: Always-on visibility and cost transparency in Console and CLI
The Web UI and CLI SHALL unify idle-sleep and always-on configuration cleanly, clearly expose per-ladder hourly/daily CU burn ranges, budget coverage estimates, scheduled auto-wake settings, sub-states, and last errors.

#### Scenario: Console shows daily CU estimate and always-on sub-states
- **WHEN** a user configures an endpoint in the Model Endpoints Workbench with a single GPU or multi-GPU hunting ladder (e.g. `T4`, or `A100 -> L4`) and selects an idle-sleep duration (`5m`..`12h` or `Never sleep / 24h Always-On`)
- **THEN** the UI maps `Never sleep` to `lifecycle_mode="always_on"` (`idle_ttl_seconds=0`) and finite durations to `scale_to_zero` with `max_session_seconds >= max(43200, idle_ttl_seconds)`, displays the estimated 24-hour/hourly CU burn range and continuous-online hours for the active ladder (e.g. ~47.0 CU/day on T4 with matching 4-step dynamic CU chips and low-budget warning), exposes optional SGT/JST scheduled auto-wake, displays `last_error` / `health_failures` when present, and distinguishes active, hunting, self-healing, manually paused, and budget-paused states with direct resume/edit/log actions

#### Scenario: Endpoints management respects `endpoints:manage` scope
- **WHEN** a user authenticates with a key or role having `endpoints:manage` (without `admin`)
- **THEN** the Console enables endpoint creation, editing, wake/hunting, sleep, and deletion actions consistent with backend authorization

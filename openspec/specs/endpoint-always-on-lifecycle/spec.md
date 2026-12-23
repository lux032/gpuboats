# endpoint-always-on-lifecycle Specification

## Purpose

Manages the always-on lifecycle for Google Colab model endpoints so lightweight inference APIs (such as translation services) remain warm continuously without idle or session-duration eviction, while enforcing CU budgets, kill-switch guardrails, safe manual pause/resume, and bounded self-healing after Colab VM reclamation.

## Requirements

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
硬成本预算与全局安全熔断 SHALL 无条件高于常驻保活与后台 GPU 蹲卡（`hunting`）。每日预算耗尽时 SHALL 暂停自动重启，直至操作者手动恢复或调高预算。

#### Scenario: Daily or monthly CU cap reached
- **WHEN** 活跃常驻端点累计 CU 达到 `max_daily_cu` 或所属账号达到 `max_monthly_cu`
- **THEN** 系统排空并休眠远端运行时（或取消正在进行的蹲卡任务），设置 `keep_warm_active=false` 与 `pause_reason="daily_budget"`（或 `"monthly_budget"`），发送包含 `pause_reason` 的 `endpoint.state_changed` 事件，且不会在 UTC 零点重置后自动恢复

#### Scenario: Global GPU kill switch activated
- **WHEN** GPU 端点处于 `warm`、`warming` 或 `hunting` 状态时开启 `GPU_BOATS_GPU_KILL_SWITCH`
- **THEN** 系统立即排空并休眠 GPU 运行时或中止蹲卡任务，设置 `keep_warm_active=false` 与 `pause_reason="kill_switch"`，并阻断后续自愈唤醒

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

### Requirement: Bounded self-healing after Colab VM reclamation without account freeze
当 Google Colab 回收长运行 VM（如满约 12 小时）或远端 Worker 异常退出时，系统 SHALL 确认旧运行时已释放而不误冻结账号，并使用端点配置的显卡回退链执行有限次指数退避自愈。

#### Scenario: Reclaimed Colab VM is confirmed absent and re-woken
- **WHEN** 健康探测发现活跃常驻端点的 Colab 运行时已失效，且 `stop_runtime` 因会话已不存在返回非零退出码
- **THEN** 系统通过 `list_sessions` 核实目标运行时已消失且无未纳管匿名会话，清理陈旧运行时标识且不冻结账号，并按指数退避（`60s -> 180s -> 600s`）结合该端点的 `accelerator_fallback` 回退链安排后台重新唤醒

#### Scenario: Self-healing halts after three consecutive failures
- **WHEN** 常驻端点连续三次自愈唤醒均失败
- **THEN** 系统设置 `keep_warm_active=false`、`pause_reason="self_heal_exhausted"`，在 `last_error` 中记录脱敏错误并发送 `endpoint.state_changed` 告警事件

#### Scenario: Unconfirmed runtime release still fails closed
- **WHEN** `stop_runtime` 失败且 `list_sessions` 仍显示目标运行时或未纳管匿名会话
- **THEN** 系统保留运行时标识，将端点标记为 `error`，冻结账号等待人工核查，并停止自愈

### Requirement: Control Plane restart preserves running always-on Colab workers
The system SHALL persist per-endpoint worker authentication tokens in encrypted vault storage (bound to `lease_epoch` and `provider_runtime_id`) so a Control Plane restart can resume communicating with a still-healthy remote Colab worker without tearing it down.

#### Scenario: Control Plane restarts while Colab worker is still alive
- **WHEN** the Control Plane restarts and an endpoint row is `warm` with a matching encrypted worker token in vault
- **THEN** startup reconciliation probes the remote worker's `/healthz` endpoint and, upon `200 OK`, keeps the runtime warm and serving without re-creating the Colab VM

#### Scenario: Missing or mismatched vault token falls back to fail-closed cleanup
- **WHEN** an endpoint is `warm` after restart but its encrypted worker token is missing, unreadable, or bound to a different `lease_epoch`/`provider_runtime_id`
- **THEN** the system stops and confirms release of the orphaned runtime before allowing a fresh wake

### Requirement: Always-on visibility and cost transparency in Console and CLI
The Web UI and CLI SHALL unify idle-sleep and always-on configuration cleanly, clearly expose per-ladder hourly/daily CU burn ranges, budget coverage estimates, scheduled auto-wake settings, sub-states, and last errors.

#### Scenario: Console shows daily CU estimate and always-on sub-states
- **WHEN** a user configures an endpoint in the Model Endpoints Workbench with a single GPU or multi-GPU hunting ladder (e.g. `T4`, or `A100 -> L4`) and selects an idle-sleep duration (`5m`..`12h` or `Never sleep / 24h Always-On`)
- **THEN** the UI maps `Never sleep` to `lifecycle_mode="always_on"` (`idle_ttl_seconds=0`) and finite durations to `scale_to_zero` with `max_session_seconds >= max(43200, idle_ttl_seconds)`, displays the estimated 24-hour/hourly CU burn range and continuous-online hours for the active ladder (e.g. ~47.0 CU/day on T4 with matching 4-step dynamic CU chips and low-budget warning), exposes optional SGT/JST scheduled auto-wake, displays `last_error` / `health_failures` when present, and distinguishes active, hunting, self-healing, manually paused, and budget-paused states with direct resume/edit/log actions

#### Scenario: Endpoints management respects `endpoints:manage` scope
- **WHEN** a user authenticates with a key or role having `endpoints:manage` (without `admin`)
- **THEN** the Console enables endpoint creation, editing, wake/hunting, sleep, and deletion actions consistent with backend authorization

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

### Requirement: `comfyui` 端点复用统一 Colab 生命周期、CU 计费与故障清理流水线
运行于 `comfyui` 后端的端点 SHALL 完整复用现有 `EndpointManager` 的唤醒、保活、基于 `active_accelerator` 的 CU 计费、预算停止、断线自愈、控制面重启恢复、日志脱敏与 fail-closed 资源清理流水线，不得另起独立调度系统。

#### Scenario: `comfyui` 引导或模型加载失败时干净释放远端 GPU
- **WHEN** `comfyui` 端点在 ComfyUI 安装或环回 Worker 启动阶段发生失败
- **THEN** `EndpointManager` 自动停止并确认释放远端 GPU 运行时，按 `active_accelerator` 结算启动耗时 CU，在 `last_error` 中记录脱敏诊断信息并将端点置为 `error`，绝不泄漏孤儿会话

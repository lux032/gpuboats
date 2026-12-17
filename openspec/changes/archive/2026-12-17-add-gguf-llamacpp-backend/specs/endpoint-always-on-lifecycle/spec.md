# 规格变更（Spec Delta）：endpoint-always-on-lifecycle

## MODIFIED Requirements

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

## ADDED Requirements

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

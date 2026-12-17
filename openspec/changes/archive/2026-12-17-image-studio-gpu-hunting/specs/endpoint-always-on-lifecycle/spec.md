# Spec Delta

## MODIFIED Requirements

### Requirement: Endpoint lifecycle mode selection and editing
系统 SHALL 在所有受支持的推理后端（`auto`、`vllm`、`llamacpp`、`strata`、`magnitude`、`comfyui`）的创建及 `PATCH /api/v1/endpoints/{id}`（需 `endpoints:manage` 或 `admin` 权限）中统一支持 `scale_to_zero`（默认）与 `always_on` 两种生命周期模式，且 `scale_to_zero` 允许配置 `60` 至 `7200` 秒的 `idle_ttl_seconds`。

#### Scenario: Create an always-on Colab endpoint
- **WHEN** 具备权限的调用方在 Colab 账号上创建 `lifecycle_mode="always_on"` 的端点（使用 `vllm`、`llamacpp`、`comfyui`、`auto` 或 `SentenceTransformers`，可选指定 `model_file`、固定 `model_revision`、`accelerator_fallback`、`hunting_config` 与 `engine_config`）
- **THEN** 系统持久化 `lifecycle_mode="always_on"`、`keep_warm_active=false`、`state="sleeping"`（唤醒前 0 CU），并在响应中返回完整的生命周期字段、`model_file`、`accelerator_fallback`、`hunting_config` 与 `engine_config`

#### Scenario: Edit live-safe fields on a warm endpoint
- **WHEN** 具备权限的调用方在端点处于 `warm` 状态时发送 `PATCH /api/v1/endpoints/{id}` 更新 `lifecycle_mode`、`idle_ttl_seconds` 或 `max_daily_cu`
- **THEN** 系统原子更新配置；若调低后的 `max_daily_cu` 小于等于当日已计 `daily_estimated_cu`，则立即排空并休眠端点，记录 `pause_reason="daily_budget"`

#### Scenario: Reject runtime-bound mutations while endpoint is not sleeping
- **WHEN** 调用方在端点 `state` 非 `sleeping`（包含 `hunting`、`warming`、`warm`、`draining`）时发送 `PATCH /api/v1/endpoints/{id}` 修改 `model_name`、`model_revision`、`model_file`、`quantization`、`accelerator`、`accelerator_fallback`、`hunting_config`、`engine`、`max_model_len` 或 `engine_config`
- **THEN** 系统返回 HTTP `409`（`ENDPOINT_MUST_BE_SLEEPING`）并保持原配置不变

### Requirement: Budget caps and GPU kill switch override always-on mode
硬成本预算与全局安全熔断 SHALL 无条件高于常驻保活与后台 GPU 蹲卡（`hunting`）。每日预算耗尽时 SHALL 暂停自动重启，直至操作者手动恢复或调高预算。

#### Scenario: Daily or monthly CU cap reached
- **WHEN** 活跃常驻端点累计 CU 达到 `max_daily_cu` 或所属账号达到 `max_monthly_cu`
- **THEN** 系统排空并休眠远端运行时（或取消正在进行的蹲卡任务），设置 `keep_warm_active=false` 与 `pause_reason="daily_budget"`（或 `"monthly_budget"`），发送包含 `pause_reason` 的 `endpoint.state_changed` 事件，且不会在 UTC 零点重置后自动恢复

#### Scenario: Global GPU kill switch activated
- **WHEN** GPU 端点处于 `warm`、`warming` 或 `hunting` 状态时开启 `GPU_BOATS_GPU_KILL_SWITCH`
- **THEN** 系统立即排空并休眠 GPU 运行时或中止蹲卡任务，设置 `keep_warm_active=false` 与 `pause_reason="kill_switch"`，并阻断后续自愈唤醒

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

## ADDED Requirements

### Requirement: `comfyui` 端点复用统一 Colab 生命周期、CU 计费与故障清理流水线
运行于 `comfyui` 后端的端点 SHALL 完整复用现有 `EndpointManager` 的唤醒、保活、基于 `active_accelerator` 的 CU 计费、预算停止、断线自愈、控制面重启恢复、日志脱敏与 fail-closed 资源清理流水线，不得另起独立调度系统。

#### Scenario: `comfyui` 引导或模型加载失败时干净释放远端 GPU
- **WHEN** `comfyui` 端点在 ComfyUI 安装或环回 Worker 启动阶段发生失败
- **THEN** `EndpointManager` 自动停止并确认释放远端 GPU 运行时，按 `active_accelerator` 结算启动耗时 CU，在 `last_error` 中记录脱敏诊断信息并将端点置为 `error`，绝不泄漏孤儿会话

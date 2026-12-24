# Spec Delta

## MODIFIED Requirements

### Requirement: Manual sleep pauses auto-keep-warm and explicit wake resumes it
The system SHALL distinguish an operator's explicit stop from an unexpected runtime drop so manually slept always-on endpoints are never automatically restarted, and SHALL support an optional `detach_only` boolean query parameter on `POST /api/v1/endpoints/{id}/sleep` (and `POST /api/v1/media-studio/runtime/sleep`, defaulting to `false`) so operators can optionally terminate only the GPU.Boats remote worker process and unbind the endpoint while preserving an adopted browser Colab runtime.

#### Scenario: Manual sleep pauses an always-on endpoint
- **WHEN** an operator calls `POST /api/v1/endpoints/{id}/sleep` (`detach_only=false`) on a warm `always_on` endpoint
- **THEN** the system stops and verifies release of the remote runtime, transitions state to `sleeping`, sets `keep_warm_active=false` and `pause_reason="manual"`, and background reconciliation does not re-wake it

#### Scenario: Manual detach-only sleep stops remote worker without releasing the Colab VM
- **WHEN** an operator calls `POST /api/v1/endpoints/{id}/sleep?detach_only=true` on a warm endpoint
- **THEN** the system drains in-flight requests, accrues wall-clock CU up to detach time, terminates the remote GPU.Boats worker process (`llama-server` / `vllm` / `comfyui` / wrapper) so GPU VRAM is freed, removes the local `sessions.json` alias without invoking `colab stop` / `unassign`, deletes the vault worker token, sets `state="sleeping"`, `keep_warm_active=false`, and `pause_reason="manual"`, leaving the underlying Colab VM alive for browser use

#### Scenario: Explicit wake resumes an always-on endpoint
- **WHEN** an operator calls `POST /api/v1/endpoints/{id}/wake` on a paused `always_on` endpoint (with remaining budget and kill switch off)
- **THEN** the system sets `keep_warm_active=true`, clears `pause_reason`, resets `rewake_attempts=0`, and warms the Colab runtime

### Requirement: Bounded self-healing after Colab VM reclamation without account freeze
当 Google Colab 回收长运行 VM（如满约 12 小时）或远端 Worker 异常退出时，系统 SHALL 确认旧运行时已释放而不误冻结账号（即使同一账号下存在与目标 `provider_runtime_id` 不同的其他浏览器外部会话），并使用端点配置的显卡回退链执行有限次指数退避自愈。

#### Scenario: Reclaimed Colab VM is confirmed absent and re-woken
- **WHEN** 健康探测发现活跃常驻端点的 Colab 运行时（具有明确 `provider_runtime_id`）已失效，且 `stop_runtime` 因会话已不存在返回非零退出码
- **THEN** 系统通过 `list_sessions` 核实目标 `provider_runtime_id` 与对应 `session_name` 均已消失（忽略 `endpoint_id` 不同的无关浏览器外部会话），清理陈旧运行时标识且不冻结账号，并按指数退避（`60s -> 180s -> 600s`）结合该端点的 `accelerator_fallback` 回退链安排后台重新唤醒

#### Scenario: Self-healing halts after three consecutive failures
- **WHEN** 常驻端点连续三次自愈唤醒均失败
- **THEN** 系统设置 `keep_warm_active=false`、`pause_reason="self_heal_exhausted"`，在 `last_error` 中记录脱敏错误并发送 `endpoint.state_changed` 告警事件

#### Scenario: Unconfirmed runtime release still fails closed
- **WHEN** `stop_runtime` 失败且 `list_sessions` 仍显示目标 `provider_runtime_id` 或 `session_name`（或者在缺少明确 `provider_runtime_id` 时存在无法排除归属的未纳管匿名会话）
- **THEN** 系统保留运行时标识，将端点标记为 `error`，冻结账号等待人工核查，并停止自愈

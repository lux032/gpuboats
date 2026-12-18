# media-async-generation Specification

## Purpose

为 GPU.Boats 媒体工坊提供持久化的异步生成任务队列与细粒度阶段进度追踪能力，解决大模型首次下载与长耗时多图/视频生成在同步 HTTP 下的超时与黑盒问题，并支持页面刷新续看、任务取消与服务重启状态收敛。

## Requirements

### Requirement: 持久化的异步生成任务提交与状态查询
系统 SHALL 提供非阻塞异步媒体生成提交接口（支持文生图与多参考图编辑）与任务查询/列表接口，将任务状态持久化至 SQLite `media_generation_tasks` 表，使客户端在刷新页面或断开连接后仍可追踪任务进度与最终归档结果。

#### Scenario: 提交异步生成任务并立即返回排队句柄
- **WHEN** 已鉴权客户端向 `POST /api/v1/endpoints/{id}/studio/tasks` 提交合法的文生图或多图编辑请求
- **THEN** 控制面在 SQLite 中创建 `status="queued"` 的任务记录并立即返回 HTTP `202`（包含 `task_id`、当前状态与所属 `endpoint_id`），在后台按端点单卡串行顺序执行推理而不阻塞 HTTP 响应

#### Scenario: 轮询获取下载与采样实时进度并在完成后关联永久画廊
- **WHEN** 客户端调用 `GET /api/v1/media-studio/tasks/{task_id}` 或 `GET /api/v1/media-studio/tasks?endpoint_id={id}`
- **THEN** 响应返回实时状态（`queued`、`downloading`、`running`、`uploading`、`succeeded`、`failed`、`cancelled`）、阶段描述（如当前下载文件名或采样步数 `progress_step / progress_total`），任务成功后附带归档的 `generation_id` 与画廊记录索引

#### Scenario: 端点处于蹲卡或预算超限时拒绝接收新异步任务
- **WHEN** 客户端向处于 `state="hunting"` 或超出当日 CU 预算的端点提交异步任务
- **THEN** API 返回 HTTP `503`（`ENDPOINT_HUNTING` 及 `Retry-After`）或 HTTP `429` 拒绝提交，不创建僵尸任务

### Requirement: 异步任务的排队取消与运行中中断
系统 SHALL 允许任务所属用户或管理员取消尚未完成的异步生成任务，在排队阶段立即标记取消，在远端执行阶段向远端 Worker 转发中断指令并安全收敛任务状态。

#### Scenario: 取消仍在排队的异步任务
- **WHEN** 用户对 `status="queued"` 的任务调用 `POST /api/v1/media-studio/tasks/{task_id}/cancel`
- **THEN** 任务立即转为 `status="cancelled"` 并记录 `finished_at`，后台调度器跳过该任务且不向远端 GPU 发起调用

#### Scenario: 中断远端正在采样的异步任务
- **WHEN** 用户对 `status="running"` 的任务调用取消接口
- **THEN** 控制面向远端 ComfyUI Worker 发起 `/interrupt` 取消请求，待当前工作流中止后将任务置为 `status="cancelled"`，且端点保持 `warm` 状态继续服务后续任务

### Requirement: `mock` 模式确定性异步进度模拟与服务重启收敛
系统 SHALL 在 `provider_mode="mock"` 下完整模拟异步任务状态推进并生成确定性 PNG 归档，并在控制面重启时自动收敛遗留的非终态任务，防止任务永久卡死在运行态。

#### Scenario: `mock` 模式下零 CU 走通异步任务与归档闭环
- **WHEN** 向运行于 `provider_mode="mock"` 的媒体端点提交异步生成任务
- **THEN** 任务以 `0 CU` 经 `queued -> running -> succeeded` 完成，写入确定性 PNG 至 `ArtifactObjectStore` 并关联 `image_generations` 永久画廊记录

#### Scenario: 控制面重启后自动标记遗留孤儿任务为失败
- **WHEN** 控制面进程在存在 `status IN ('queued', 'downloading', 'running', 'uploading')` 任务期间意外重启
- **THEN** 启动恢复流程自动将这些未完成任务收敛为 `status="failed"` 并记录脱敏错误码 `CONTROL_PLANE_RESTARTED`，避免前端无限轮询

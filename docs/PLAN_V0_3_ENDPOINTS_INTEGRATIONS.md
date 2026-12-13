# Colab.casa v0.3.0 架构与实施计划（Pi Review 修正版 v1.1）

> **编制日期**：2026-12-14  
> **修订说明**：已完成独立 `pi-review`（`opencode-go/deepseek-v4.1-flash`，只读核对架构与后端源码），全量吸收 1 项 P0（Webhook SSRF/DNS Rebinding）与 10 项 P1（Runtime 租约对账、响应通道与 Token 注入、全局护栏与并发上限、Webhook 白名单脱敏、作用域闭合、`tach.toml` 边界）审查结论并修订方案。  
> **核心目标**：让任意外部业务项目（如 `linuxband`、内容站点、CI、AI Agent）通过**标准兼容 API（OpenAI Embeddings / Chat Completions + Cohere/Jina Rerank）**与 **Webhook 异步回调**按需拉起 Colab / SSH / RunPod 算力，并在空闲超时后自动释放回零消耗（Scale-to-Zero）。

---

## 1. 安全与架构硬约束（Pi Review 加固后）

1. **Webhook SSRF 与出站脱敏硬约束（修复 P0-1 & P1-7）**
   - **防 DNS Rebinding / 重定向**：校验阶段解析全部 A/AAAA 并逐条拒绝 loopback / RFC1918 私网 / link-local / ULA / multicast / 未指定地址；**投递阶段将已校验的 IP 钉死连接**（保留原 `Host` 与 TLS SNI），硬性 `follow_redirects=False`（遇 3xx 记失败），拒绝 `userinfo@host`。
   - **云元数据永久硬拒**：即使开启 `COLAB_CASA_ALLOW_PRIVATE_WEBHOOKS=1`（放行本机 `127.0.0.1` 与私网回调），也**永久拒绝 `169.254.0.0/16` 与 `fe80::/10` 链路本地/云元数据段**。
   - **防盲 SSRF Oracle**：`POST /api/v1/webhooks/{id}/test` 仅返回 `{"status": "delivered"|"failed", "http_status": int|null, "error_class": str|null}`，不回显对端响应 body。
   - **严格白名单事件 Payload**：禁止序列化完整 `JobRecord.payload`（避免泄露 `env_vars`），仅发送白名单字段（`event_id`, `event_type`, `timestamp`, `job_id`, `template_name`, `status`, `runtime_cleanup_state`, `error_code`, `accelerator`, `estimated_cu`）。
   - **HMAC-SHA256 签名**：Secret 加密存于本地 Vault，出站附带 `X-ColabCasa-Timestamp` 与 `X-ColabCasa-Signature: sha256=<hex>`，异步 3 次指数退避重试。

2. **Scale-to-Zero 租约纳入 Reconciler & 统一护栏（修复 P1-1, P1-5, P1-6, P1-10）**
   - **Runtime 所有权与重启恢复**：`model_endpoints` 增加 `lease_epoch`、`last_health_at`、`health_failures`；`runtimes` 记录 `kind`（`job` / `endpoint`）；控制平面启动及周期性 `reconcile_once()` 统一核对超时/孤儿端点 Runtime 并执行 `stop_runtime`，彻底杜绝重启后 GPU 泄漏。
   - **统一准入护栏**：所有端点 `wake` / `embeddings` / `rerank` / `chat/completions` 必须经过 `ControlPlaneServices` 统一准入函数，严格校验 `gpu_kill_switch`、`AccountStatus.FROZEN` / `DISABLED`、`max_monthly_cu` 与端点 `max_daily_cu`（单条原子 SQL 按 UTC 日期重置，避免跨日并发竞态）。
   - **账号级/全局并发上限**：新增 `max_warm_endpoints_per_account`（默认 `1`）与 `max_total_warm_endpoints`（默认 `2`），超限返回 `503 Service Unavailable` + `Retry-After`，防止多端点并发冷启动风暴。

3. **推理响应独立通道 & Worker Token 文件注入（修复 P1-2, P1-3）**
   - **独立响应通道**：不从 `ExecResult.stdout`（1MB 截断 + 日志脱敏）解析推理结果；远端环回调用脚本将原始 JSON 写入临时文件，控制平面通过 `provider.download()` 读取原始字节（受 16 MB 显式上限保护，超限返回 `RESPONSE_TOO_LARGE`），彻底避免向量 JSON 截断或模型输出被 `[REDACTED]` 篡改。
   - **Token 文件注入**：一次性 `X-Worker-Token` 不经 `--env`（防 `/proc/<pid>/cmdline` 泄露），而是写入本地 0600 临时文件经 `provider.upload()` 下发，远端 Worker 读取后立即 `unlink`；同时在 `LogSanitizer` 新增 `(?i)x-worker-token` 脱敏规则。
   - **独立日志命名空间**：端点推理使用 `ep-{endpoint_id}-{req_id}`，避免污染或无限追加单一日志文件。

4. **最小权限作用域闭合（修复 P1-8）**
   - `endpoints:invoke`：仅允许推理（`embeddings`/`rerank`/`chat/completions`）与 `wake`；
   - `endpoints:manage`：允许创建 / 删除 / 强制 `sleep`（`admin` 作为超集兼容）；
   - `webhooks:manage`：允许 Webhook 管理与测试（`admin` 作为超集兼容）；
   - 文档与 UI 明确提示：给外部业务项目签发 Key 时仅勾选 `endpoints:invoke`（如需查任务列表再加 `jobs:read`），**勿随意授予 `jobs:write`**（防任意脚本执行）。

5. **`tach.toml` 精确模块依赖清单（修复 P1-9）**
   - 保持 `api.py` 仅依赖 `["colab_casa.models", "colab_casa.services"]`（不直接 import `endpoints` / `webhooks`）；
   - 新增模块：
     - `colab_casa.webhooks` → `depends_on = ["colab_casa.config", "colab_casa.models", "colab_casa.security", "colab_casa.storage"]`
     - `colab_casa.endpoints` → `depends_on = ["colab_casa.config", "colab_casa.estimator", "colab_casa.models", "colab_casa.providers", "colab_casa.security", "colab_casa.storage"]`
   - 扩展依赖：
     - `colab_casa.scheduler` += `["colab_casa.webhooks"]`
     - `colab_casa.services` += `["colab_casa.endpoints", "colab_casa.webhooks"]`
     - `colab_casa.app` += `["colab_casa.endpoints", "colab_casa.webhooks"]`

---

## 2. REST API 契约

### 2.1 模型端点（Scale-to-Zero）
| Method | Endpoint | Scope | 说明 |
|---|---|---|---|
| `GET` | `/api/v1/endpoints` | `jobs:read` / `endpoints:invoke` | 列出端点、实时状态（`sleeping`/`warming`/`warm`/`stopping`/`error`）、剩余 TTL 与今日预估 CU |
| `POST` | `/api/v1/endpoints` | `endpoints:manage` | 创建按需端点（含 `UNIQUE(account_id, name)` 与 DB 级 `CHECK` 约束） |
| `DELETE` | `/api/v1/endpoints/{id}` | `endpoints:manage` | 先释放活跃 Runtime 再删除端点 |
| `POST` | `/api/v1/endpoints/{id}/wake` | `endpoints:invoke` | 手动预热（返回 `202`） |
| `POST` | `/api/v1/endpoints/{id}/sleep` | `endpoints:manage` | 立即休眠并释放 GPU |
| `POST` | `/api/v1/endpoints/{id}/embeddings` | `endpoints:invoke` | OpenAI `/v1/embeddings` 兼容（支持 `wait: bool = true`，冷启动可选等待或 `503 Retry-After`） |
| `POST` | `/api/v1/endpoints/{id}/rerank` | `endpoints:invoke` | Cohere/Jina `/v1/rerank` 兼容（`query`, `documents`, `top_n`） |
| `POST` | `/api/v1/endpoints/{id}/chat/completions` | `endpoints:invoke` | OpenAI `/v1/chat/completions` 兼容（非流式，支持 Qwen 8B/27B/35B AWQ/FP8） |

### 2.2 Webhook 管理
| Method | Endpoint | Scope | 说明 |
|---|---|---|---|
| `GET` | `/api/v1/webhooks` | `webhooks:manage` | 列出 Webhook（不返回 secret） |
| `POST` | `/api/v1/webhooks` | `webhooks:manage` | 创建 Webhook（SSRF 校验 + 一次性返回签名 Secret，Vault 加密存盘） |
| `DELETE` | `/api/v1/webhooks/{id}` | `webhooks:manage` | 删除 Webhook |
| `POST` | `/api/v1/webhooks/{id}/test` | `webhooks:manage` | 发送脱敏测试事件，返回 `{status, http_status, error_class}` |
| `GET` | `/api/v1/webhooks/{id}/deliveries` | `webhooks:manage` | 查看最近 50 条投递历史 |

---

## 3. 四阶段实施路线

| Phase | 主题 | 核心交付与验收 |
|---|---|---|
| **Phase 1** | Webhook 异步回调系统（SSRF 防护 + HMAC 签名） | `config.py` / `models.py` / `storage.py` / `webhooks.py` / `scheduler.py` / `services.py` / `api.py` / `tach.toml` + SSRF（含 169.254 硬拒与重定向拒绝）与 HMAC 签名全套单测 |
| **Phase 2** | Scale-to-Zero 按需模型端点核心引擎 | `storage.py`（`model_endpoints` + `runtimes.kind`）/ `endpoints.py`（`EndpointManager`、单飞锁、文件注入 Token、download 响应通道、原子日预算、账号并发上限、Reconciler 回收、MockProvider 完整 OpenAI/Cohere 仿真）/ `api.py` + 全套单测 |
| **Phase 3** | Web UI「模型端点（Endpoints）」与「接入集成（Integrations）」工作台 | 侧栏新增「模型端点」与「接入集成」：端点创建/预热/休眠/在线试跑；Scoped API Key 签发/吊销；Webhook 管理与测试；`curl` / OpenAI Python & TS SDK / Rerank / MCP JSON 一键代码生成 |
| **Phase 4** | 客户端 SDK 样例 + 全链路 5 门禁与 Playwright 验收 | `examples/integrations/python/colab_casa_client.py` 与 `examples/integrations/typescript/colabCasaClient.ts`；`VM 290` 后端 5 门禁（`ruff`/`ty`/`tach`/`deptry`/`pytest`）+ `VM 291` Playwright 实机验证与本地预览更新 |
